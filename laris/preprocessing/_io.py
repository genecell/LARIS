"""
Input adapters for LARIS.

Lets the LARIS pipeline accept a cytome dataset (a ``.cytome`` path or an
open ``cytome.CytomeDataset``) anywhere an expression AnnData is expected.

LARIS only ever needs the expression of the ligand/receptor genes plus cell
metadata and spatial coordinates, so cytome sources are converted by
streaming just that gene subset into a small in-memory AnnData
(:func:`readCytome`), and the existing AnnData code paths run unchanged.
This makes cytome and AnnData inputs produce identical results by
construction.

cytome is an optional dependency: ``pip install laris[cytome]``.
"""

import warnings
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad


def _import_cytome():
    try:
        import cytome
    except ImportError as exc:
        raise ImportError(
            "Reading a .cytome dataset requires the optional cytome "
            "dependency.\n    pip install 'laris[cytome]'   (or: pip install cytome)\n"
            "AnnData input does not need it."
        ) from exc
    return cytome


def _looks_like_cytome_dataset(obj) -> bool:
    """Pure type test for a cytome Dataset instance (no liveness probe).

    Duck-typed on the class module and name (mirrors
    ``piaso.utils._cytome_compat``), so it accepts Dataset subclasses and
    never imports cytome — the check works when cytome is not installed.
    """
    if isinstance(obj, (str, Path)):
        return False
    cls = type(obj)
    module = cls.__module__ or ""
    return "cytome" in module.lower() and "dataset" in cls.__name__.lower()


def _assert_cytome_open(obj) -> None:
    """Raise an actionable error if ``obj`` is a closed cytome Dataset.

    Surfaces the closed state at the LARIS entry point instead of a
    confusing ``sqlite3.ProgrammingError`` deep inside a matrix read.
    Closed datasets are NOT auto-reopened: ``ds.close()`` is explicit user
    intent. Same behavior as PIASO's cytome compatibility layer.
    """
    if not _looks_like_cytome_dataset(obj):
        return
    check = getattr(obj, "_check_open", None)
    if callable(check):
        check()
        return
    is_closed = getattr(obj, "is_closed", None)
    if callable(is_closed):
        is_closed = is_closed()
    if is_closed is True:
        path = getattr(obj, "path", "<unknown>")
        raise RuntimeError(
            f"cytome Dataset is closed (path: {path}). "
            f"Re-open with cytome.open(...) and retry, or pass the path "
            f"string directly to the function."
        )


def _is_cytome_source(obj) -> bool:
    """True if ``obj`` is a cytome Dataset or a path to a .cytome/.db file.

    A *closed* Dataset raises ``RuntimeError`` (actionable message) instead
    of silently returning True — matching PIASO's `is_cytome_input`.
    """
    if isinstance(obj, (str, Path)):
        s = str(obj)
        return s.endswith('.cytome') or s.endswith('.db')
    if _looks_like_cytome_dataset(obj):
        _assert_cytome_open(obj)
        return True
    return False


def _open_cytome(source):
    """Return ``(ds, opened_here)`` for a path-or-Dataset cytome source.

    An already-open Dataset is returned as-is with ``opened_here=False``
    (the caller owns its lifecycle); a path is opened here and the caller
    must close it.
    """
    if isinstance(source, (str, Path)):
        cytome = _import_cytome()
        return cytome.open(source), True
    return source, False



def _strip_embedding_prefix(key: str, modality: str = 'RNA'):
    """Short obsm name for a cytome embedding key, or None if not ours.

    Cytome 0.2.6 renamed embeddings from ``{modality}_obsm_{key}`` to
    ``{modality}_{key}``; both generations remain readable, so both forms
    must resolve. Never hard-code either literal.
    """
    for prefix in (f"{modality}_obsm_", f"{modality}_"):
        if key.startswith(prefix):
            return key[len(prefix):]
    return None


def _obsm_names_for(key: str, modality: str = 'RNA'):
    """Every obsm name a cytome embedding key should be exposed under.

    ``cytome.from_anndata`` drops the scanpy ``X_`` prefix when it stores an
    embedding (``obsm['X_spatial']`` -> ``RNA_spatial``) and ``to_anndata``
    puts it back. Stripping only the modality prefix therefore yields
    ``spatial`` where the writer's own reader yields ``X_spatial``, so
    LARIS's default ``use_rep_spatial='X_spatial'`` raised KeyError on any
    single-key file. Expose both spellings - they share one array, so the
    alias is free - and callers work whichever name they pass.
    """
    short = _strip_embedding_prefix(key, modality)
    if short is None:
        return ()
    if short.startswith('X_'):
        return (short, short[2:])
    return (f'X_{short}', short)


def _resolve_x_layer(ds, modality: str = 'RNA') -> str:
    """Bare name of the layer holding what was ``adata.X``.

    cytome < 0.3.0 stored ``adata.X`` as ``{modality}_counts`` whatever it
    contained. cytome 0.3.0 keeps that name only for genuine raw integer
    counts and writes ``{modality}_data`` otherwise, so a hard-coded
    'counts' raises ``KeyError`` on any file converted from normalised
    expression - which is what LARIS is normally given.

    The dataset records which matrix was ``X`` in ``_anndata_X_layer``, and
    that is authoritative on both generations. The name-based fallbacks
    only run for files that predate the metadata or were built by hand.
    """
    prefix = f'{modality}_'
    recorded = None
    try:
        recorded = ds.metadata.get('_anndata_X_layer')
    except Exception:
        recorded = None
    if recorded:
        return recorded[len(prefix):] if recorded.startswith(prefix) else recorded

    matrices = [m for m in ds.list_matrices() if m.startswith(prefix)]
    for candidate in (f'{prefix}data', f'{prefix}counts'):
        if candidate in matrices:
            return candidate[len(prefix):]
    if len(matrices) == 1:
        return matrices[0][len(prefix):]
    raise ValueError(
        f"Cannot tell which {modality} matrix holds the expression to use "
        f"(found {matrices or 'none'}). Pass layer= explicitly."
    )


def _spatial_uns_from(source) -> dict:
    """A scanpy-style ``uns['spatial']`` dict from any source, or ``{}``.

    Cytome first (the ``spatial_images`` accessor, cytome >= 0.2.6), then
    AnnData ``uns``. A file-backed image whose decoder is missing (PIL for
    PNG/JPEG, tifffile for TIFF, imagecodecs for JPEG-2000 OME-TIFF)
    degrades to no-image with a warning rather than failing a plot.

    Adapted from ``piaso.plotting._spatial_image`` (PIASO 1.2.2); kept as a
    copy so LARIS installs without piaso-tools. Keep the two in step if the
    overlay contract changes.
    """
    if isinstance(source, (str, Path)):
        if not _is_cytome_source(source):
            return {}
        try:
            ds, opened = _open_cytome(source)
        except Exception as exc:  # unreadable path: no image, not a crash
            warnings.warn(f"could not read spatial images from {source!r}: {exc}")
            return {}
        try:
            return _spatial_uns_from(ds)
        finally:
            if opened:
                ds.close()
    acc = getattr(source, 'spatial_images', None)
    if acc is not None:
        try:
            # Materialised: readCytome returns a detached AnnData that the
            # caller may write to h5ad, and anndata's writer rejects a lazy
            # image proxy in `uns`. Callers holding the Dataset open can use
            # `ds.spatial_images.as_uns()` directly for the lazy form.
            try:
                return acc.as_uns(lazy=False) or {}
            except TypeError:            # cytome < 0.4 has no `lazy` argument
                return acc.as_uns() or {}
        except ImportError as exc:      # optional decoder missing
            warnings.warn(f"spatial image present but not decodable: {exc}")
            return {}
        except Exception as exc:        # e.g. tifffile needs imagecodecs
            warnings.warn(f"spatial image could not be read: {exc}")
            return {}
    uns = getattr(source, 'uns', None)
    if uns is not None and 'spatial' in uns and isinstance(uns['spatial'], dict):
        return uns['spatial']
    return {}


def _cytome_gene_names(ds, gene_name_column: str = 'auto') -> pd.Index:
    """Gene names of a cytome, one per stored feature column, in file order.

    'auto' uses ``symbol`` where present and fills the gaps from
    ``gene_id`` (``cytome.from_anndata`` stores AnnData var_names in
    ``gene_id`` and leaves ``symbol`` empty). Position ``i`` of the result
    names stored column ``i``, so it doubles as the column index used by
    :func:`_read_cytome_columns`.
    """
    genes_df = ds.genes.to_pandas()
    if gene_name_column == 'auto':
        symbols = genes_df.get('symbol')
        gene_ids = genes_df.get('gene_id')
        if symbols is None and gene_ids is None:
            raise KeyError(
                f"Neither 'symbol' nor 'gene_id' found in the cytome "
                f"genes table (available: {list(genes_df.columns)}). "
                f"Pass gene_name_column= explicitly."
            )
        if symbols is None:
            symbols = gene_ids.astype(str)
        elif gene_ids is not None:
            symbols = symbols.where(symbols.notna(), gene_ids).astype(str)
        else:
            symbols = symbols.astype(str)
    else:
        if gene_name_column not in genes_df.columns:
            raise KeyError(
                f"Column {gene_name_column!r} not found in the cytome genes "
                f"table (available: {list(genes_df.columns)}). Pass "
                f"gene_name_column= explicitly."
            )
        symbols = genes_df[gene_name_column].astype(str)
    return pd.Index(np.asarray(symbols), dtype=object)



def _name_genes_by_column(ds, adata, gene_name_column: str) -> None:
    """Name a whole-file read's genes as every other LARIS cytome read does (v0.16.2).

    ``cytome.to_anndata`` indexes var by the unique ``gene_id`` column. A cytome
    written from an AnnData with 10x ``var['gene_ids']`` (or a symbol column such
    as ``feature_name``) holds Ensembl ids there and the readable names in
    ``symbol``. Until v0.16.1 ``readCytome(path)`` therefore returned Ensembl ids,
    while ``readCytome(path, genes=...)``, ``prepareLRInteraction``,
    ``prepareLRBackground`` and ``runLARIS`` on the same file used
    :func:`_cytome_gene_names`. ``var['gene_id']`` keeps the ids. Names are not
    made unique: a repeated symbol stays repeated, as in the AnnData the cytome
    was written from. A modality whose features are not the genes table (no
    ``gene_id`` column, or other ids) keeps the names cytome gives it.
    """
    if 'gene_id' not in adata.var.columns:
        return
    genes_df = ds.genes.to_pandas()
    var_ids = adata.var['gene_id'].astype(str).to_numpy()
    if 'gene_id' not in genes_df.columns or not np.array_equal(
            genes_df['gene_id'].astype(str).to_numpy(), var_ids):
        return
    adata.var_names = _cytome_gene_names(ds, gene_name_column)
    adata.var.index.name = None

def _read_cytome_columns(ds, modality: str, layer: str, feat_indices,
                         batch_size: int = 4096) -> sp.csr_matrix:
    """Stored feature columns as a cells x features CSR matrix.

    One streaming pass over the on-disk chunks (``ds.iter_chunks`` with a
    column mask). The result stays sparse and keeps the **stored dtype and
    values**, so a gene-subset read equals the same columns of a whole-file
    read (``ds.to_anndata``) exactly.

    ``cytome.read_feature_columns``, used here up to v0.14.0, densifies to
    an n_cells x features **float32** array instead: that costs
    n_cells x features x 4 bytes (8.5 GB for 500,000 cells and 4,240
    genes) and rounds float64 data, so subset reads and whole-file reads of
    the same file disagreed beyond float32 precision.
    """
    fi = np.asarray(feat_indices, dtype=np.int64)
    n_cells = int(ds.n_cells)
    parts, rows = [], []
    for chunk, idx in ds.iter_chunks(modality=modality, layer=layer,
                                     col_mask=fi, batch_size=batch_size):
        parts.append(chunk if sp.issparse(chunk) else sp.csr_matrix(chunk))
        rows.append(np.asarray(idx, dtype=np.int64))
    if not parts:
        return sp.csr_matrix((n_cells, fi.size), dtype=np.float32)
    X = sp.vstack(parts, format='csr')
    r = np.concatenate(rows)
    if r.size == n_cells and np.array_equal(r, np.arange(n_cells)):
        return X
    # Chunks out of order or rows missing: place every row by its global
    # cell index (missing cells stay empty), as a whole-file read would.
    coo = X.tocoo()
    return sp.csr_matrix((coo.data, (r[coo.row], coo.col)),
                         shape=(n_cells, fi.size), dtype=X.dtype)


def _restore_cell_dtypes(ds, obs: pd.DataFrame) -> pd.DataFrame:
    """Give ``obs`` the column dtypes ``ds.to_anndata`` restores.

    The cells table stores categoricals as plain strings; ``to_anndata``
    restores them (and bool / integer columns) from the file's column
    metadata. Gene-subset reads skipped that, so a label column came back
    as ``object`` instead of ``category`` - and COSG then took a different
    floating-point route: cell type specificity differed by up to 1.2e-14
    from a whole-file read of the same data (Xenium benchmark, 10,000
    cells), enough to move interaction scores in the last bit.

    Uses cytome's own restorer so both reads cannot drift apart; it is not
    public cytome API, so on any failure ``obs`` is returned as stored.
    """
    try:
        from cytome.io.convert_anndata import _restore_column_dtypes
        return _restore_column_dtypes(ds._conn, "cells", obs)
    except Exception:
        return obs


def readCytome(
    source,
    genes: Optional[List[str]] = None,
    modality: str = 'RNA',
    layer: str = 'auto',
    gene_name_column: str = 'auto',
    obs_name_column: str = 'barcode',
) -> ad.AnnData:
    """
    Read a cytome dataset (optionally a gene subset) into an AnnData.

    Parameters
    ----------
    source : str, Path or cytome.CytomeDataset
        Path to a ``.cytome`` file, or an open dataset.
    genes : list of str, optional
        Gene names to load. When given, only these genes' expression is
        streamed from disk (one pass, sparse, in the stored dtype, so the
        values equal the same columns of a whole-file read) — for LARIS this is
        the union of ligand and receptor names, typically a few thousand
        genes. Genes absent from the dataset are silently skipped here;
        `prepareLRInteraction` reports them through its `unmatched`
        handling. When None, the full matrix is materialized via
        ``cytome.to_anndata``; its genes are named by `gene_name_column` as
        for a subset, and ``var['gene_id']`` keeps the cytome's ids.
    modality : str, default='RNA'
        Cytome modality to read.
    layer : str, default='auto'
        Matrix layer within the modality (``{modality}_{layer}``). 'auto'
        reads whichever matrix the file records as having been
        ``adata.X`` - ``counts`` on cytome < 0.3.0 and on genuine raw
        counts, ``data`` on 0.3.0+ files converted from normalised
        expression. Pass a name to override.
    gene_name_column : str, default='auto'
        Column of the cytome genes table holding the gene names that match
        the LR database. 'auto' uses ``symbol`` where present and falls back
        to ``gene_id`` (``cytome.from_anndata`` stores AnnData var_names in
        ``gene_id`` and leaves ``symbol`` empty; GTF-annotated datasets
        carry readable names in ``symbol``, and so does a cytome written
        from an AnnData with 10x ``var['gene_ids']``, whose Ensembl ids
        go to ``gene_id``). Whole-file and subset reads alike use it;
        until v0.16.1 a whole-file read ignored it and kept ``gene_id``.
        Pass ``'gene_id'`` for the ids.
    obs_name_column : str, default='barcode'
        Column of the cytome cells table to use as ``obs_names``.

    Returns
    -------
    AnnData
        With ``.X`` (CSR), ``.obs`` from the cells table, and every
        each embedding exposed under its short obsm key (``RNA_spatial``
        or the pre-0.2.6 ``RNA_obsm_X_spatial`` both give
        ``obsm['spatial']`` / ``obsm['X_spatial']``), and, when the
        dataset stores tissue images (cytome >= 0.2.6),
        ``uns['spatial']`` in the scanpy convention.
    """
    _import_cytome()                       # clear error if cytome is missing
    ds, opened_here = _open_cytome(source)
    try:
        if layer == 'auto':
            layer = _resolve_x_layer(ds, modality)
        if genes is None:
            adata = ds.to_anndata(modality=modality, layer=layer)
            if not sp.issparse(adata.X):
                adata.X = sp.csr_matrix(adata.X)
            _name_genes_by_column(ds, adata, gene_name_column)
            return adata

        symbols = _cytome_gene_names(ds, gene_name_column)
        requested = pd.Index(pd.unique(pd.Series(genes, dtype=str)))
        # Keep the dataset's first occurrence per symbol; preserve requested
        # gene order for a deterministic var_names layout.
        symbol_to_idx = {}
        for idx, symbol in enumerate(symbols):
            if symbol not in symbol_to_idx:
                symbol_to_idx[symbol] = idx
        found = [g for g in requested if g in symbol_to_idx]
        if not found:
            raise ValueError(
                f"None of the {len(requested)} requested genes were found in "
                f"the cytome genes table column {gene_name_column!r}."
            )
        feat_indices = [symbol_to_idx[g] for g in found]

        X = _read_cytome_columns(ds, modality, layer, feat_indices)

        obs = _restore_cell_dtypes(ds, ds.cells.to_pandas().copy())
        if obs_name_column in obs.columns:
            obs.index = obs[obs_name_column].astype(str)
        obs.index.name = None

        adata = ad.AnnData(
            X=X,
            obs=obs,
            var=pd.DataFrame(index=pd.Index(found, name=None)),
        )

        # Embedding names differ across cytome generations: files written
        # before 0.2.6 store obsm arrays as "{modality}_obsm_{key}", 0.2.6+
        # as "{modality}_{key}". Accept BOTH - a hard-coded prefix works on
        # one generation and KeyErrors on the other.
        for key in ds.embeddings.keys():
            names = _obsm_names_for(key, modality)
            if names:
                array = np.asarray(ds.embeddings[key])
                for name in names:
                    adata.obsm[name] = array

        # Tissue images (cytome >= 0.2.6) travel with the data: expose them
        # in the scanpy convention so every downstream consumer - including
        # laris.pl.plotCCCSpatial - needs no cytome-specific branch.
        spatial_uns = _spatial_uns_from(ds)
        if spatial_uns:
            adata.uns['spatial'] = spatial_uns
        return adata
    finally:
        if opened_here:
            ds.close()


def _cytome_cell_table(source, obs_name_column: str = 'barcode') -> pd.DataFrame:
    """The cells table of a cytome as cell metadata, with the cell names
    :func:`readCytome` gives its AnnData. Read without touching the
    expression, so that runLARIS can check a streamed cytome against the LR
    scores (same cells, same order, same labels)."""
    ds, opened_here = _open_cytome(source)
    try:
        obs = _restore_cell_dtypes(ds, ds.cells.to_pandas().copy())
        if obs_name_column in obs.columns:
            obs.index = obs[obs_name_column].astype(str)
        obs.index.name = None
        return obs
    finally:
        if opened_here:
            ds.close()


def _ensure_expression_anndata(
    source,
    genes: Optional[List[str]] = None,
    modality: str = 'RNA',
    layer: str = 'auto',
) -> ad.AnnData:
    """Pass AnnData through; convert cytome sources via :func:`readCytome`."""
    if isinstance(source, ad.AnnData):
        return source
    if _is_cytome_source(source):
        return readCytome(source, genes=genes, modality=modality, layer=layer)
    raise TypeError(
        f"Expected an AnnData, a .cytome/.db path, or an open cytome "
        f"Dataset; got {type(source).__name__}."
    )


# ---------------------------------------------------------------------------
# LR-score cytome objects
# ---------------------------------------------------------------------------
# ``prepareLRInteraction`` produces a cells x LR-pairs matrix. Stored as a
# cytome, that is a dataset whose *features are ligand-receptor pairs*
# rather than genes: it reuses the registered ``RNA`` modality (so every
# cytome reader works, with no new modality registration) but carries a
# single ``RNA_lrscore`` layer and no counts, because there are no counts
# to store. The gene entity table holds the pair names ("Tgfb1::Tgfbr1").

LR_MODALITY = 'RNA'
LR_LAYER = 'lrscore'
LR_MATRIX = f'{LR_MODALITY}_{LR_LAYER}'


def _is_lr_cytome(source) -> bool:
    """True if ``source`` is a cytome holding an LR-score matrix."""
    if not _is_cytome_source(source):
        return False
    ds, opened_here = _open_cytome(source)
    try:
        return LR_MATRIX in ds.list_matrices()
    except Exception:
        return False
    finally:
        if opened_here:
            ds.close()


def _obs_for_cytome(obs: pd.DataFrame, obs_names) -> pd.DataFrame:
    """A cells table for cytome: index materialised, dtypes SQLite-safe."""
    cells = pd.DataFrame(index=range(len(obs)))
    cells['cell_idx'] = np.arange(len(obs))
    cells['barcode'] = np.asarray(obs_names, dtype=str)
    for column in obs.columns:
        if column in ('cell_idx', 'barcode'):
            continue
        values = obs[column]
        # Categoricals and object columns round-trip as plain strings;
        # numeric columns keep their dtype.
        if isinstance(values.dtype, pd.CategoricalDtype) or values.dtype == object:
            cells[column] = values.astype(str).to_numpy()
        elif values.dtype == bool:
            cells[column] = values.astype(np.int64).to_numpy()
        else:
            cells[column] = values.to_numpy()
    return cells


class _LRCytomeWriter:
    """Streaming writer for an LR-score cytome.

    Blocks of rows (cells) are appended as they are computed, so the full
    cells x LR-pairs matrix never has to exist in memory. The underlying
    layer writer is created on the first block so that the on-disk dtype
    matches the computed scores exactly rather than being upcast.
    """

    def __init__(self, output, lr_names, obs, obs_names, obsm,
                 spatial_uns=None, overwrite=False, diffusion=None):
        cytome = _import_cytome()
        output = str(output)
        if Path(output).exists():
            if not overwrite:
                raise FileExistsError(
                    f"{output} already exists. Pass overwrite=True to replace "
                    f"it, or give a different output= path."
                )
            Path(output).unlink()
        self.path = output
        self.n_obs = len(obs_names)
        self.lr_names = list(lr_names)
        self._writer = None
        self._rows_written = 0
        self._obsm = obsm
        self._spatial_uns = spatial_uns or {}
        self._diffusion = diffusion

        self.ds = cytome.create(output)
        self.ds.set_entity('cells', _obs_for_cytome(obs, obs_names))
        self.ds.set_entity('genes', pd.DataFrame({
            'gene_idx': np.arange(len(self.lr_names)),
            'gene_id': self.lr_names,
            'symbol': self.lr_names,
        }))

    def write_block(self, block, row_offset: int) -> None:
        block = sp.csr_matrix(block)
        if self._writer is None:
            self._writer = self.ds.create_layer_writer(
                LR_MATRIX,
                n_rows=self.n_obs,
                n_cols=len(self.lr_names),
                dtype=block.dtype,
                col_entity='genes',
            )
        self._writer.write_chunk(block, row_offset)
        self._rows_written += block.shape[0]

    def close(self) -> str:
        if self._writer is not None:
            self._writer.finalize()
        # add_matrix/create_layer_writer buffer their writes: without an
        # explicit flush the matrix is silently absent from list_matrices()
        # and every later read raises KeyError.
        self.ds.flush()

        for key, array in (self._obsm or {}).items():
            array = np.asarray(array)
            if array.ndim != 2:
                continue
            self.ds.add_embedding(f'{LR_MODALITY}_{key}', array)

        if self._spatial_uns:
            _copy_spatial_images(self._spatial_uns, self.ds)

        stored = _write_diffusion_record(self.ds, self._diffusion)
        self.ds.close()
        if (self._diffusion and not stored
                and not self._diffusion.get('mask_unexpressed', True)):
            # runLARIS must be able to tell an unmasked map from the LARIS
            # score: its P values are defined for the masked score only.
            Path(self.path).unlink(missing_ok=True)
            raise RuntimeError(
                "prepareLRInteraction(mask_unexpressed=False): this cytome "
                "version cannot record the setting with the scores, so the "
                "output was not kept. Use return_type='anndata', or update "
                "cytome.")
        return self.path


DIFFUSION_KEY = 'laris_diffusion'


def _write_diffusion_record(ds, record) -> bool:
    """Store prepareLRInteraction's diffusion settings in the cytome's
    metadata (best effort: a cytome without a metadata store just lacks the
    record, and runLARIS then skips the early check). Returns whether the
    record was stored."""
    if not record:
        return False
    store = getattr(ds, 'metadata', None)
    if store is None:
        return False
    try:
        store[DIFFUSION_KEY] = dict(record)
    except Exception:
        return False
    return True


def _read_diffusion_record(ds):
    store = getattr(ds, 'metadata', None)
    if store is None:
        return None
    try:
        rec = store.get(DIFFUSION_KEY)
    except Exception:
        return None
    return dict(rec) if rec else None


def _copy_spatial_images(spatial_uns: dict, ds) -> None:
    """Copy scanpy-style ``uns['spatial']`` images into a cytome dataset.

    Best effort: a dataset that cannot store images, or an image whose
    decoder is unavailable, warns and leaves the LR cytome imageless rather
    than failing the whole computation. The images remain in the source
    dataset, and can still be passed to plotting via ``img=``.
    """
    add = getattr(ds, 'add_spatial_image', None)
    if add is None:
        return
    for library_id, entry in spatial_uns.items():
        if not isinstance(entry, dict):
            continue
        scalefactors = entry.get('scalefactors')
        for img_key, image in (entry.get('images') or {}).items():
            try:
                add(library_id, img_key, image, scalefactors=scalefactors,
                    replace=True)
            except Exception as exc:
                warnings.warn(
                    f"could not copy tissue image "
                    f"{library_id!r}/{img_key!r} into the LR cytome: {exc}. "
                    f"The image is still available in the source dataset."
                )
                return


def readLRCytome(source, obs_name_column: str = 'barcode') -> ad.AnnData:
    """
    Read an LR-score cytome (written by :func:`prepareLRInteraction`).

    The matrix is streamed back in chunks, so peak memory is one chunk plus
    the assembled result.

    Parameters
    ----------
    source : str, Path or cytome.CytomeDataset
        Path to a ``.cytome`` file holding an ``RNA_lrscore`` matrix, or an
        open dataset.
    obs_name_column : str, default='barcode'
        Column of the cells table to use as ``obs_names``.

    Returns
    -------
    AnnData
        ``.X`` cells x LR pairs (CSR), ``.var_names`` the pair names,
        ``.obs`` from the cells table, ``.obsm`` from the embeddings and,
        when present, ``.uns['spatial']``.

    Notes
    -----
    String columns come back as ``object`` dtype: SQLite storage does not
    preserve pandas categoricals. Cast with ``.astype('category')`` if a
    downstream step needs it.
    """
    ds, opened_here = _open_cytome(source)
    try:
        if LR_MATRIX not in ds.list_matrices():
            raise ValueError(
                f"{source!r} does not contain an LR-score matrix "
                f"({LR_MATRIX!r}; found {ds.list_matrices()}). It looks like "
                f"an expression cytome - pass it as `data=`, not `lr_data=`."
            )
        blocks = [
            sp.csr_matrix(chunk)
            for chunk, _ in ds.iter_chunks(modality=LR_MODALITY, layer=LR_LAYER)
        ]
        X = sp.vstack(blocks).tocsr() if blocks else sp.csr_matrix((0, 0))

        genes_df = ds.genes.to_pandas()
        pair_names = genes_df.get('gene_id', genes_df.get('symbol')).astype(str)

        obs = ds.cells.to_pandas().copy()
        if obs_name_column in obs.columns:
            obs.index = obs[obs_name_column].astype(str)
            obs = obs.drop(columns=[obs_name_column])
        obs = obs.drop(columns=[c for c in ('cell_idx',) if c in obs.columns])
        obs.index.name = None

        lr_adata = ad.AnnData(
            X=X, obs=obs,
            var=pd.DataFrame(index=pd.Index(list(pair_names), name=None)),
        )
        for key in ds.embeddings.keys():
            names = _obsm_names_for(key, LR_MODALITY)
            if names:
                array = np.asarray(ds.embeddings[key])
                for name in names:
                    lr_adata.obsm[name] = array
        spatial_uns = _spatial_uns_from(ds)
        if spatial_uns:
            lr_adata.uns['spatial'] = spatial_uns
        record = _read_diffusion_record(ds)
        if record:
            lr_adata.uns[DIFFUSION_KEY] = record
        return lr_adata
    finally:
        if opened_here:
            ds.close()


def _ensure_lr_anndata(source) -> ad.AnnData:
    """Pass an AnnData through; read an LR cytome into one."""
    if isinstance(source, ad.AnnData):
        return source
    if _is_cytome_source(source):
        return readLRCytome(source)
    raise TypeError(
        f"Expected an AnnData of LR scores, a .cytome/.db path, or an open "
        f"cytome Dataset; got {type(source).__name__}."
    )
