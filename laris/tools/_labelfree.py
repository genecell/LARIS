"""Label-free spatial association of a ligand with its receptor (v0.17.0).

One number per LR pair, without cell type labels: are the cells around a
ligand-carrying cell richer in the receptor than the tissue average? It is
a bivariate spatial association in the family of Lee's L (Lee 2001) and
the bivariate Moran statistic, computed on values per unit of sequencing
depth without the log, with row-normalised weights and without the
products of ligand and receptor in the same cell.
"""
import warnings
from typing import Optional, Union

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import _utils

__all__ = ['spatialAssociation']

# cells per block when the smoothed values are formed
_BLOCK = 4096
# the columns this module adds to a table of LR pairs
COLUMNS = ['spatial_association', 'spatial_association_z',
           'spatial_association_depth_adjusted', 'n_cells_ligand',
           'n_cells_receptor']


# ---------------------------------------------------------------------------
# the statistic
# ---------------------------------------------------------------------------
def _row_normalised_weights(X_spatial, obs_names, sections,
                            number_nearest_neighbors, sigma):
    """The diffusion weights of :func:`prepareLRInteraction` (the nearest
    cells and the cell itself, exponential kernel), each row divided by its
    sum, so that a smoothed value is a weighted mean over the neighbourhood."""
    W = _utils._sectioned_kneighbors_graph(
        np.asarray(X_spatial, dtype=np.float64),
        n_neighbors=number_nearest_neighbors,
        sections=sections,
        mode='distance',
        include_self=True,
        tie_breaker=np.asarray(obs_names, dtype=str),
    )
    W = sp.csr_matrix(_utils._apply_knn_kernel(W, sigma=sigma),
                      dtype=np.float64)
    rs = np.asarray(W.sum(axis=1)).ravel()
    return (sp.diags(1.0 / np.where(rs > 0, rs, 1.0)) @ W).tocsr()


def _association(X, ligand_idx, receptor_idx, Wn, design=None,
                 block_size: Optional[int] = None) -> np.ndarray:
    """The statistic for every pair ``(ligand_idx[k], receptor_idx[k])``.

    With ``l`` and ``r`` the two genes' values over the cells, each with the
    span of ``design`` removed (``design=None`` removes the mean), and
    ``K = Wn' Wn``:

        L = (l' K r - sum_i K_ii l_i r_i) / (|l| |r|)

    ``l' K r = (Wn l) . (Wn r)`` compares the two smoothed maps; the second
    term takes out what one cell contributes through its own ligand times
    its own receptor, so that co-expression in the same cells is not read
    as a spatial association. Everything is accumulated from sparse
    products; no cells x genes dense matrix is formed.

    ``X`` is cells x genes; ``design`` is cells x p and must contain the
    constant column. Returns NaN for a pair with a gene that has no
    variation left.
    """
    X = sp.csr_matrix(X, dtype=np.float64)
    n, G = X.shape
    li = np.asarray(ligand_idx, dtype=np.int64)
    ri = np.asarray(receptor_idx, dtype=np.int64)
    D = (np.ones((n, 1), dtype=np.float64) if design is None
         else np.asarray(design, dtype=np.float64))
    if D.ndim != 2 or D.shape[0] != n:
        raise ValueError("design must be a cells x p array")
    Wn = sp.csr_matrix(Wn, dtype=np.float64)
    kd = np.asarray(Wn.multiply(Wn).sum(axis=0)).ravel()      # diag(Wn' Wn)

    # per gene: the regression on the design, and the residual sum of squares
    DtX = np.asarray(X.T @ D).T                                # p x G
    # pinv, not solve: a design column without variation (every cell at the
    # same depth) must not break the projection
    beta = np.linalg.pinv(D.T @ D) @ DtX                       # p x G
    xx = np.asarray(X.multiply(X).sum(axis=0)).ravel()
    ss = xx - np.einsum('pg,pg->g', DtX, beta)
    Xk = (sp.diags(kd) @ X).tocsr()                            # rows weighted by K_ii
    v = np.asarray(Xk.T @ D).T                                 # p x G: D' (K_ii x)
    Bk = D.T @ (kd[:, None] * D)

    # smoothed terms, in blocks of cells
    step = int(block_size or _BLOCK)
    p = D.shape[1]
    u = np.zeros((p, G), dtype=np.float64)                     # (Wn D)' (Wn x)
    Amat = np.zeros((p, p), dtype=np.float64)                  # (Wn D)' (Wn D)
    c1 = np.zeros(len(li), dtype=np.float64)                   # (Wn l) . (Wn r)
    for start in range(0, n, step):
        Wb = Wn[start:start + step]
        S = (Wb @ X).tocsc()
        WD = np.asarray(Wb @ D)
        u += np.asarray(S.T @ WD).T
        Amat += WD.T @ WD
        c1 += np.asarray(S[:, li].multiply(S[:, ri]).sum(axis=0)).ravel()
    Xc = X.tocsc()
    c2 = np.asarray(Xk.tocsc()[:, li].multiply(Xc[:, ri]).sum(axis=0)).ravel()

    bL, bR = beta[:, li], beta[:, ri]
    smooth = (c1 - np.einsum('pk,pk->k', bR, u[:, li])
              - np.einsum('pk,pk->k', bL, u[:, ri])
              + np.einsum('pk,pq,qk->k', bL, Amat, bR))
    same_cell = (c2 - np.einsum('pk,pk->k', bR, v[:, li])
                 - np.einsum('pk,pk->k', bL, v[:, ri])
                 + np.einsum('pk,pq,qk->k', bL, Bk, bR))
    # a gene is constant (after the design) when its residual sum of squares
    # is at rounding level relative to its raw sum of squares
    ok = ss > 1e-12 * np.maximum(xx, 1e-300)
    den = np.sqrt(np.where(ok[li] & ok[ri], ss[li] * ss[ri], np.nan))
    return (smooth - same_cell) / den


def _null_spread(Wn, block_size: Optional[int] = None) -> float:
    """Standard deviation of the statistic for two genes placed over the
    cells at random, independently of each other.

    The statistic is ``u' M v`` with ``M = K - diag K``, ``K = Wn' Wn``, and
    ``u``, ``v`` the two genes' centred values scaled to unit length. Over
    independent random placements of both, ``E[u u'] = P / (n - 1)`` with
    ``P`` the centring matrix, so the mean is 0 and the variance is exactly

        ||P M P||_F^2 / (n - 1)^2
          = (||M||_F^2 - (2/n) ||M 1||^2 + (1' M 1)^2 / n^2) / (n - 1)^2

    for any two vectors, however sparse or skewed. It is one number of the
    graph: it does not depend on how widely the two genes are expressed.
    ``||K||_F`` is computed from ``Wn Wn'`` in blocks of rows
    (``||A'A||_F = ||AA'||_F``).
    """
    Wn = sp.csr_matrix(Wn, dtype=np.float64)
    n = Wn.shape[0]
    if n < 2:
        return 0.0
    Wt = Wn.T.tocsr()
    step = int(block_size or _BLOCK)
    total = 0.0
    for start in range(0, n, step):
        G = Wn[start:start + step] @ Wt
        total += float(G.multiply(G).sum())
    kd = np.asarray(Wn.multiply(Wn).sum(axis=0)).ravel()
    frob2 = total - float((kd ** 2).sum())                     # ||M||_F^2
    m1 = np.asarray(Wt @ np.asarray(Wn.sum(axis=1)).ravel()).ravel() - kd   # M 1
    var = (frob2 - 2.0 * float(m1 @ m1) / n + float(m1.sum()) ** 2 / n ** 2)
    return float(np.sqrt(max(var, 0.0)) / (n - 1))


# ---------------------------------------------------------------------------
# the input: values per unit of depth, without the log
# ---------------------------------------------------------------------------
def _resolve_library_size(adata, library_size):
    if library_size is None:
        return None
    if isinstance(library_size, str):
        if library_size not in adata.obs:
            raise KeyError(f"library_size={library_size!r} is not a column of .obs")
        depth = np.asarray(adata.obs[library_size], dtype=np.float64)
    else:
        depth = np.asarray(library_size, dtype=np.float64).ravel()
        if depth.shape[0] != adata.n_obs:
            raise ValueError(
                f"library_size has {depth.shape[0]} values for "
                f"{adata.n_obs} cells")
    if not np.all(np.isfinite(depth)) or np.any(depth <= 0):
        raise ValueError("library_size must be finite and positive for every cell")
    return depth


# Ratios to a cell's smallest value, and values, above these carry no
# evidence: the tolerance that absorbs float32 rounding no longer tells a
# whole number from any other number there.
_RATIO_CAP = 100.0
_WHOLE_CAP = 1.0e4
# a log1p value times log(base) above this is not a log value (e^25 = 7e10)
_LOG_CAP = 25.0
# rows with evidence needed before the values decide anything
_MIN_ROWS = 20
# the smallest count of a cell that is still recognised (deep or binned data)
_MAX_SMALLEST_COUNT = 30


def _sample_rows(M, n_rows: int = 2000, min_values: int = 4):
    """The non-zero values of up to ``n_rows`` rows that hold at least
    ``min_values`` of them, evenly spread over the matrix (no random draw).
    ``M`` is read and never changed."""
    if sp.issparse(M):
        M = M if M.format == 'csr' else M.tocsr()
        rows = np.flatnonzero(np.diff(M.indptr) >= min_values)
        if rows.size > n_rows:
            rows = rows[np.linspace(0, rows.size - 1, n_rows).astype(np.int64)]
        out = (np.asarray(M.data[M.indptr[i]:M.indptr[i + 1]], dtype=np.float64)
               for i in rows)
    else:
        M = np.asarray(M)
        rows = np.arange(M.shape[0])
        if rows.size > 4 * n_rows:
            rows = rows[np.linspace(0, rows.size - 1, 4 * n_rows).astype(np.int64)]
        out = (np.asarray(M[i], dtype=np.float64).ravel() for i in rows)
    kept = []
    for v in out:
        v = v[v != 0]
        if v.size >= min_values:
            kept.append(v)
    if len(kept) > n_rows:
        kept = [kept[i] for i in
                np.linspace(0, len(kept) - 1, n_rows).astype(np.int64)]
    return kept


def _has_negative(M) -> bool:
    """Whether any value is below zero (a NaN beside it does not hide it)."""
    values = M.data if sp.issparse(M) else np.asarray(M)
    if not values.size:
        return False
    lowest = values.min()
    if np.isnan(lowest):               # the minimum of values with a NaN is NaN
        return bool(np.any(values < 0))
    return bool(lowest < 0)


def _largest(M) -> float:
    """The largest finite value (0 when there is none). No copy of the values
    is made unless one of them is NaN or infinite."""
    values = M.data if sp.issparse(M) else np.asarray(M)
    if not values.size:
        return 0.0
    top = float(values.max())
    if np.isfinite(top):
        return top
    values = values[np.isfinite(values)]
    return float(values.max()) if values.size else 0.0


def _whole_share(rows):
    """``(share, n)``: among the ``n`` rows that hold a value up to
    ``_WHOLE_CAP``, the share whose such values are all whole numbers."""
    ok = n = 0
    for v in rows:
        w = v[np.isfinite(v) & (np.abs(v) <= _WHOLE_CAP)]
        if w.size == 0:
            continue
        n += 1
        ok += bool(np.all(np.abs(w - np.rint(w)) <= 1e-3 + 1e-6 * np.abs(w)))
    return (ok / n if n else 0.0), n


def _unit_share(rows):
    """``(share, n)``: among the ``n`` rows that carry evidence, the share
    whose values are whole multiples of one unit. That is what counts
    multiplied by one factor per cell look like. The unit is the row's
    smallest value (one count).

    Only ratios up to ``_RATIO_CAP`` are looked at, and always all of them.
    A row carries evidence when one of them differs from 1; a row whose
    values are all equal, or all far apart, fits any reading and is left
    out.

    Where a cell's smallest count is above 1 (deep or binned data), the unit
    is the smallest value over a whole number up to ``_MAX_SMALLEST_COUNT``.
    That is one free number, and one free number fits one or two ratios by
    chance (22 x 2.7727 = 61.00002: the square root of counts would pass as
    a log1p in base 10). It is therefore tried only for a row with at least
    three distinct ratios above 1.
    """
    def whole(x):
        return bool(np.all(np.abs(x - np.rint(x)) <= 2e-3 + 1e-6 * x))

    ok = n = 0
    for v in rows:
        lo = float(v.min())
        if not (np.isfinite(lo) and lo > 0):
            continue
        with np.errstate(over='ignore', invalid='ignore'):
            r = v / lo
        r = r[np.isfinite(r) & (r <= _RATIO_CAP)]
        above = r[r > 1.0 + 2e-3]
        if above.size == 0:
            continue
        n += 1
        if whole(r):
            ok += 1
        elif np.unique(np.round(above, 3)).size >= 3:
            ok += any(whole(r * d) for d in range(2, _MAX_SMALLEST_COUNT + 1))
    return (ok / n if n else 0.0), n


def _undo_log(values, base):
    with np.errstate(over='ignore'):
        return np.expm1(values * np.log(base))


def _recognise_x(M, recorded_base, has_record, x_is_log1p):
    """What ``.X`` holds, read from its values (all genes, not only the LR
    genes).

    Returns ``(logged, base, counts, how)``: whether the values are
    log1p-transformed (and in which base), whether they are raw counts once
    the log is undone, and a short text saying how this was decided.

    Counts multiplied by one factor per cell (what depth normalisation
    gives) have a signature: within a cell every value is a whole multiple
    of the smallest one. The values are tested for it as they are and, only
    when they do not carry it, after undoing a log1p in base e, 2 and 10.
    This does not depend on a record in ``.uns``, which a file written by
    another tool, or read from a cytome, does not carry.

    Negative values are neither counts nor a log1p of counts: they are used
    as they are, whatever ``.uns`` records.
    """
    if recorded_base is not None and not recorded_base > 1:
        recorded_base = None
    if _has_negative(M):
        if x_is_log1p:
            raise ValueError(
                "x_is_log1p=True, but .X holds negative values, and a log1p of "
                "counts is never negative. Pass the counts with counts_layer=.")
        return False, None, False, 'negative values: neither counts nor log1p of counts'
    rows = _sample_rows(M)
    enough = len(rows) >= _MIN_ROWS
    top = _largest(M)
    if x_is_log1p is None:
        logged, base, how = False, None, None
        if enough:
            whole, n_whole = _whole_share(rows)
            plain, n_plain = _unit_share(rows)
            if n_whole >= _MIN_ROWS and whole == 1.0:
                how = 'whole numbers'
            elif n_plain >= _MIN_ROWS and plain >= 0.8:
                how = 'counts scaled per cell, recognised from the values'
            else:
                best_share, best = 0.0, None
                for b in dict.fromkeys(
                        b for b in (recorded_base, np.e, 2.0, 10.0) if b is not None):
                    share, m = _unit_share([
                        _undo_log(v, b) for v in rows
                        if float(v.max()) * np.log(b) <= _LOG_CAP])
                    if m >= _MIN_ROWS and share > best_share:
                        best_share, best = share, b
                if best_share >= 0.8:
                    logged, base, how = True, best, 'log1p recognised from the values'
        if how is None:
            # not recognisable (too few values, or not counts-based): the
            # record that scanpy.pp.log1p leaves decides, unless the values
            # are too large to be log values
            base = recorded_base or np.e
            if has_record and top * np.log(base) <= _LOG_CAP:
                logged, how = True, 'log1p recorded in .uns'
            elif has_record:
                logged, base = False, None
                how = ('a log1p is recorded in .uns, but the values are too '
                       'large to be log values')
            else:
                logged, base = False, None
                how = 'not recognised as counts or as log1p of counts'
    else:
        logged = bool(x_is_log1p)
        base = (recorded_base or np.e) if logged else None
        if logged and top * np.log(base) > _LOG_CAP:
            raise ValueError(
                f"x_is_log1p=True, but .X holds values up to {top:.4g}, which "
                "are too large to be log values. Pass x_is_log1p=False, or "
                "the counts with counts_layer=.")
        how = f"x_is_log1p={logged}"
    undone = [_undo_log(v, base) for v in rows] if logged else rows
    whole, n_whole = _whole_share(undone)
    counts = bool(enough and n_whole >= _MIN_ROWS and whole >= 0.99)
    return logged, base, counts, how


def _row_sums(M, base=None, step: int = 65536) -> np.ndarray:
    """Row sums of ``M`` (after undoing a log1p in ``base``), in blocks."""
    if base is None:
        return np.asarray(M.sum(axis=1), dtype=np.float64).ravel()
    M = M if sp.issparse(M) else np.asarray(M)
    out = np.empty(M.shape[0], dtype=np.float64)
    for start in range(0, M.shape[0], step):
        blk = M[start:start + step]
        if sp.issparse(blk):
            blk = sp.csr_matrix(blk, dtype=np.float64)
            blk.data = np.rint(_undo_log(blk.data, base))
            out[start:start + step] = np.asarray(blk.sum(axis=1)).ravel()
        else:
            out[start:start + step] = np.rint(_undo_log(
                np.asarray(blk, dtype=np.float64), base)).sum(axis=1)
    return out


def _values(adata, positions, counts_layer, library_size, x_is_log1p):
    """``(V, depth, text)``: the genes at ``positions`` as values per unit of
    depth without the log (cells x genes, CSR), each cell's depth (None when
    it is not known) and a text saying what was used."""
    depth = _resolve_library_size(adata, library_size)
    given = depth is not None
    if counts_layer is not None:
        if counts_layer not in adata.layers:
            raise KeyError(f"counts_layer={counts_layer!r} is not a layer of the data")
        full = adata.layers[counts_layer]
        Cg = sp.csr_matrix(full[:, positions], dtype=np.float64)
        logged, base, counts = False, None, True
        text = f"counts in layer {counts_layer!r}"
    else:
        full = adata.X
        Cg = sp.csr_matrix(full[:, positions], dtype=np.float64)
        record = adata.uns.get('log1p') if 'log1p' in adata.uns else None
        recorded_base = None
        if isinstance(record, dict) and record.get('base') is not None:
            recorded_base = float(record['base'])
        logged, base, counts, how = _recognise_x(
            full, recorded_base, record is not None, x_is_log1p)
        if how.startswith('negative values'):
            warnings.warn(
                ".X holds negative values, so it is neither counts nor a "
                "log1p of counts (scaled or residual values?). The spatial "
                "association is computed on the values as they are: depth is "
                "not removed, and n_cells_ligand / n_cells_receptor count "
                "positive values. Pass the counts with counts_layer= for the "
                "documented statistic.", UserWarning, stacklevel=4)
        text = ("counts in .X" if counts and not logged else
                f"log1p of counts in .X, log undone ({how})" if counts else
                f".X with the log undone ({how})" if logged else
                f".X as it is ({how})")
    if logged:
        Cg.data = _undo_log(Cg.data, base)
    if not counts:
        # already per unit of depth (or taken as such): nothing to divide
        return Cg, depth, text
    Cg.data = np.rint(Cg.data)
    if depth is None:
        depth = _row_sums(full, base if logged else None)
    positive = depth > 0
    med = float(np.median(depth[positive])) if positive.any() else 1.0
    V = (sp.diags(np.where(positive, med / np.where(positive, depth, 1.0),
                           0.0)) @ Cg).tocsr()
    text += (", divided by library_size" if given
             else ", divided by each cell's total")
    if not positive.all():
        # cells without a count: their rows are zero whatever the depth, but
        # log depth is undefined, so the column that needs it is skipped
        depth = None
        text += (f"; {int((~positive).sum()):,} cells have no counts, so the "
                 "depth-adjusted column is not computed")
    return V, depth, text


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------
def spatialAssociation(
    data: ad.AnnData,
    lr_df: pd.DataFrame,
    use_rep_spatial: str = 'X_spatial',
    number_nearest_neighbors: int = 20,
    sigma: Union[float, str] = 'adaptive',
    section_key: Optional[str] = None,
    counts_layer: Optional[str] = None,
    library_size: Optional[Union[str, np.ndarray]] = None,
    x_is_log1p: Optional[bool] = None,
    block_size: Optional[int] = None,
) -> pd.DataFrame:
    """
    Label-free spatial association of each ligand with its receptor.

    For every LR pair, without cell type labels: are the cells around a
    ligand-carrying cell richer in the receptor than the tissue average,
    and the other way round? The statistic is

        L = (l' K r - sum_i K_ii l_i r_i) / (|l| |r|),   K = W' W,

    where ``l`` and ``r`` are the two genes' values over the cells minus
    their means and ``W`` holds the diffusion weights of
    :func:`prepareLRInteraction`, each row divided by its sum. It belongs to
    the family of Lee's L and the bivariate Moran statistic. Three choices
    make it usable for ranking LR pairs:

    - It is centred, so a pair expressed evenly over the tissue scores 0,
      and so does a pair whose two genes are scattered independently,
      whatever share of the cells carries them. A pair confined to one
      place scores the same whether the place is small or large.
    - It leaves out the product of ligand and receptor in the same cell
      (the ``K_ii`` term), so co-expression in the same cells is not read
      as a spatial association.
    - It is computed on values per unit of sequencing depth **without the
      log**. With log values, or with raw counts, a pair of genes with no
      biology at all scores above zero wherever depth differs between
      regions or cell types, more so the higher the expression.

    What it measures is whether the two genes share a territory. A ligand
    and a receptor expressed in two adjacent compartments that do not
    overlap score low or negative; the cell-type analysis of
    :func:`runLARIS` is the tool for signalling across a border.

    Parameters
    ----------
    data : AnnData
        Expression with spatial coordinates in ``.obsm[use_rep_spatial]``.
    lr_df : pd.DataFrame
        Ligand-receptor pairs, with columns 'ligand' and 'receptor'. Pairs
        with a gene that is not in ``data`` are left out.
    use_rep_spatial : str, default='X_spatial'
        Key in ``.obsm`` with the coordinates.
    number_nearest_neighbors : int, default=20
        Number of nearest cells in a neighbourhood (the cell itself is added).
    sigma : float or 'adaptive', default='adaptive'
        Bandwidth of the exponential kernel, as in
        :func:`prepareLRInteraction`.
    section_key : str, optional
        Column in ``.obs`` naming the tissue section of each cell;
        neighbourhoods are then built within sections.
    counts_layer : str, optional
        Layer with raw counts. When given, the values are these counts
        divided by each cell's depth. When None, the values come from
        ``.X``, and what ``.X`` holds is read from its values: raw counts
        are divided by depth; log1p-transformed values have the log undone;
        depth-normalised values without a log are used as they are (see
        ``x_is_log1p``). What ``.X`` holds is read over all its genes, not
        only the LR genes. Values that are not counts-based are used as they
        are; negative values (scaled or residual data) never have a log
        undone and raise a warning. The input that was used is recorded in
        the result.
    library_size : str or array, optional
        Sequencing depth of each cell: a column of ``.obs`` (for example
        'total_counts' from scanpy's quality-control metrics) or one value
        per cell. With counts it replaces each cell's total over the genes
        of ``data``, which is not the depth when ``data`` holds only part of
        the genes. With normalised values in ``.X`` the depth cannot be read
        from the data, and this argument is what makes the depth-adjusted
        column possible.
    x_is_log1p : bool, optional
        Whether ``.X`` is log1p-transformed. None (the default) decides from
        the values: counts multiplied by one factor per cell are recognised
        by every value of a cell being a whole multiple of one unit (the
        smallest value), as they are or, when they are not, after undoing
        a log1p (base e, 2 or 10); where neither is recognisable the record
        of ``scanpy.pp.log1p`` in ``data.uns['log1p']`` decides. Pass True
        or False to override.
        Ignored with ``counts_layer``.
    block_size : int, optional
        Cells per block when the smoothed values are formed. Changes peak
        memory, not the result.

    Returns
    -------
    pd.DataFrame
        One row per LR pair, indexed by "ligand::receptor", sorted by
        ``spatial_association`` (descending), with columns:

        - 'ligand', 'receptor'
        - 'spatial_association': the statistic on values per depth without
          the log.
        - 'spatial_association_z': the statistic divided by its noise level,
          the standard deviation it has when the two genes are placed over
          the cells at random, independently of each other. That level is
          one number of the graph, ``||P (K - diag K) P||_F / (n - 1)``
          with ``P`` the centring matrix: exact for any two genes, however
          widely they are expressed, and it needs no random draws. For
          genes placed at random, values above about 3 are rare when both
          are detected in a hundred cells or more; a pair resting on a
          handful of cells has the same spread but a heavier tail and can
          reach far higher values by chance.

          **It is not a test of association between two real genes.** Real
          genes follow cell types and tissue regions, so two genes that
          have nothing to do with each other usually differ from zero by
          several noise levels, in either direction: of random gene pairs
          outside the LR database, 5% exceeded 3 in a Slide-tags tonsil and
          10% in a Visium HD section. Use the column to set aside pairs
          that cannot be told from noise, not to call a pair significant.
          (When the coordinates of the cells are shuffled instead, a pair
          whose two genes are correlated within cells by ``r`` spreads
          ``sqrt(1 + r^2)`` times as widely.)
        - 'spatial_association_depth_adjusted': the same statistic on the
          log values with log depth regressed out of both genes: a second,
          independent way to remove depth, for comparison. The log is
          taken of the values as given (counts: at the median depth), so
          unlike the statistic itself this column changes a little with the
          normalisation target. NaN when the depth is not known.
        - 'n_cells_ligand', 'n_cells_receptor': cells in which each gene is
          detected. Filter on these: see the note on rare genes above.

        ``.attrs['laris_spatial_association']`` records the input that was
        used, the graph settings and the noise level (``noise_sd``).

    See Also
    --------
    runLARIS : computes this table as its first output when it is given the
        expression data.

    Examples
    --------
    >>> import laris as la
    >>> sa = la.tl.spatialAssociation(adata, lr_df, counts_layer='counts')
    >>> sa[(sa.n_cells_ligand >= 100) & (sa.n_cells_receptor >= 100)].head()
    """
    if not isinstance(data, ad.AnnData):
        raise TypeError("spatialAssociation needs an AnnData")
    if use_rep_spatial not in data.obsm:
        raise KeyError(f"'{use_rep_spatial}' not found in .obsm")
    _utils._check_no_duplicate_entries(data.X)
    if counts_layer is not None and counts_layer in data.layers:
        _utils._check_no_duplicate_entries(
            data.layers[counts_layer], f"layers['{counts_layer}']")
    return _association_table(
        data, lr_df, data.obsm[use_rep_spatial], data.obs_names,
        _utils._resolve_sections(data, section_key, data.n_obs),
        number_nearest_neighbors=number_nearest_neighbors, sigma=sigma,
        counts_layer=counts_layer, library_size=library_size,
        x_is_log1p=x_is_log1p, block_size=block_size,
        record=dict(use_rep_spatial=use_rep_spatial, section_key=section_key))


def _association_table(data, lr_df, X_spatial, obs_names, sections, *,
                       number_nearest_neighbors, sigma, counts_layer,
                       library_size, x_is_log1p, block_size, record,
                       sort: bool = True) -> pd.DataFrame:
    """:func:`spatialAssociation` with the coordinates, cell names and
    sections given explicitly (runLARIS takes them from the LR object)."""
    _utils._require_unique_gene_names(data.var_names, 'var_names')
    lr = lr_df[['ligand', 'receptor']].astype(str).drop_duplicates()
    first = {str(name): i for i, name in enumerate(data.var_names)}
    lr = lr[lr['ligand'].isin(first) & lr['receptor'].isin(first)]
    if len(lr) == 0:
        raise ValueError("No ligand-receptor pair has both genes in the data")
    genes = list(pd.unique(np.concatenate([lr['ligand'].to_numpy(),
                                           lr['receptor'].to_numpy()])))
    positions = np.asarray([first[g] for g in genes], dtype=np.int64)
    gi = pd.Index(genes)
    li, ri = gi.get_indexer(lr['ligand']), gi.get_indexer(lr['receptor'])

    V, depth, source = _values(data, positions, counts_layer, library_size,
                               x_is_log1p)
    Wn = _row_normalised_weights(X_spatial, obs_names, sections,
                                 number_nearest_neighbors, sigma)

    noise_sd = _null_spread(Wn, block_size)
    out = pd.DataFrame({
        'ligand': lr['ligand'].to_numpy(),
        'receptor': lr['receptor'].to_numpy(),
        'spatial_association': _association(V, li, ri, Wn, None, block_size),
    }, index=(lr['ligand'] + '::' + lr['receptor']).to_numpy())
    out['spatial_association_z'] = (
        out['spatial_association'] / noise_sd if noise_sd > 0 else np.nan)
    if depth is not None:
        Vlog = V.copy()
        Vlog.data = np.log1p(Vlog.data)
        log_depth = np.log(depth)
        design = np.column_stack([np.ones(data.n_obs),
                                  log_depth - log_depth.mean()])
        out['spatial_association_depth_adjusted'] = _association(
            Vlog, li, ri, Wn, design, block_size)
    else:
        out['spatial_association_depth_adjusted'] = np.nan
    detected = np.asarray((V > 0).sum(axis=0)).ravel()
    out['n_cells_ligand'] = detected[li]
    out['n_cells_receptor'] = detected[ri]
    if sort:
        out = out.sort_values('spatial_association', ascending=False,
                              kind='mergesort', na_position='last')
    out.attrs['laris_spatial_association'] = dict(
        input=source, depth_known=depth is not None, noise_sd=noise_sd,
        number_nearest_neighbors=int(number_nearest_neighbors),
        sigma=sigma, **record)
    return out


def _for_lr_object(adata, lr_adata, *, number_nearest_neighbors,
                   use_rep_spatial, section_key, counts_layer, library_size):
    """The table for the pairs of an LR object, one row per pair in the order
    of its ``var_names``, on the diffusion graph that
    :func:`prepareLRInteraction` recorded on it (the caller's settings where
    the object carries no record).

    Returns ``(table, None)``, or ``(None, reason)`` when the association
    cannot be computed for this pair of objects.
    """
    names = [str(n) for n in lr_adata.var_names]
    lr_df = pd.DataFrame({'ligand': [n.split('::')[0] for n in names],
                          'receptor': [n.split('::', 1)[1] for n in names]},
                         index=names)
    rec = lr_adata.uns.get('laris_diffusion') or {}
    k = int(rec.get('number_nearest_neighbors', number_nearest_neighbors))
    rep = str(rec.get('use_rep_spatial', use_rep_spatial))
    sigma = rec.get('sigma', 'adaptive')
    key = rec.get('section_key', section_key)
    if rep not in lr_adata.obsm:
        return None, f"the LR object has no coordinates in .obsm['{rep}']"
    if adata.n_obs != lr_adata.n_obs or not np.array_equal(
            np.asarray(adata.obs_names, dtype=str),
            np.asarray(lr_adata.obs_names, dtype=str)):
        return None, ("the expression data and the LR object do not hold "
                      "the same cells in the same order")
    known = set(map(str, adata.var_names))
    if not any(l in known and r in known
               for l, r in zip(lr_df['ligand'], lr_df['receptor'])):
        return None, "no LR pair has both genes in the expression data"
    table = _association_table(
        adata, lr_df, lr_adata.obsm[rep], lr_adata.obs_names,
        _utils._resolve_sections(lr_adata, key, lr_adata.n_obs),
        number_nearest_neighbors=k, sigma=sigma, counts_layer=counts_layer,
        library_size=library_size, x_is_log1p=None, block_size=None,
        record=dict(use_rep_spatial=rep, section_key=key), sort=False)
    attrs = dict(table.attrs)
    table = table[COLUMNS].reindex(names)
    table.attrs.update(attrs)
    return table, None
