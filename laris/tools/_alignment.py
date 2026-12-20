"""One cell identity for the two inputs of runLARIS (v0.17.0).

``runLARIS`` combines the LR scores of ``prepareLRInteraction`` with the
expression data row by row: the LR map comes from the first object, the
neighbourhood of cell types, the specificity and the significance test from
the second. Up to v0.16.2 nothing checked that row ``i`` is the same cell in
both, or that both carry the same labels, coordinates and sections. An
expression object that was reordered, subset or relabelled after the LR scores
were prepared gave wrong scores and P values without a message (540 of 540
scores on a 150-cell example; a detection fraction of 1.44).

The checks here run before anything is computed. The rule: the two objects
describe the same cells, in the same order, with the same labels, coordinates
and sections. A mismatch is an error that says what differs and how to mend
it; nothing is reordered or overridden silently, because which object is right
is the caller's knowledge.

``prepareLRInteraction`` also writes a fingerprint of its cells into the
diffusion record, so that an LR object that was subset after its scores were
computed can be recognised (a warning: the remaining cells' scores still
include the removed neighbours). LR objects written by earlier versions have
no fingerprint; for them only the checks between the two objects apply.
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np

# relative tolerance for coordinates: a round trip through single precision
# (an LR cytome, an h5ad written as float32) changes a coordinate of 5000 by
# about 1e-4, far above any absolute tolerance near machine precision. Two
# coordinates agree if they differ by at most this fraction of their own
# value or of the extent of the tissue; the second part is needed for a
# coordinate at or near 0 (centred coordinates), which has no size of its own
_COORD_RTOL = 1e-6

# what a missing label is compared as: no label a user can type equals it
_MISSING = "\x00missing"


def _sha(lines) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _as_str(values) -> np.ndarray:
    """Values as text, cell by cell, for display and grouping. The column
    type (categorical, object, unused categories) plays no part."""
    import pandas as pd
    return pd.Series(np.asarray(values, dtype=object)).astype(str).to_numpy()


def _as_key(values) -> np.ndarray:
    """Values as text for comparing two columns cell by cell. A missing
    value (NaN, None, NA) becomes one fixed marker, so two columns agree
    only if they are missing in the same cells, and a missing value never
    equals a label that reads 'nan' or 'None'."""
    import pandas as pd
    s = pd.Series(np.asarray(values, dtype=object))
    out = s.astype(str).to_numpy().astype(object)
    out[pd.isna(s).to_numpy()] = _MISSING
    return out


def cell_fingerprint(obs_names, coords=None, sections=None) -> dict:
    """Number of cells and hashes of their names (in order, and as a set),
    of the coordinates and of the section labels.

    The coordinate and section hashes are taken with the cells sorted by
    name, so reordering an object does not change them, and the coordinates
    are hashed in single precision, so a float32 round trip does not either
    (a negative zero is hashed as zero).
    """
    names = np.asarray(obs_names, dtype=str)
    order = np.argsort(names, kind="stable")
    fp = {"n_obs": int(names.size),
          "cells_sha256": _sha(names),
          "cell_set_sha256": _sha(names[order])}
    if coords is not None:
        c = np.ascontiguousarray(np.asarray(coords, dtype=np.float32)[order])
        c = c + np.float32(0.0)             # -0.0 and 0.0 are the same place
        fp["coords_sha256"] = hashlib.sha256(c.tobytes()).hexdigest()
    if sections is not None:
        fp["sections_sha256"] = _sha(_as_key(sections)[order])
    return fp


def check_cell_identity(lr_adata, expr_names=None, expr_obs=None,
                        expr_obsm=None, *, groupby=None, coord_keys=(),
                        section_key=None) -> None:
    """Raise ``ValueError`` unless the LR object and the expression data
    describe the same cells, in the same order, with the same labels,
    coordinates and sections. Warn when the LR object was subset after its
    scores were computed.

    ``expr_names`` / ``expr_obs`` / ``expr_obsm`` are the cell names, the
    cell metadata and the embeddings of the expression data (``None`` when
    no expression data are given, or for a part a streamed cytome does not
    hold). ``groupby`` is checked when given.
    """
    lr_names = np.asarray(lr_adata.obs_names, dtype=str)
    n = lr_names.size
    if len(set(lr_names)) != n:
        raise ValueError(
            "The LR object has duplicate cell names, so its cells cannot be "
            "matched to the expression data. Make them unique (for example "
            "with .obs_names_make_unique()) before prepareLRInteraction.")

    if expr_names is not None:
        ex_names = np.asarray(expr_names, dtype=str)
        if len(set(ex_names)) != ex_names.size:
            raise ValueError(
                "The expression data have duplicate cell names, so their "
                "cells cannot be matched to the LR scores. Make them unique "
                "before prepareLRInteraction.")
        if ex_names.size != n or not np.array_equal(lr_names, ex_names):
            if ex_names.size == n and np.array_equal(np.sort(lr_names),
                                                     np.sort(ex_names)):
                raise ValueError(
                    f"The LR scores and the expression data list the same "
                    f"{n:,} cells in a different order. runLARIS combines "
                    f"the two row by row, so every score would be wrong. "
                    f"Put the expression data in the LR object's order, for "
                    f"example data = data[lr_data.obs_names].copy(), or "
                    f"prepare the LR scores again from the object you pass.")
            only_lr = int(np.setdiff1d(lr_names, ex_names).size)
            only_ex = int(np.setdiff1d(ex_names, lr_names).size)
            raise ValueError(
                f"The LR scores and the expression data do not describe the "
                f"same cells: {n:,} cells in the LR object, "
                f"{ex_names.size:,} in the expression data; {only_lr:,} only "
                f"in the LR object, {only_ex:,} only in the expression data. "
                f"runLARIS combines the two row by row. Prepare the LR "
                f"scores from the object you pass as data "
                f"(prepareLRInteraction), or pass the object they were "
                f"prepared from.")

    if groupby is not None and expr_obs is not None \
            and groupby in lr_adata.obs:
        if groupby not in expr_obs:
            raise ValueError(
                f"The cell type column '{groupby}' is in the LR object's "
                f"cell metadata but not in the expression data's. runLARIS "
                f"reads labels from both; add the column to the expression "
                f"data.")
        a = _as_key(lr_adata.obs[groupby])
        b = _as_key(expr_obs[groupby])
        n_diff = int((a != b).sum())
        if n_diff:
            raise ValueError(
                f"The column '{groupby}' differs between the LR object and "
                f"the expression data in {n_diff:,} of {n:,} cells. runLARIS "
                f"reads labels from both objects, so they must agree. If the "
                f"expression data carry the labels you want, copy them: "
                f"lr_data.obs['{groupby}'] = data.obs['{groupby}'].to_numpy()")

    if expr_obsm is not None:
        for key in dict.fromkeys(k for k in coord_keys if k is not None):
            if key not in lr_adata.obsm or key not in expr_obsm:
                continue
            a = np.asarray(lr_adata.obsm[key], dtype=np.float64)
            b = np.asarray(expr_obsm[key], dtype=np.float64)
            if a.shape != b.shape:
                raise ValueError(
                    f".obsm['{key}'] has shape {a.shape} in the LR object "
                    f"and {b.shape} in the expression data.")
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError(
                    f".obsm['{key}'] has non-finite coordinates (NaN or "
                    f"inf); neighbours cannot be found for those cells.")
            extent = float(max(np.ptp(a, axis=0).max(), np.ptp(b, axis=0).max())) \
                if a.size else 0.0
            if not np.allclose(a, b, rtol=_COORD_RTOL,
                               atol=_COORD_RTOL * extent):
                raise ValueError(
                    f"The coordinates in .obsm['{key}'] differ between the "
                    f"LR object and the expression data (largest difference "
                    f"{float(np.abs(a - b).max()):.3g}). The LR scores were "
                    f"computed on the LR object's coordinates and the cell "
                    f"type neighbourhoods would be computed on the other "
                    f"ones. Make them equal, or prepare the LR scores again.")

    if section_key is not None and expr_obs is not None \
            and section_key in lr_adata.obs and section_key in expr_obs:
        n_diff = int((_as_key(lr_adata.obs[section_key])
                      != _as_key(expr_obs[section_key])).sum())
        if n_diff:
            raise ValueError(
                f"The section column '{section_key}' differs between the LR "
                f"object and the expression data in {n_diff:,} of {n:,} "
                f"cells, so their neighbour graphs would have different "
                f"section boundaries. Make the two columns equal.")

    rec = dict(lr_adata.uns.get("laris_diffusion") or {})
    if "number_nearest_neighbors" not in rec:
        return                      # no record: an LR object of an early version
    prepared = rec.get("section_key")
    prepared = None if prepared is None else str(prepared)
    asked = None if section_key is None else str(section_key)
    if prepared != asked:
        raise ValueError(
            f"The LR scores were prepared with section_key={prepared!r} and "
            f"runLARIS is called with section_key={asked!r}. The neighbour "
            f"graphs of the two steps would have different section "
            f"boundaries. Pass the same section_key to both.")
    if "cell_set_sha256" not in rec:
        return                      # no fingerprint: written before v0.17.0
    coord_key = str(rec.get("use_rep_spatial", ""))
    now = cell_fingerprint(
        lr_names,
        coords=lr_adata.obsm[coord_key] if coord_key in lr_adata.obsm else None,
        sections=(lr_adata.obs[section_key]
                  if section_key is not None and section_key in lr_adata.obs
                  else None))
    if now["cell_set_sha256"] != str(rec["cell_set_sha256"]):
        n_prepared = int(rec.get("n_obs", 0))
        if n < n_prepared:
            warnings.warn(
                f"The LR scores were computed on {n_prepared:,} cells and "
                f"this LR object holds {n:,}: it was subset afterwards. The "
                f"scores of the remaining cells still include the neighbours "
                f"that were removed, while the cell type analysis sees the "
                f"remaining cells only. Prepare the LR scores again on the "
                f"subset for a self-contained analysis.",
                UserWarning, stacklevel=3)
        else:
            warnings.warn(
                "The cells of this LR object are not the ones its scores "
                "were computed on (cells were renamed or replaced after "
                "prepareLRInteraction); that the scores belong to these "
                "cells cannot be verified.", UserWarning, stacklevel=3)
        return
    if "sections_sha256" in rec and "sections_sha256" in now \
            and now["sections_sha256"] != str(rec["sections_sha256"]):
        raise ValueError(
            f"The section labels in '{section_key}' are not the ones the LR "
            f"scores were computed with, so the neighbour graphs of the two "
            f"steps would have different section boundaries. Prepare the LR "
            f"scores again.")
    if "coords_sha256" in rec and "coords_sha256" in now \
            and now["coords_sha256"] != str(rec["coords_sha256"]):
        warnings.warn(
            f"The coordinates in .obsm['{coord_key}'] of this LR object are "
            f"not the ones its scores were computed with. The scores keep "
            f"the neighbourhoods of the earlier coordinates.",
            UserWarning, stacklevel=3)


def check_background_cells(background, lr_adata) -> None:
    """A matched-gene background holds per-cell profiles, combined with the
    LR scores by position: it must come from the same cells in the same
    order. Backgrounds built before v0.17.0 record only their number of
    cells."""
    params = getattr(background, "params", None) or {}
    n = int(lr_adata.n_obs)
    if "cells_sha256" in params:
        if str(params["cells_sha256"]) != _sha(
                np.asarray(lr_adata.obs_names, dtype=str)):
            raise ValueError(
                "The background was built on other cells than the LR scores, "
                "or on the same cells in another order. Its profiles are "
                "combined with the LR scores cell by cell. Build the "
                "background (prepareLRBackground) and the LR scores "
                "(prepareLRInteraction) from the same object.")
    elif int(getattr(background, "n_cells", n)) != n:
        raise ValueError(
            f"The background was built on {int(background.n_cells):,} cells "
            f"and the LR scores have {n:,}. Build both from the same object.")
