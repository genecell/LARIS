"""Which cells supply the spatial evidence of a row of the cell type-specific table (v0.17.0).

For a row (ligand L from sender A, receptor R on receiver B) the spatial part of the score rests on the overlap of two
maps over focal cells c:

    the LR map          m_c (W x)_c (W y)_c      x, y: expression of L and R; W: the kernel of prepareLRInteraction (the
                                                 neighbours and the cell itself); m_c = 1 where L or R is detected in c
    the A-B profile     (V a)_c (V b)_c          a, b: indicators of the two cell types; V: the kernel of the cell type
                                                 step (the neighbours, the cell itself excluded)

    D = sum_c m_c (V a)_c (V b)_c (W x)_c (W y)_c = sum over source cells i (of L) and j (of R) of K_ij x_i y_j,
    K = W' diag(h) W,  h = m (V a)(V b).

Every term is >= 0, so D splits exactly by who the two source cells are. ``traceLARIS`` reports that split. It is a
diagnostic: it changes neither the score nor the test, and it is not a weight, a gate or a P value.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

from . import _alignment
from . import _utils

_COLUMNS = ['overlap', 'named_share', 'reverse_share', 'same_cell_share', 'other_share', 'n_effective_senders',
            'n_effective_receivers', 'ligand_from_sender', 'receptor_from_receiver', 'top_ligand_source',
            'top_receptor_source', 'remarks']


def _kernel(coords, names, sections, n_neighbors, sigma, include_self):
    g = _utils._sectioned_kneighbors_graph(coords, n_neighbors=n_neighbors, sections=sections, mode='distance',
                                          include_self=include_self, tie_breaker=names)
    return sp.csr_matrix(_utils._apply_knn_kernel(g, sigma=sigma))


def traceLARIS(
    lr_data,
    data: ad.AnnData,
    rows: pd.DataFrame,
    groupby: str = 'CellTypes',
    use_rep_spatial: str = 'X_spatial',
    number_nearest_neighbors: int = 20,
    sigma_celltype='adaptive',
    section_key=None,
    neighbours: bool = False,
) -> pd.DataFrame:
    """
    Trace rows of the cell type-specific table back to the cells that supply their spatial evidence.

    For a row (ligand L from sender A, receptor R on receiver B), the spatial
    part of the LARIS score rests on the overlap between the LR map of
    ``prepareLRInteraction`` and the map of A-B neighbourhoods. That overlap
    is a sum over pairs of source cells, one supplying L and one supplying R.
    This function sorts the sum by who the two source cells are.

    It is a diagnostic for inspecting candidates and for figures. It changes
    neither the score nor the test, and its shares are not error rates: a
    rare cell type supplies a small share even when its expression is
    specific. Do not use a share as a weight, a filter with a fixed cut-off,
    or a second P value.

    Parameters
    ----------
    lr_data : AnnData
        The LR scores of ``prepareLRInteraction`` for the same cells.
    data : AnnData
        The expression data the LR scores were computed from (same cells,
        same order, same labels and coordinates; checked).
    rows : pandas.DataFrame
        The rows to trace: columns 'sender', 'receiver', 'ligand' and
        'receptor' (for example the calls of ``runLARIS``).
    groupby : str, default='CellTypes'
        Column of the cell metadata with the cell types.
    use_rep_spatial : str, default='X_spatial'
        Key of ``.obsm`` with the coordinates, as passed to ``runLARIS``.
    number_nearest_neighbors : int, default=20
        Neighbours of the cell type step, as passed to ``runLARIS``.
    sigma_celltype : float or 'adaptive', default='adaptive'
        Kernel of the cell type step, as passed to ``runLARIS``.
    section_key : str, optional
        Column naming each cell's section, as passed to both steps.
    neighbours : bool, default=False
        Also report how much of the named share runs through pairs of
        directly neighbouring cells, and how many such expressing pairs
        exist. Slower on large data.

    Returns
    -------
    pandas.DataFrame
        One line per requested row, in the order given, with the four key
        columns and:

        - 'overlap': the overlap D of the LR map with the A-B profile (the
          numerator of the score's spatial cosine). 0 means that the two
          maps do not meet; the shares are then empty.
        - 'named_share': the share of D supplied by L in a cell of the
          sender type together with R in another cell of the receiver type.
        - 'reverse_share': L in a receiver cell together with R in a sender
          cell. Empty when sender and receiver are the same type.
        - 'same_cell_share': L and R in one and the same cell, of any type
          (for spots: in the same spot, which can hold several cells).
        - 'other_share': everything else, that is at least one of the two
          source cells belongs to a third cell type, or both belong to the
          same one of the two named types.
          The four shares add up to 1.
        - 'n_effective_senders', 'n_effective_receivers': how many cells
          of the sender type, and how many of the receiver type, carry the
          named share, as (sum of weights) squared over the sum of squared
          weights: k equal cells give k, one dominant cell gives a value
          near 1. A measure of concentration, not a sample size.
        - 'ligand_from_sender', 'receptor_from_receiver': the share of D in
          which L comes from the sender type, and the share in which R comes
          from the receiver type. Secondary columns: they include what one
          and the same cell supplies, and a row can have two large values
          here and a 'named_share' of 0 when the two never meet.
        - 'top_ligand_source', 'top_receptor_source': the cell type that
          supplies most of L, and of R, in D.
        - 'remarks': structural remarks, separated by commas: 'no_overlap',
          'no_named_support' (named share 0), 'reverse_larger',
          'same_cell_larger', 'few_senders' / 'few_receivers' (fewer than 2
          effective cells), 'same_gene' (ligand = receptor: the two
          directions are equal by symmetry and are reported together as the
          named share; the effective numbers remain those of the sender
          type and of the receiver type).
        - with ``neighbours=True``: 'named_share_neighbours' (the part of
          the named share that runs through pairs of directly neighbouring
          cells) and 'n_expressing_neighbour_pairs', the number of pairs of
          directly neighbouring cells made of a sender-type cell with L and
          a receiver-type cell with R. Pairs are ordered (sender cell,
          receiver cell): with one cell type on both sides, two cells that
          each hold both genes count twice.

    See Also
    --------
    runLARIS : the table whose rows are traced.

    Notes
    -----
    The spatial part of the LARIS score does not use cell types on the
    expression side: it asks whether L and R, from any cell, are high where
    A and B are neighbours; the direction A to B comes from the two genes'
    specificity. The trace shows how much of that evidence the named cells
    supply themselves.

    The kernels are rebuilt from the settings recorded in the LR object and
    the arguments above, and the rebuilt LR map is compared with the stored
    one before anything is reported.

    Examples
    --------
    >>> import laris as la
    >>> lr = la.tl.prepareLRInteraction(adata, lr_df)
    >>> _, res = la.tl.runLARIS(lr, adata, groupby='cell_type')
    >>> calls = res[res.in_family & (res.p_value_fdr < 0.05)]
    >>> trace = la.tl.traceLARIS(lr, adata, calls, groupby='cell_type')
    >>> trace[['sender', 'receiver', 'ligand', 'receptor', 'named_share']].head()
    """
    if not isinstance(data, ad.AnnData) or not isinstance(lr_data, ad.AnnData):
        raise TypeError("traceLARIS needs the LR scores and the expression data as AnnData objects")
    for c in ('sender', 'receiver', 'ligand', 'receptor'):
        if c not in rows.columns:
            raise ValueError(f"rows needs the column '{c}'")
    if groupby not in data.obs:
        raise ValueError(f"'{groupby}' not found in the cell metadata of data")
    _alignment.check_cell_identity(lr_data, data.obs_names, data.obs, data.obsm, groupby=groupby,
                                   coord_keys=(use_rep_spatial,), section_key=section_key)
    _utils._check_no_duplicate_entries(data.X)
    rec = dict(lr_data.uns.get('laris_diffusion') or {})
    if 'number_nearest_neighbors' not in rec:
        raise ValueError("The LR object carries no record of how its scores were computed (it was written by an "
                         "early version); prepare the LR scores again to trace them.")
    if str(rec.get('use_rep_spatial')) != str(use_rep_spatial):
        raise ValueError(f"The LR scores were computed on .obsm['{rec.get('use_rep_spatial')}'], and use_rep_spatial is "
                         f"'{use_rep_spatial}'.")
    masked = bool(rec.get('mask_unexpressed', True))
    n = data.n_obs
    names = np.asarray(data.obs_names, dtype=str)
    coords = np.asarray(data.obsm[use_rep_spatial])
    sections = _utils._resolve_sections(data, section_key, n)
    W = _kernel(coords, names, sections, int(rec['number_nearest_neighbors']), rec.get('sigma', 'adaptive'), True)
    V = _kernel(coords, names, sections, int(number_nearest_neighbors), sigma_celltype, False)
    W2 = W.multiply(W).tocsr()
    Wt, W2t = W.T.tocsr(), W2.T.tocsr()
    labels = _alignment._as_str(data.obs[groupby])
    types = sorted(set(labels))
    tix = {t: i for i, t in enumerate(types)}
    lab = np.array([tix[x] for x in labels])
    T = len(types)
    onehot = sp.csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, T))
    Vt = np.asarray((V @ onehot).todense())                      # (V a)_c for every cell type
    adj = ((V + V.T) > 0).astype(np.float64).tocsr() if neighbours else None
    var = pd.Index(np.asarray(data.var_names).astype(str))
    X = sp.csc_matrix(data.X, dtype=np.float64)
    lr_names = pd.Index(np.asarray(lr_data.var_names).astype(str))
    lrX = sp.csc_matrix(lr_data.X) if len(lr_names) else None

    cache = {}

    def gene(g):
        if g not in cache:
            if len(cache) >= 64:
                cache.pop(next(iter(cache)))
            x = np.asarray(X[:, var.get_loc(g)].todense()).ravel()
            cache[g] = (x, np.asarray((W @ onehot.multiply(x[:, None]).tocsr()).todense()))
        return cache[g]

    checked = set()

    def check_map(ligand, receptor, x, y, Lx, Ry):
        name = f"{ligand}::{receptor}"
        if name in checked or name not in lr_names:
            return
        checked.add(name)
        mine = Lx.sum(1) * Ry.sum(1)
        if masked:
            mine = mine * ((x != 0) | (y != 0))
        theirs = np.asarray(lrX[:, lr_names.get_loc(name)].todense()).ravel()
        scale = max(float(np.abs(theirs).max()), 1e-300)
        if float(np.abs(mine - theirs).max()) / scale > 1e-6:
            raise ValueError(
                f"The LR map of {name} rebuilt from data does not equal the one stored in the LR object. The LR scores "
                f"were not computed from this expression matrix with the recorded settings, so the trace would "
                f"describe another map. Prepare the LR scores again from this object.")

    out = []
    for r in rows[['sender', 'receiver', 'ligand', 'receptor']].itertuples(index=False):
        sender, receiver, ligand, receptor = (str(v) for v in r)
        res = dict(sender=sender, receiver=receiver, ligand=ligand, receptor=receptor)
        res.update({c: np.nan for c in _COLUMNS[:-3]})
        res.update(top_ligand_source=None, top_receptor_source=None, remarks='')
        if neighbours:
            res.update(named_share_neighbours=np.nan, n_expressing_neighbour_pairs=0)
        missing = [v for v in (sender, receiver) if v not in tix] + [g for g in (ligand, receptor) if g not in var]
        if missing:
            raise ValueError(f"Not found in data: {missing[:4]} (row {sender}, {receiver}, {ligand}, {receptor})")
        a, b = tix[sender], tix[receiver]
        x, Lx = gene(ligand)
        y, Ry = gene(receptor)
        check_map(ligand, receptor, x, y, Lx, Ry)
        h = Vt[:, a] * Vt[:, b]
        if masked:
            h = h * ((x != 0) | (y != 0))
        table = Lx.T @ (h[:, None] * Ry)                         # by (type of the L source, type of the R source)
        total = float(table.sum())
        res['overlap'] = total
        flags = []
        if ligand == receptor:
            flags.append('same_gene')
        if total <= 0:
            flags.insert(0, 'no_overlap')
            res['remarks'] = ','.join(flags)
            out.append(res)
            continue
        same_by_cell = (W2t @ h) * (x * y)                       # i = j
        same_all = float(same_by_cell.sum())
        same_t = np.bincount(lab, weights=same_by_cell, minlength=T)
        if a != b:
            named, reverse = float(table[a, b]), float(table[b, a])
        else:
            named, reverse = float(table[a, a] - same_t[a]), np.nan
        if ligand == receptor and a != b:                         # the two directions are equal by symmetry
            named, reverse = named + reverse, np.nan
        other = total - named - same_all - (0.0 if np.isnan(reverse) else reverse)
        # the cells that carry the named share: weights by sender cell and by receiver cell
        u_s, u_r = (lab == a) * x, (lab == b) * y
        v_send = u_s * (Wt @ (h * Ry[:, b]))
        w_recv = u_r * (Wt @ (h * Lx[:, a]))
        if a == b:
            v_send = v_send - same_by_cell * (lab == a)
            w_recv = w_recv - same_by_cell * (lab == a)
        # ligand = receptor with two cell types: the named share is the sum of the two directions, and K is symmetric,
        # so a sender-type cell carries exactly twice v_send and a receiver-type cell twice w_recv. The factor cancels
        # in the effective numbers, which therefore stay those of the sender type and of the receiver type. (They are
        # not pooled over the two types: that would hide a single cell on one side behind many on the other.)
        v_send, w_recv = np.clip(v_send, 0, None), np.clip(w_recv, 0, None)
        eff_s = float(v_send.sum() ** 2 / (v_send ** 2).sum()) if named > 0 and (v_send ** 2).sum() > 0 else np.nan
        eff_r = float(w_recv.sum() ** 2 / (w_recv ** 2).sum()) if named > 0 and (w_recv ** 2).sum() > 0 else np.nan
        res.update(named_share=named / total, reverse_share=(reverse / total if not np.isnan(reverse) else np.nan),
                   same_cell_share=same_all / total, other_share=max(other, 0.0) / total,
                   n_effective_senders=eff_s, n_effective_receivers=eff_r,
                   ligand_from_sender=float(table[a, :].sum()) / total, receptor_from_receiver=float(table[:, b].sum()) / total,
                   top_ligand_source=types[int(table.sum(1).argmax())], top_receptor_source=types[int(table.sum(0).argmax())])
        if named <= 0:
            flags.append('no_named_support')
        if not np.isnan(reverse) and reverse > named:
            flags.append('reverse_larger')
        if same_all > named:
            flags.append('same_cell_larger')
        if named > 0 and eff_s < 2:
            flags.append('few_senders')
        if named > 0 and eff_r < 2:
            flags.append('few_receivers')
        if neighbours:
            K = ((W @ sp.diags(u_s)).T @ sp.diags(h) @ (W @ sp.diags(u_r))).tocsr()
            if a == b:
                K = K - sp.diags(K.diagonal())
            pairs = adj[np.flatnonzero(u_s > 0)][:, np.flatnonzero(u_r > 0)]
            through = float(K.multiply(adj).sum())
            if ligand == receptor and a != b:
                K2 = ((W @ sp.diags((lab == b) * x)).T @ sp.diags(h) @ (W @ sp.diags((lab == a) * y))).tocsr()
                through += float(K2.multiply(adj).sum())
            res.update(named_share_neighbours=through / total, n_expressing_neighbour_pairs=int(pairs.nnz))
        res['remarks'] = ','.join(flags)
        out.append(res)
    cols = ['sender', 'receiver', 'ligand', 'receptor'] + _COLUMNS[:-1] \
        + (['named_share_neighbours', 'n_expressing_neighbour_pairs'] if neighbours else []) + ['remarks']
    result = pd.DataFrame(out, columns=cols)
    result.index = rows.index
    result.attrs['laris_trace'] = {
        'diffusion': {k: rec[k] for k in ('number_nearest_neighbors', 'sigma', 'use_rep_spatial') if k in rec},
        'masked': masked, 'number_nearest_neighbors': int(number_nearest_neighbors), 'sigma_celltype': sigma_celltype,
        'section_key': section_key, 'cell_types': types, 'lr_maps_checked': len(checked)}
    if not checked and len(rows):
        warnings.warn("None of the traced LR pairs is in the LR object, so the rebuilt maps could not be compared "
                      "with stored ones.", UserWarning, stacklevel=2)
    return result
