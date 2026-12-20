"""v0.17.0: traceLARIS, which cells supply the spatial evidence of a row.

For a row (ligand L from sender A, receptor R on receiver B) the overlap of the LR map with the A-B profile is a sum
over pairs of source cells, D = sum_ij K_ij x_i y_j with K = W' diag(h) W. traceLARIS sorts that sum by who the source
cells are. A diagnostic: nothing here changes a score or a P value.

1. The four shares add up to 1 and equal an enumeration of every term K_ij x_i y_j on a small data set; so do the
   effective numbers of cells, the two side shares and the neighbour option.
2. The overlap is the numerator the score's spatial term uses (LR map times A-B profile, summed over cells).
3. Structure: same cell type (no reverse share), ligand = receptor (the two directions reported together, the
   effective numbers kept apart for the sender type and the receiver type), a row whose named cells never meet
   (share 0, flagged), a row without overlap.
4. Inputs: the two objects must describe the same cells; the LR map rebuilt from the data must equal the stored one;
   an unmasked LR object and sections are handled.
"""
import contextlib
import io
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import laris as la
from laris.tools import _utils as U

KEYS = ["sender", "receiver", "ligand", "receptor"]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args, **kwargs)


def _make(seed=7, n_per=60, n_genes=120):
    """Three cell types in bands A | B | C; genes 0-9 raised in A, 10-19 in B, 20-29 in C."""
    rng = np.random.default_rng(seed)
    n = 3 * n_per
    group = np.repeat(np.arange(3), n_per)
    xy = rng.standard_normal((n, 2)); xy[:, 0] += 2.5 * group
    X = rng.poisson(0.5, size=(n, n_genes)).astype(float)
    for t in range(3):
        X[group == t, 10 * t:10 * t + 10] += rng.poisson(3.0, size=(n_per, 10))
    X = np.log1p(X / X.sum(1, keepdims=True) * 1e4)
    A = ad.AnnData(X=sp.csr_matrix(X), obs=pd.DataFrame({"ct": pd.Categorical(np.array(["A", "B", "C"])[group])},
                                                        index=[f"c{i}" for i in range(n)]),
                   var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]))
    A.obsm["X_spatial"] = xy
    pairs = [(0, 10), (1, 11), (10, 20), (2, 3), (12, 13), (5, 5), (40, 41), (0, 21), (30, 11)]
    db = pd.DataFrame({"ligand": [f"g{a}" for a, _ in pairs], "receptor": [f"g{b}" for _, b in pairs]})
    return A, db


@pytest.fixture(scope="module")
def case():
    A, db = _make()
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    rows = pd.DataFrame([(s, r, lg, rc) for lg, rc in zip(db.ligand, db.receptor) for s in "ABC" for r in "ABC"],
                        columns=KEYS)
    tr = _quiet(la.tl.traceLARIS, lr, A, rows, groupby="ct", neighbours=True)
    return A, db, lr, rows, tr


def _kernels(A):
    names = np.asarray(A.obs_names, dtype=str)
    xy = np.asarray(A.obsm["X_spatial"])

    def k(include_self):
        g = U._sectioned_kneighbors_graph(xy, n_neighbors=20, sections=None, mode="distance", include_self=include_self,
                                          tie_breaker=names)
        return np.asarray(sp.csr_matrix(U._apply_knn_kernel(g, sigma="adaptive")).todense())
    return k(True), k(False)


def _enumerate(A, W, V, sender, receiver, ligand, receptor):
    """Every term K_ij x_i y_j, sorted by who i and j are (dense, for a small data set)."""
    lab = A.obs["ct"].astype(str).to_numpy()
    x = np.asarray(A[:, ligand].X.todense()).ravel(); y = np.asarray(A[:, receptor].X.todense()).ravel()
    a, b = (lab == sender).astype(float), (lab == receiver).astype(float)
    h = ((x != 0) | (y != 0)) * (V @ a) * (V @ b)
    terms = (W.T * h) @ W * np.outer(x, y)                       # terms[i, j] = K_ij x_i y_j
    total = terms.sum()
    same = np.trace(terms)
    off = terms - np.diag(np.diag(terms))
    ia, ib = lab == sender, lab == receiver
    named = off[np.ix_(ia, ib)].sum()
    reverse = off[np.ix_(ib, ia)].sum() if sender != receiver else np.nan
    weights_s = off[np.ix_(ia, ib)].sum(1); weights_r = off[np.ix_(ia, ib)].sum(0)
    if ligand == receptor and sender != receiver:
        named, reverse = named + reverse, np.nan
        # all the named mass a sender-type cell carries, in either role, and the same for a receiver-type cell
        weights_s = weights_s + off[np.ix_(ib, ia)].sum(0); weights_r = weights_r + off[np.ix_(ib, ia)].sum(1)
    adj = ((V + V.T) > 0)
    through = (off * adj)[np.ix_(ia, ib)].sum()
    if ligand == receptor and sender != receiver:
        through += (off * adj)[np.ix_(ib, ia)].sum()
    n_pairs = int(adj[np.ix_(ia & (x > 0), ib & (y > 0))].sum())
    return dict(total=total, named=named, reverse=reverse, same=same, weights_s=weights_s, weights_r=weights_r,
                lig_side=terms[ia, :].sum(), rec_side=terms[:, ib].sum(), through=through, n_pairs=n_pairs)


def _eff(w):
    return w.sum() ** 2 / (w ** 2).sum() if (w ** 2).sum() > 0 else np.nan


# ------------------------------------------------------------------------------------------------ 1. the split
def test_shares_equal_an_enumeration_of_every_term(case):
    A, db, lr, rows, tr = case
    W, V = _kernels(A)
    assert len(tr) == len(rows) and tr.index.equals(rows.index)
    seen = 0
    for i, r in rows.iterrows():
        e = _enumerate(A, W, V, r.sender, r.receiver, r.ligand, r.receptor)
        t = tr.loc[i]
        assert np.isclose(t.overlap, e["total"], rtol=1e-10, atol=1e-12)
        if e["total"] <= 0:
            assert "no_overlap" in t["remarks"] and np.isnan(t.named_share)
            continue
        seen += 1
        assert np.isclose(t.named_share, e["named"] / e["total"], atol=1e-10)
        assert np.isclose(t.same_cell_share, e["same"] / e["total"], atol=1e-10)
        if np.isnan(e["reverse"]):
            assert np.isnan(t.reverse_share)
        else:
            assert np.isclose(t.reverse_share, e["reverse"] / e["total"], atol=1e-10)
        parts = np.nansum([t.named_share, t.reverse_share, t.same_cell_share, t.other_share])
        assert np.isclose(parts, 1.0, atol=1e-9)
        assert np.isclose(t.ligand_from_sender, e["lig_side"] / e["total"], atol=1e-10)
        assert np.isclose(t.receptor_from_receiver, e["rec_side"] / e["total"], atol=1e-10)
        assert np.isclose(t.named_share_neighbours, e["through"] / e["total"], atol=1e-10)
        assert t.n_expressing_neighbour_pairs == e["n_pairs"] or r.ligand == r.receptor
        if e["named"] > 0:
            assert np.isclose(t.n_effective_senders, _eff(e["weights_s"]), rtol=1e-8)
            assert np.isclose(t.n_effective_receivers, _eff(e["weights_r"]), rtol=1e-8)
    assert seen > 30


def test_overlap_is_the_numerator_of_the_scores_spatial_term(case):
    A, db, lr, rows, tr = case
    _, V = _kernels(A)
    lab = A.obs["ct"].astype(str).to_numpy()
    names = pd.Index(np.asarray(lr.var_names).astype(str))
    X = sp.csc_matrix(lr.X)
    for i, r in rows.iterrows():
        m = np.asarray(X[:, names.get_loc(f"{r.ligand}::{r.receptor}")].todense()).ravel()
        profile = (V @ (lab == r.sender).astype(float)) * (V @ (lab == r.receiver).astype(float))
        assert np.isclose(tr.loc[i, "overlap"], float(m @ profile), rtol=1e-9, atol=1e-12)


# ------------------------------------------------------------------------------------------------ 3. structure
def test_same_type_and_same_gene_rows(case):
    A, db, lr, rows, tr = case
    same_type = tr[(tr.sender == tr.receiver) & tr.named_share.notna()]
    assert len(same_type) and same_type.reverse_share.isna().all()
    same_gene = tr[(tr.ligand == tr.receptor)]
    assert len(same_gene) and same_gene["remarks"].str.contains("same_gene").all()
    assert same_gene.reverse_share.isna().all()                     # the two directions are reported together
    marker = tr[(tr.sender == "A") & (tr.receiver == "B") & (tr.ligand == "g0") & (tr.receptor == "g10")].iloc[0]
    assert marker.named_share > 0.3 and marker.top_ligand_source == "A"
    # The receptor side is not asserted to come from B: on the sender's side of the interface most neighbours are
    # sender cells, and their background expression of the receptor can outweigh the few receiver cells there. That
    # is what the secondary columns are for.
    assert marker.top_receptor_source in ("A", "B") and 0 < marker.receptor_from_receiver < 1
    assert marker.named_share_neighbours <= marker.named_share + 1e-12


def test_same_gene_keeps_the_sender_type_and_the_receiver_type_apart():
    """One cell of A in the middle of ten equal cells of B, the same gene as ligand and receptor. The named share
    rests on ONE cell of A and on ten cells of B, and the row must say so. Pooling the two types (as the first version
    did) reported 3.64 on both sides and hid the single cell (found by the audit of 17 December 2026)."""
    ang = 2 * np.pi * np.arange(10) / 10
    xy = np.vstack([[0.0, 0.0]] + [[np.cos(t), np.sin(t)] for t in ang])
    lab = np.array(["A"] + ["B"] * 10)
    X = np.ones((11, 3)); X[:, 1] = np.arange(11) % 2                    # g0 and g2 are equal in every cell
    A = ad.AnnData(X=sp.csr_matrix(X), obs=pd.DataFrame({"ct": pd.Categorical(lab)}, index=[f"c{i}" for i in range(11)]),
                   var=pd.DataFrame(index=["g0", "g1", "g2"]))
    A.obsm["X_spatial"] = xy
    db = pd.DataFrame({"ligand": ["g0", "g0"], "receptor": ["g0", "g2"]})
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial", number_nearest_neighbors=10)
    rows = pd.DataFrame([("A", "B", "g0", "g0"), ("B", "A", "g0", "g0"), ("A", "B", "g0", "g2"), ("B", "A", "g0", "g2")],
                        columns=KEYS)
    t = _quiet(la.tl.traceLARIS, lr, A, rows, groupby="ct", number_nearest_neighbors=10)
    same_ab, same_ba, twin_ab, twin_ba = (t.iloc[i] for i in range(4))
    assert np.isclose(same_ab.n_effective_senders, 1.0) and np.isclose(same_ab.n_effective_receivers, 10.0)
    assert np.isclose(same_ba.n_effective_senders, 10.0) and np.isclose(same_ba.n_effective_receivers, 1.0)
    assert "few_senders" in same_ab["remarks"] and "few_receivers" not in same_ab["remarks"]
    assert "few_receivers" in same_ba["remarks"] and "few_senders" not in same_ba["remarks"]
    # the same geometry with two genes of equal values: the effective numbers are the same, the named share is half
    # (one direction instead of the two that a single gene reports together)
    assert np.isclose(same_ab.n_effective_senders, twin_ab.n_effective_senders)
    assert np.isclose(same_ab.n_effective_receivers, twin_ab.n_effective_receivers)
    assert np.isclose(same_ba.n_effective_senders, twin_ba.n_effective_senders)
    assert np.isclose(same_ab.named_share, 2 * twin_ab.named_share) and np.isclose(same_ab.named_share, same_ba.named_share)
    assert "same_gene" in same_ab["remarks"] and np.isnan(same_ab.reverse_share)


def test_named_cells_that_never_meet_are_flagged():
    """The receptor is kept only in the receiver cells farthest from the sender: both sides still supply their gene,
    but never to the same neighbourhood, so the named share is 0 while the two side shares are not."""
    A, db = _make()
    X = A.X.toarray()
    lab = A.obs["ct"].astype(str).to_numpy()
    far_b = (lab == "B") & (A.obsm["X_spatial"][:, 0] > np.quantile(A.obsm["X_spatial"][lab == "B", 0], 0.85))
    near_a = (lab == "A") & (A.obsm["X_spatial"][:, 0] < np.quantile(A.obsm["X_spatial"][lab == "A", 0], 0.15))
    X[(lab == "B") & ~far_b, 110] = 0; X[far_b, 110] = 2.0; X[lab != "B", 110] = 0     # receptor: far B cells only
    X[:, 100] = 0; X[near_a, 100] = 2.0                                               # ligand: far A cells only
    X[lab == "C", 100] = 1.0; X[lab == "C", 110] = 1.0                                # and both in C, where they do meet
    A.X = sp.csr_matrix(X)
    db = pd.DataFrame({"ligand": ["g100"], "receptor": ["g110"]})
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    t = _quiet(la.tl.traceLARIS, lr, A, pd.DataFrame([("A", "B", "g100", "g110")], columns=KEYS), groupby="ct").iloc[0]
    if t.overlap > 0:
        assert t.named_share == 0 and "no_named_support" in t["remarks"]
    else:
        assert "no_overlap" in t["remarks"]


# ------------------------------------------------------------------------------------------------ 4. inputs
def test_inputs_are_checked(case):
    A, db, lr, rows, tr = case
    few = rows.iloc[:3]
    perm = np.random.default_rng(0).permutation(A.n_obs)
    with pytest.raises(ValueError, match="different order"):
        _quiet(la.tl.traceLARIS, lr, A[perm].copy(), few, groupby="ct")
    B = A.copy(); X = B.X.toarray(); X[:, 0] = X[::-1, 0]; B.X = sp.csr_matrix(X)       # another expression matrix
    with pytest.raises(ValueError, match="does not equal the one stored"):
        _quiet(la.tl.traceLARIS, lr, B, rows[rows.ligand == "g0"].iloc[:1], groupby="ct")
    old = lr.copy(); del old.uns["laris_diffusion"]
    with pytest.raises(ValueError, match="no record"):
        _quiet(la.tl.traceLARIS, old, A, few, groupby="ct")
    with pytest.raises(ValueError, match="needs the column"):
        _quiet(la.tl.traceLARIS, lr, A, few.drop(columns="receptor"), groupby="ct")
    with pytest.raises(ValueError, match="Not found in data"):
        _quiet(la.tl.traceLARIS, lr, A, pd.DataFrame([("A", "Z", "g0", "g10")], columns=KEYS), groupby="ct")
    assert len(_quiet(la.tl.traceLARIS, lr, A, rows.iloc[:0], groupby="ct")) == 0


def test_unmasked_map_and_sections():
    A, db = _make()
    A.obs["section"] = pd.Categorical(np.where(np.arange(A.n_obs) % 2 == 0, "s1", "s2"))
    rows = pd.DataFrame([("A", "B", "g0", "g10"), ("B", "B", "g12", "g13")], columns=KEYS)
    un = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial", mask_unexpressed=False)
    t = _quiet(la.tl.traceLARIS, un, A, rows, groupby="ct")
    assert t.attrs["laris_trace"]["masked"] is False and t.named_share.notna().all()
    assert np.allclose(t[["named_share", "same_cell_share", "other_share"]].sum(1) + t.reverse_share.fillna(0), 1.0)
    sec = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial", section_key="section")
    t2 = _quiet(la.tl.traceLARIS, sec, A, rows, groupby="ct", section_key="section")
    assert t2.named_share.notna().all() and t2.attrs["laris_trace"]["lr_maps_checked"] == 2
    with pytest.raises(ValueError, match="section_key"):
        _quiet(la.tl.traceLARIS, sec, A, rows, groupby="ct")


def test_the_trace_changes_nothing(case):
    """A diagnostic: the LR object and the data are left as they were, and the table of runLARIS does not depend on it."""
    A, db, lr, rows, tr = case
    before = (sp.csr_matrix(lr.X).copy(), A.X.copy(), dict(lr.uns["laris_diffusion"]))
    _quiet(la.tl.traceLARIS, lr, A, rows.iloc[:5], groupby="ct")
    assert (sp.csr_matrix(lr.X) != before[0]).nnz == 0 and (A.X != before[1]).nnz == 0
    assert dict(lr.uns["laris_diffusion"]) == before[2]
