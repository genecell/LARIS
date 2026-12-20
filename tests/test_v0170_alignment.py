"""v0.17.0: the LR scores and the expression data must describe the same cells.

runLARIS combines the two objects row by row. Up to v0.16.2 nothing checked that row i is the same cell in both, or that
both carry the same labels, coordinates and sections: an expression object that was reordered or relabelled after
prepareLRInteraction gave wrong scores without a message (the reproducer of the independent review of 16 December 2026:
540 of 540 scores, a detection fraction of 1.44).

1. A mismatch is refused, with a message that says what differs: another order, other cells, duplicate names, other
   labels, other coordinates, other sections, another section_key than at preparation. Nothing is computed.
2. What is not a mismatch passes without a warning: both objects reordered together, the same labels in another column
   type, coordinates after a round trip through single precision, a coordinate at 0 against one at 1e-16 (in any
   unit). A missing label is equal only to a missing label, never to a label that reads 'nan'.
3. A subset LR object gives a warning; changed section labels are refused; changed coordinates give a warning.
4. A matched-gene background from other cells is refused; a streamed expression cytome is checked like an AnnData.
5. The fingerprint that prepareLRInteraction writes, and LR objects without one.
6. The two family columns, and the floor flag at an exact boundary.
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
from laris.tools import _alignment, _runLARIS
from laris.tools import _weakerpartner as wp

KEYS = ["sender", "receiver", "ligand", "receptor"]
KW = dict(groupby="group", use_rep="X_spatial", use_rep_spatial="X_spatial", n_top_lr=4000)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args, **kwargs)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(io.StringIO()):
            out = fn(*args, **kwargs)
    return out, [str(x.message) for x in w]


def _make(seed=412, n_per=50, n_genes=240, sections=False):
    """The reproducer of the review: three groups, 240 genes, 60 LR pairs; markers of group t are genes 20t..20t+19."""
    rng = np.random.default_rng(seed)
    n = 3 * n_per
    group = np.repeat(np.arange(3), n_per)
    xy = rng.standard_normal((n, 2)); xy[:, 0] += 2 * group
    X = rng.poisson(0.4, size=(n, n_genes)).astype(float)
    for t in range(3):
        X[group == t, 20 * t:20 * t + 20] += rng.poisson(2.5, size=(n_per, 20))
    X = np.log1p(X / X.sum(1, keepdims=True) * 1e4)
    A = ad.AnnData(X=sp.csr_matrix(X),
                   obs=pd.DataFrame({"group": pd.Categorical([f"t{g}" for g in group])}, index=[f"u{i}" for i in range(n)]),
                   var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]))
    A.obsm["X_spatial"] = xy
    if sections:
        A.obs["section"] = pd.Categorical(np.where(np.arange(n) % 2 == 0, "s1", "s2"))
    db = pd.DataFrame({"ligand": [f"g{j}" for j in range(60)], "receptor": [f"g{j}" for j in range(20, 80)]})
    return A, db


@pytest.fixture(scope="module")
def case():
    A, db = _make()
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    base = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)[1]
    return A, db, lr, base


def _keyed(t):
    t = t.copy()
    for c in KEYS:
        t[c] = t[c].astype(str)
    return t.set_index(KEYS).sort_index()


# ------------------------------------------------------------------------------------------------ 1. mismatches
def test_expression_rows_in_another_order_are_refused(case):
    A, db, lr, base = case
    perm = np.random.default_rng(1).permutation(A.n_obs)
    with pytest.raises(ValueError, match="same 150 cells in a different order"):
        _quiet(la.tl.runLARIS, lr.copy(), A[perm].copy(), **KW)
    with pytest.raises(ValueError, match="different order"):                       # also without the cell type step
        _quiet(la.tl.runLARIS, lr.copy(), A[perm].copy(), by_celltype=False, use_rep="X_spatial")


def test_other_cells_are_refused(case):
    A, db, lr, base = case
    B = A.copy(); names = np.asarray(B.obs_names).astype(object); names[0] = "other_cell"; B.obs_names = names
    with pytest.raises(ValueError, match="1 only in the LR object, 1 only in the expression data"):
        _quiet(la.tl.runLARIS, lr.copy(), B, **KW)
    with pytest.raises(ValueError, match="150 cells in the LR object, 140 in the expression data"):
        _quiet(la.tl.runLARIS, lr.copy(), A[:140].copy(), **KW)


def test_duplicate_cell_names_are_refused(case):
    A, db, lr, base = case
    B = A.copy(); names = np.asarray(B.obs_names).astype(object); names[1] = names[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        B.obs_names = names
        with pytest.raises(ValueError, match="duplicate cell names"):
            with contextlib.redirect_stdout(io.StringIO()):
                la.tl.runLARIS(lr.copy(), B, **KW)
        with pytest.raises(ValueError, match="not unique"):
            with contextlib.redirect_stdout(io.StringIO()):
                la.tl.prepareLRInteraction(B, db, use_rep_spatial="X_spatial")


def test_stale_labels_are_refused_and_the_named_remedy_works(case):
    A, db, lr, base = case
    B = A.copy()
    B.obs["group"] = pd.Categorical(np.repeat(["t0", "t1", "t2"], [102, 26, 22]))
    with pytest.raises(ValueError, match="differs between the LR object and the expression data in 78 of 150 cells"):
        _quiet(la.tl.runLARIS, lr.copy(), B, **KW)
    lr2 = lr.copy(); lr2.obs["group"] = B.obs["group"].to_numpy()          # the remedy the message names
    r = _quiet(la.tl.runLARIS, lr2, B, **KW)[1]
    for c in ("sender_fraction", "receiver_fraction"):
        assert r[c].between(0, 1).all(), c
    size = B.obs["group"].astype(str).value_counts()
    assert (r["n_sender_expressing"] <= r["sender"].astype(str).map(size)).all()
    assert (r["n_receiver_expressing"] <= r["receiver"].astype(str).map(size)).all()
    fresh = _quiet(la.tl.runLARIS, _quiet(la.tl.prepareLRInteraction, B, db, use_rep_spatial="X_spatial"), B, **KW)[1]
    a, b = _keyed(fresh), _keyed(r)
    for c in ("interaction_score", "p_value", "p_value_fdr", "sender_fraction"):
        assert np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True), c


def test_a_label_column_missing_from_the_expression_data(case):
    A, db, lr, base = case
    B = A.copy(); del B.obs["group"]
    with pytest.raises(ValueError, match="not in the expression data"):
        _quiet(la.tl.runLARIS, lr.copy(), B, **KW)


def test_other_coordinates_are_refused(case):
    A, db, lr, base = case
    B = A.copy(); B.obsm["X_spatial"] = B.obsm["X_spatial"] + 0.01
    with pytest.raises(ValueError, match="coordinates in .obsm\\['X_spatial'\\] differ"):
        _quiet(la.tl.runLARIS, lr.copy(), B, **KW)
    C = A.copy(); xy = C.obsm["X_spatial"].copy(); xy[3, 0] = np.nan; C.obsm["X_spatial"] = xy
    with pytest.raises(ValueError, match="non-finite coordinates"):
        _quiet(la.tl.runLARIS, lr.copy(), C, **KW)


def test_sections(case):
    A, db = _make(sections=True)
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial", section_key="section")
    ok = _quiet(la.tl.runLARIS, lr.copy(), A, section_key="section", **KW)[1]
    assert len(ok)
    # another section_key than at preparation, in either direction
    with pytest.raises(ValueError, match="prepared with section_key='section' and runLARIS is called with section_key=None"):
        _quiet(la.tl.runLARIS, lr.copy(), A, **KW)
    lr0 = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    with pytest.raises(ValueError, match="prepared with section_key=None"):
        _quiet(la.tl.runLARIS, lr0.copy(), A, section_key="section", **KW)
    # the section column differs between the two objects
    B = A.copy(); B.obs["section"] = pd.Categorical(np.where(np.arange(B.n_obs) % 3 == 0, "s1", "s2"))
    with pytest.raises(ValueError, match="section column 'section' differs"):
        _quiet(la.tl.runLARIS, lr.copy(), B, section_key="section", **KW)
    # ... or was changed in both after the scores were computed
    lr2 = lr.copy(); lr2.obs["section"] = B.obs["section"].to_numpy()
    with pytest.raises(ValueError, match="not the ones the LR scores were computed with"):
        _quiet(la.tl.runLARIS, lr2, B, section_key="section", **KW)


# ------------------------------------------------------------------------------------------------ 2. not a mismatch
def test_both_objects_reordered_together_pass_without_a_warning(case):
    A, db, lr, base = case
    perm = np.random.default_rng(2).permutation(A.n_obs)
    (out, messages) = _caught(la.tl.runLARIS, lr[perm].copy(), A[perm].copy(), **KW)
    assert not any("subset" in m or "not the ones" in m for m in messages), messages
    a, b = _keyed(base), _keyed(out[1])
    assert np.allclose(a["interaction_score"], b["interaction_score"], rtol=0, atol=1e-9)
    assert np.array_equal(a["p_value"].to_numpy(), b["p_value"].to_numpy())
    assert np.array_equal(a["p_value_fdr"].to_numpy(), b["p_value_fdr"].to_numpy(), equal_nan=True)


def test_the_same_labels_in_another_column_type_pass(case):
    A, db, lr, base = case
    B = A.copy()
    B.obs["group"] = pd.Categorical(B.obs["group"].astype(str), categories=["t2", "t0", "t1", "unused"])
    C = A.copy(); C.obs["group"] = C.obs["group"].astype(str).astype(object)
    for other in (B, C):
        r = _quiet(la.tl.runLARIS, lr.copy(), other, **KW)[1]
        a, b = _keyed(base), _keyed(r)
        assert np.array_equal(a["p_value"].to_numpy(), b["p_value"].to_numpy())
        assert np.allclose(a["interaction_score"], b["interaction_score"], rtol=0, atol=1e-9)


def test_coordinates_after_a_round_trip_through_single_precision_pass(case):
    A, db, lr, base = case
    B = A.copy(); B.obsm["X_spatial"] = (B.obsm["X_spatial"] * 1000).astype(np.float32).astype(np.float64) / 1000
    assert not np.array_equal(B.obsm["X_spatial"], A.obsm["X_spatial"])
    _alignment.check_cell_identity(lr, B.obs_names, B.obs, B.obsm, groupby="group", coord_keys=("X_spatial",))


def _bare(A, xy=None, labels=None):
    """An object with the cells of A and no record of a preparation: only the two objects are compared."""
    B = ad.AnnData(X=sp.csr_matrix((A.n_obs, 1)), obs=pd.DataFrame(index=A.obs_names.copy()))
    B.obs["group"] = np.asarray(A.obs["group"].astype(object) if labels is None else labels, dtype=object)
    B.obsm["X_spatial"] = np.asarray(A.obsm["X_spatial"] if xy is None else xy, dtype=np.float64).copy()
    return B


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_a_coordinate_at_zero_is_compared_against_the_extent_of_the_tissue(case, unit):
    """A coordinate at 0 has no size of its own: 0 against 1e-16 of the tissue's extent (centred coordinates computed
    twice) is the same place, in micrometres as in metres. A shift of one thousandth of the extent is refused."""
    A = case[0]
    xy = np.asarray(A.obsm["X_spatial"], dtype=np.float64); xy = (xy - xy[0]) * unit      # cell 0 at exactly (0, 0)
    extent = float(np.ptp(xy, axis=0).max())
    near = xy.copy(); near[0] = 1e-16 * extent
    one, two = _bare(A, xy), _bare(A, near)
    assert xy[0, 0] == 0.0 and near[0, 0] != 0.0
    _alignment.check_cell_identity(one, two.obs_names, two.obs, two.obsm, groupby="group", coord_keys=("X_spatial",))
    _alignment.check_cell_identity(two, one.obs_names, one.obs, one.obsm, groupby="group", coord_keys=("X_spatial",))
    moved = xy.copy(); moved[0, 0] = 1e-3 * extent
    three = _bare(A, moved)
    with pytest.raises(ValueError, match="coordinates in .obsm\\['X_spatial'\\] differ"):
        _alignment.check_cell_identity(one, three.obs_names, three.obs, three.obsm, groupby="group", coord_keys=("X_spatial",))


def test_a_missing_label_equals_only_a_missing_label(case):
    A = case[0]
    lab = np.asarray(A.obs["group"].astype(object), dtype=object)
    missing, none, text = lab.copy(), lab.copy(), lab.copy()
    missing[4], none[4], text[4] = np.nan, None, "nan"
    a, b, c = _bare(A, labels=missing), _bare(A, labels=none), _bare(A, labels=text)
    _alignment.check_cell_identity(a, b.obs_names, b.obs, b.obsm, groupby="group")       # missing in the same cell
    for other in (c, _bare(A)):                                                          # the text 'nan'; a real label
        with pytest.raises(ValueError, match="differs between the LR object and the expression data in 1 of"):
            _alignment.check_cell_identity(a, other.obs_names, other.obs, other.obsm, groupby="group")
    with pytest.raises(ValueError, match="differs between the LR object and the expression data in 1 of"):
        _alignment.check_cell_identity(c, b.obs_names, b.obs, b.obsm, groupby="group")


# ------------------------------------------------------------------------------------------------ 3. after preparation
def test_a_subset_lr_object_gives_a_warning(case):
    A, db, lr, base = case
    keep = np.arange(A.n_obs) % 5 != 0
    (out, messages) = _caught(la.tl.runLARIS, lr[keep].copy(), A[keep].copy(), **KW)
    assert any("computed on 150 cells and this LR object holds 120" in m for m in messages), messages
    assert len(out[1])


def test_changed_coordinates_in_both_objects_give_a_warning(case):
    A, db, lr, base = case
    B = A.copy(); B.obsm["X_spatial"] = B.obsm["X_spatial"][::-1].copy()
    lr2 = lr.copy(); lr2.obsm["X_spatial"] = B.obsm["X_spatial"].copy()
    (_, messages) = _caught(la.tl.runLARIS, lr2, B, **KW)
    assert any("not the ones its scores were computed with" in m for m in messages), messages


# ------------------------------------------------------------------------------------------------ 4. other inputs
def test_a_background_from_other_cells_is_refused(case):
    A, db, lr, base = case
    perm = np.random.default_rng(3).permutation(A.n_obs)
    bg_other = _quiet(la.tl.prepareLRBackground, A[perm].copy(), db, use_rep_spatial="X_spatial", use_rep_gsp="X_spatial")
    assert "cells_sha256" in bg_other.params
    with pytest.raises(ValueError, match="background was built on other cells"):
        _quiet(la.tl.runLARIS, lr.copy(), A, background=bg_other, **KW)
    bg_small = _quiet(la.tl.prepareLRBackground, A[:140].copy(), db, use_rep_spatial="X_spatial", use_rep_gsp="X_spatial")
    del bg_small.params["cells_sha256"]                         # as a background built before v0.17.0
    with pytest.raises(ValueError, match="built on 140 cells and the LR scores have 150"):
        _quiet(la.tl.runLARIS, lr.copy(), A, background=bg_small, **KW)
    bg = _quiet(la.tl.prepareLRBackground, A, db, use_rep_spatial="X_spatial", use_rep_gsp="X_spatial")
    assert _quiet(la.tl.runLARIS, lr.copy(), A, background=bg, **KW)[1].attrs["laris_null"] == "matched-gene"


def test_an_expression_cytome_is_checked_like_an_anndata(case, tmp_path):
    cytome = pytest.importorskip("cytome", reason="cytome not installed")
    A, db, lr, base = case
    perm = np.random.default_rng(4).permutation(A.n_obs)
    other_order = str(tmp_path / "other_order.cytome")
    _quiet(cytome.from_anndata, A[perm].copy(), output=other_order).close()
    B = A.copy(); B.obs["group"] = pd.Categorical(np.repeat(["t0", "t1", "t2"], [102, 26, 22]))
    other_labels = str(tmp_path / "other_labels.cytome")
    _quiet(cytome.from_anndata, B, output=other_labels).close()
    same = str(tmp_path / "same.cytome")
    _quiet(cytome.from_anndata, A, output=same).close()
    for backend in ("stream", "memory"):
        kw = dict(KW, cosg_backend=backend, calculate_pvalues=False)
        with pytest.raises(ValueError, match="different order"):
            _quiet(la.tl.runLARIS, lr.copy(), other_order, **kw)
        with pytest.raises(ValueError, match="differs between the LR object and the expression data"):
            _quiet(la.tl.runLARIS, lr.copy(), other_labels, **kw)
        assert len(_quiet(la.tl.runLARIS, lr.copy(), same, **kw)[1])


# ------------------------------------------------------------------------------------------------ 5. the fingerprint
def test_fingerprint_is_written_and_old_objects_still_work(case):
    A, db, lr, base = case
    rec = dict(lr.uns["laris_diffusion"])
    fp = _alignment.cell_fingerprint(A.obs_names, coords=A.obsm["X_spatial"])
    for k in ("n_obs", "cells_sha256", "cell_set_sha256", "coords_sha256"):
        assert rec[k] == fp[k], k
    assert "sections_sha256" not in rec
    perm = np.random.default_rng(5).permutation(A.n_obs)
    moved = _alignment.cell_fingerprint(A.obs_names[perm], coords=A.obsm["X_spatial"][perm])
    assert moved["cell_set_sha256"] == fp["cell_set_sha256"] and moved["coords_sha256"] == fp["coords_sha256"]
    assert moved["cells_sha256"] != fp["cells_sha256"]
    # a negative zero is the same place as zero; a missing section label is not the label 'nan'
    names = ["a", "b", "c"]
    plus = _alignment.cell_fingerprint(names, coords=np.array([[0.0, 1.0], [2.0, 0.0], [1.0, 1.0]]))
    minus = _alignment.cell_fingerprint(names, coords=np.array([[-0.0, 1.0], [2.0, -0.0], [1.0, 1.0]]))
    assert plus["coords_sha256"] == minus["coords_sha256"]
    sec = lambda v: _alignment.cell_fingerprint(names, sections=np.array(v, dtype=object))["sections_sha256"]   # noqa: E731
    assert sec(["s1", np.nan, "s2"]) == sec(["s1", None, "s2"]) != sec(["s1", "nan", "s2"])
    assert sec(["s1", "s1", "s2"]) == _alignment._sha(["s1", "s1", "s2"])          # without a missing label: as before
    # an LR object of an earlier version: no fingerprint; the checks between the two objects still apply
    old = lr.copy()
    old.uns["laris_diffusion"] = {k: v for k, v in rec.items() if k not in _alignment.cell_fingerprint(["a"], [[0.0, 0.0]], ["s"])}
    keep = np.arange(A.n_obs) % 5 != 0
    (_, messages) = _caught(la.tl.runLARIS, old[keep].copy(), A[keep].copy(), **KW)
    assert not any("computed on" in m for m in messages)                # nothing to compare with: no warning
    with pytest.raises(ValueError, match="different order"):
        _quiet(la.tl.runLARIS, old.copy(), A[perm].copy(), **KW)


# ------------------------------------------------------------------------------------------------ 6. family, floor
def test_family_columns(case):
    A, db, lr, base = case
    r = base
    fam = r["in_family"].to_numpy()
    assert r["family_size"].dtype == np.float64 and r["family_calls"].dtype == np.float64
    assert r.loc[~fam, ["family_size", "family_calls"]].isna().all().all()
    assert r.loc[fam, ["family_size", "family_calls"]].notna().all().all()
    called = r["p_value_fdr"] < 0.05
    for (s, v), g in r[fam].groupby(["sender", "receiver"], observed=True):
        assert (g["family_size"] == len(g)).all()
        assert (g["family_calls"] == int(called[g.index].sum())).all()
    assert r.attrs["laris_test"]["family_pairs"] == r[fam].groupby(["sender", "receiver"], observed=True).ngroups
    # cutting the table does not change them
    top = _quiet(la.tl.runLARIS, lr.copy(), A, **dict(KW, n_top_lr=10))[1]
    m = _keyed(top).join(_keyed(r)[["family_size", "family_calls"]], rsuffix="_full")
    assert np.array_equal(m["family_size"].to_numpy(), m["family_size_full"].to_numpy(), equal_nan=True)
    assert np.array_equal(m["family_calls"].to_numpy(), m["family_calls_full"].to_numpy(), equal_nan=True)


@pytest.mark.parametrize("k, m, lone_row_called", [(39, 80, False), (69, 245, True), (189, 1805, True), (19, 20, False),
                                                    (39, 79, True), (39, 81, False)])
def test_floor_flag_agrees_with_the_tests_own_adjustment(monkeypatch, k, m, lone_row_called):
    """One row at the best rank in a family of m rows. At m = 0.05 (k + 1)^2 exactly, floating point decides: the
    frozen adjustment calls the row for (69, 245) and (189, 1805) and not for (39, 80) or (19, 20). The flag and the
    count must say what the test does in every case; the frozen file's own flag does not."""
    best = (np.array([1], dtype=np.int64) / (k + 1)) ** 2
    adjusted = wp.bh_within(np.r_[best, np.ones(m - 1)], np.zeros(m, dtype=np.int64))
    assert bool(adjusted[0] < 0.05) == lone_row_called                              # the premise of each case
    rows = pd.DataFrame({"sender": "A", "receiver": "B", "ligand": [f"L{i}" for i in range(m)],
                         "receptor": [f"R{i}" for i in range(m)], "S_L": 1.0, "S_R": 1.0,
                         "q_L": np.r_[1 / (k + 1), np.ones(m - 1)], "q_R": np.r_[1 / (k + 1), np.ones(m - 1)],
                         "support": 1.0, "family": True, "p_value": np.r_[best, np.ones(m - 1)]})
    rows["p_value_fdr"] = adjusted
    rows["called"] = adjusted < 0.05
    frozen_ok = (k + 1) ** 2 >= m / 0.05
    report = {"params": dict(wp.DEFAULTS), "k": k, "m_max": m, "floor_check_ok": bool(frozen_ok), "family_pairs": 1,
              "family_rows": m, "sender_receiver_pairs_in_contact": 1, "calls": int(rows.called.sum()),
              "pairs_with_call": int(rows.called.any()), "n_reference_genes": 2000,
              "warnings": [] if frozen_ok else ["(k + 1)^2 < m_max / alpha: no row can be called on its own"]}
    monkeypatch.setattr(wp, "weaker_partner_test", lambda *a, **kw: (rows.copy(), dict(report)))
    res = rows[KEYS].copy()
    res["interaction_score"] = 1.0
    res["interaction_name"] = res["ligand"] + "::" + res["receptor"]
    res["same_cell_type"] = False
    out, messages = _caught(_runLARIS._attach_weaker_partner_test, res, None, rows[["ligand", "receptor"]],
                            groupby="g", use_rep_spatial="X_spatial", section_key=None, sort_by="interaction_score")
    rep = out.attrs["laris_test"]
    assert rep["floor_check_ok"] is lone_row_called
    assert rep["single_row_floor"]["families_where_one_row_alone_cannot_be_called"] == (0 if lone_row_called else 1)
    assert int((out["p_value_fdr"] < 0.05).sum()) == (1 if lone_row_called else 0)
    assert any("one row alone cannot be called" in x for x in messages) == (not lone_row_called)
    assert not any("no row can be called on its own" in w for w in rep["warnings"])       # the frozen wording is not shown
    assert rep["frozen_floor_check_ok"] == bool(frozen_ok)
