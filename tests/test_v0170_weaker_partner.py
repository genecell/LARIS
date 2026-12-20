"""v0.17.0: the weaker-partner test as the default test of the cell type-specific table.

1. The module is the reference implementation, unchanged: its text from the first constant on has a fixed SHA-256.
2. Which test runs: the default, a background object, 'legacy', None; contradictions raise.
3. The table: the columns, the values of rows inside and outside the family and of rows the test does not cover,
   the guard, the order, the report.
4. runLARIS adds nothing to the test: its columns equal a direct call of the test with the score table as guard.
5. n_top_lr restricts what is returned, not what is tested.
6. Arguments that belong to the earlier tests warn; a streaming cytome is refused.
7. The plotting functions accept the table (its FDR is NaN outside the families).
8. Reading the table: `test_status` names every row's case; a row outside the family never leads a table sorted by
   P value; both ranks of a call are below sqrt(0.05 r / m), which is what a call guarantees about the two partners.
9. Score settings that differ from the test's fixed ones warn and are recorded; a score below the threshold is a zero
   for the guard.
10. Inputs the test would misread are refused: non-finite values, and a sparse matrix that stores entries twice.
"""
import contextlib
import hashlib
import io
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import laris as la
from laris.tools import _weakerpartner as wp

KEYS = ["sender", "receiver", "ligand", "receptor"]
BODY_SHA256 = "862f68f9fa1fcb06590d980c374c652b0591fe58a675afa09347da1c44a87179"


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args, **kwargs)


def _data(seed=11, nx=40, ny=30, n_genes=2000):
    """1,200 cells on a grid, three cell types in vertical bands A | B | C (A and C never touch).

    Genes: 2,000, each with its own background level (so that every gene has close matches in detection, mean and
    variance); six marker genes per cell type (g0-g5 for A, g6-g11 for B, g12-g17 for C), raised in their type by
    different amounts; g200-g203 are found in type A only, so their rows with another cell type score 0 (the guard).
    LR pairs: marker pairs between and within cell types, one between A and C, the four A-only genes, and 30 pairs of
    unspecific genes."""
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    third = nx // 3
    lab = np.where(xy[:, 0] < third, "A", np.where(xy[:, 0] < nx - third, "B", "C")).astype(object)
    n = xy.shape[0]
    rate = np.exp(rng.uniform(np.log(0.05), np.log(3.0), n_genes))
    X = rng.poisson(rate[None, :], size=(n, n_genes)).astype(np.float32)
    for j in range(18):
        t = "ABC"[j // 6]
        X[lab == t, j] += rng.poisson(2.0 + j % 6, size=int((lab == t).sum()))
    X[lab != "A", 200:204] = 0
    X = np.log1p(X / X.sum(1, keepdims=True) * 1e4)
    A = ad.AnnData(X=sp.csr_matrix(X.astype(np.float32)),
                   obs=pd.DataFrame({"cell_type": pd.Categorical(lab)}, index=[f"c{i}" for i in range(n)]),
                   var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]))
    A.obsm["X_spatial"] = xy
    pairs = [(0, 6), (1, 7), (6, 12), (7, 13), (2, 3), (8, 9), (14, 15), (4, 16), (200, 201), (202, 203)] \
        + [(100 + 2 * i, 101 + 2 * i) for i in range(30)]
    db = pd.DataFrame({"ligand": [f"g{a}" for a, _ in pairs], "receptor": [f"g{b}" for _, b in pairs]})
    return A, db


def _run(A, db, **kw):
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    kw.setdefault("n_top_lr", max(4000, len(db)))
    return _quiet(la.tl.runLARIS, lr, A, groupby="cell_type", use_rep="X_spatial", use_rep_spatial="X_spatial", **kw)


@pytest.fixture(scope="module")
def data():
    return _data()


@pytest.fixture(scope="module")
def default_table(data):
    return _run(*data)[1]


# ---------------------------------------------------------------------------------------------------- 1. the module
def test_module_body_is_the_reference_implementation():
    lines = Path(wp.__file__).read_text().splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith("CONTROL_RE = "))
    assert hashlib.sha256("".join(lines[start:]).encode()).hexdigest() == BODY_SHA256, \
        "laris/tools/_weakerpartner.py was edited below its imports: it must stay the confirmed reference text"


def test_fixed_settings():
    assert wp.DEFAULTS == dict(k=None, k_fraction=0.02, k_min=20, floor=0.01, alpha=0.05, min_cells=3,
                               expressed_pct=0.1, mu=100, min_contact_cells=3, n_neighbors_contact=20)


# ---------------------------------------------------------------------------------------------------- 2. routing
def test_default_is_the_weaker_partner_test(default_table):
    assert default_table.attrs["laris_null"] == "weaker-partner"
    assert "laris_test" in default_table.attrs and default_table.attrs["laris_test"]["k"] >= 20


def test_scores_only(data):
    r = _run(*data, calculate_pvalues=False)[1]
    assert r.attrs["laris_null"] == "none" and r["p_value"].isna().all()
    assert "in_family" not in r.columns


def test_background_object_keeps_the_matched_gene_test(data):
    A, db = data
    bg = _quiet(la.tl.prepareLRBackground, A, db, use_rep_spatial="X_spatial", use_rep_gsp="X_spatial")
    r = _run(A, db, background=bg)[1]
    assert r.attrs["laris_null"] == "matched-gene" and "null_support" in r.columns and "in_family" not in r.columns
    r2 = _run(A, db, background=bg, test="matched-gene")[1]
    assert np.array_equal(r["p_value"].to_numpy(), r2["p_value"].to_numpy())


def test_legacy_requests(data):
    A, db = data
    assert _run(A, db, background="legacy")[1].attrs["laris_null"] == "legacy"
    assert _run(A, db, test="legacy")[1].attrs["laris_null"] == "legacy"
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    with pytest.warns(UserWarning, match="legacy sampled test"):
        with contextlib.redirect_stdout(io.StringIO()):
            r = la.tl.runLARIS(lr, A, groupby="cell_type", use_rep="X_spatial", use_rep_spatial="X_spatial",
                               background=None)[1]
    assert r.attrs["laris_null"] == "legacy"


def test_contradictions_raise(data):
    A, db = data
    bg = _quiet(la.tl.prepareLRBackground, A, db, use_rep_spatial="X_spatial", use_rep_gsp="X_spatial")
    with pytest.raises(ValueError, match="does not use a background"):
        _run(A, db, test="weaker-partner", background=bg)
    with pytest.raises(ValueError, match="does not use a background"):
        _run(A, db, test="weaker-partner", background="legacy")
    with pytest.raises(ValueError, match="needs background"):
        _run(A, db, test="matched-gene", background=None)
    with pytest.raises(ValueError, match="does not use a background"):
        _run(A, db, test="legacy", background=bg)
    with pytest.raises(ValueError, match="test must be"):
        _run(A, db, test="exact")


def test_matched_gene_builds_its_background_when_asked(data):
    r = _run(*data, test="matched-gene")[1]                       # background='auto' builds one
    assert r.attrs["laris_null"] == "matched-gene"


# ---------------------------------------------------------------------------------------------------- 3. the table
def test_columns_and_ranges(default_table):
    r = default_table
    for c in ("p_value", "p_value_fdr", "nlog10_p_value_fdr", "ligand_rank", "receptor_rank", "support", "in_family",
              "test_status", "family_size", "family_calls", "pair_breadth", "rank_in_class"):
        assert c in r.columns, c
    assert r["in_family"].dtype == bool
    assert not r["p_value"].isna().any() and r["p_value"].between(0, 1).all()
    fam = r["in_family"].to_numpy()
    assert fam.any() and (~fam).any()
    assert r.loc[fam, "p_value_fdr"].between(0, 1).all()
    assert r.loc[~fam, "p_value_fdr"].isna().all()
    assert (r.loc[fam, "p_value_fdr"] >= r.loc[fam, "p_value"] - 1e-15).all()
    nl = r.loc[fam, "nlog10_p_value_fdr"].to_numpy()
    assert np.allclose(nl, -np.log10(r.loc[fam, "p_value_fdr"].to_numpy())) and (nl >= 0).all() and not np.signbit(nl).any()


def test_p_value_is_the_squared_larger_rank_and_the_guard_sets_one(default_table):
    r = default_table
    covered = r["ligand_rank"].notna().to_numpy()
    assert covered.any()
    pos = covered & (r["interaction_score"].to_numpy() > 0) & (r["ligand"] != r["receptor"]).to_numpy()
    expect = np.maximum(r.loc[pos, "ligand_rank"], r.loc[pos, "receptor_rank"]) ** 2
    assert np.array_equal(r.loc[pos, "p_value"].to_numpy(), expect.to_numpy())
    zero = covered & ~(r["interaction_score"].to_numpy() > 0)
    assert zero.any() and (r.loc[zero, "p_value"] == 1.0).all()
    called = r["p_value_fdr"].to_numpy() < 0.05
    assert called.any(), "the planted marker genes should give calls"
    assert (r.loc[called, "interaction_score"] > 0).all() and r.loc[called, "in_family"].all()


def test_rows_between_cell_types_that_do_not_touch(default_table):
    """A and C are separated by B: no cell of A has a cell of C among its 20 nearest neighbours."""
    r = default_table
    ac = ((r["sender"].astype(str) == "A") & (r["receiver"].astype(str) == "C")) | \
         ((r["sender"].astype(str) == "C") & (r["receiver"].astype(str) == "A"))
    assert ac.any()
    assert (r.loc[ac, "interaction_score"] == 0).all()
    assert (r.loc[ac, "p_value"] == 1.0).all() and r.loc[ac, "p_value_fdr"].isna().all()
    assert not r.loc[ac, "in_family"].any()
    assert r.loc[ac, "ligand_rank"].isna().all() and r.loc[ac, "receptor_rank"].isna().all() and r.loc[ac, "support"].isna().all()


def test_the_tests_contact_rule_does_not_follow_the_scores(data):
    """With min_contact_cells=0 the score of A-C rows may be positive; the test still covers touching pairs only."""
    r = _run(*data, min_contact_cells=0)[1]
    ac = ((r["sender"].astype(str) == "A") & (r["receiver"].astype(str) == "C"))
    assert (r.loc[ac, "p_value"] == 1.0).all() and r.loc[ac, "p_value_fdr"].isna().all() and not r.loc[ac, "in_family"].any()
    assert r.attrs["laris_test"]["params"]["min_contact_cells"] == 3


def test_order(data, default_table):
    s = default_table["interaction_score"].to_numpy()
    assert (np.diff(s) <= 0).all()
    r = _run(*data, sort_by="p_value")[1]
    p = r["p_value"].to_numpy(); fam = r["in_family"].to_numpy(); n_fam = int(fam.sum())
    assert fam[:n_fam].all() and not fam[n_fam:].any()             # the tested rows come first
    assert (np.diff(p[:n_fam]) >= 0).all() and (np.diff(p[n_fam:]) >= 0).all()
    a = default_table.set_index(KEYS).sort_index(); b = r.set_index(KEYS).sort_index()
    for c in ("p_value", "p_value_fdr", "interaction_score", "ligand_rank", "support"):
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c


def test_report(default_table):
    rep = default_table.attrs["laris_test"]
    r = default_table
    assert rep["calls"] == int((r["p_value_fdr"] < 0.05).sum())
    assert rep["family_rows"] == int(r["in_family"].sum())
    assert rep["sender_receiver_pairs_in_contact"] == 7           # A-A, A-B, B-A, B-B, B-C, C-B, C-C


# ---------------------------------------------------------------------------------------------------- 4. no additions
def test_runlaris_columns_equal_a_direct_call_of_the_test(data, default_table):
    A, db = data
    score = _run(A, db, calculate_pvalues=False)[1][KEYS + ["interaction_score"]].copy()
    for c in KEYS:
        score[c] = score[c].astype(str)
    rows, rep = wp.weaker_partner_test(A, db, groupby="cell_type", coords_key="X_spatial", score_table=score)
    r = default_table.copy()
    for c in KEYS:
        r[c] = r[c].astype(str); rows[c] = rows[c].astype(str)
    m = rows.merge(r, on=KEYS, how="left", suffixes=("_t", "_r"), validate="one_to_one")
    assert m["in_family"].notna().all(), "every row of the test is in the table"
    assert np.array_equal(m["p_value_t"].to_numpy(), m["p_value_r"].to_numpy())
    assert np.array_equal(m["p_value_fdr_t"].to_numpy(), m["p_value_fdr_r"].to_numpy(), equal_nan=True)
    assert np.array_equal(m["q_L"].to_numpy(), m["ligand_rank"].to_numpy())
    assert np.array_equal(m["q_R"].to_numpy(), m["receptor_rank"].to_numpy())
    assert np.array_equal(m["support_t"].to_numpy(), m["support_r"].to_numpy())
    assert np.array_equal(m["family"].to_numpy(bool), m["in_family"].to_numpy(bool))
    assert np.array_equal(m["called"].to_numpy(bool), (m["p_value_fdr_r"] < 0.05).to_numpy())
    assert rep["calls"] == default_table.attrs["laris_test"]["calls"]


def test_same_gene_pair():
    A, db = _data(seed=5)
    db = pd.concat([db, pd.DataFrame({"ligand": ["g0", "g7"], "receptor": ["g0", "g7"]})], ignore_index=True)
    r = _run(A, db)[1]
    same = (r["ligand"].astype(str) == r["receptor"].astype(str)).to_numpy()
    assert same.sum() == 2 * 9                                     # two pairs, nine ordered pairs of cell types
    cov = same & r["ligand_rank"].notna().to_numpy()
    assert cov.any() and r.loc[cov, "p_value"].between(0, 1).all()
    aa = cov & (r["sender"].astype(str) == r["receiver"].astype(str)).to_numpy() & (r["interaction_score"] > 0).to_numpy()
    if aa.any():                                                   # one gene, one cell type: its own rank, not squared
        assert np.array_equal(r.loc[aa, "p_value"].to_numpy(), r.loc[aa, "ligand_rank"].to_numpy())


# ---------------------------------------------------------------------------------------------------- 5. n_top_lr
def test_n_top_lr_restricts_the_returned_rows_only(data, default_table):
    A, db = data
    top, r = _run(A, db, n_top_lr=10)
    assert len(top) == 10 and r["interaction_name"].nunique() <= 10
    full = default_table.copy()
    for c in KEYS:
        r[c] = r[c].astype(str); full[c] = full[c].astype(str)
    m = r.merge(full, on=KEYS, how="left", suffixes=("_t", "_f"), validate="one_to_one")
    for c in ("p_value", "p_value_fdr", "ligand_rank", "receptor_rank", "support", "interaction_score"):
        assert np.array_equal(m[c + "_t"].to_numpy(), m[c + "_f"].to_numpy(), equal_nan=True), c
    assert np.array_equal(m["in_family_t"].to_numpy(bool), m["in_family_f"].to_numpy(bool))
    assert r.attrs["laris_test"]["lr_pairs_tested"] == default_table.attrs["laris_test"]["lr_pairs_tested"]


# ---------------------------------------------------------------------------------------------------- 6. other arguments
@pytest.mark.parametrize("kw, word", [(dict(n_permutations=200), "n_permutations"), (dict(prefilter_fdr=False), "prefilter_fdr"),
                                      (dict(min_null_support=0), "min_null_support"),
                                      (dict(use_conditional_pvalue=True), "use_conditional_pvalue")])
def test_arguments_of_the_earlier_tests_warn_and_change_nothing(data, default_table, kw, word):
    A, db = data
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    with pytest.warns(UserWarning, match=word):
        with contextlib.redirect_stdout(io.StringIO()):
            r = la.tl.runLARIS(lr, A, groupby="cell_type", use_rep="X_spatial", use_rep_spatial="X_spatial",
                               n_top_lr=max(4000, len(db)), **kw)[1]
    a = default_table.set_index(KEYS).sort_index(); b = r.set_index(KEYS).sort_index()
    assert np.array_equal(a["p_value"].to_numpy(), b["p_value"].to_numpy())
    assert np.array_equal(a["p_value_fdr"].to_numpy(), b["p_value_fdr"].to_numpy(), equal_nan=True)


def test_cytome_source(data, default_table, tmp_path):
    """A cytome is read into memory for the test (cosg_backend='auto'); an explicit 'stream' is refused."""
    cytome = pytest.importorskip("cytome", reason="cytome not installed")
    A, db = data
    path = str(tmp_path / "expr.cytome")
    _quiet(cytome.from_anndata, A, output=path).close()
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    kw = dict(groupby="cell_type", use_rep="X_spatial", use_rep_spatial="X_spatial", n_top_lr=max(4000, len(db)))
    r = _quiet(la.tl.runLARIS, lr.copy(), path, **kw)[1]
    assert r.attrs["laris_null"] == "weaker-partner"
    a = default_table.copy(); b = r.copy()
    for c in KEYS:
        a[c] = a[c].astype(str); b[c] = b[c].astype(str)
    a = a.set_index(KEYS).sort_index(); b = b.set_index(KEYS).sort_index()
    assert a.index.equals(b.index)
    assert np.array_equal(a["in_family"].to_numpy(), b["in_family"].to_numpy())
    assert np.allclose(a["p_value"].to_numpy(), b["p_value"].to_numpy(), rtol=0, atol=1e-12)
    assert np.allclose(a["p_value_fdr"].to_numpy(), b["p_value_fdr"].to_numpy(), rtol=0, atol=1e-12, equal_nan=True)
    with pytest.raises(ValueError, match="cosg_backend='stream'"):
        _quiet(la.tl.runLARIS, lr.copy(), path, cosg_backend="stream", **kw)
    s = _quiet(la.tl.runLARIS, lr.copy(), path, cosg_backend="stream", calculate_pvalues=False, **kw)[1]
    assert s.attrs["laris_null"] == "none"


def test_input_guards_of_the_test(data):
    A, db = data
    B = A.copy(); B.X = B.X.toarray(); B.X[0, 0] = -1.0; B.X = sp.csr_matrix(B.X)
    with pytest.raises(ValueError, match="negative"):
        wp.weaker_partner_test(B, db, groupby="cell_type", coords_key="X_spatial")
    C = A.copy(); names = np.asarray(C.var_names).astype(object); names[1] = names[0]; C.var_names = names
    with pytest.raises(ValueError, match="unique"):
        wp.weaker_partner_test(C, db, groupby="cell_type", coords_key="X_spatial")


# ---------------------------------------------------------------------------------------------------- 7. plots
def test_plots_accept_the_table(default_table):
    """The FDR is NaN outside the families: the three plots must filter on it without an error."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = default_table
    assert r["p_value_fdr"].isna().any()
    called = r[r["p_value_fdr"] < 0.05]
    names = list(called["interaction_name"].astype(str).unique()[:3])
    assert names
    fig = _quiet(la.pl.plotCCCHeatmap, r, return_fig=True)
    assert fig is not None
    _quiet(la.pl.plotCCCNetwork, r, cell_type_of_interest="B")
    pairs = ["A-->B", "B-->C", "B-->B"]
    out = _quiet(la.pl.plotCCCDotPlot, r, interactions_to_plot=names, sender_receiver_pairs=pairs, return_fig=True)
    assert out is not None
    _quiet(la.pl.plotCCCDotPlot, r, interactions_to_plot=names, sender_receiver_pairs=pairs + ["A-->C"],
           filter_significant=False)
    plt.close("all")



# ---------------------------------------------------------------------------------------------------- 8. reading the table
STATUS = ("tested", "score_zero", "low_support", "no_contact", "no_reference")


def test_status_names_every_case(default_table):
    r = default_table
    s = r["test_status"]
    assert set(s) <= set(STATUS)
    assert np.array_equal(r["in_family"].to_numpy(), s.isin(["tested", "score_zero"]).to_numpy())
    pos = r["interaction_score"].to_numpy() > 0
    assert (s == "tested").any() and pos[(s == "tested").to_numpy()].all()
    zero = (s == "score_zero").to_numpy()
    assert zero.any() and not pos[zero].any()
    assert (r.loc[zero, "p_value"] == 1).all() and (r.loc[zero, "p_value_fdr"] == 1).all()
    low = (s == "low_support").to_numpy()
    assert low.any() and r.loc[low, "ligand_rank"].notna().all() and (r.loc[low, "support"] < 0.01).all()
    assert r.loc[low, "p_value_fdr"].isna().all()
    nc = (s == "no_contact").to_numpy()
    assert set(zip(r.loc[nc, "sender"].astype(str), r.loc[nc, "receiver"].astype(str))) == {("A", "C"), ("C", "A")}
    assert (r.loc[nc, "p_value"] == 1).all() and r.loc[nc, "p_value_fdr"].isna().all() and r.loc[nc, "support"].isna().all()
    rep = r.attrs["laris_test"]
    assert rep["test_status_counts"] == {k: int((s == k).sum()) for k in STATUS}
    # the breadth counts the pairs the test covers (seven here), not the nine of the table
    called = (r["p_value_fdr"] < 0.05)
    expect = called.groupby(r["interaction_name"]).transform("sum") / rep["sender_receiver_pairs_in_contact"]
    assert np.allclose(r["pair_breadth"].to_numpy(), expect.to_numpy())


def test_a_gene_outside_the_reference_genes(data):
    """g300 is detected in two cells: it has no matched set, so its pair is not tested where the cell types touch."""
    A, db = data
    B = A.copy(); X = B.X.toarray(); X[:, 300] = 0; X[:2, 300] = 1.0; B.X = sp.csr_matrix(X)
    db2 = pd.concat([db, pd.DataFrame({"ligand": ["g300"], "receptor": ["g0"]})], ignore_index=True)
    r = _run(B, db2)[1]
    row = r[r["interaction_name"].astype(str) == "g300::g0"]
    assert len(row) == 9
    s = row["sender"].astype(str); v = row["receiver"].astype(str)
    apart = ((s == "A") & (v == "C")) | ((s == "C") & (v == "A"))
    assert (row.loc[~apart, "test_status"] == "no_reference").all() and (row.loc[apart, "test_status"] == "no_contact").all()
    assert (row["p_value"] == 1).all() and row["p_value_fdr"].isna().all() and not row["in_family"].any()


def test_a_row_outside_the_family_never_leads(data):
    """Two genes found in a fifth of the cells of A and nowhere else. Their matched genes (as rare, but spread over the
    tissue) fail the detection gate in A, so the pair's support is below 0.01: it is not tested, although its score is
    above 0 and the P value it shows is small. Sorted by P value it must come after every tested row."""
    A, db = data
    rng = np.random.default_rng(3)
    B = A.copy(); X = B.X.toarray(); in_a = (B.obs["cell_type"].astype(str) == "A").to_numpy()
    for j in (300, 301):
        X[:, j] = 0
        X[in_a, j] = (rng.random(int(in_a.sum())) < 0.2).astype(float)
    B.X = sp.csr_matrix(X.astype(np.float32))
    db2 = pd.concat([db, pd.DataFrame({"ligand": ["g300"], "receptor": ["g301"]})], ignore_index=True)
    r = _run(B, db2, sort_by="p_value")[1]
    here = ((r["interaction_name"].astype(str) == "g300::g301") & (r["sender"].astype(str) == "A")
            & (r["receiver"].astype(str) == "A")).to_numpy()
    assert here.sum() == 1
    row = r[here].iloc[0]
    assert row["test_status"] == "low_support" and not row["in_family"]
    assert row["interaction_score"] > 0 and row["p_value"] < 0.01 and np.isnan(row["p_value_fdr"])
    n_fam = int(r["in_family"].sum())
    assert int(np.flatnonzero(here)[0]) >= n_fam                  # after every tested row
    assert r["in_family"].to_numpy()[:n_fam].all()
    assert r.iloc[:n_fam]["p_value"].max() > row["p_value"]       # tested rows with a larger P value still come first
    calls = r[r["in_family"] & (r["p_value_fdr"] < 0.05)]
    assert len(calls) and "g300::g301" not in set(calls["interaction_name"].astype(str))


def test_both_ranks_of_a_call_are_below_the_bound(default_table):
    """What a call guarantees about the two partners: with r calls among the m rows of a family, both ranks of every
    called row (two different genes) are below sqrt(0.05 r / m). The test does not certify more about each partner."""
    r = default_table[default_table["in_family"]]
    seen = 0
    for _, g in r.groupby(["sender", "receiver"], observed=True):
        called = (g["p_value_fdr"] < 0.05).to_numpy()
        two = (g["ligand"].astype(str) != g["receptor"].astype(str)).to_numpy()
        if (called & two).any():
            bound = np.sqrt(0.05 * called.sum() / len(g))
            weaker = np.maximum(g["ligand_rank"], g["receptor_rank"]).to_numpy()[called & two]
            assert (weaker <= bound).all()
            seen += int((called & two).sum())
    assert seen > 0


# ---------------------------------------------------------------------------------------------------- 9. settings
def test_score_settings_that_differ_from_the_tests_warn(data, default_table):
    A, db = data
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    kw = dict(groupby="cell_type", use_rep="X_spatial", use_rep_spatial="X_spatial", n_top_lr=max(4000, len(db)))
    with pytest.warns(UserWarning, match="keeps its fixed settings") as rec:
        with contextlib.redirect_stdout(io.StringIO()):
            r = la.tl.runLARIS(lr.copy(), A, number_nearest_neighbors=10, min_contact_cells=0, **kw)[1]
    msg = next(str(w.message) for w in rec if "keeps its fixed settings" in str(w.message))
    assert "number_nearest_neighbors=10" in msg and "min_contact_cells=0" in msg and "mu_celltype" not in msg
    rep = r.attrs["laris_test"]
    assert rep["score_settings_differing_from_the_test"] == ["number_nearest_neighbors", "min_contact_cells"]
    assert rep["score_settings"]["number_nearest_neighbors"] == 10 and rep["params"]["n_neighbors_contact"] == 20
    a = default_table.set_index(KEYS).sort_index(); b = r.set_index(KEYS).sort_index()
    for c in ("ligand_rank", "receptor_rank", "support"):          # the ranks and the family keep the fixed settings
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c
    assert np.array_equal(a["in_family"].to_numpy(), b["in_family"].to_numpy())
    # a row between cell types that do not touch can now have a score, and is still not tested
    apart = (b["test_status"] == "no_contact").to_numpy()
    assert apart.any() and (b.loc[apart, "p_value"] == 1).all() and b.loc[apart, "p_value_fdr"].isna().all()
    # the default settings give no such warning, and neither do the exponents of the earlier score
    for extra in (dict(), dict(spatial_weight=3, abundance_weight=1)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with contextlib.redirect_stdout(io.StringIO()):
                r0 = la.tl.runLARIS(lr.copy(), A, **kw, **extra)[1]
        assert not any("keeps its fixed settings" in str(w.message) for w in caught), extra
        assert r0.attrs["laris_test"]["score_settings_differing_from_the_test"] == []


def test_a_score_below_the_threshold_is_a_zero_for_the_guard(data, default_table):
    """score_threshold turns small scores into 0. Such a row stays in its family with P value 1 ('score_zero')."""
    r = _run(*data, score_threshold=0.5)[1]
    s = r["interaction_score"].to_numpy()
    assert ((s == 0) | (s >= 0.5)).all()
    a = default_table.set_index(KEYS).sort_index(); b = r.set_index(KEYS).sort_index()
    cut = ((a["test_status"] == "tested") & (a["interaction_score"] < 0.5)).to_numpy()
    assert cut.any()
    assert (b["test_status"].to_numpy()[cut] == "score_zero").all() and (b["p_value"].to_numpy()[cut] == 1).all()
    assert np.array_equal(a["in_family"].to_numpy(), b["in_family"].to_numpy())      # the family does not move
    called = (b["p_value_fdr"] < 0.05).to_numpy()
    assert (b["interaction_score"].to_numpy()[called] >= 0.5).all()


def test_report_says_when_one_row_alone_cannot_be_called(default_table):
    rep = default_table.attrs["laris_test"]
    floor = rep["single_row_floor"]
    assert floor["smallest_p_value"] == 1.0 / (rep["k"] + 1) ** 2
    sizes = default_table[default_table["in_family"]].groupby(["sender", "receiver"], observed=True).size()
    assert floor["families"] == len(sizes)
    assert floor["families_where_one_row_alone_cannot_be_called"] == int((sizes * floor["smallest_p_value"] >= 0.05).sum())


# ---------------------------------------------------------------------------------------------------- 10. inputs
def test_non_finite_values_are_refused(data):
    A, db = data
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    B = A.copy(); X = B.X.toarray(); X[0, 0] = np.nan; B.X = sp.csr_matrix(X)
    with pytest.raises(ValueError, match="non-finite"):
        _quiet(la.tl.runLARIS, lr, B, groupby="cell_type", use_rep="X_spatial", use_rep_spatial="X_spatial")


def test_entries_stored_twice_are_refused(data, default_table):
    """A sparse matrix may store one entry in two parts. Counted as two detections it changes the detection gate, the
    matched sets and the label-free association, so runLARIS, spatialAssociation and prepareLRBackground refuse it;
    after sum_duplicates() the result is the one of the ordinary matrix. Unsorted indices alone are accepted."""
    A, db = data
    X = A.X.tocsr().copy(); X.sort_indices()
    twice = sp.csr_matrix((np.repeat(X.data / 2, 2), np.repeat(X.indices, 2), X.indptr * 2), shape=X.shape)
    assert not twice.has_canonical_format and abs(twice - X).max() == 0
    B = A.copy(); B.X = twice
    lr = _quiet(la.tl.prepareLRInteraction, A, db, use_rep_spatial="X_spatial")
    kw = dict(groupby="cell_type", use_rep="X_spatial", use_rep_spatial="X_spatial", n_top_lr=max(4000, len(db)))
    for extra in (dict(), dict(calculate_pvalues=False), dict(by_celltype=False)):
        with pytest.raises(ValueError, match="more than once"):
            _quiet(la.tl.runLARIS, lr.copy(), B, **kw, **extra)
    with pytest.raises(ValueError, match="more than once"):
        _quiet(la.tl.spatialAssociation, B, db)
    with pytest.raises(ValueError, match="more than once"):
        _quiet(la.tl.prepareLRBackground, B, db, use_rep_spatial="X_spatial", use_rep_gsp="X_spatial")
    assert B.X.nnz == 2 * X.nnz                                    # the caller's matrix was not changed by the check
    B.X.sum_duplicates()
    r = _quiet(la.tl.runLARIS, lr.copy(), B, **kw)[1]
    a = default_table.set_index(KEYS).sort_index(); b = r.set_index(KEYS).sort_index()
    for c in ("interaction_score", "p_value", "p_value_fdr", "ligand_rank", "receptor_rank", "support"):
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c
    # the same entries in another order within each row: accepted, same result
    rng = np.random.default_rng(0)
    data_, indices_ = X.data.copy(), X.indices.copy()
    for i in range(X.shape[0]):
        s_, e_ = X.indptr[i], X.indptr[i + 1]
        o = rng.permutation(e_ - s_)
        data_[s_:e_] = X.data[s_:e_][o]; indices_[s_:e_] = X.indices[s_:e_][o]
    C = A.copy(); C.X = sp.csr_matrix((data_, indices_, X.indptr.copy()), shape=X.shape)
    assert not C.X.has_sorted_indices
    r = _quiet(la.tl.runLARIS, lr.copy(), C, **kw)[1]
    b = r.set_index(KEYS).sort_index()
    for c in ("p_value", "p_value_fdr", "ligand_rank", "receptor_rank", "support"):
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), c
    assert np.allclose(a["interaction_score"].to_numpy(), b["interaction_score"].to_numpy(), rtol=0, atol=1e-12)
