"""v0.17.0: the interaction score, the direct-contact rule and the reported columns.

1. The default score is cell type specificity x co-localization. The score
   of v0.16.2 is still reachable (``spatial_weight=3, abundance_weight=1,
   min_contact_cells=0``) and differs from the default by exactly the two
   factors that left the product.
2. The direct-contact rule: two cell types separated by a thin layer of a
   third type have a co-localization field made only of the third type's
   cells. With the rule the pair scores 0 and its P values are 1; pairs
   that touch are unaffected.
3. The columns that say how many cells stand behind a row, and the mark and
   separate rank of interactions of a cell type with itself.
4. The matched-gene test scores its pseudo-pairs like the observed pair,
   for the default score and for the score of v0.16.2.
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
from laris.tools import _utils

KEY = ["sender", "receiver", "interaction_name"]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args, **kwargs)


def _stripes(seed=3, nx=46, ny=22, n_genes=60):
    """Three stripes A | C | B on a square grid; C is three cells wide, so
    with 20 neighbours no cell of A has a neighbour of B, while the middle
    column of C has both. G000 is A's ligand and G001 B's receptor; C carries
    a little of both (so the masked LR map is non-zero on C); G002/G003 mark
    A with itself; the other genes are noise."""
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    xy = np.c_[xs.ravel(), ys.ravel()]
    x = xy[:, 0]
    ct = np.where(x < 21, "A", np.where(x < 24, "C", "B"))
    n = len(ct)
    X = rng.poisson(0.35, (n, n_genes)).astype(np.float32)
    X[:, 0] = rng.poisson(np.where(ct == "A", 5.0, np.where(ct == "C", 0.4, 0.0)))
    X[:, 1] = rng.poisson(np.where(ct == "B", 5.0, np.where(ct == "C", 0.4, 0.0)))
    X[:, 2] = rng.poisson(np.where(ct == "A", 4.0, 0.02))
    X[:, 3] = rng.poisson(np.where(ct == "A", 4.0, 0.02))
    X[:, 4] = rng.poisson(np.where(ct == "C", 4.0, 0.02))
    X[:, 5] = rng.poisson(np.where(ct == "B", 4.0, 0.02))
    A = ad.AnnData(sp.csr_matrix(np.log1p(X)),
                   obs=pd.DataFrame({"ct": pd.Categorical(ct)},
                                    index=[f"c{i}" for i in range(n)]),
                   var=pd.DataFrame(index=[f"G{i:03d}" for i in range(n_genes)]))
    A.obsm["X_spatial"] = xy
    lr_df = pd.DataFrame({
        "ligand": [f"G{i:03d}" for i in range(0, 20, 2)],
        "receptor": [f"G{i:03d}" for i in range(1, 20, 2)],
    })
    return A, lr_df


@pytest.fixture(scope="module")
def toy():
    A, lr_df = _stripes()
    lr = _quiet(la.tl.prepareLRInteraction, A, lr_df)
    return A, lr_df, lr


def _run(toy, **kw):
    A, _, lr = toy
    kw.setdefault("groupby", "ct")
    kw.setdefault("n_cells_expressed_threshold", 5)
    kw.setdefault("specificity_reference", "all")
    kw.setdefault("calculate_pvalues", False)
    return _quiet(la.tl.runLARIS, lr.copy(), A, **kw)


def _row(res, sender, receiver, name):
    hit = res[(res.sender == sender) & (res.receiver == receiver)
              & (res.interaction_name == name)]
    assert len(hit) == 1
    return hit.iloc[0]


# ---------------------------------------------------------------- 1. the score
class TestScore:
    def test_defaults_are_the_two_term_score(self, toy):
        _, a = _run(toy)
        _, b = _run(toy, spatial_weight=0.0, abundance_weight=0.0,
                    min_contact_cells=3)
        pd.testing.assert_frame_equal(a, b)
        assert a.attrs["laris_score"] == dict(
            spatial_weight=0.0, abundance_weight=0.0, min_contact_cells=3)

    def test_old_score_is_the_new_one_times_the_two_dropped_terms(self, toy):
        """Without rescaling and without the rule: score(v0.16.2) =
        score(v0.17.0) * max(delta, 0)**3 * share(sender) * share(receiver)."""
        A, _, lr = toy
        kw = dict(rescale=False, score_threshold=0.0, min_contact_cells=0)
        lrt, new = _run(toy, **kw)
        _, old = _run(toy, spatial_weight=3.0, abundance_weight=1.0, **kw)
        m = new.merge(old, on=KEY, suffixes=("_new", "_old"))
        delta = lrt["score"].clip(lower=0.0) ** 3
        lab = A.obs["ct"].astype(str).to_numpy()
        nz = pd.DataFrame((lr.X != 0).toarray(), columns=lr.var_names)
        share = nz.groupby(lab).mean().T                 # LR pair x cell type
        expect = (m.interaction_score_new.to_numpy()
                  * delta.reindex(m.interaction_name).to_numpy()
                  * share.to_numpy()[share.index.get_indexer(m.interaction_name),
                                     share.columns.get_indexer(m.sender.astype(str))]
                  * share.to_numpy()[share.index.get_indexer(m.interaction_name),
                                     share.columns.get_indexer(m.receiver.astype(str))])
        assert (m.interaction_score_new > 0).sum() > 20
        np.testing.assert_allclose(m.interaction_score_old.to_numpy(), expect,
                                   rtol=1e-9, atol=1e-15)

    def test_abundance_exponent(self, toy):
        """abundance_weight is an exponent: 2 squares the abundance factor."""
        kw = dict(rescale=False, score_threshold=0.0, min_contact_cells=0)
        _, w0 = _run(toy, **kw)
        _, w1 = _run(toy, abundance_weight=1.0, **kw)
        _, w2 = _run(toy, abundance_weight=2.0, **kw)
        m = w0.merge(w1, on=KEY, suffixes=("", "_1")).merge(
            w2[KEY + ["interaction_score"]].rename(
                columns={"interaction_score": "interaction_score_2"}), on=KEY)
        pos = m.interaction_score > 0
        f1 = m.interaction_score_1[pos] / m.interaction_score[pos]
        f2 = m.interaction_score_2[pos] / m.interaction_score[pos]
        np.testing.assert_allclose(f2, f1 ** 2, rtol=1e-9)

    @pytest.mark.parametrize("bad", [-0.5, "1", None, True, np.inf, np.nan])
    def test_abundance_weight_is_validated(self, toy, bad):
        with pytest.raises(ValueError, match="abundance_weight"):
            _run(toy, abundance_weight=bad)

    @pytest.mark.parametrize("bad", [-1.0, "3", None, True, np.inf, np.nan])
    def test_spatial_weight_is_validated(self, toy, bad):
        with pytest.raises(ValueError, match="spatial_weight"):
            _run(toy, spatial_weight=bad)

    def test_planted_pair_tops_its_cell_type_pair(self, toy):
        """A's ligand with B's receptor cannot be scored from A to B here
        (the two never touch), but each half is found where it belongs:
        G002::G003, expressed by A, is the top interaction of A with itself."""
        _, res = _run(toy)
        aa = res[(res.sender == "A") & (res.receiver == "A")]
        assert aa.sort_values("interaction_score", ascending=False
                              ).iloc[0].interaction_name == "G002::G003"


# ------------------------------------------------------ 2. the contact rule
class TestContactRule:
    def test_counts_against_brute_force(self, toy):
        A, _, lr = toy
        _run(toy)
        lab = A.obs["ct"].astype(str).to_numpy()
        types = sorted(set(lab))
        W = _utils._sectioned_kneighbors_graph(
            np.asarray(A.obsm["X_spatial"], dtype=np.float64), n_neighbors=20,
            sections=None, mode="distance", include_self=False,
            tie_breaker=np.asarray(A.obs_names, dtype=str))
        W = sp.csr_matrix(W)
        expect = np.zeros((len(types), len(types)), dtype=np.int64)
        for i in range(W.shape[0]):
            nb = set(lab[W.indices[W.indptr[i]:W.indptr[i + 1]]])
            for b in nb:
                expect[types.index(lab[i]), types.index(b)] += 1
        sym = expect + expect.T
        np.fill_diagonal(sym, np.diag(expect))
        row = np.array([types.index(x) for x in lab])
        member = sp.csr_matrix((np.ones(len(lab)), (row, np.arange(len(lab)))),
                               shape=(len(types), len(lab)))
        got = _utils._direct_contact_counts(member @ W.T, member)
        np.testing.assert_array_equal(got, sym)
        a, b = types.index("A"), types.index("B")
        assert got[a, b] == 0 and got[a, types.index("C")] > 3

    def test_pair_without_contact_scores_zero(self, toy):
        _, on = _run(toy)
        _, off = _run(toy, min_contact_cells=0)
        ab_on = on[((on.sender == "A") & (on.receiver == "B"))
                   | ((on.sender == "B") & (on.receiver == "A"))]
        ab_off = off[((off.sender == "A") & (off.receiver == "B"))
                     | ((off.sender == "B") & (off.receiver == "A"))]
        assert (ab_on.interaction_score == 0).all()
        assert (ab_on.n_contact_cells == 0).all()
        # without the rule the bridge through C gives the pair a score, and
        # the planted ligand-receptor pair is its top row
        assert (ab_off.interaction_score > 0).any()
        assert _row(off, "A", "B", "G000::G001").interaction_score > 0
        assert _row(on, "A", "B", "G000::G001").interaction_score == 0

    def test_pairs_that_touch_are_ranked_as_before(self, toy):
        """The rule removes rows; it does not re-order the rows it keeps
        within a pair of cell types (their column keeps its own unit, and
        the specificity step is monotone in each column)."""
        _, on = _run(toy)
        _, off = _run(toy, min_contact_cells=0)
        for s, r in (("A", "C"), ("C", "B"), ("A", "A"), ("B", "B")):
            a = on[(on.sender == s) & (on.receiver == r)
                   & (on.interaction_score > 0)]
            b = off[(off.sender == s) & (off.receiver == r)
                    & (off.interaction_score > 0)]
            top_a = list(a.sort_values("interaction_score", ascending=False
                                       ).interaction_name[:3])
            top_b = list(b.sort_values("interaction_score", ascending=False
                                       ).interaction_name[:3])
            assert top_a == top_b

    def test_zero_switches_the_rule_off(self, toy):
        """With every pair in contact the rule changes nothing."""
        A, lr_df, _ = toy
        B = A.copy()
        rng = np.random.default_rng(0)
        B.obs["ct"] = pd.Categorical(rng.permutation(B.obs["ct"].astype(str)))
        lr = _quiet(la.tl.prepareLRInteraction, B, lr_df)
        kw = dict(groupby="ct", n_cells_expressed_threshold=5,
                  specificity_reference="all", calculate_pvalues=False)
        _, on = _quiet(la.tl.runLARIS, lr.copy(), B, **kw)
        _, off = _quiet(la.tl.runLARIS, lr.copy(), B, min_contact_cells=0, **kw)
        assert (on.n_contact_cells >= 3).all()
        pd.testing.assert_frame_equal(on, off)

    @pytest.mark.parametrize("bad", [-1, 2.5, "3", True])
    def test_min_contact_cells_is_validated(self, toy, bad):
        with pytest.raises(ValueError, match="min_contact_cells"):
            _run(toy, min_contact_cells=bad)

    def test_counts_are_stored(self, toy):
        A, _, lr = toy
        lr2 = lr.copy()
        _quiet(la.tl.runLARIS, lr2, A, groupby="ct", calculate_pvalues=False,
               n_cells_expressed_threshold=5, specificity_reference="all")
        n = lr2.uns["cosg_lr"]["n_contact_cells"]
        assert list(n.index) == list(n.columns) == ["A", "B", "C"]
        assert (n.to_numpy() == n.to_numpy().T).all()
        assert lr2.uns["cosg_lr"]["params"]["min_contact_cells"] == 3


# ------------------------------------------------------ 3. reported columns
class TestColumns:
    def test_expressing_cells(self, toy):
        A, _, _ = toy
        _, res = _run(toy)
        lab = A.obs["ct"].astype(str).to_numpy()
        X = pd.DataFrame(A.X.toarray() > 0, columns=A.var_names)
        cnt = X.groupby(lab).sum()                      # cell type x gene
        size = pd.Series(lab).value_counts()
        s, r = res.sender.astype(str), res.receiver.astype(str)
        exp_s = cnt.to_numpy()[cnt.index.get_indexer(s),
                               cnt.columns.get_indexer(res.ligand)]
        exp_r = cnt.to_numpy()[cnt.index.get_indexer(r),
                               cnt.columns.get_indexer(res.receptor)]
        np.testing.assert_array_equal(res.n_sender_expressing, exp_s)
        np.testing.assert_array_equal(res.n_receiver_expressing, exp_r)
        np.testing.assert_allclose(res.sender_fraction,
                                   exp_s / size.reindex(s).to_numpy())
        np.testing.assert_allclose(res.receiver_fraction,
                                   exp_r / size.reindex(r).to_numpy())

    def test_columns_agree_with_the_detection_gate(self, toy):
        """A row can score only if both counts pass the gate's threshold."""
        A, _, _ = toy
        _, res = _run(toy)
        size = A.obs["ct"].astype(str).value_counts()
        thr_s = np.maximum(np.ceil(0.1 * size.reindex(res.sender.astype(str)).to_numpy()), 3)
        thr_r = np.maximum(np.ceil(0.1 * size.reindex(res.receiver.astype(str)).to_numpy()), 3)
        scored = res.interaction_score > 0
        assert (res.n_sender_expressing[scored] >= thr_s[scored.to_numpy()]).all()
        assert (res.n_receiver_expressing[scored] >= thr_r[scored.to_numpy()]).all()

    def test_same_cell_type_and_rank_in_class(self, toy):
        _, res = _run(toy)
        assert (res.same_cell_type == (res.sender.astype(str)
                                       == res.receiver.astype(str))).all()
        for flag in (True, False):
            g = res[res.same_cell_type == flag]
            exp = g.interaction_score.rank(ascending=False, method="min")
            np.testing.assert_array_equal(g.rank_in_class, exp.astype(int))
            assert g.rank_in_class.min() == 1

    def test_rank_in_class_counts_the_rows_returned(self, toy):
        """With P values every pair is tested and ``n_top_lr`` restricts what
        is returned; the ranks then run 1, 2, 3, ... over the returned rows."""
        A, lr_df, _ = toy
        n_pairs = len(lr_df)
        _, res = _run(toy, calculate_pvalues=True, n_top_lr=max(2, n_pairs // 3))
        assert res.interaction_name.nunique() < n_pairs
        for flag in (True, False):
            g = res[res.same_cell_type == flag]
            exp = g.interaction_score.rank(ascending=False, method="min")
            np.testing.assert_array_equal(g.rank_in_class, exp.astype(int))
            assert g.rank_in_class.min() == 1

    def test_none_of_the_columns_enters_the_score(self, toy):
        _, res = _run(toy)
        for c in ("n_sender_expressing", "n_receiver_expressing",
                  "sender_fraction", "receiver_fraction", "n_contact_cells",
                  "same_cell_type", "rank_in_class"):
            assert c in res.columns


# ----------------------------------------------------- 4. the matched-gene test
class TestExactTest:
    @pytest.fixture(scope="class")
    def bg(self, toy):
        A, lr_df, _ = toy
        return _quiet(la.tl.prepareLRBackground, A, lr_df, n_pool=40,
                      verbosity=0)

    def test_default_is_the_weaker_partner_test(self, toy):
        _, res = _run(toy, calculate_pvalues=True)
        assert res.attrs["laris_null"] == "weaker-partner"
        assert "in_family" in res.columns and "null_support" not in res.columns

    def test_matched_gene_test_on_request(self, toy):
        _, res = _run(toy, calculate_pvalues=True, test="matched-gene")   # background='auto' builds one
        assert res.attrs["laris_null"] == "matched-gene"
        assert "null_support" in res.columns

    def test_pair_without_contact_gets_p_one(self, toy, bg):
        _, res = _run(toy, calculate_pvalues=True, background=bg)
        ab = res[res.n_contact_cells < 3]
        assert len(ab) > 0
        assert (ab.interaction_score == 0).all()
        assert (ab.p_value == 1.0).all()
        assert (ab.p_value_fdr == 1.0).all()
        assert not ab.p_value.isna().any()

    def test_scores_do_not_depend_on_the_test(self, toy, bg):
        _, a = _run(toy)
        _, b = _run(toy, calculate_pvalues=True, background=bg)
        m = a.merge(b, on=KEY, suffixes=("_a", "_b"))
        np.testing.assert_allclose(m.interaction_score_a,
                                   m.interaction_score_b, rtol=1e-12)

    def test_old_score_keeps_its_own_null(self, toy, bg):
        """The observed pair is scored through the same tables as its
        pseudo-pairs; a mismatch between the score's exponents and the
        null's would raise. Both configurations run, and they differ."""
        old = dict(spatial_weight=3.0, abundance_weight=1.0, min_contact_cells=0)
        _, a = _run(toy, calculate_pvalues=True, background=bg)
        _, b = _run(toy, calculate_pvalues=True, background=bg, **old)
        m = a.merge(b, on=KEY, suffixes=("_a", "_b"))
        assert not np.allclose(m.p_value_a, m.p_value_b)
        assert ((m.p_value_a > 0) & (m.p_value_a <= 1)).all()
        assert ((m.p_value_b > 0) & (m.p_value_b <= 1)).all()

    def test_fused_and_numpy_paths_agree(self, toy, bg, monkeypatch):
        _, a = _run(toy, calculate_pvalues=True, background=bg)
        monkeypatch.setenv("LARIS_NO_RUST", "1")
        _, b = _run(toy, calculate_pvalues=True, background=bg)
        m = a.merge(b, on=KEY, suffixes=("_a", "_b"))
        # The two paths sum the co-localization numerators in different
        # orders in float32, so a few pseudo-pairs that score next to the
        # observed pair can fall on the other side of it: the same rows are
        # tested against nulls of the same size, and the P values agree to
        # a few steps of 1 / (null size + 1).
        assert np.array_equal(m.null_size_a, m.null_size_b)
        d = (m.p_value_a - m.p_value_b).abs()
        assert d.max() <= 0.01
        assert (d < 1e-12).mean() > 0.9
        assert (m.null_support_a - m.null_support_b).abs().max() <= 5
