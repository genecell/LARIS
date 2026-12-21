"""v0.17.0: the order of runLARIS's first (label-free) table.

Decided on 19 December 2026: the table is ranked by ``score``, the spatial
specificity of each pair's map, in every path, as up to v0.16.2: pairs carried
by at least ``n_cells_expressed_threshold`` cells first, then decreasing score,
then ascending pair name. The label-free association of ``spatialAssociation``
is an optional set of columns and never ranks the table.

What must hold (checked here on a small tissue):

1. the returned order is exactly the two-tier sort recomputed from the table's
   own columns, for the full table and for any ``n_top_lr`` (a prefix);
2. the first tier starts at the cutoff itself (a pair carried by exactly the
   cutoff is in it, one cell fewer is not), for whole and fractional cutoffs;
3. exact ties are broken by the pair name, and NaN scores come last in a tier;
4. the order and the scores do not depend on the order of the cells, on
   whether the expression data are passed, or on asking for the association
   columns; ligand and receptor play the same role in a pair's map;
5. ``.attrs['laris_label_free_order']`` records what the order was made of.
"""
import contextlib
import io
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp

import laris as la


def _tissue(seed=0, side=36, normalise=True):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    xy = (np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
          + rng.normal(0, 0.15, (side * side, 2)))
    n = len(xy)
    depth = 2000.0 * rng.gamma(20.0, 1 / 20.0, n)
    cols = {}
    for i in range(16):                               # genes of different extent and pattern
        frac = 0.02 + 0.06 * i
        on = rng.uniform(0, 1, n) < frac
        if i % 3 == 0:                                # some confined to a band
            on &= xy[:, 0] < side * (0.3 + 0.04 * i)
        cols[f"g{i}"] = rng.poisson(3e-3 * depth) * on
    cols["twinA"] = cols["g4"].copy()                 # identical to g4: exact ties
    cols["twinB"] = cols["g4"].copy()
    filler = rng.poisson(np.outer(depth, np.full(60, 1.0 / 60.0)))
    names = list(cols) + [f"other{i}" for i in range(filler.shape[1])]
    counts = np.column_stack([np.column_stack(list(cols.values())), filler]).astype(np.float32)
    adata = ad.AnnData(X=sp.csr_matrix(counts),
                       obs=pd.DataFrame({"CellTypes": np.where(xy[:, 1] < side / 2, "low", "up")},
                                        index=[f"c{i}" for i in range(n)]),
                       var=pd.DataFrame(index=names))
    adata.obsm["X_spatial"] = xy
    if normalise:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    lig = [f"g{i}" for i in range(0, 16, 2)] + ["twinA", "twinB", "g7"]
    rec = [f"g{i}" for i in range(1, 16, 2)] + ["g9", "g9", "g4"]
    lr = pd.DataFrame({"ligand": lig, "receptor": rec})
    return adata, lr


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _expected(table, cutoff):
    low = (table.n_cells_expressed.to_numpy() < cutoff).astype(np.int8)
    sc_ = table.score.to_numpy(dtype=float)
    neg = np.where(np.isnan(sc_), np.inf, -sc_)
    names = np.asarray(table.index, dtype=str)
    return list(table.index[np.lexsort((names, neg, low))])


@pytest.fixture(scope="module")
def tissue():
    adata, lr = _tissue()
    lr_adata = _quiet(la.tl.prepareLRInteraction, adata, lr, number_nearest_neighbors=10)
    return adata, lr, lr_adata


def _table(lr_adata, *args, **kwargs):
    return _quiet(la.tl.runLARIS, lr_adata.copy(), *args, by_celltype=False, **kwargs)


class TestOrder:
    def test_the_order_is_the_two_tier_sort_of_the_score(self, tissue):
        adata, _, lr_adata = tissue
        for thr in (1, 50, 200, 400):
            t = _table(lr_adata, adata, n_cells_expressed_threshold=thr)
            assert list(t.index) == _expected(t, thr)
            assert (t.Rank.to_numpy() == np.arange(len(t))).all()
            assert t.attrs["laris_label_free_order"]["n_cells_expressed_cutoff"] == thr

    def test_n_top_lr_returns_a_prefix(self, tissue):
        adata, _, lr_adata = tissue
        full = _table(lr_adata, adata, n_cells_expressed_threshold=200)
        for k in (1, 3, len(full) - 1, len(full) + 5):
            top = _table(lr_adata, adata, n_cells_expressed_threshold=200, n_top_lr=k)
            assert list(top.index) == list(full.index[:k])
            pd.testing.assert_series_equal(top.score, full.score.iloc[:k])

    def test_the_first_tier_starts_at_the_cutoff(self, tissue):
        adata, _, lr_adata = tissue
        t = _table(lr_adata, adata)
        counts = sorted(set(int(c) for c in t.n_cells_expressed if c > 0))
        c = counts[len(counts) // 2]
        at = _table(lr_adata, adata, n_cells_expressed_threshold=c)
        above = _table(lr_adata, adata, n_cells_expressed_threshold=c + 1)
        first_at = set(at.index[at.n_cells_expressed >= c])
        assert set(at.index[:len(first_at)]) == first_at
        exactly = set(t.index[t.n_cells_expressed == c])
        assert exactly and exactly <= first_at
        first_above = set(above.index[:int((above.n_cells_expressed >= c + 1).sum())])
        assert not (exactly & first_above)

    def test_a_fractional_cutoff_is_a_share_of_the_cells(self, tissue):
        adata, _, lr_adata = tissue
        t = _table(lr_adata, adata, n_cells_expressed_threshold=0.1)
        cut = int(np.ceil(0.1 * adata.n_obs))
        assert t.attrs["laris_label_free_order"]["n_cells_expressed_cutoff"] == cut
        assert list(t.index) == _expected(t, cut)

    def test_exact_ties_are_broken_by_the_pair_name(self, tissue):
        adata, _, lr_adata = tissue
        t = _table(lr_adata, adata, n_cells_expressed_threshold=1)
        a, b = "twinA::g9", "twinB::g9"
        assert t.loc[a, "score"] == t.loc[b, "score"]
        assert list(t.index).index(a) == list(t.index).index(b) - 1

    def test_nan_scores_come_last_in_their_tier(self, tissue):
        """A non-finite value upstream makes one pair's score NaN; it comes last in its tier. The NaN is injected
        (the fixture has none), so the test cannot pass vacuously (AGY 113, Codex 33.1)."""
        adata, _, lr_adata = tissue
        lr_nan = lr_adata.copy()
        X = sp.csc_matrix(lr_nan.X, dtype=np.float64)
        j = list(lr_nan.var_names).index("g0::g1")
        X.data[X.indptr[j]] = np.nan
        lr_nan.X = sp.csr_matrix(X)
        for thr in (1, 200):
            t = _table(lr_nan, adata, n_cells_expressed_threshold=thr)
            assert np.isnan(t.loc["g0::g1", "score"])
            first = t.n_cells_expressed.to_numpy() >= thr
            for tier in (t[first], t[~first]):
                s_ = tier.score.to_numpy(dtype=float)
                if np.isnan(s_).any():
                    first_nan = int(np.flatnonzero(np.isnan(s_))[0])
                    assert np.isnan(s_[first_nan:]).all() and first_nan == len(s_) - int(np.isnan(s_).sum())
            assert t.index.get_loc("g0::g1") in (int(first.sum()) - 1, len(t) - 1)


class TestInvariance:
    def test_the_expression_data_and_the_association_do_not_change_the_order(self, tissue):
        adata, _, lr_adata = tissue
        with_data = _table(lr_adata, adata)
        without = _table(lr_adata)
        asked = _table(lr_adata, adata, spatial_association=True)
        pd.testing.assert_frame_equal(with_data, without)
        assert list(asked.index) == list(with_data.index)
        pd.testing.assert_series_equal(asked.score, with_data.score)

    def test_the_order_of_the_cells_does_not_matter(self, tissue):
        adata, lr, lr_adata = tissue
        perm = np.random.default_rng(3).permutation(adata.n_obs)
        moved = adata[perm].copy()
        lr_moved = _quiet(la.tl.prepareLRInteraction, moved, lr, number_nearest_neighbors=10)
        a = _table(lr_adata, adata)
        b = _table(lr_moved, moved)
        assert list(a.index) == list(b.index)
        assert np.allclose(a.score.to_numpy(), b.score.reindex(a.index).to_numpy(), rtol=0, atol=1e-10)

    def test_ligand_and_receptor_play_the_same_role(self, tissue):
        adata, lr, _ = tissue
        both = pd.concat([lr, pd.DataFrame({"ligand": lr.receptor, "receptor": lr.ligand})],
                         ignore_index=True).drop_duplicates().reset_index(drop=True)
        lr_both = _quiet(la.tl.prepareLRInteraction, adata, both, number_nearest_neighbors=10)
        t = _table(lr_both, adata, n_cells_expressed_threshold=1)
        for l_, r_ in zip(lr.ligand, lr.receptor):
            if f"{r_}::{l_}" in t.index and l_ != r_:
                assert np.isclose(t.loc[f"{l_}::{r_}", "score"], t.loc[f"{r_}::{l_}", "score"],
                                  rtol=0, atol=1e-12, equal_nan=True)
                assert t.loc[f"{l_}::{r_}", "n_cells_expressed"] == t.loc[f"{r_}::{l_}", "n_cells_expressed"]

    def test_the_record_says_what_the_order_was_made_of(self, tissue):
        adata, _, lr_adata = tissue
        t = _table(lr_adata, adata, mu=0.4)
        rec = t.attrs["laris_label_free_order"]
        assert rec["statistic"] == "score" and rec["mu"] == 0.4
        assert "n_cells_expressed >= cutoff first" in rec["order"]
        assert t.attrs["laris_spatial_association"] is None


class TestBackends:
    def test_an_lr_cytome_gives_the_same_table(self, tissue, tmp_path):
        """LR scores written to a cytome file (the streaming path) give the same first table as the scores in
        memory: the same pairs in the same order, full and truncated, the same scores and the same record."""
        pytest.importorskip("cytome")        # optional dependency, absent in CI (as in the file's other cytome tests)
        adata, lr, lr_adata = tissue
        path = str(tmp_path / "lr.cytome")
        _quiet(la.tl.prepareLRInteraction, adata, lr, number_nearest_neighbors=10,
               return_type="cytome", output=path)
        for kw in ({}, {"n_top_lr": 5}):
            mem = _table(lr_adata, adata, n_cells_expressed_threshold=200, **kw)
            disk = _quiet(la.tl.runLARIS, path, adata, by_celltype=False,
                          n_cells_expressed_threshold=200, **kw)
            assert list(disk.index) == list(mem.index)
            assert np.allclose(disk.score.to_numpy(float), mem.score.to_numpy(float), rtol=1e-5, atol=1e-7)
            assert (disk.n_cells_expressed.to_numpy() == mem.n_cells_expressed.to_numpy()).all()
            assert disk.attrs["laris_label_free_order"] == mem.attrs["laris_label_free_order"]


class TestArguments:
    @pytest.fixture(scope="class")
    def small(self):
        adata, lr = _tissue(seed=3, side=15)
        adata = adata[:200].copy()                                 # exactly 200 cells
        lr_adata = _quiet(la.tl.prepareLRInteraction, adata, lr, number_nearest_neighbors=10)
        return adata, lr_adata

    def test_a_fractional_cutoff_is_the_exact_decimal_ceiling(self, small):
        """7% of 200 cells is 14 (binary floating point gave 14.000000000000002 and a cutoff of 15)."""
        adata, lr_adata = small
        assert 0.07 * 200 > 14                                     # the floating-point trap this guards against
        for thr, cut in ((0.07, 14), (0.0701, 15), (0.065, 13), (0.5, 100)):
            t = _table(lr_adata, adata, n_cells_expressed_threshold=thr)
            assert t.attrs["laris_label_free_order"]["n_cells_expressed_cutoff"] == cut, thr
            first = t.n_cells_expressed.to_numpy() >= cut
            n1 = int(first.sum())
            assert first[:n1].all() and not first[n1:].any()       # the tiers follow the recorded cutoff

    @pytest.mark.parametrize("bad", [-1, 0, 1.8, -2.5, True, float("nan"), float("inf"), "10", None])
    def test_n_top_lr_must_be_an_integer_of_at_least_one(self, small, bad):
        adata, lr_adata = small
        with pytest.raises(ValueError, match="n_top_lr"):
            _table(lr_adata, adata, n_top_lr=bad)

    @pytest.mark.parametrize("ok", [3, 3.0, np.int64(3)])
    def test_integral_n_top_lr_values_are_accepted(self, small, ok):
        adata, lr_adata = small
        assert len(_table(lr_adata, adata, n_top_lr=ok)) == 3

    def test_association_on_an_unloaded_cytome_warns(self, small, tmp_path):
        """by_celltype=False with a cytome for the expression: the cytome is not loaded, so the requested association
        columns cannot be computed; the run says so (AGY 113) and the order is unchanged."""
        cytome = pytest.importorskip("cytome")
        adata, lr_adata = small
        path = str(tmp_path / "expr.cytome")
        ds = cytome.from_anndata(adata, output=path)
        ds.close()
        with pytest.warns(UserWarning, match="cytome file"):
            t = _quiet_keep_warnings(la.tl.runLARIS, lr_adata.copy(), path, by_celltype=False,
                                     spatial_association=True)
        mem = _table(lr_adata, adata)
        assert list(t.index) == list(mem.index)
        assert t["spatial_association"].isna().all()


def _quiet_keep_warnings(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


class TestCutoffRule:
    """The cutoff is the smallest number of cells c with c / n >= the fraction, in double precision (Codex 35.2)."""

    def test_named_cases(self):
        from laris.tools._runLARIS import _cells_expressed_cutoff as cut
        assert cut(1 / 11, 11) == 1                    # a decimal ceiling of the printed fraction gave 2
        assert cut(0.07, 200) == 14                    # the ceiling of the product gave 15
        assert cut(np.nextafter(0.07, 1.0), 200) == 15
        assert cut(np.float32(0.07), 200) == 15        # converted exactly: slightly above 0.07
        assert cut(0.5, 200) == 100 and cut(0.999, 3) == 3
        assert cut(100, 5000) == 100 and cut(1, 10) == 1

    def test_every_exact_boundary_fraction(self):
        from laris.tools._runLARIS import _cells_expressed_cutoff as cut
        wrong = [(k, n) for n in range(2, 257) for k in range(1, n) if cut(k / n, n) != k]
        assert not wrong, wrong[:5]


class TestAssociationNeedsAllGenes:
    """The association columns need the expression data of all genes (Codex 35.1 and 38.2, AGY 116): a cytome read for
    the LR genes only gives NaN with a warning, with or without library_size, for raw and logged inputs and for one or
    two pairs; full data give the same values whatever other pairs are scored."""

    @pytest.fixture(scope="class", params=[False, True], ids=["counts", "lognorm"])
    def data(self, request):
        adata, lr = _tissue(seed=6, side=14, normalise=request.param)
        return adata, lr

    def _assoc(self, lr_adata, data, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            return la.tl.runLARIS(lr_adata.copy(), data, by_celltype=False, spatial_association=True, **kw)

    @pytest.mark.parametrize("n_pairs", [1, 2])
    @pytest.mark.parametrize("with_totals", [False, True])
    def test_a_partial_read_never_gives_the_association(self, data, n_pairs, with_totals, tmp_path):
        cytome = pytest.importorskip("cytome")
        adata, lr = data
        lr_small = lr.iloc[:n_pairs].reset_index(drop=True)
        lr_adata = _quiet(la.tl.prepareLRInteraction, adata, lr_small, number_nearest_neighbors=10)
        path = str(tmp_path / "expr.cytome")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = cytome.from_anndata(adata, output=path)
            ds.close()
        kw = {"cosg_backend": "memory"}
        if with_totals:
            kw["library_size"] = np.asarray(adata.X.sum(axis=1)).ravel()
        with pytest.warns(UserWarning, match="subset of the expression genes"):
            sub = self._assoc(lr_adata, path, **kw)
        full = self._assoc(lr_adata, adata)
        assert sub["spatial_association"].isna().all()
        assert full["spatial_association"].notna().any()
        assert list(sub.index) == list(full.index)
        assert np.array_equal(sub["score"].to_numpy(float), full["score"].to_numpy(float), equal_nan=True)

    def test_appending_a_pair_leaves_the_other_rows_unchanged(self, data):
        adata, lr = data
        lr2 = pd.concat([lr, pd.DataFrame({"ligand": ["g11"], "receptor": ["g14"]})], ignore_index=True)
        a = self._assoc(_quiet(la.tl.prepareLRInteraction, adata, lr, number_nearest_neighbors=10), adata)
        b = self._assoc(_quiet(la.tl.prepareLRInteraction, adata, lr2, number_nearest_neighbors=10), adata)
        for col in ("spatial_association", "spatial_association_z", "spatial_association_depth_adjusted"):
            assert np.allclose(a[col].to_numpy(float), b.loc[a.index, col].to_numpy(float),
                               rtol=1e-9, atol=1e-12, equal_nan=True), col
