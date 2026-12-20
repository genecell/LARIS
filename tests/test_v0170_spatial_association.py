"""v0.17.0: the label-free spatial association of a ligand with its receptor
(``laris.tl.spatialAssociation``) and its optional columns in runLARIS's first
table.

What must hold:

1. the statistic is centred, leaves out the products of ligand and receptor
   in the same cell, and is computed on values per unit of depth without the
   log, so that two genes without biology score 0 where depth differs
   between regions;
2. its noise level is one number of the graph, and the statistic divided by
   it has mean 0 and spread 1 for pairs of pure noise;
3. what ``.X`` holds is read from its values, so the same data give the same
   result as counts, as log1p of normalised counts (with or without scanpy's
   record) and as normalised counts without the log;
4. inside runLARIS it is an optional set of descriptive columns
   (``spatial_association=True``): it never ranks the first table (ranked by
   ``score`` in every path, as up to v0.16.2; decided 19 December 2026), the
   cell-type results do not depend on it, and the call without expression
   data works as before.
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
from laris.tools import _labelfree as LF

NAMED = ("TerrL::TerrR", "HalfL::HalfR", "SameL::SameR", "EveryL::EveryR")


def _toy(seed=0, side=50, n_noise=200):
    """A square tissue whose left half is four times deeper than its right
    half. Genes: pairs of pure noise (one rate per unit of depth everywhere);
    two genes sharing a disc without sharing a cell; two genes filling the
    lower and the upper half; two genes in the same scattered cells; two
    genes expressed in every cell."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    xy = (np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
          + rng.normal(0, 0.15, (side * side, 2)))
    n = len(xy)
    depth = (np.where(xy[:, 0] < side / 2, 4000.0, 1000.0)
             * rng.gamma(20.0, 1 / 20.0, n))
    rate = np.exp(rng.uniform(np.log(2e-5), np.log(4e-4), n_noise))
    cols = {f"noise{i}": rng.poisson(rate[i] * depth) for i in range(n_noise)}
    disc = ((xy[:, 0] - 0.65 * side) ** 2 + (xy[:, 1] - 0.35 * side) ** 2) < 7 ** 2
    idx = np.flatnonzero(disc)
    lig, rec = np.zeros(n, bool), np.zeros(n, bool)
    lig[idx[::2]] = True
    rec[idx[1::2]] = True
    cols["TerrL"] = rng.poisson(2e-3 * depth) * lig
    cols["TerrR"] = rng.poisson(2e-3 * depth) * rec
    cols["HalfL"] = rng.poisson(5e-4 * depth) * (xy[:, 1] < side / 2)
    cols["HalfR"] = rng.poisson(5e-4 * depth) * (xy[:, 1] >= side / 2)
    same = np.zeros(n, bool)
    same[rng.choice(n, 120, replace=False)] = True
    cols["SameL"] = (rng.poisson(2e-3 * depth) + 1) * same
    cols["SameR"] = (rng.poisson(2e-3 * depth) + 1) * same
    cols["EveryL"] = rng.poisson(3e-3 * depth)
    cols["EveryR"] = rng.poisson(3e-3 * depth)
    filler = rng.poisson(np.outer(depth, np.full(200, 0.9 / 200.0)))
    names = list(cols) + [f"other{i}" for i in range(filler.shape[1])]
    counts = np.column_stack(
        [np.column_stack(list(cols.values())), filler]).astype(np.float32)
    adata = ad.AnnData(
        X=sp.csr_matrix(counts),
        obs=pd.DataFrame({"CellTypes": np.where(xy[:, 1] < side / 2, "low", "up")},
                         index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=names))
    adata.obsm["X_spatial"] = xy
    pairs = n_noise // 2
    lr = pd.DataFrame({
        "ligand": [f"noise{2 * i}" for i in range(pairs)]
                  + ["TerrL", "HalfL", "SameL", "EveryL"],
        "receptor": [f"noise{2 * i + 1}" for i in range(pairs)]
                    + ["TerrR", "HalfR", "SameR", "EveryR"]})
    return adata, lr


def _lognorm(adata, **kwargs):
    out = adata.copy()
    sc.pp.normalize_total(out, target_sum=1e4)
    sc.pp.log1p(out, **kwargs)
    out.X = out.X.astype(np.float32)
    return out


def _noise(table):
    return table.loc[[i for i in table.index if i.startswith("noise")],
                     "spatial_association_z"]


def _dense_reference(X, li, ri, Wn, D=None):
    D = np.ones((len(X), 1)) if D is None else D
    R = X - D @ np.linalg.pinv(D.T @ D) @ (D.T @ X)
    kd = np.asarray(Wn.multiply(Wn).sum(0)).ravel()
    S = Wn @ R
    num = (np.einsum("ij,ij->j", S[:, li], S[:, ri])
           - np.einsum("i,ij,ij->j", kd, R[:, li], R[:, ri]))
    return num / np.sqrt((R[:, li] ** 2).sum(0) * (R[:, ri] ** 2).sum(0))


@pytest.fixture(scope="module")
def toy():
    return _toy()


@pytest.fixture(scope="module")
def on_counts(toy):
    adata, lr = toy
    return la.tl.spatialAssociation(adata, lr)


class TestStatistic:
    def test_sparse_accumulation_equals_the_dense_formula(self):
        rng = np.random.default_rng(1)
        n, G, P = 500, 25, 60
        X = rng.poisson(0.6, (n, G)).astype(float)
        Wn = LF._row_normalised_weights(
            rng.random((n, 2)) * 40, np.array([f"c{i}" for i in range(n)]),
            None, 12, "adaptive")
        li, ri = rng.integers(0, G, P), rng.integers(0, G, P)
        got = LF._association(sp.csr_matrix(X), li, ri, Wn)
        assert np.abs(got - _dense_reference(X, li, ri, Wn)).max() < 1e-12
        D = np.column_stack([np.ones(n), rng.normal(size=n)])
        got = LF._association(sp.csr_matrix(X), li, ri, Wn, D, block_size=97)
        assert np.abs(got - _dense_reference(X, li, ri, Wn, D)).max() < 1e-12

    def test_block_size_does_not_change_the_result(self, toy, on_counts):
        adata, lr = toy
        other = la.tl.spatialAssociation(adata, lr, block_size=333)
        assert np.allclose(other.spatial_association,
                           on_counts.spatial_association.reindex(other.index),
                           rtol=0, atol=1e-12)

    def test_a_gene_without_variation_gives_nan_not_an_error(self):
        adata, lr = _toy(side=20, n_noise=4)
        X = adata.X.toarray()
        X[:, adata.var_names.get_loc("noise0")] = 0
        adata.X = sp.csr_matrix(X)
        out = la.tl.spatialAssociation(adata, lr)
        assert np.isnan(out.loc["noise0::noise1", "spatial_association"])
        assert out.index[-1] == "noise0::noise1"          # NaN sorts last

    def test_noise_level_is_the_closed_form_of_the_graph(self, toy, on_counts):
        adata, _ = toy
        Wn = LF._row_normalised_weights(adata.obsm["X_spatial"], adata.obs_names,
                                        None, 20, "adaptive")
        K = (Wn.T @ Wn).toarray()
        np.fill_diagonal(K, 0.0)
        n = adata.n_obs
        P = np.eye(n) - 1.0 / n                              # centring
        expected = np.linalg.norm(P @ K @ P) / (n - 1)       # exact, any two genes
        assert expected == pytest.approx(np.linalg.norm(K) / n, rel=0.01)
        got = on_counts.attrs["laris_spatial_association"]["noise_sd"]
        assert got == pytest.approx(expected, rel=1e-10)
        assert LF._null_spread(Wn, block_size=101) == pytest.approx(expected, rel=1e-10)
        assert np.allclose(on_counts.spatial_association_z,
                           on_counts.spatial_association / got)

    def test_noise_level_is_exact_on_a_small_graph(self):
        """``||P M P||_F / (n - 1)``, against independent random placements
        of two sparse, skewed genes."""
        rng = np.random.default_rng(5)
        n = 120
        Wn = LF._row_normalised_weights(rng.uniform(0, 20, (n, 2)),
                                        np.arange(n).astype(str), None, 6, "adaptive")
        K = (Wn.T @ Wn).toarray()
        np.fill_diagonal(K, 0.0)
        u = rng.gamma(0.3, 1.0, n) * (rng.random(n) < 0.3)
        v = rng.gamma(0.3, 1.0, n) * (rng.random(n) < 0.5)
        u, v = u - u.mean(), v - v.mean()
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        draws = np.array([u[rng.permutation(n)] @ K @ v[rng.permutation(n)]
                          for _ in range(60000)])
        exact = LF._null_spread(Wn)
        P = np.eye(n) - 1.0 / n
        assert exact == pytest.approx(np.linalg.norm(P @ K @ P) / (n - 1), rel=1e-10)
        assert abs(draws.mean()) < 4 * exact / np.sqrt(len(draws))
        assert draws.std() == pytest.approx(exact, rel=0.02)

    def test_pairs_of_pure_noise_have_mean_zero_and_unit_spread(self, on_counts):
        """With a four-fold depth step across the tissue."""
        z = _noise(on_counts)
        assert len(z) == 100
        assert abs(z.mean()) < 0.5
        assert 0.7 < z.std() < 1.5
        assert (z > 4).mean() <= 0.02

    def test_log_values_as_they_are_carry_the_depth_artefact(self, toy):
        """Why the statistic is not computed on the log values: the same
        noise pairs then score far above zero."""
        adata, lr = toy
        biased = la.tl.spatialAssociation(_lognorm(adata), lr, x_is_log1p=False)
        assert _noise(biased).mean() > 2

    def test_a_shared_territory_scores_high(self, on_counts):
        assert on_counts.loc["TerrL::TerrR", "spatial_association_z"] > 20
        assert on_counts.index[0] == "TerrL::TerrR"

    def test_two_compartments_that_do_not_overlap_score_negative(self, on_counts):
        """The stated limit: signalling across a border is for the cell-type
        analysis."""
        assert on_counts.loc["HalfL::HalfR", "spatial_association_z"] < -20

    def test_coexpression_in_the_same_scattered_cells_is_not_an_association(
            self, on_counts):
        assert abs(on_counts.loc["SameL::SameR", "spatial_association_z"]) < 4

    def test_a_pair_expressed_everywhere_scores_zero(self, on_counts):
        assert abs(on_counts.loc["EveryL::EveryR", "spatial_association_z"]) < 4

    def test_columns_and_support(self, toy, on_counts):
        adata, _ = toy
        assert list(on_counts.columns) == ["ligand", "receptor"] + LF.COLUMNS
        X = adata.X.toarray()
        for pair in NAMED:
            lig, rec = pair.split("::")
            assert on_counts.loc[pair, "n_cells_ligand"] == (
                X[:, adata.var_names.get_loc(lig)] > 0).sum()
            assert on_counts.loc[pair, "n_cells_receptor"] == (
                X[:, adata.var_names.get_loc(rec)] > 0).sum()
        values = on_counts.spatial_association.to_numpy()
        assert (np.diff(values) <= 0).all()


class TestInput:
    def test_counts_layer_equals_counts_in_x(self, toy, on_counts):
        adata, lr = toy
        other = _lognorm(adata)
        other.layers["counts"] = adata.X.copy()
        got = la.tl.spatialAssociation(other, lr, counts_layer="counts")
        rec = got.attrs["laris_spatial_association"]
        assert rec["input"].startswith("counts in layer 'counts'")
        assert rec["depth_known"]
        pd.testing.assert_frame_equal(got, on_counts)

    @pytest.mark.parametrize("kind", ["log1p", "log1p, no record", "log2, no record",
                                      "normalised, no log"])
    def test_normalised_input_is_recognised_from_its_values(self, toy, on_counts, kind):
        adata, lr = toy
        if kind == "normalised, no log":
            data = adata.copy()
            sc.pp.normalize_total(data, target_sum=1e4)
            data.X = data.X.astype(np.float32)
        else:
            data = _lognorm(adata, **({"base": 2} if kind.startswith("log2") else {}))
            if kind.endswith("no record"):
                del data.uns["log1p"]
        got = la.tl.spatialAssociation(data, lr)
        rec = got.attrs["laris_spatial_association"]
        assert rec["input"].startswith(
            ".X as it is (counts scaled" if kind == "normalised, no log"
            else ".X with the log undone (log1p recognised")
        assert not rec["depth_known"]
        assert got.spatial_association_depth_adjusted.isna().all()
        assert np.allclose(got.spatial_association,
                           on_counts.spatial_association.reindex(got.index),
                           rtol=0, atol=1e-6)

    def test_log1p_of_raw_counts_is_divided_by_depth(self, toy, on_counts):
        adata, lr = toy
        data = adata.copy()
        data.X.data = np.log1p(data.X.data).astype(np.float32)
        got = la.tl.spatialAssociation(data, lr)
        rec = got.attrs["laris_spatial_association"]
        assert rec["input"].startswith("log1p of counts in .X, log undone")
        assert rec["depth_known"]
        assert np.allclose(got.spatial_association,
                           on_counts.spatial_association.reindex(got.index),
                           rtol=0, atol=1e-9)

    def test_values_that_are_not_counts_are_used_as_they_are_and_said_so(self, toy):
        adata, lr = toy
        data = _lognorm(adata)
        del data.uns["log1p"]
        data.X.data = data.X.data ** 1.3
        rec = la.tl.spatialAssociation(data, lr).attrs["laris_spatial_association"]
        assert rec["input"] == ".X as it is (not recognised as counts or as log1p of counts)"
        data.uns["log1p"] = {"base": None}                  # scanpy's record decides
        rec = la.tl.spatialAssociation(data, lr).attrs["laris_spatial_association"]
        assert rec["input"] == ".X with the log undone (log1p recorded in .uns)"

    def test_library_size_gives_the_depth_adjusted_column(self, toy, on_counts):
        """The column is computed on the log of the values as given: counts
        are logged at the median depth, so normalised values at that target
        give the same number."""
        adata, lr = toy
        depth = np.asarray(adata.X.sum(axis=1)).ravel()
        data = adata.copy()
        sc.pp.normalize_total(data, target_sum=float(np.median(depth)))
        sc.pp.log1p(data)
        data.obs["total_counts"] = depth
        by_name = la.tl.spatialAssociation(data, lr, library_size="total_counts")
        by_array = la.tl.spatialAssociation(data, lr, library_size=depth)
        pd.testing.assert_frame_equal(by_name, by_array)
        assert by_name.attrs["laris_spatial_association"]["depth_known"]
        assert np.allclose(
            by_name.spatial_association_depth_adjusted,
            on_counts.spatial_association_depth_adjusted.reindex(by_name.index),
            rtol=0, atol=1e-6)
        # at another target the log values differ, and so does this column;
        # the statistic itself does not depend on the target
        other = la.tl.spatialAssociation(_lognorm(adata), lr, library_size=depth)
        assert np.isfinite(other.spatial_association_depth_adjusted).all()
        assert np.allclose(other.spatial_association,
                           on_counts.spatial_association.reindex(other.index),
                           rtol=0, atol=1e-6)

    def test_depth_adjusted_statistic_also_removes_the_artefact(self, on_counts):
        """A second, independent way to remove depth: the same noise pairs
        centre on zero."""
        sd = on_counts.attrs["laris_spatial_association"]["noise_sd"]
        z = on_counts.loc[_noise(on_counts).index,
                          "spatial_association_depth_adjusted"] / sd
        assert abs(z.mean()) < 0.5

    def test_cells_at_one_depth_do_not_break_the_depth_regression(self, toy):
        adata, lr = toy
        got = la.tl.spatialAssociation(adata, lr, library_size=np.ones(adata.n_obs))
        assert np.isfinite(got.spatial_association_depth_adjusted).all()

    @pytest.mark.parametrize("depth_factor", [0.2, 1.0, 25.0])
    @pytest.mark.parametrize("kind", ["plain", "log1p", "log2", "log10"])
    def test_recognition_at_any_depth_and_target(self, depth_factor, kind):
        """The values, not their size, decide. Shallow cells normalised to
        10,000 hold large values without a log; they were once read as log
        values (a tolerance relative to the value accepts any large number
        as whole) and silently exponentiated."""
        adata, lr = _toy(side=30, n_noise=40)
        rng = np.random.default_rng(1)
        X = adata.X.toarray()
        if depth_factor < 1:
            X = rng.binomial(X.astype(np.int64), depth_factor).astype(np.float32)
        elif depth_factor > 1:
            X = (X * depth_factor + rng.poisson(depth_factor, X.shape)).astype(np.float32)
        adata.X = sp.csr_matrix(X)
        want = la.tl.spatialAssociation(adata, lr)
        assert want.attrs["laris_spatial_association"]["input"].startswith("counts in .X")
        data = adata.copy()
        sc.pp.normalize_total(data, target_sum=1e4)
        if kind != "plain":
            sc.pp.log1p(data, base={"log1p": None, "log2": 2, "log10": 10}[kind])
            del data.uns["log1p"]
        data.X = data.X.astype(np.float32)
        got = la.tl.spatialAssociation(data, lr)
        text = got.attrs["laris_spatial_association"]["input"]
        assert text.startswith(".X as it is (counts scaled" if kind == "plain"
                               else ".X with the log undone (log1p recognised"), text
        both = np.isfinite(want.spatial_association) & np.isfinite(
            got.spatial_association.reindex(want.index))
        assert both.sum() >= 20
        assert np.allclose(got.spatial_association.reindex(want.index)[both],
                           want.spatial_association[both], rtol=0, atol=1e-5)

    def test_a_stale_log1p_record_does_not_undo_a_log_that_is_not_there(self, toy, on_counts):
        adata, lr = toy
        data = adata.copy()
        sc.pp.normalize_total(data, target_sum=1e4)
        data.uns["log1p"] = {"base": None}
        got = la.tl.spatialAssociation(data, lr)
        assert got.attrs["laris_spatial_association"]["input"].startswith(
            ".X as it is (counts scaled")
        assert np.allclose(got.spatial_association,
                           on_counts.spatial_association.reindex(got.index),
                           rtol=0, atol=1e-6)
        # not counts-based, a record, and values no log could have produced
        data.X = data.X.power(1.3)
        text = la.tl.spatialAssociation(data, lr).attrs["laris_spatial_association"]["input"]
        assert "too large to be log values" in text and text.startswith(".X as it is")

    def test_negative_values_are_never_exponentiated(self, toy):
        """Scaled data with the record that log1p left behind."""
        adata, lr = toy
        data = _lognorm(adata)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc.pp.scale(data)
        assert "log1p" in data.uns and data.X.min() < 0
        with pytest.warns(UserWarning, match="negative values"):
            got = la.tl.spatialAssociation(data, lr)
        rec = got.attrs["laris_spatial_association"]
        assert rec["input"] == ".X as it is (negative values: neither counts nor log1p of counts)"
        assert not rec["depth_known"]
        with pytest.raises(ValueError, match="never negative"):
            la.tl.spatialAssociation(data, lr, x_is_log1p=True)

    def test_x_is_log1p_true_on_values_that_cannot_be_logs_raises(self, toy):
        adata, lr = toy
        data = adata.copy()
        sc.pp.normalize_total(data, target_sum=1e6)
        with pytest.raises(ValueError, match="too large to be log values"):
            la.tl.spatialAssociation(data, lr, x_is_log1p=True)

    def test_what_x_holds_is_read_over_all_genes(self, toy, on_counts):
        """One LR pair: its two columns alone say nothing about the matrix."""
        adata, lr = toy
        one = lr[lr.ligand == "TerrL"]
        got = la.tl.spatialAssociation(adata, one)
        assert got.attrs["laris_spatial_association"]["input"].startswith("counts in .X")
        assert got.spatial_association.iloc[0] == pytest.approx(
            on_counts.loc["TerrL::TerrR", "spatial_association"], abs=1e-12)
        got = la.tl.spatialAssociation(_lognorm(adata), one)
        assert got.spatial_association.iloc[0] == pytest.approx(
            on_counts.loc["TerrL::TerrR", "spatial_association"], abs=1e-6)

    @pytest.mark.parametrize("kind", ["plain", "log1p"])
    def test_cells_whose_smallest_count_is_above_one(self, kind):
        """Deep or binned data: the unit is the smallest value over a whole number."""
        rng = np.random.default_rng(2)
        n, g = 900, 60
        counts = rng.poisson(25.0, (n, g)).astype(np.float32)
        assert counts[counts > 0].min() >= 2
        adata = ad.AnnData(sp.csr_matrix(counts),
                           var=pd.DataFrame(index=[f"g{i}" for i in range(g)]))
        adata.obsm["X_spatial"] = rng.uniform(0, 30, (n, 2))
        lr = pd.DataFrame({"ligand": [f"g{i}" for i in range(0, 20, 2)],
                           "receptor": [f"g{i}" for i in range(1, 20, 2)]})
        want = la.tl.spatialAssociation(adata, lr)
        data = adata.copy()
        sc.pp.normalize_total(data, target_sum=1e4)
        if kind == "log1p":
            sc.pp.log1p(data)
            del data.uns["log1p"]
        got = la.tl.spatialAssociation(data, lr)
        assert "recognised" in got.attrs["laris_spatial_association"]["input"]
        assert np.allclose(got.spatial_association.reindex(want.index),
                           want.spatial_association, rtol=0, atol=1e-6)

    @pytest.mark.parametrize("values", ["gamma", "lognormal", "means"])
    @pytest.mark.parametrize("logged", [False, True])
    def test_values_that_are_not_counts_are_not_recognised(self, values, logged):
        rng = np.random.default_rng(3)
        shape = (600, 80)
        keep = rng.random(shape) < 0.4
        X = {"gamma": rng.gamma(0.5, 2.0, shape) * keep,
             "lognormal": np.exp(rng.normal(0, 1, shape)) * keep,
             "means": rng.poisson(3.0, shape) / rng.integers(2, 9, (shape[0], 1))
                      + 0.37 * (rng.random(shape) < 0.2)}[values]
        M = sp.csr_matrix(np.log1p(X) if logged else X)
        assert LF._recognise_x(M, None, False, None) == (
            False, None, False, "not recognised as counts or as log1p of counts")

    @pytest.mark.parametrize("transform", ["sqrt", "arcsinh", "Freeman-Tukey", "cube root"])
    @pytest.mark.parametrize("rate", [0.15, 2.0, 25.0])
    def test_other_transforms_of_counts_are_not_read_as_a_log(self, transform, rate):
        """Found by AGY (its notes, section 67): the square root of raw counts
        passed as a log1p in base 10, because 22 x (10**sqrt(2) - 1) / 9 is
        61.00002 and the larger ratios were dropped as the unit shrank. Sparse
        data are the hard case: most cells hold nothing but ones and twos."""
        rng = np.random.default_rng(6)
        counts = rng.poisson(rate, (2500, 300)).astype(np.float64)
        f = {"sqrt": np.sqrt, "arcsinh": np.arcsinh, "cube root": np.cbrt,
             "Freeman-Tukey": lambda c: (np.sqrt(c) + np.sqrt(c + 1) - 1) * (c > 0)}[transform]
        for scale in (1.0, rng.uniform(0.5, 20.0, (len(counts), 1))):
            assert LF._recognise_x(sp.csr_matrix(f(counts) * scale), None, False, None) == (
                False, None, False, "not recognised as counts or as log1p of counts")

    def test_a_unit_below_the_smallest_value_needs_three_ratios(self):
        """One free number fits one or two ratios by chance; all ratios up to
        the cap are checked, whatever the unit."""
        rng = np.random.default_rng(7)
        two = [np.array([9.0, 9.0, 24.954553519470085, 9.0])] * 300     # 10**sqrt(k) - 1, k = 1, 2
        assert LF._unit_share(two) == (0.0, 300)
        mixed = [np.r_[1.0, 1.5, rng.uniform(3.5, 50.0, 10) * np.pi / 3] for _ in range(300)]
        assert LF._unit_share(mixed) == (0.0, 300)
        deep = [rng.integers(5, 60, 40) * rng.uniform(0.2, 9.0) for _ in range(300)]
        share, n = LF._unit_share([v.astype(np.float32).astype(np.float64) for v in deep])
        assert n == 300 and share == 1.0

    def test_a_nan_does_not_hide_negative_values(self, toy):
        adata, lr = toy
        data = _lognorm(adata)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc.pp.scale(data)
        X = np.array(data.X, dtype=np.float64)
        X[0, -1] = np.nan                                    # a filler gene, not an LR gene
        data.X = X
        assert LF._has_negative(X) and LF._has_negative(sp.csr_matrix(X))
        assert np.isfinite(LF._largest(X)) and LF._largest(np.full((2, 2), np.nan)) == 0.0
        clean = np.abs(np.nan_to_num(X))
        assert not LF._has_negative(clean) and LF._largest(clean) == clean.max()
        with_inf = clean.copy()
        with_inf[1, 1] = np.inf
        assert LF._largest(with_inf) == clean[np.isfinite(with_inf)].max()
        with_inf[2, 2] = -np.inf
        assert LF._has_negative(with_inf) and not LF._has_negative(np.zeros((0, 3)))
        with pytest.warns(UserWarning, match="negative values"):
            got = la.tl.spatialAssociation(data, lr)
        assert got.attrs["laris_spatial_association"]["input"].startswith(".X as it is (negative values")
        with pytest.raises(ValueError, match="never negative"):
            la.tl.spatialAssociation(data, lr, x_is_log1p=True)

    def test_rows_of_equal_values_decide_nothing(self):
        """Very sparse data: most cells hold nothing but single counts, which
        fit every reading. The cells with a second value decide."""
        rng = np.random.default_rng(4)
        counts = (rng.random((4000, 300)) < 0.02).astype(np.float32)
        counts[:400] += rng.poisson(0.05, (400, 300))
        scaled = counts * rng.uniform(5.0, 40.0, (4000, 1))
        assert LF._recognise_x(sp.csr_matrix(scaled), None, False, None)[::3] == (
            False, "counts scaled per cell, recognised from the values")
        assert LF._recognise_x(sp.csr_matrix(np.log1p(scaled)), None, False, None)[::3] == (
            True, "log1p recognised from the values")
        only_ones = (rng.random((4000, 300)) < 0.02) * rng.uniform(5.0, 40.0, (4000, 1))
        assert LF._recognise_x(sp.csr_matrix(only_ones), None, False, None)[3] == (
            "not recognised as counts or as log1p of counts")

    def test_x_is_not_changed(self, toy):
        adata, lr = toy
        data = adata.copy()
        data.X.data[:7] = 0.0                                # explicit zeros stay
        before = (data.X.nnz, data.X.data.copy(), data.X.indices.copy())
        la.tl.spatialAssociation(data, lr)
        assert data.X.nnz == before[0]
        assert np.array_equal(data.X.data, before[1])
        assert np.array_equal(data.X.indices, before[2])

    def test_duplicated_gene_names_raise(self, toy):
        adata, lr = toy
        data = adata.copy()
        names = list(data.var_names)
        names[-1] = "TerrL"
        data.var_names = names
        with pytest.raises(ValueError, match="TerrL"):
            la.tl.spatialAssociation(data, lr)

    def test_cells_without_counts_do_not_raise(self):
        adata, lr = _toy(side=20, n_noise=20)
        X = adata.X.toarray()
        X[:5, :] = 0
        adata.X = sp.csr_matrix(X)
        got = la.tl.spatialAssociation(adata, lr)
        rec = got.attrs["laris_spatial_association"]
        assert "5 cells have no counts" in rec["input"]
        assert rec["input"].endswith("so the depth-adjusted column is not computed")
        assert not rec["depth_known"]
        assert rec["noise_sd"] > 0 and np.isfinite(got.spatial_association_z).any()
        assert np.isfinite(got.loc[list(NAMED), "spatial_association"]).all()
        assert got.spatial_association_depth_adjusted.isna().all()

    def test_bad_arguments_raise(self, toy):
        adata, lr = toy
        with pytest.raises(KeyError, match="counts_layer"):
            la.tl.spatialAssociation(adata, lr, counts_layer="absent")
        with pytest.raises(KeyError, match="library_size"):
            la.tl.spatialAssociation(adata, lr, library_size="absent")
        with pytest.raises(ValueError, match="values for"):
            la.tl.spatialAssociation(adata, lr, library_size=np.ones(3))
        with pytest.raises(ValueError, match="positive"):
            la.tl.spatialAssociation(adata, lr, library_size=np.zeros(adata.n_obs))
        with pytest.raises(KeyError, match="obsm"):
            la.tl.spatialAssociation(adata, lr, use_rep_spatial="absent")
        with pytest.raises(ValueError, match="No ligand-receptor pair"):
            la.tl.spatialAssociation(
                adata, pd.DataFrame({"ligand": ["x"], "receptor": ["y"]}))

    def test_pairs_with_a_gene_outside_the_data_are_left_out(self, toy, on_counts):
        adata, lr = toy
        more = pd.concat([lr, pd.DataFrame({"ligand": ["absent"], "receptor": ["TerrR"]})])
        got = la.tl.spatialAssociation(adata, more)
        pd.testing.assert_frame_equal(got, on_counts)


def _run(lr_adata, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = la.tl.runLARIS(lr_adata, *args, **kwargs)
    return result, out.getvalue()


@pytest.fixture(scope="module")
def prepared(toy):
    adata, lr = toy
    data = _lognorm(adata)
    with contextlib.redirect_stdout(io.StringIO()):
        lr_adata = la.tl.prepareLRInteraction(data, lr, number_nearest_neighbors=20)
    return data, lr, lr_adata


class TestRunLARIS:
    def test_first_table_is_ranked_by_the_spatial_specificity(self, prepared):
        data, lr, lr_adata = prepared
        table, text = _run(lr_adata.copy(), data, by_celltype=False)
        assert list(table.columns) == ["ligand", "receptor", "score", "n_cells_expressed", "Rank"]
        first = table[table.n_cells_expressed >= 100]
        assert (np.diff(first.score.to_numpy()) <= 0).all()
        assert (table.n_cells_expressed.to_numpy()[:len(first)] >= 100).all()
        assert (table.Rank.to_numpy() == np.arange(len(table))).all()
        assert "Ranked by the spatial specificity ('score')" in text
        assert "Label-free association" not in text
        assert table.attrs["laris_spatial_association"] is None
        rec = table.attrs["laris_label_free_order"]
        assert rec["statistic"] == "score" and rec["n_cells_expressed_cutoff"] == 100 and rec["mu"] == 0.25

    def test_association_columns_on_request_leave_the_order_unchanged(self, prepared, on_counts):
        data, lr, lr_adata = prepared
        plain, _ = _run(lr_adata.copy(), data, by_celltype=False)
        table, text = _run(lr_adata.copy(), data, by_celltype=False, spatial_association=True)
        assert list(table.columns) == (["ligand", "receptor", "score", "n_cells_expressed"]
                                       + LF.COLUMNS + ["Rank"])
        assert list(table.index) == list(plain.index)
        pd.testing.assert_series_equal(table.score, plain.score)
        assert np.allclose(table.spatial_association,
                           on_counts.spatial_association.reindex(table.index),
                           rtol=0, atol=1e-6)
        assert "they do not rank this table" in text
        rec = table.attrs["laris_spatial_association"]
        assert rec["number_nearest_neighbors"] == 20 and rec["noise_sd"] > 0

    def test_the_graph_is_the_one_recorded_on_the_lr_object(self, toy):
        """runLARIS's own number_nearest_neighbors must not change it."""
        adata, lr = toy
        data = _lognorm(adata)
        with contextlib.redirect_stdout(io.StringIO()):
            lr_adata = la.tl.prepareLRInteraction(data, lr, number_nearest_neighbors=8)
        table, _ = _run(lr_adata, data, by_celltype=False, number_nearest_neighbors=20,
                        spatial_association=True)
        alone = la.tl.spatialAssociation(data, lr, number_nearest_neighbors=8)
        assert table.attrs["laris_spatial_association"]["number_nearest_neighbors"] == 8
        assert np.allclose(table.spatial_association,
                           alone.spatial_association.reindex(table.index),
                           rtol=0, atol=1e-12)

    def test_the_order_does_not_depend_on_the_expression_data(self, prepared):
        data, _, lr_adata = prepared
        with_data, _ = _run(lr_adata.copy(), data, by_celltype=False)
        without, _ = _run(lr_adata.copy(), by_celltype=False)
        pd.testing.assert_frame_equal(with_data, without)
        asked, text = _run(lr_adata.copy(), by_celltype=False, spatial_association=True)
        assert asked[LF.COLUMNS].isna().all().all() and "expression data are needed" in text
        assert list(asked.index) == list(without.index)

    def test_cell_type_results_do_not_depend_on_the_association(self, prepared):
        data, _, lr_adata = prepared
        kwargs = dict(groupby="CellTypes", calculate_pvalues=False)
        (_, without_it), _ = _run(lr_adata.copy(), data, **kwargs)
        (first, with_it), _ = _run(lr_adata.copy(), data, spatial_association=True, **kwargs)
        assert first[LF.COLUMNS].notna().any().any()
        pd.testing.assert_frame_equal(with_it, without_it)

    def test_n_top_lr_keeps_the_top_of_the_ranking(self, prepared):
        data, _, lr_adata = prepared
        full, _ = _run(lr_adata.copy(), data, by_celltype=False)
        top, _ = _run(lr_adata.copy(), data, by_celltype=False, n_top_lr=7)
        assert list(top.index) == list(full.index[:7])
        top_a, _ = _run(lr_adata.copy(), data, by_celltype=False, n_top_lr=7, spatial_association=True)
        assert list(top_a.index) == list(full.index[:7])

    def test_depth_arguments_reach_the_association(self, prepared, toy):
        data, _, lr_adata = prepared
        depth = np.asarray(toy[0].X.sum(axis=1)).ravel()
        plain, text = _run(lr_adata.copy(), data, by_celltype=False, spatial_association=True)
        assert plain.spatial_association_depth_adjusted.isna().all()
        assert "Depth of the cells not known" in text
        table, _ = _run(lr_adata.copy(), data, by_celltype=False, library_size=depth,
                        spatial_association=True)
        assert table.spatial_association_depth_adjusted.notna().all()
        with_layer = data.copy()
        with_layer.layers["counts"] = toy[0].X.copy()
        table2, _ = _run(lr_adata.copy(), with_layer, by_celltype=False,
                         counts_layer="counts", spatial_association=True)
        assert table2.attrs["laris_spatial_association"]["input"].startswith(
            "counts in layer 'counts'")
        with pytest.raises(KeyError, match="counts_layer"):
            _run(lr_adata.copy(), data, by_celltype=False, counts_layer="absent",
                 spatial_association=True)

    def test_depth_arguments_without_the_option_warn(self, prepared, toy):
        data, _, lr_adata = prepared
        depth = np.asarray(toy[0].X.sum(axis=1)).ravel()
        with contextlib.redirect_stdout(io.StringIO()):
            with pytest.warns(UserWarning, match="ignored unless spatial_association=True"):
                la.tl.runLARIS(lr_adata.copy(), data, by_celltype=False, library_size=depth)

    def test_cells_in_another_order_are_refused(self, prepared):
        """Up to the first draft of v0.17.0 the association was skipped with a
        note and the run went on; the two inputs are combined row by row, so
        runLARIS now refuses them (tests/test_v0170_alignment.py)."""
        data, _, lr_adata = prepared
        shuffled = data[np.random.default_rng(0).permutation(data.n_obs)].copy()
        with pytest.raises(ValueError, match="different order"):
            _run(lr_adata.copy(), shuffled, by_celltype=False)
