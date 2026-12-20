"""Which null a ``runLARIS`` call uses, and the unmasked cell-level map.

1. A plain ``runLARIS`` call runs the documented test (since v0.17.0 the
   weaker-partner test). ``background=None`` still runs the legacy sampled
   test, with unchanged results, and says so; ``background='legacy'``
   chooses it silently.
2. With ``test='matched-gene'``, ``background='auto'`` builds the
   matched-gene background inside ``runLARIS`` and gives exactly the results
   of the two-step call.
3. ``prepareLRInteraction(mask_unexpressed=False)`` returns the plain
   product of the two diffused maps. The setting travels with the scores,
   and ``runLARIS`` refuses to compute P values from them: its nulls are
   built for the masked score.
"""

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
import pytest
import anndata as ad
import scipy.sparse as sp

import laris as la
from laris.tools import _background, _prepare, _utils
from laris.tools._runLARIS import _check_background_graph

LEGACY = "legacy sampled test"
PANEL = "comparison genes"
UNMASKED = "mask_unexpressed=False"
KEY = ["sender", "receiver", "interaction_name"]


def _silent(fn, *args, **kwargs):
    """Run without the printed progress; warnings are left alone."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _silent(fn, *args, **kwargs)


def _messages(record):
    return [str(w.message) for w in record]


def _make(n=1200, g=60, seed=12):
    """A spatially coherent A->B interaction G000::G001, noise pairs, and
    dense non-LR genes above them (every LR gene has peers on both sides)."""
    rng = np.random.default_rng(seed)
    genes = [f"G{i:03d}" for i in range(g)]
    X = sp.random(n, g, density=0.2, random_state=2,
                  data_rvs=lambda k: rng.poisson(2, k) + 1).tolil()
    coords = rng.random((n, 2)) * 100
    blob = np.linalg.norm(coords - [50, 50], axis=1) < 25
    ct = np.where(rng.random(n) < 0.5, "A", "B")
    X[np.flatnonzero(blob & (ct == "A")), 0] = 30
    X[np.flatnonzero(blob & (ct == "B")), 1] = 30
    X[:, g - 10:] = rng.poisson(6, (n, 10)) + 1
    A = ad.AnnData(X=X.tocsr().astype(np.float32),
                   var=pd.DataFrame(index=genes))
    A.obsm["X_spatial"] = coords
    A.obs["ct"] = pd.Categorical(ct)
    lr_df = pd.DataFrame({
        "ligand": [f"G{i:03d}" for i in range(0, 20, 2)],
        "receptor": [f"G{i:03d}" for i in range(1, 20, 2)],
    })
    return A, lr_df


@pytest.fixture(scope="module")
def data():
    A, lr_df = _make()
    lr = _quiet(la.tl.prepareLRInteraction, A, lr_df)
    return A, lr_df, lr


def _run(A, lr, **kw):
    kw.setdefault("n_cells_expressed_threshold", 5)
    kw.setdefault("groupby", "ct")
    kw.setdefault("specificity_reference", "all")
    lr = lr if isinstance(lr, str) else lr.copy()      # a path: an LR cytome
    return _silent(la.tl.runLARIS, lr, A, **kw)


def _same(a, b):
    a = a.sort_values(KEY).reset_index(drop=True)
    b = b.sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=True)


# ---------------------------------------------------------------------------
# 1. the plain call says which test it runs
# ---------------------------------------------------------------------------

class TestPlainCallWarns:
    """Since v0.17.0 the plain call runs the documented test (the
    weaker-partner test); background=None still runs the legacy test and
    says so."""

    def test_plain_call_runs_the_documented_test(self, data):
        A, _, lr = data
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _, res = _run(A, lr)
        assert not [m for m in _messages(record) if LEGACY in m]
        assert res.attrs["laris_null"] == "weaker-partner"

    def test_background_none_warns_and_names_the_documented_test(self, data):
        A, _, lr = data
        with pytest.warns(UserWarning, match=LEGACY) as record:
            _, res = _run(A, lr, background=None)
        text = "\n".join(_messages(record))
        assert "weaker-partner test" in text and "at their defaults" in text
        assert "test='legacy'" in text and "background='legacy'" in text
        assert res.attrs["laris_null"] == "legacy"

    def test_the_warning_points_at_the_caller(self, data):
        A, _, lr = data
        with pytest.warns(UserWarning, match=LEGACY) as record:
            _run(A, lr, background=None)
        hit = [w for w in record if LEGACY in str(w.message)]
        assert len(hit) == 1                      # once per call
        assert hit[0].filename == __file__

    def test_legacy_is_silent_and_gives_the_same_results(self, data):
        A, _, lr = data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, plain = _run(A, lr, background=None)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _, legacy = _run(A, lr, background="legacy")
        assert not [m for m in _messages(record) if LEGACY in m]
        assert legacy.attrs["laris_null"] == "legacy"
        _same(plain, legacy)

    @pytest.mark.parametrize("kw", [dict(calculate_pvalues=False),
                                    dict(by_celltype=False)])
    def test_no_warning_when_no_p_values_are_computed(self, data, kw):
        A, _, lr = data
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            out = _run(A, lr, **kw)
        assert not [m for m in _messages(record) if LEGACY in m]
        if kw.get("by_celltype", True):
            assert out[1].attrs["laris_null"] == "none"

    def test_no_warning_with_a_background(self, data):
        A, lr_df, lr = data
        bg = _quiet(la.tl.prepareLRBackground, A, lr_df, n_pool=40,
                    n_matched_genes=6, verbosity=0)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _, res = _run(A, lr, background=bg)
        assert not [m for m in _messages(record) if LEGACY in m]
        assert res.attrs["laris_null"] == "matched-gene"

    @pytest.mark.parametrize("bad", ["exact", "matched", ""])
    def test_an_unknown_name_is_an_error(self, data, bad):
        A, _, lr = data
        with pytest.raises(ValueError, match="'auto', 'legacy' or None"):
            _run(A, lr, background=bad)


# ---------------------------------------------------------------------------
# 2. background='auto' is the two-step call
# ---------------------------------------------------------------------------

class TestAutoBackground:
    def test_auto_equals_the_two_step_call(self, data):
        A, lr_df, lr = data
        bg = _quiet(la.tl.prepareLRBackground, A, lr_df, verbosity=0)
        _, two_step = _quiet(_run, A, lr, background=bg)
        with pytest.warns(UserWarning, match=PANEL):       # 60-gene "panel"
            _, auto = _run(A, lr, background="auto", test="matched-gene")
        assert auto.attrs["laris_null"] == "matched-gene"
        assert "null_size" in auto.columns                 # the exact test ran
        _same(two_step, auto)

    def test_auto_does_not_warn_about_the_legacy_test(self, data):
        A, _, lr = data
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _run(A, lr, background="auto", test="matched-gene")
        assert not [m for m in _messages(record) if LEGACY in m]

    def test_auto_says_how_to_reuse_the_background(self, data):
        A, _, lr = data
        out = io.StringIO()
        with contextlib.redirect_stdout(out), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            la.tl.runLARIS(lr.copy(), A, groupby="ct", background="auto",
                           test="matched-gene",
                           n_cells_expressed_threshold=5,
                           specificity_reference="all")
        text = out.getvalue()
        assert "rebuilt on every call" in text
        assert "prepareLRBackground(data, lr_df)" in text

    def test_auto_follows_the_graphs_of_the_scores_and_of_the_call(self, data):
        """The diffusion graph comes from the record on the LR scores, the
        spatial-specificity graph from this runLARIS call; with other
        settings _check_background_graph would refuse the background."""
        A, lr_df, _ = data
        lr = _quiet(la.tl.prepareLRInteraction, A, lr_df,
                    number_nearest_neighbors=8, sigma=4.0)
        bg = _quiet(la.tl.prepareLRBackground, A, lr_df, verbosity=0,
                    number_nearest_neighbors=8, sigma=4.0,
                    n_nearest_neighbors_gsp=12, sigma_gsp=6.0)
        call = dict(n_nearest_neighbors=12, sigma=6.0)
        _, two_step = _quiet(_run, A, lr, background=bg, **call)
        _, auto = _quiet(_run, A, lr, background="auto",
                         test="matched-gene", **call)
        _same(two_step, auto)

    def test_auto_with_scores_that_carry_no_record(self, data):
        """LR objects written before v0.15.0 have no diffusion record: the
        cell-type graph settings of the call are used instead."""
        A, lr_df, lr = data
        old = lr.copy()
        del old.uns["laris_diffusion"]
        bg = _quiet(la.tl.prepareLRBackground, A, lr_df, verbosity=0)
        _, two_step = _quiet(_run, A, old, background=bg)
        _, auto = _quiet(_run, A, old, background="auto",
                         test="matched-gene")
        _same(two_step, auto)

    def test_nothing_is_built_when_no_p_values_are_asked_for(self, data,
                                                               monkeypatch):
        A, _, lr = data

        def boom(*a, **k):
            raise AssertionError("the background must not be built")

        monkeypatch.setattr(_background, "prepareLRBackground", boom)
        _quiet(_run, A, lr, background="auto", calculate_pvalues=False)
        _quiet(_run, A, lr, background="auto", by_celltype=False)
        _quiet(_run, A, lr, test="matched-gene", calculate_pvalues=False)
        _quiet(_run, A, lr)             # the default test needs no background

    def test_no_panel_warning_with_enough_comparison_genes(self):
        A, lr_df = _make(n=500, g=640)
        lr = _quiet(la.tl.prepareLRInteraction, A, lr_df)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _, res = _run(A, lr, background="auto", test="matched-gene")
        assert not [m for m in _messages(record) if PANEL in m]
        assert res.attrs["laris_null"] == "matched-gene"

    def test_auto_reads_a_cytome_source(self, data, tmp_path):
        """With a cytome the expression object is never loaded as a whole:
        the background must be built from the source itself."""
        cytome = pytest.importorskip("cytome")
        A, lr_df, _ = data
        path = str(tmp_path / "expr.cytome")
        _quiet(cytome.from_anndata, A, output=path).close()
        lr = _quiet(la.tl.prepareLRInteraction, path, lr_df,
                    return_type="anndata")
        bg = _quiet(la.tl.prepareLRBackground, path, lr_df, verbosity=0)
        _, two_step = _quiet(_run, path, lr, background=bg)
        _, auto = _quiet(_run, path, lr, background="auto",
                         test="matched-gene")
        _same(two_step, auto)


# ---------------------------------------------------------------------------
# 3. the unmasked map
# ---------------------------------------------------------------------------

def _diffused(A, k=20, sigma="adaptive"):
    W = _utils._sectioned_kneighbors_graph(
        A.obsm["X_spatial"], n_neighbors=k, sections=None, mode="distance",
        include_self=True)
    W = sp.csr_matrix(_utils._apply_knn_kernel(W, sigma=sigma))
    return np.asarray((W @ A.X).todense())


class TestUnmaskedMap:
    def test_default_output_and_record_are_unchanged(self, data):
        A, lr_df, lr = data
        explicit = _quiet(la.tl.prepareLRInteraction, A, lr_df,
                          mask_unexpressed=True)
        assert (lr.X != explicit.X).nnz == 0
        # the settings of a default call are recorded as v0.15.0 wrote them;
        # v0.17.0 adds the fingerprint of the cells and nothing else
        fingerprint = {"n_obs", "cells_sha256", "cell_set_sha256",
                       "coords_sha256"}
        record = dict(lr.uns["laris_diffusion"])
        assert fingerprint <= set(record)
        assert {k: v for k, v in record.items() if k not in fingerprint} == {
            "number_nearest_neighbors": 20, "use_rep_spatial": "X_spatial",
            "sigma": "adaptive"}
        assert dict(explicit.uns["laris_diffusion"]) == dict(
            lr.uns["laris_diffusion"])

    def test_unmasked_is_the_product_of_the_two_diffused_maps(self, data):
        A, lr_df, lr = data
        un = _quiet(la.tl.prepareLRInteraction, A, lr_df,
                    mask_unexpressed=False)
        D = _diffused(A)
        pos = {g: i for i, g in enumerate(A.var_names)}
        li = [pos[g] for g in lr_df["ligand"]]
        ri = [pos[g] for g in lr_df["receptor"]]
        expected = D[:, li] * D[:, ri]
        assert list(un.var_names) == list(lr.var_names)
        np.testing.assert_allclose(un.X.toarray(), expected, rtol=1e-5)

        # the masked score is that product in the cells that express the
        # ligand or the receptor, and zero elsewhere
        X = A.X.toarray()
        expressed = (X[:, li] != 0) | (X[:, ri] != 0)
        np.testing.assert_allclose(lr.X.toarray(),
                                   np.where(expressed, expected, 0.0),
                                   rtol=1e-5)
        assert un.X.nnz > lr.X.nnz
        assert un.uns["laris_diffusion"]["mask_unexpressed"] is False

    def test_block_size_does_not_change_the_unmasked_map(self, data):
        A, lr_df, _ = data
        one = _quiet(la.tl.prepareLRInteraction, A, lr_df,
                     mask_unexpressed=False)
        blocks = _quiet(la.tl.prepareLRInteraction, A, lr_df,
                        mask_unexpressed=False, block_size=250)
        assert (one.X != blocks.X).nnz == 0

    def test_dense_result_in_memory_warns(self, data, monkeypatch):
        A, lr_df, _ = data
        monkeypatch.setattr(_prepare, "_UNMASKED_DENSE_WARN", 100)
        with pytest.warns(UserWarning, match="being built in memory"):
            _silent(la.tl.prepareLRInteraction, A, lr_df,
                    mask_unexpressed=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _silent(la.tl.prepareLRInteraction, A, lr_df)      # masked: silent


class TestUnmaskedScoresAreNotTested:
    @pytest.fixture(scope="class")
    def unmasked(self, data):
        A, lr_df, _ = data
        un = _quiet(la.tl.prepareLRInteraction, A, lr_df,
                    mask_unexpressed=False)
        bg = _quiet(la.tl.prepareLRBackground, A, lr_df, n_pool=40,
                    n_matched_genes=6, verbosity=0)
        return A, lr_df, un, bg

    @pytest.mark.parametrize("background", ["bg", "auto", "legacy", None])
    def test_every_p_value_path_refuses(self, unmasked, background):
        A, _, un, bg = unmasked
        background = bg if background == "bg" else background
        with pytest.raises(ValueError, match=UNMASKED):
            _quiet(_run, A, un, background=background)

    def test_the_graph_check_itself_refuses(self, unmasked):
        """The guard sits where the background is compared with the scores,
        so no other entry point can pair a masked null with unmasked scores."""
        _, _, un, bg = unmasked
        with pytest.raises(ValueError, match=UNMASKED):
            _check_background_graph(
                bg, use_rep="X_spatial", n_nearest_neighbors=20,
                sigma="adaptive", section_key=None,
                diffusion=un.uns["laris_diffusion"])

    def test_masked_scores_still_pass_the_graph_check(self, data, unmasked):
        _, _, lr = data
        _, _, _, bg = unmasked
        _check_background_graph(
            bg, use_rep="X_spatial", n_nearest_neighbors=20,
            sigma="adaptive", section_key=None,
            diffusion=lr.uns["laris_diffusion"])

    def test_scores_without_p_values_run_with_a_warning(self, unmasked):
        A, _, un, _ = unmasked
        with pytest.warns(UserWarning, match="not the documented LARIS"):
            _, res = _run(A, un, calculate_pvalues=False)
        assert len(res) and res["p_value"].isna().all()
        assert res.attrs["laris_null"] == "none"

    def test_the_setting_survives_h5ad(self, unmasked, tmp_path):
        A, _, un, bg = unmasked
        path = tmp_path / "unmasked.h5ad"
        un.write_h5ad(path)
        back = ad.read_h5ad(path)
        assert not bool(back.uns["laris_diffusion"]["mask_unexpressed"])
        with pytest.raises(ValueError, match=UNMASKED):
            _quiet(_run, A, back, background=bg)

    def test_the_setting_survives_a_cytome(self, unmasked, tmp_path):
        pytest.importorskip("cytome")
        A, lr_df, un, bg = unmasked
        path = str(tmp_path / "unmasked.lr.cytome")
        out = _quiet(la.tl.prepareLRInteraction, A, lr_df,
                     mask_unexpressed=False, return_type="cytome",
                     output=path)
        back = _quiet(la.pp.readLRCytome, out)
        assert not bool(back.uns["laris_diffusion"]["mask_unexpressed"])
        np.testing.assert_allclose(back.X.toarray(), un.X.toarray(),
                                   rtol=1e-6)
        with pytest.raises(ValueError, match=UNMASKED):
            _quiet(_run, A, out, background=bg)

    def test_a_cytome_that_cannot_record_the_setting_is_not_kept(
            self, unmasked, tmp_path, monkeypatch):
        pytest.importorskip("cytome")
        from laris.preprocessing import _io
        A, lr_df, _, _ = unmasked
        monkeypatch.setattr(_io, "_write_diffusion_record",
                            lambda ds, record: False)
        path = tmp_path / "lost.lr.cytome"
        with pytest.raises(RuntimeError, match="cannot record the setting"):
            _quiet(la.tl.prepareLRInteraction, A, lr_df,
                   mask_unexpressed=False, return_type="cytome",
                   output=str(path))
        assert not path.exists()
        # a masked map needs no record to be safe: written as before
        kept = _quiet(la.tl.prepareLRInteraction, A, lr_df,
                      return_type="cytome", output=str(path))
        assert kept == str(path) and path.exists()
