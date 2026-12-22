"""v0.17.1: computeDecoyFDR runs the decoy with the target run's own test, and plots give distinct
default colours beyond ten groups.

Up to v0.17.0 computeDecoyFDR required a background and always ran the matched-gene test, so a
target from the default (weaker-partner) test was compared with a decoy from another test without
warning. plotCCCSpatial sampled tab10 at evenly spaced points, which repeats colours from 11 groups on,
and the network plots cycled tab20, which repeats from 21 groups on.
"""
import contextlib
from pathlib import Path
import io
import warnings

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import laris as la  # noqa: E402
from laris.plotting._colors import (  # noqa: E402
    _distinct_colors, _get_cmap, _resolve_cell_type_colors)


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


@pytest.fixture(scope="module")
def fixture():
    rng = np.random.default_rng(0)
    n, g = 900, 80
    genes = [f"G{i:03d}" for i in range(g)]
    X = sp.random(n, g, density=0.25, random_state=1,
                  data_rvs=lambda k: rng.poisson(4, k) + 1).tocsr()
    A = ad.AnnData(X=X, var=pd.DataFrame(index=genes))
    A.obsm["X_spatial"] = rng.random((n, 2)) * 100
    A.obs["ct"] = pd.Categorical(rng.choice(["A", "B", "C"], n))
    lr_df = pd.DataFrame({
        "ligand": [f"G{i:03d}" for i in range(0, 24, 2)],
        "receptor": [f"G{i:03d}" for i in range(1, 24, 2)],
    })
    lr = _quiet(la.tl.prepareLRInteraction, A, lr_df,
                use_rep_spatial="X_spatial")
    bg = _quiet(la.tl.prepareLRBackground, A, lr_df, n_pool=40,
                n_matched_genes=6, use_rep_spatial="X_spatial", verbosity=0)
    return A, lr_df, lr, bg


KW = dict(use_rep="X_spatial", use_rep_spatial="X_spatial", groupby="ct",
          n_cells_expressed_threshold=5, specificity_reference="all")
PREP = {"use_rep_spatial": "X_spatial"}


class TestDecoyRunsTheTargetsTest:

    def test_default_test_target(self, fixture):
        A, lr_df, lr, _ = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)
        assert res.attrs["laris_null"] == "weaker-partner"
        q, dec = _quiet(la.tl.computeDecoyFDR, A, lr_df, res,
                        prepare_kwargs=PREP, run_kwargs=KW, verbosity=0)
        assert dec.attrs["laris_null"] == "weaker-partner"
        assert q.index.equals(res.index)
        real = set(lr_df.ligand + "::" + lr_df.receptor)
        assert not set(dec.interaction_name) & real
        # v0.17.1 (AGY 121): only the tested rows are compared (every row of this
        # small fixture is tested; the exclusion itself is tested on synthetic tables)
        fam = res["in_family"].astype(bool)
        assert fam.any()
        assert q[~fam].isna().all()
        assert q[fam & res["p_value"].notna()].notna().all()

    def test_legacy_target(self, fixture):
        A, lr_df, lr, _ = fixture
        kw = {**KW, "n_permutations": 50}
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, test="legacy", **kw)
        assert res.attrs["laris_null"] == "legacy"
        q, dec = _quiet(la.tl.computeDecoyFDR, A, lr_df, res,
                        prepare_kwargs=PREP, run_kwargs=kw, verbosity=0)
        assert dec.attrs["laris_null"] == "legacy"
        assert "in_family" not in dec.columns
        assert q.index.equals(res.index)
        assert q[res["p_value"].notna()].notna().all()

    @pytest.mark.parametrize("extra, message", [
        ({"calculate_pvalues": False}, "calculate_pvalues=False"),
        ({"by_celltype": False}, "by_celltype=False")])
    def test_run_kwargs_that_give_no_comparable_table(self, fixture, monkeypatch,
                                                      extra, message):
        """Refused before the decoy is built (AGY 121)."""
        import laris.tools._background as bgmod
        A, lr_df, lr, _ = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)

        def _built(*a, **k):
            raise AssertionError("the decoy was built before the check")
        monkeypatch.setattr(bgmod, "permuteLRPairs", _built)
        with pytest.raises(ValueError, match=message):
            la.tl.computeDecoyFDR(A, lr_df, res, prepare_kwargs=PREP,
                                  run_kwargs={**KW, **extra}, verbosity=0)

    def test_default_test_target_refuses_a_background(self, fixture):
        A, lr_df, lr, bg = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)
        with pytest.raises(ValueError, match="takes no background"):
            la.tl.computeDecoyFDR(A, lr_df, res, background=bg,
                                  prepare_kwargs=PREP, run_kwargs=KW,
                                  verbosity=0)

    def test_matched_gene_target_gives_the_v0170_result(self, fixture):
        """The matched-gene path is unchanged: the same q-values as the v0.17.0 code path."""
        A, lr_df, lr, bg = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, background=bg, **KW)
        assert res.attrs["laris_null"] == "matched-gene"
        q, dec = _quiet(la.tl.computeDecoyFDR, A, lr_df, res, background=bg,
                        random_seed=1, prepare_kwargs=PREP, run_kwargs=KW,
                        verbosity=0)
        assert dec.attrs["laris_null"] == "matched-gene"
        # v0.17.0: the decoy scored with runLARIS(background=bg), real pairs dropped afterwards
        decoy = la.tl.permuteLRPairs(lr_df, A, random_seed=1, method="degree")
        lr_d = _quiet(la.tl.prepareLRInteraction, A,
                      decoy[["ligand", "receptor"]], **PREP)
        _, d0 = _quiet(la.tl.runLARIS, lr_d, A, background=bg, **KW)
        real = set(decoy.loc[decoy["is_real"], "interaction_name"])
        d0 = d0[~d0["interaction_name"].isin(real)].copy()
        pd.testing.assert_series_equal(q, la.tl.decoyFDR(res, d0))
        pd.testing.assert_frame_equal(dec.reset_index(drop=True),
                                      d0.reset_index(drop=True))

    def test_matched_gene_target_needs_its_background(self, fixture):
        A, lr_df, lr, bg = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, background=bg, **KW)
        with pytest.raises(ValueError, match="pass its background"):
            la.tl.computeDecoyFDR(A, lr_df, res, prepare_kwargs=PREP,
                                  run_kwargs=KW, verbosity=0)

    def test_unrecorded_test_needs_the_test_argument(self, fixture):
        A, lr_df, lr, _ = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)
        bare = res.copy()
        bare.attrs = {}
        with pytest.raises(ValueError, match="does not record"):
            la.tl.computeDecoyFDR(A, lr_df, bare, prepare_kwargs=PREP,
                                  run_kwargs=KW, verbosity=0)
        q, dec = _quiet(la.tl.computeDecoyFDR, A, lr_df, bare,
                        test="weaker-partner", prepare_kwargs=PREP,
                        run_kwargs=KW, verbosity=0)
        assert dec.attrs["laris_null"] == "weaker-partner"
        assert q.index.equals(bare.index)

    def test_test_argument_must_agree_with_the_record(self, fixture):
        A, lr_df, lr, _ = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)
        with pytest.raises(ValueError, match="must run the target's test"):
            la.tl.computeDecoyFDR(A, lr_df, res, test="legacy",
                                  prepare_kwargs=PREP, run_kwargs=KW,
                                  verbosity=0)
        with pytest.raises(ValueError, match="test must be one of"):
            la.tl.computeDecoyFDR(A, lr_df, res, test="exact",
                                  prepare_kwargs=PREP, run_kwargs=KW,
                                  verbosity=0)

    def test_run_kwargs_cannot_choose_the_test(self, fixture):
        A, lr_df, lr, bg = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)
        for extra in ({"test": "legacy"}, {"background": bg}):
            with pytest.raises(ValueError, match="run_kwargs must not set"):
                la.tl.computeDecoyFDR(A, lr_df, res, prepare_kwargs=PREP,
                                      run_kwargs={**KW, **extra}, verbosity=0)

    def test_a_target_without_p_values(self, fixture):
        A, lr_df, lr, _ = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, calculate_pvalues=False,
                        **KW)
        assert res.attrs["laris_null"] == "none"
        with pytest.raises(ValueError, match="no P values"):
            la.tl.computeDecoyFDR(A, lr_df, res, prepare_kwargs=PREP,
                                  run_kwargs=KW, verbosity=0)

    def test_fdr_and_report_refuse_tables_from_two_tests(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(size=200)
        t = pd.DataFrame({"p_value": p, "p_value_fdr": p})
        d = pd.DataFrame({"p_value": p[::-1].copy(), "p_value_fdr": p[::-1].copy()})
        t.attrs["laris_null"] = "weaker-partner"
        d.attrs["laris_null"] = "matched-gene"
        with pytest.raises(ValueError, match="same test"):
            la.tl.decoyFDR(t, d)
        with pytest.raises(ValueError, match="same test"):
            la.tl.decoyReport(t, d, verbosity=0)
        d.attrs["laris_null"] = "weaker-partner"          # the same test: fine, given
        t2, d2 = t.assign(in_family=True), d.assign(in_family=True)  # its in_family column
        t2.attrs, d2.attrs = dict(t.attrs), dict(d.attrs)
        assert len(la.tl.decoyFDR(t2, d2)) == 200
        t.attrs, d.attrs = {}, {}                          # no record: not checked
        assert len(la.tl.decoyFDR(t, d)) == 200
        for rec_t, rec_d in (("none", "weaker-partner"), ("none", "none")):
            t.attrs["laris_null"], d.attrs["laris_null"] = rec_t, rec_d
            with pytest.raises(ValueError, match="no P values"):
                la.tl.decoyFDR(t, d)

    def test_tested_rows_only_when_both_tables_carry_in_family(self):
        """v0.17.1 (AGY 121): rows outside the family never enter the comparison."""
        rng = np.random.default_rng(1)

        def table(n, n_out):
            p = rng.uniform(size=n)
            fam = np.ones(n, dtype=bool)
            fam[:n_out] = False
            p[:n_out] = 1e-6                                # small raw P, never adjusted
            fdr = np.where(fam, np.clip(p * 3, 0, 1), np.nan)
            return pd.DataFrame({"p_value": p, "p_value_fdr": fdr, "in_family": fam})

        t, d = table(300, 40), table(250, 30)
        q = la.tl.decoyFDR(t, d)
        assert q[~t.in_family].isna().all()
        ref = la.tl.decoyFDR(t[t.in_family].drop(columns="in_family"),
                             d[d.in_family].drop(columns="in_family"))
        np.testing.assert_array_equal(q[t.in_family].to_numpy(), ref.to_numpy())
        rep = la.tl.decoyReport(t, d, verbosity=0)
        assert rep["n_rows"] == {"target": 260, "decoy": 220}
        with pytest.raises(ValueError, match="in_family"):
            la.tl.decoyFDR(t, d.drop(columns="in_family"))


    def test_scores_only_table_saved_as_csv(self, fixture, monkeypatch, tmp_path):
        """Codex 49.1: a table without P values whose record was lost is refused
        before the decoy is built, whichever test is named."""
        import laris.tools._background as bgmod
        A, lr_df, lr, bg = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, calculate_pvalues=False, **KW)
        f = tmp_path / "scores.csv"
        res.to_csv(f, index=False)
        back = pd.read_csv(f)
        assert back.attrs == {}

        def _built(*a, **k):
            raise AssertionError("the decoy was built before the check")
        monkeypatch.setattr(bgmod, "permuteLRPairs", _built)
        for test, extra in (("weaker-partner", {}), ("legacy", {}),
                            ("matched-gene", {"background": bg})):
            with pytest.raises(ValueError):
                la.tl.computeDecoyFDR(A, lr_df, back, test=test, prepare_kwargs=PREP,
                                      run_kwargs=KW, verbosity=0, **extra)
        with pytest.raises(ValueError, match="no P value"):
            la.tl.computeDecoyFDR(A, lr_df, back, test="legacy", prepare_kwargs=PREP,
                                  run_kwargs=KW, verbosity=0)
        with pytest.raises(ValueError, match="p_value"):
            la.tl.computeDecoyFDR(A, lr_df, back.drop(columns="p_value", errors="ignore"),
                                  test="legacy", prepare_kwargs=PREP, run_kwargs=KW,
                                  verbosity=0)

    def test_raw_p_values_are_checked(self):
        """Codex 49.1: missing rows are kept; non-numbers and values outside [0, 1] raise."""
        d = pd.DataFrame({"p_value": [0.01, 0.5, 0.9], "p_value_fdr": [0.02, 0.6, 0.9]})
        t = pd.DataFrame({"p_value": [0.01, 0.5, np.nan], "p_value_fdr": [0.02, 0.6, np.nan]})
        q = la.tl.decoyFDR(t, d)
        assert np.isnan(q.iloc[2]) and q.iloc[:2].notna().all()
        for bad in ([0.01, 1.5, np.nan], [0.01, -0.1, 0.2], ["0.01", "abc", 0.3],
                    [0.01, np.inf, 0.2]):
            tb = pd.DataFrame({"p_value": bad, "p_value_fdr": [0.1, 0.1, 0.1]})
            with pytest.raises(ValueError, match="P values"):
                la.tl.decoyFDR(tb, d)
            with pytest.raises(ValueError, match="P values"):
                la.tl.decoyReport(tb, d, verbosity=0)

    def test_a_duplicated_database_row_changes_nothing(self, fixture):
        """Codex 49.1: the rewiring sees each pair once, as prepareLRInteraction does."""
        A, lr_df, lr, _ = fixture
        dup = pd.concat([lr_df, lr_df.iloc[[0]]], ignore_index=True)
        for method in ("degree", "uniform"):
            d0 = _quiet(la.tl.permuteLRPairs, lr_df, A, random_seed=0, method=method)
            d1 = _quiet(la.tl.permuteLRPairs, dup, A, random_seed=0, method=method)
            pd.testing.assert_frame_equal(d0.reset_index(drop=True),
                                          d1.reset_index(drop=True))
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)
        q0, dec0 = _quiet(la.tl.computeDecoyFDR, A, lr_df, res, prepare_kwargs=PREP,
                          run_kwargs=KW, verbosity=0)
        q1, dec1 = _quiet(la.tl.computeDecoyFDR, A, dup, res, prepare_kwargs=PREP,
                          run_kwargs=KW, verbosity=0)
        pd.testing.assert_series_equal(q0, q1)
        pd.testing.assert_frame_equal(dec0.reset_index(drop=True),
                                      dec1.reset_index(drop=True))

    def test_columns_must_agree_with_the_named_test(self, fixture, tmp_path):
        """Codex 49.3: only the weaker-partner test writes in_family."""
        A, lr_df, lr, bg = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)
        f = tmp_path / "wp.csv"
        res.to_csv(f, index=False)
        back = pd.read_csv(f)
        with pytest.raises(ValueError, match="only the weaker-partner test writes"):
            la.tl.computeDecoyFDR(A, lr_df, back, test="legacy", prepare_kwargs=PREP,
                                  run_kwargs=KW, verbosity=0)
        _, res_mg = _quiet(la.tl.runLARIS, lr.copy(), A, background=bg, **KW)
        bare = res_mg.copy()
        bare.attrs = {}
        with pytest.raises(ValueError, match="which the weaker-partner"):
            la.tl.computeDecoyFDR(A, lr_df, bare, test="weaker-partner",
                                  prepare_kwargs=PREP, run_kwargs=KW, verbosity=0)

    def test_permute_reads_gene_names_from_a_cytome_path(self, fixture, tmp_path):
        """Codex 49.3: a cytome path is read for its gene names."""
        cytome = pytest.importorskip("cytome")
        A, lr_df, _, _ = fixture
        path = str(tmp_path / "x.cytome")
        ds = cytome.from_anndata(A, output=path)
        ds.close()
        d_path = _quiet(la.tl.permuteLRPairs, lr_df, path, random_seed=0)
        d_ad = _quiet(la.tl.permuteLRPairs, lr_df, A, random_seed=0)
        pd.testing.assert_frame_equal(d_path.reset_index(drop=True),
                                      d_ad.reset_index(drop=True))


    def test_distinct_pairs_whose_joined_names_coincide_are_kept(self):
        """Codex 51: A::BC and AB::C are two pairs; a repeat of the first counts once."""
        from collections import Counter
        lr_df = pd.DataFrame({
            "ligand": ["A", "AB", "A", "L1", "L2", "L3", "L4", "L5"],
            "receptor": ["BC", "C", "BC", "R1", "R2", "R3", "R4", "R5"]})
        uniq = lr_df.drop_duplicates(subset=["ligand", "receptor"])
        assert len(uniq) == 7
        d = _quiet(la.tl.permuteLRPairs, lr_df, None, random_seed=0)
        assert len(d) == 7
        assert Counter(d.ligand) == Counter(uniq.ligand)
        assert Counter(d.receptor) == Counter(uniq.receptor)

    def test_in_family_flags_are_parsed_not_cast(self):
        """Codex 51: the text 'False' must not count as True; bad or missing flags raise."""
        rng = np.random.default_rng(3)

        def table(n, n_out):
            p = rng.uniform(size=n)
            fam = np.ones(n, dtype=bool)
            fam[:n_out] = False
            p[:n_out] = 1e-6
            return pd.DataFrame({"p_value": p,
                                 "p_value_fdr": np.where(fam, np.clip(p * 3, 0, 1), np.nan),
                                 "in_family": fam})

        t, d = table(200, 30), table(180, 20)
        ref_q = la.tl.decoyFDR(t, d)
        ref_rep = la.tl.decoyReport(t, d, verbosity=0)
        for conv in (lambda x: x.astype(str), lambda x: x.astype(int),
                     lambda x: x.map({True: "TRUE", False: " false "})):
            t2, d2 = t.copy(), d.copy()
            t2["in_family"], d2["in_family"] = conv(t.in_family), conv(d.in_family)
            pd.testing.assert_series_equal(la.tl.decoyFDR(t2, d2), ref_q)
            assert la.tl.decoyReport(t2, d2, verbosity=0) == ref_rep
        for bad in ("maybe", np.nan):
            t3 = t.copy()
            t3["in_family"] = t3["in_family"].astype(object)
            t3.loc[0, "in_family"] = bad
            with pytest.raises(ValueError, match="in_family"):
                la.tl.decoyFDR(t3, d)
        t4, d4 = t.drop(columns="in_family"), d.drop(columns="in_family")
        t4.attrs["laris_null"] = "weaker-partner"
        with pytest.raises(ValueError, match="records the weaker-partner test"):
            la.tl.decoyReport(t4, d4, verbosity=0)
        t4.attrs = {}
        assert la.tl.decoyReport(t4, d4, verbosity=0)["n_rows"] == {"target": 200, "decoy": 180}

    def test_report_refuses_an_adjusted_p_without_a_raw_p(self):
        """Codex 51: one row must not give two calls."""
        t = pd.DataFrame({"p_value": [0.01, np.nan], "p_value_fdr": [0.03, 0.03],
                          "in_family": [True, True]})
        d = pd.DataFrame({"p_value": [0.2, 0.5], "p_value_fdr": [0.4, 0.5],
                          "in_family": [True, True]})
        with pytest.raises(ValueError, match="adjusted P value but no raw P"):
            la.tl.decoyReport(t, d, verbosity=0)

    def test_cytome_decoy_leaves_the_target_lr_file_alone(self, fixture, tmp_path,
                                                         monkeypatch):
        """Codex 51 / AGY 122: a cytome target, then two decoys (one with overwrite=True);
        the target's LR file is untouched and the private decoy folder is removed."""
        import hashlib
        import tempfile
        cytome = pytest.importorskip("cytome")
        made = []
        real_mkdtemp = tempfile.mkdtemp

        def mkdtemp(*a, **k):
            made.append(real_mkdtemp(*a, **k))
            return made[-1]
        monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
        A, lr_df, _, _ = fixture
        path = str(tmp_path / "a.cytome")
        ds = cytome.from_anndata(A, output=path)
        ds.close()
        lr_path = _quiet(la.tl.prepareLRInteraction, path, lr_df, **PREP)
        assert str(lr_path).endswith("a.lr.cytome")
        _, res = _quiet(la.tl.runLARIS, lr_path, path, **KW)

        def digest(pth):
            pth = Path(pth)
            files = [pth] if pth.is_file() else sorted(x for x in pth.rglob("*") if x.is_file())
            h = hashlib.sha256()
            for f in files:
                h.update(f.read_bytes())
            return h.hexdigest()

        before = digest(lr_path)
        q1, dec1 = _quiet(la.tl.computeDecoyFDR, path, lr_df, res, prepare_kwargs=PREP,
                          run_kwargs=KW, verbosity=0)
        q2, dec2 = _quiet(la.tl.computeDecoyFDR, path, lr_df, res,
                          prepare_kwargs={**PREP, "overwrite": True},
                          run_kwargs=KW, verbosity=0)
        assert digest(lr_path) == before
        assert len(made) == 2 and not any(Path(m).exists() for m in made)
        pd.testing.assert_series_equal(q1, q2)
        pd.testing.assert_frame_equal(dec1.reset_index(drop=True), dec2.reset_index(drop=True))
        assert sorted(x.name for x in tmp_path.iterdir()) == ["a.cytome", "a.lr.cytome"]


    def test_no_compared_row_with_a_p_value_is_refused_before_rewiring(self, fixture,
                                                                       monkeypatch):
        """AGY 122: all in_family False (only display P values) -> refused up front."""
        import laris.tools._background as bgmod
        A, lr_df, lr, _ = fixture
        _, res = _quiet(la.tl.runLARIS, lr.copy(), A, **KW)
        out = res.copy()
        out["in_family"] = False

        def _built(*a, **k):
            raise AssertionError("the decoy was built before the check")
        monkeypatch.setattr(bgmod, "permuteLRPairs", _built)
        with pytest.raises(ValueError, match="no raw P value among the rows compared"):
            la.tl.computeDecoyFDR(A, lr_df, out, prepare_kwargs=PREP, run_kwargs=KW,
                                  verbosity=0)


    def test_cytome_decoy_never_writes_over_an_existing_file(self, fixture, tmp_path,
                                                            monkeypatch):
        """Codex 52: repeating the target's output and overwrite=True is refused before
        rewiring; the target file is unchanged; a new explicit path gives the same decoy."""
        import hashlib
        import laris.tools._background as bgmod
        cytome = pytest.importorskip("cytome")
        A, lr_df, _, _ = fixture
        path = str(tmp_path / "t.cytome")
        ds = cytome.from_anndata(A, output=path)
        ds.close()
        custom = str(tmp_path / "custom.lr.cytome")
        lr_path = _quiet(la.tl.prepareLRInteraction, path, lr_df, output=custom,
                         overwrite=True, **PREP)
        _, res = _quiet(la.tl.runLARIS, lr_path, path, **KW)

        def digest(pth):
            pth = Path(pth)
            files = [pth] if pth.is_file() else sorted(x for x in pth.rglob("*") if x.is_file())
            h = hashlib.sha256()
            for f in files:
                h.update(f.read_bytes())
            return h.hexdigest()

        before = digest(custom)
        real_permute = bgmod.permuteLRPairs

        def _built(*a, **k):
            raise AssertionError("the decoy was built before the check")
        monkeypatch.setattr(bgmod, "permuteLRPairs", _built)
        default_name = str(tmp_path / "t.lr.cytome")
        _quiet(la.tl.prepareLRInteraction, path, lr_df, **PREP)   # the default target file too
        for out in (custom, default_name):
            with pytest.raises(ValueError, match="never writes the decoy's LR scores over a file"):
                la.tl.computeDecoyFDR(path, lr_df, res,
                                      prepare_kwargs={**PREP, "output": out, "overwrite": True},
                                      run_kwargs=KW, verbosity=0)
        assert digest(custom) == before
        monkeypatch.setattr(bgmod, "permuteLRPairs", real_permute)
        fresh = str(tmp_path / "decoy_fresh.lr.cytome")
        q_f, dec_f = _quiet(la.tl.computeDecoyFDR, path, lr_df, res,
                            prepare_kwargs={**PREP, "output": fresh, "overwrite": True},
                            run_kwargs=KW, verbosity=0)
        q_a, dec_a = _quiet(la.tl.computeDecoyFDR, path, lr_df, res, prepare_kwargs=PREP,
                            run_kwargs=KW, verbosity=0)
        assert Path(fresh).exists() and digest(custom) == before
        pd.testing.assert_series_equal(q_f, q_a)
        pd.testing.assert_frame_equal(dec_f.reset_index(drop=True), dec_a.reset_index(drop=True))

    def test_boolean_categorical_flags(self):
        """Codex 52: a missing categorical flag raises; a complete one works."""
        t = pd.DataFrame({"p_value": [0.02, 0.000001, 0.9], "p_value_fdr": [0.05, np.nan, 0.9],
                          "in_family": [True, False, True]})
        d = pd.DataFrame({"p_value": [0.4, 0.6, 0.8], "p_value_fdr": [0.5, 0.6, 0.8],
                          "in_family": [True, True, True]})
        ref = la.tl.decoyFDR(t, d)
        assert np.isnan(ref.iloc[1]) and ref.iloc[[0, 2]].notna().all()
        t_cat = t.assign(in_family=pd.Categorical([True, False, True], categories=[True, False]))
        pd.testing.assert_series_equal(la.tl.decoyFDR(t_cat, d), ref)
        t_miss = t.assign(in_family=pd.Categorical([True, None, True], categories=[True, False]))
        with pytest.raises(ValueError, match="missing value"):
            la.tl.decoyFDR(t_miss, d)
        t_na = t.assign(in_family=pd.array([True, pd.NA, True], dtype="boolean"))
        with pytest.raises(ValueError, match="missing value"):
            la.tl.decoyFDR(t_na, d)


class TestDistinctDefaultColours:

    def test_up_to_ten_groups_the_colours_are_unchanged(self):
        for n in range(1, 11):
            before = [matplotlib.colors.to_hex(c)
                      for c in _get_cmap("tab10")(np.linspace(0, 1, n))]
            assert _distinct_colors(n) == before

    def test_the_old_sampling_repeated_from_eleven_groups(self):
        old = [matplotlib.colors.to_hex(c)
               for c in _get_cmap("tab10")(np.linspace(0, 1, 11))]
        assert len(set(old)) < 11

    @pytest.mark.parametrize("n", [11, 12, 20, 21, 25, 28, 29, 60, 102])
    def test_all_distinct_up_to_102_groups(self, n):
        c = _distinct_colors(n)
        assert len(c) == n and len(set(c)) == n

    def test_beyond_102_groups_warns(self):
        with pytest.warns(UserWarning, match="102"):
            c = _distinct_colors(110)
        assert len(c) == 110

    @staticmethod
    def _many_groups(n_groups, per=6):
        rng = np.random.default_rng(2)
        n = n_groups * per
        lr = ad.AnnData(X=sp.csr_matrix(rng.random((n, 1)) + 0.1),
                        var=pd.DataFrame(index=["L::R"]))
        cats = [f"g{i:03d}" for i in range(n_groups)]
        lr.obs["g"] = pd.Categorical(np.repeat(cats, per), categories=cats)
        lr.obsm["X_spatial"] = rng.random((n, 2)) * 100
        return lr

    def test_no_default_palette_warning_when_uns_colours_cover_all_groups(self):
        lr = self._many_groups(105)
        lr.uns["g_colors"] = [matplotlib.colors.to_hex((i / 105, (i * 7 % 105) / 105, 0.5))
                              for i in range(105)]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with contextlib.redirect_stdout(io.StringIO()):
                fig = la.pl.plotCCCSpatial(lr, "X_spatial", "L::R", cell_type="g",
                                           highlight_all_expressing=True, size=3,
                                           return_fig=True, verbosity=0)
        plt.close(fig)
        assert not [x for x in w if "distinct default colours" in str(x.message)]

    def test_default_palette_warning_when_colours_are_missing(self):
        lr = self._many_groups(105)
        with pytest.warns(UserWarning, match="distinct default colours"):
            with contextlib.redirect_stdout(io.StringIO()):
                fig = la.pl.plotCCCSpatial(lr, "X_spatial", "L::R", cell_type="g",
                                           highlight_all_expressing=True, size=3,
                                           return_fig=True, verbosity=0)
        plt.close(fig)

    def test_network_palette_unchanged_to_20_and_distinct_beyond(self):
        A = ad.AnnData(np.zeros((30, 1)))
        A.obs["g"] = pd.Categorical([f"t{i:02d}" for i in range(15)] * 2)
        pal = _resolve_cell_type_colors(A, "g")
        cmap = _get_cmap("tab20")
        assert list(pal.values()) == [matplotlib.colors.to_hex(cmap(i)) for i in range(15)]
        B = ad.AnnData(np.zeros((25, 1)))
        B.obs["g"] = pd.Categorical([f"t{i:02d}" for i in range(25)])
        assert len(set(_resolve_cell_type_colors(B, "g").values())) == 25

    def test_cell_type_mode_draws_twelve_distinct_colours(self):
        rng = np.random.default_rng(1)
        n = 1200
        lr = ad.AnnData(X=sp.csr_matrix(rng.random((n, 1)) + 0.1),
                        var=pd.DataFrame(index=["L::R"]))
        lr.obs["g"] = pd.Categorical([f"c{i:02d}" for i in rng.integers(0, 12, n)],
                                     categories=[f"c{i:02d}" for i in range(12)])
        lr.obsm["X_spatial"] = rng.random((n, 2)) * 100
        fig = _quiet(la.pl.plotCCCSpatial, lr, "X_spatial", "L::R", cell_type="g",
                     highlight_all_expressing=True, size=5, return_fig=True,
                     verbosity=0)
        assert fig is not None
        drawn = set()
        for ax in fig.axes:
            for coll in ax.collections:
                fc = coll.get_facecolors()
                drawn |= {matplotlib.colors.to_hex(c) for c in fc}
        plt.close(fig)
        expected = set(_distinct_colors(12))
        assert expected <= drawn


@contextlib.contextmanager
def _copy_on_write():
    """pandas 3's behaviour on pandas 2: to_numpy() can return a read-only
    view of the table (copy-on-write is always on from pandas 3)."""
    if int(pd.__version__.split(".")[0]) >= 3:
        yield
    elif not hasattr(pd.options.mode, "copy_on_write"):
        pytest.skip("this pandas has no copy-on-write mode")
    else:
        with pd.option_context("mode.copy_on_write", True):
            yield


class TestReadOnlyArraysFromPandas:
    """CI on Python 3.12 (pandas 3.1) failed 28 tests of v0.17.1 with
    "output array is read-only": the raw-P check wrote into a view that
    pandas returned read-only."""

    @staticmethod
    def _tables():
        t = pd.DataFrame({"p_value": [0.001, 0.02, 0.3, np.nan, 0.8],
                          "p_value_fdr": [0.005, 0.05, 0.5, np.nan, 0.9],
                          "in_family": [True, True, True, False, True]})
        d = pd.DataFrame({"p_value": [0.04, 0.5, 0.7, 0.9],
                          "p_value_fdr": [0.2, 0.6, 0.8, 0.9],
                          "in_family": [True, True, True, True]})
        return t, d

    def test_decoy_fdr_and_report_under_copy_on_write(self):
        t, d = self._tables()
        ref_q = la.tl.decoyFDR(t, d)
        ref_rep = la.tl.decoyReport(t, d, verbosity=0)
        with _copy_on_write():
            t2, d2 = self._tables()
            q = la.tl.decoyFDR(t2, d2)
            rep = la.tl.decoyReport(t2, d2, verbosity=0)
            unchanged = self._tables()
            pd.testing.assert_frame_equal(t2, unchanged[0])
            pd.testing.assert_frame_equal(d2, unchanged[1])
        pd.testing.assert_series_equal(q, ref_q)
        assert rep == ref_rep
        assert rep["n_rows"] == {"target": 4, "decoy": 4}
        assert np.isnan(q.iloc[3]) and q.drop(index=3).notna().all()

    @pytest.mark.parametrize("bad, message", [
        (["0.1", "x", 0.3, np.nan, 0.8], "not P values"),
        ([0.1, np.inf, 0.3, np.nan, 0.8], "not P values"),
        ([0.1, 1.5, 0.3, np.nan, 0.8], "outside")])
    def test_invalid_p_values_raise_under_copy_on_write(self, bad, message):
        t, d = self._tables()
        with _copy_on_write():
            with pytest.raises(ValueError, match=message):
                la.tl.decoyFDR(t.assign(p_value=bad), d)
            with pytest.raises(ValueError, match=message):
                la.tl.decoyReport(t.assign(p_value=bad), d, verbosity=0)
