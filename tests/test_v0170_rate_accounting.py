"""v0.17.0: the accounting of total against matched rate in compareLARISCounts (rateAccounting).

The total rate U and the matched rate M of a row can differ because the matching drops cell pairs, because it replaces
each subject's exposure shares by common weights, and because its normalisation factors differ. The accounting states
the three parts exactly, per row and subject. It is descriptive: nothing here feeds an estimate or a P value.

1. The helper on fixtures with a known answer: the same support, weights only, normalisation only, support only, a
   pruned stratum, nothing available; and the identity on random inputs.
2. In compareLARISCounts: the three parts add up to U - M for every row and subject; U and M are the ones the two
   analyses use; the results of the comparison do not change when the accounting is computed.
"""
import numpy as np
import pandas as pd
import pytest

import laris as la
from laris.tools import _compareCounts as CC
from tests.test_compare_counts import _make_two_niche_cohort


def test_helper_on_fixtures_with_a_known_answer():
    E = np.array([[[4.0, 2.0, 2.0], [2.0, 2.0, 4.0]]]); r = np.array([1.0, 2.0, 3.0]); N = E * r
    ones = np.ones((1, 2)); valid = np.ones((1, 3), bool); w_common = np.array([[0.25, 0.25, 0.5]])
    w_own = E[0, 0] / E[0, 0].sum()
    one = (slice(None), slice(0, 1))
    o = CC._rate_accounting(N[one], E[one], E[one], valid, w_own[None, :], ones[:, :1], N[one].sum(2), E[one].sum(2))
    assert np.allclose([o["support"], o["weights"], o["normalisation"]], 0) and np.isclose(o["U"], o["M"])       # the same
    o = CC._rate_accounting(N, E, E, valid, w_common, ones, N.sum(2), E.sum(2))                                     # weights only
    assert np.allclose(o["support"], 0) and np.allclose(o["normalisation"], 0) and not np.allclose(o["weights"], 0)
    assert np.allclose(o["U"] - o["M"], o["weights"]) and np.allclose(o["M"], (w_common * r).sum())
    o = CC._rate_accounting(N[one], E[one], 2.0 * E[one], valid, w_own[None, :], ones[:, :1], N[one].sum(2), E[one].sum(2))
    assert np.allclose(o["support"], 0) and np.allclose(o["weights"], 0) and np.isclose(o["M"], o["U"] / 2)       # normalisation only
    assert np.allclose(o["normalisation"], o["U"] - o["M"])
    o = CC._rate_accounting(N[one], E[one], E[one], valid, w_own[None, :], ones[:, :1], N[one].sum(2) + 10.0, E[one].sum(2) + 2.0)
    assert np.allclose(o["weights"], 0) and np.allclose(o["normalisation"], 0)                                    # support only
    assert np.isclose(o["support"], o["U"] - o["M"]) and np.isclose(o["retained_exposure"], 0.8)
    keep = np.array([[True, True, False]]); w2 = np.array([[0.5, 0.5, 0.0]])                                        # a pruned stratum
    o = CC._rate_accounting(N, E, E, keep, w2, ones, N.sum(2), E.sum(2))
    assert np.allclose(o["U"] - o["M"], o["support"] + o["weights"] + o["normalisation"]) and not np.allclose(o["support"], 0)
    assert np.allclose(o["retained_exposure"], E[0, :, :2].sum(1) / E[0].sum(1))
    o = CC._rate_accounting(N, E, E, np.zeros((1, 3), bool), np.zeros((1, 3)), ones, N.sum(2), E.sum(2))            # nothing kept
    assert all(np.isnan(o[k]).all() for k in CC._RATE_ACCOUNTING_KEYS)
    o = CC._rate_accounting(N, E, E, valid, w_common, ones, N.sum(2), np.zeros((1, 2)))                             # no exposure
    assert np.isnan(o["support"]).all()


def test_helper_identity_on_random_inputs():
    rng = np.random.default_rng(113)
    for _ in range(200):
        R, S, M = rng.integers(1, 5), rng.integers(2, 7), rng.integers(1, 6)
        E_c = rng.uniform(0.5, 5, (R, S, M)); N_c = rng.uniform(0.1, 2, (R, S, M)) * E_c
        E_adj = rng.uniform(0.7, 1.4, (R, S, M)) * E_c
        valid = rng.random((R, M)) < 0.8; valid[:, 0] = True
        w = rng.random((R, M)) * valid; w /= w.sum(1, keepdims=True)
        tf = rng.uniform(0.7, 1.4, (R, S))
        o = CC._rate_accounting(N_c, E_c, E_adj, valid, w, tf, N_c.sum(2) + rng.uniform(0, 3, (R, S)), E_c.sum(2) + rng.uniform(0, 3, (R, S)))
        assert np.allclose(o["U"] - o["M"], o["support"] + o["weights"] + o["normalisation"], rtol=0, atol=1e-12)


@pytest.fixture(scope="module")
def both():
    merged, _, lr_df = _make_two_niche_cohort(seed=521, n_ref=3, n_alt=4, n_cells=90, n_lr_pairs=12, n_nonlr=60)
    kw = dict(conditionKey="condition", referenceCondition="ref", sampleKey="sample", subjectKey="subject",
              groupby="cell_type", strataMode="niche", nStrata=3, minCellsPerStratum=5, number_nearest_neighbors=8,
              random_seed=7)
    res = la.tl.compareLARISCounts(merged, lr_df, estimand="both", returnEffectiveCounts=True, **kw)
    plain = la.tl.compareLARISCounts(merged, lr_df, estimand="both", **kw)
    return res, plain


@pytest.mark.parametrize("level", [0, 1])
def test_the_three_parts_add_up_to_total_minus_matched(both, level):
    res, _ = both
    total, matched = res.total[level], res.matched[level]
    acct = la.tl.rateAccounting(matched)
    ec_u, ec_m = total.attrs["effective_counts"], matched.attrs["effective_counts"]
    S = len(ec_m["subjects"])
    assert len(acct) == ec_m["M_hat"].shape[0] * S and list(acct["subject"].iloc[:S]) == list(ec_m["subjects"])
    ok = acct["total_rate"].notna().to_numpy()
    assert ok.any()
    parts = acct[["support_term", "weights_term", "normalisation_term"]].sum(axis=1).to_numpy()
    assert np.allclose((acct["total_rate"] - acct["matched_rate"]).to_numpy()[ok], parts[ok], rtol=0, atol=1e-10)
    # U and M are the two analyses' own rates (same rows, same subjects)
    assert {k: v for k, v in ec_u["row_keys"].items()} == {k: v for k, v in ec_m["row_keys"].items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        U_own = (ec_u["N_raw"] / ec_u["E_adj"]).ravel()
    assert np.allclose(acct["total_rate"].to_numpy()[ok], U_own[ok], rtol=1e-12, atol=0)
    assert np.allclose(acct["matched_rate"].to_numpy()[ok], ec_m["M_hat"].ravel()[ok], rtol=1e-12, atol=1e-15)
    kept = acct["retained_exposure"].to_numpy()[ok]
    assert (kept > 0).all() and (kept <= 1 + 1e-9).all()


def test_the_comparison_itself_is_unchanged(both):
    res, plain = both
    for level in (0, 1):
        for a, b in ((res.total[level], plain.total[level]), (res.matched[level], plain.matched[level])):
            pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)


def test_without_both_estimands_there_is_no_accounting():
    merged, _, lr_df = _make_two_niche_cohort(seed=521, n_ref=3, n_alt=4, n_cells=90, n_lr_pairs=12, n_nonlr=60)
    lr_m, _ = la.tl.compareLARISCounts(merged, lr_df, conditionKey="condition", referenceCondition="ref", sampleKey="sample",
                                       subjectKey="subject", groupby="cell_type", estimand="matched", strataMode="niche",
                                       nStrata=3, minCellsPerStratum=5, number_nearest_neighbors=8, random_seed=7,
                                       returnEffectiveCounts=True)
    assert "rate_accounting" not in lr_m.attrs["effective_counts"]
    with pytest.raises(ValueError, match="no rate accounting"):
        la.tl.rateAccounting(lr_m)
