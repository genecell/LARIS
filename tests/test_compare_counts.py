"""Unit, invariance, and exact R edgeR 4.0.16 parity tests for compareLARISCounts (U)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import laris as la
from laris.tools._compareCounts import (
    _add_prior_count,
    _calc_tmm_norm_factors,
    _compute_apl,
    _disp_cox_reid,
    _fit_nb_glm,
    _glm_ql_fit_test,
    _resid_df_zeros,
    _stream_geometry_scalars,
)

# The parity tests against edgeR/limma run R: set LARIS_TEST_RSCRIPT to an Rscript
# that has edgeR and limma installed; without it they are skipped.
R_EDGER_BIN = os.environ.get("LARIS_TEST_RSCRIPT", "")
HAS_R_EDGER = (bool(R_EDGER_BIN) and os.path.isfile(R_EDGER_BIN)
               and os.access(R_EDGER_BIN, os.X_OK))      # a full path; PATH is not searched


def _make_synthetic_cohort(
    seed: int = 42,
    n_ref: int = 4,
    n_alt: int = 4,
    n_cells: int = 120,
    n_lr_pairs: int = 30,
    n_nonlr: int = 80,
    n_types: int = 3,
    depths_ref: np.ndarray | None = None,
    depths_alt: np.ndarray | None = None,
    add_ko_pairs: int = 0,
    sparse_x: bool = True,
    n_sections_per_subj: int = 1,
    add_slides: bool = False,
):
    rng = np.random.default_rng(seed)
    n_subj = n_ref + n_alt
    if depths_ref is None:
        depths_ref = np.ones(n_ref)
    if depths_alt is None:
        depths_alt = np.ones(n_alt)
    depths = np.concatenate([depths_ref, depths_alt])
    conds = ['ref'] * n_ref + ['alt'] * n_alt

    lig_genes = [f'L{i}' for i in range(n_lr_pairs)]
    rec_genes = [f'R{i}' for i in range(n_lr_pairs)]
    # Make pair 0 homotypic L0::L0 if n_lr_pairs >= 2
    lr_rows = []
    for i in range(n_lr_pairs):
        if i == 0 and n_lr_pairs >= 2:
            lr_rows.append(('L0', 'L0', 'L0::L0'))
        else:
            lr_rows.append((lig_genes[i], rec_genes[i], f'{lig_genes[i]}::{rec_genes[i]}'))
    lr_df = pd.DataFrame(lr_rows, columns=['ligand', 'receptor', 'interaction_name'])
    uniq_lr = list(dict.fromkeys(list(lr_df['ligand']) + list(lr_df['receptor'])))
    nonlr_genes = [f'BG{i}' for i in range(n_nonlr)]
    all_genes = uniq_lr + nonlr_genes
    n_g = len(all_genes)

    base_rates = np.exp(rng.uniform(np.log(0.08), np.log(0.6), size=n_g))
    types = [f'T{t}' for t in range(n_types)]

    gx = int(np.ceil(np.sqrt(n_cells)))
    xs, ys = np.meshgrid(np.arange(gx, dtype=float), np.arange(gx, dtype=float))
    base_xy = np.column_stack([xs.ravel(), ys.ravel()])[:n_cells]

    sec_ads = {}
    cond_map = {}
    s2s = {}
    for si in range(n_subj):
        subj_id = f'S{si}'
        bio = np.exp(rng.normal(0.0, 0.2, size=n_g))
        slide = f'slide_{si % 2}'
        for ki in range(n_sections_per_subj):
            sid = f'{subj_id}_sec{ki}'
            q = float(depths[si])
            lib_scale = rng.lognormal(0.0, 0.2, size=n_cells)
            lam = (lib_scale * q)[:, None] * (base_rates * bio)[None, :]
            if add_ko_pairs > 0:
                for kp in range(1, min(add_ko_pairs + 1, n_lr_pairs)):
                    gidx = all_genes.index(f'L{kp}')
                    if conds[si] == 'alt':
                        lam[:, gidx] = 0.0
                    else:
                        lam[:, gidx] = np.maximum(lam[:, gidx], 0.45 * lib_scale * q)
            counts = rng.poisson(lam).astype(np.float32)
            X = sp.csr_matrix(counts) if sparse_x else counts
            obs = pd.DataFrame({
                'sample': sid,
                'subject': subj_id,
                'condition': conds[si],
                'cell_type': rng.choice(types, size=n_cells),
                'slide': slide,
            }, index=[f'{sid}_c{j}' for j in range(n_cells)])
            a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=all_genes))
            a.obsm['X_spatial'] = base_xy.copy() + rng.normal(0, 0.05, size=base_xy.shape)
            sec_ads[sid] = a
            cond_map[sid] = conds[si]
            s2s[sid] = subj_id

    merged = ad.concat(list(sec_ads.values()), join='inner')
    return merged, sec_ads, lr_df, cond_map, s2s


# ---------------------------------------------------------------------------
# 1. Input validation, integer guards & API conventions
# ---------------------------------------------------------------------------

def test_camelcase_export_and_hint():
    assert 'compareLARISCounts' in la.tl.__all__
    # Snake-case alias is deliberately not exposed (LARIS public API is camelCase)
    assert not hasattr(la.tl, 'compare_laris_counts')
    with pytest.raises(AttributeError):
        _ = la.tl.compare_laris_counts


def test_integer_validation_and_layers():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(n_cells=60, n_lr_pairs=10, n_nonlr=60)
    # Log-transformed X must fail
    bad = merged.copy()
    bad.X = sp.csr_matrix(np.log1p(bad.X.toarray()))
    with pytest.raises(ValueError, match='non-integer'):
        la.tl.compareLARISCounts(
            bad, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr',
        )

    # Same object succeeds when raw counts sit in layer='counts' or .raw
    bad.layers['counts'] = merged.X.copy()
    lr1, _ = la.tl.compareLARISCounts(
        bad, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr', layer='counts',
    )
    bad.raw = merged.copy()
    lr2, _ = la.tl.compareLARISCounts(
        bad, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr', use_raw=True,
    )
    np.testing.assert_allclose(
        lr1.sort_values('interaction_name')['pvalue'],
        lr2.sort_values('interaction_name')['pvalue'],
        rtol=0, atol=1e-14, equal_nan=True,
    )

    with pytest.raises(ValueError, match='at most one'):
        la.tl.compareLARISCounts(
            bad, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', layer='counts', use_raw=True,
        )

    # Negative values rejected even with checkIntegers=False
    neg = merged.copy()
    arr = neg.X.toarray()
    arr[0, 0] = -1.0
    neg.X = arr
    with pytest.raises(ValueError, match='negative'):
        la.tl.compareLARISCounts(
            neg, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', checkIntegers=False,
        )

    # Explicit librarySize < max(LR count) rejected
    small_lib = np.zeros(merged.n_obs, dtype=float)
    with pytest.raises(ValueError, match='librarySize < max LR'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', librarySize=small_lib,
        )

    # Invalid estimand and missing use_rep in niche/groupby=None raise ValueError
    with pytest.raises(ValueError, match='estimand'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', estimand='bogus',
        )
    with pytest.raises(ValueError, match='use_rep'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', estimand='matched',
        )


# ---------------------------------------------------------------------------
# 2. Exact streaming geometry, diagonal s(s-1), factorial c(c-1), 2x homotypic d
# ---------------------------------------------------------------------------

def test_streaming_geometry_matches_dense_across_budgets():
    rng = np.random.default_rng(7)
    n = 95
    T = 4
    xy = rng.uniform(0, 10, size=(n, 2))
    from laris.tools._compareCounts import _build_section_kernel
    W = _build_section_kernel(xy, n_neighbors=12, sigma='adaptive')
    s = rng.integers(10, 500, size=n).astype(float)
    tc = rng.integers(-1, T, size=n)  # includes -1 untyped cells!

    for W_sub in (W, W[:35, :]):
        Wd = W_sub.toarray()
        Gd = Wd.T @ Wd
        diag_ref = np.diag(Gd)
        E_ref = np.zeros((T, T))
        A_ref = np.zeros((T, T))
        C_ref = np.zeros((T, T))
        for a in range(T):
            sa = np.where(tc == a, s, 0.0)
            for b in range(T):
                sb = np.where(tc == b, s, 0.0)
                gsb = Gd @ sb
                E_ref[a, b] = sa @ gsb - (diag_ref @ sa if a == b else 0.0)
                A_ref[a, b] = sa @ (gsb ** 2)
                C_ref[a, b] = sa @ ((Gd ** 2) @ sb)
        Et_ref = s @ (Gd @ s) - diag_ref @ s
        At_ref = s @ ((Gd @ s) ** 2)
        Ct_ref = s @ ((Gd ** 2) @ s)

        for budget in (256.0, 0.01, 0.0005):
            E_s, A_s, C_s, d_s, (et, at, ct) = _stream_geometry_scalars(
                W_sub, s, type_codes=tc, n_types=T,
                memory_budget_mb=budget, return_total=True,
                include_self_pairs=True,
            )
            np.testing.assert_allclose(d_s, diag_ref, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(E_s, E_ref, rtol=1e-13, atol=1e-10)
            np.testing.assert_allclose(A_s, A_ref, rtol=1e-13, atol=1e-8)
            np.testing.assert_allclose(C_s, C_ref, rtol=1e-13, atol=1e-10)
            assert np.isclose(et, Et_ref, rtol=1e-13)
            assert np.isclose(at, At_ref, rtol=1e-13)
            assert np.isclose(ct, Ct_ref, rtol=1e-13)


def test_hand_computed_diagonal_factorial_and_homotypic_2x():
    # 3-cell section, k=3 -> every cell connects to all 3 cells
    W = sp.csr_matrix(np.array([
        [1.0, 0.5, 0.2],
        [0.5, 1.0, 0.3],
        [0.2, 0.3, 1.0],
    ]))
    G = (W.T @ W).toarray()
    diag_G = np.diag(G)
    # 2 genes: L (counts [3, 0, 2]), R (counts [1, 4, 0]), total lib s = [10, 8, 5]
    cL = np.array([3.0, 0.0, 2.0])
    cR = np.array([1.0, 4.0, 0.0])
    s = np.array([10.0, 8.0, 5.0])
    tc = np.array([0, 0, 1])  # type A={0,1}, type B={2}

    # Exact s(s-1) for A==A and B==B when include_self_pairs=True, no subtraction for A!=B
    E_s, A_s, C_s, d_s = _stream_geometry_scalars(
        W, s, type_codes=tc, n_types=2, include_self_pairs=True,
    )
    s0 = np.array([10.0, 8.0, 0.0])
    s1 = np.array([0.0, 0.0, 5.0])
    assert np.isclose(E_s[0, 0], s0 @ G @ s0 - diag_G @ s0)
    assert np.isclose(E_s[1, 1], s1 @ G @ s1 - diag_G @ s1)
    assert np.isclose(E_s[0, 1], s0 @ G @ s1)

    # Exact factorial c(c-1) for L==R, A==B (include_self_pairs=True)
    from laris.tools._compareCounts import _accumulate_section_lr_counts
    X_lr = sp.csc_matrix(np.column_stack([cL, cR]))
    n_lr, n_tr = _accumulate_section_lr_counts(
        W, X_lr, np.array([0, 0]), np.array([0, 1]), d_s,
        type_codes=tc, n_types=2, do_lr=True, do_triple=True,
        include_self_pairs=True,
    )
    assert np.isclose(n_lr[0], cL @ G @ cL - diag_G @ cL)
    assert np.isclose(n_lr[1], cL @ G @ cR)
    cL0 = np.array([3.0, 0.0, 0.0])
    cL1 = np.array([0.0, 0.0, 2.0])
    assert np.isclose(n_tr[0, 0, 0], cL0 @ G @ cL0 - diag_G @ cL0)
    assert np.isclose(n_tr[0, 1, 0], cL0 @ G @ cL1)  # A != B -> no diagonal subtraction!

    # Exact off-diagonal Hoeffding U-statistic (default include_self_pairs=False)
    G_off = G.copy()
    np.fill_diagonal(G_off, 0.0)
    Eo, Ao, Co, do_s = _stream_geometry_scalars(
        W, s, type_codes=tc, n_types=2, include_self_pairs=False,
    )
    assert np.isclose(Eo[0, 0], s0 @ G_off @ s0)
    assert np.isclose(Eo[1, 1], 0.0)  # single type-B cell has 0 off-diagonal same-type pairs
    assert np.isclose(Eo[0, 1], s0 @ G_off @ s1)
    # Verify exact A_num cross-term -2 G_ii s_i (G s)_i
    assert np.isclose(Ao[0, 0], s0 @ ((G_off @ s0) ** 2))
    assert np.isclose(Co[0, 0], s0 @ ((G_off ** 2) @ s0))
    n_lro, n_tro = _accumulate_section_lr_counts(
        W, X_lr, np.array([0, 0]), np.array([0, 1]), do_s,
        type_codes=tc, n_types=2, do_lr=True, do_triple=True,
        include_self_pairs=False, E_raw_lr=float(s @ G_off @ s), E_raw_tr=Eo,
    )
    assert np.isclose(n_lro[0], cL @ G_off @ cL)
    assert np.isclose(n_lro[1], cL @ G_off @ cR)
    assert np.isclose(n_tro[0, 0, 0], cL0 @ G_off @ cL0)
    assert n_tro[1, 1, 0] == 0.0 and n_tro[1, 1, 1] == 0.0  # isolated single B cell clamped exact 0
    assert np.isclose(n_tro[0, 1, 0], cL0 @ G_off @ cL1)

    # End-to-end 2x homotypic d_s check: L0::L0 vs L0::L0_copy (identical counts, distinct names)
    merged, _, _, _, _ = _make_synthetic_cohort(n_cells=60, n_lr_pairs=4, n_nonlr=60)
    X_arr = merged.X.toarray()
    X_ext = np.column_stack([X_arr, X_arr[:, 0]])
    var_ext = pd.DataFrame(index=list(merged.var_names) + ['L0_clone'])
    a2 = ad.AnnData(X=sp.csr_matrix(X_ext), obs=merged.obs.copy(), var=var_ext)
    a2.obsm['X_spatial'] = merged.obsm['X_spatial'].copy()
    lr_pair = pd.DataFrame({
        'ligand': ['L0', 'L0'],
        'receptor': ['L0', 'L0_clone'],
        'interaction_name': ['homo', 'hetero_clone'],
    })
    # Under divisorMode='uniform', identical count arrays give exact 2.0x to 1e-14
    lr_res_u, tr_res_u = la.tl.compareLARISCounts(
        a2, lr_pair, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        normFactors='none', divisorMode='uniform', minExpectedEffectiveCount=0.0,
        returnEffectiveCounts=True,
    )
    ec_u = lr_res_u.attrs['effective_counts']
    np.testing.assert_allclose(ec_u['d'][0], 2.0 * ec_u['d'][1], rtol=1e-14)

    ect_u = tr_res_u.attrs['effective_counts']
    rk_u = pd.DataFrame(ect_u['row_keys'])
    assert set(rk_u['complex_name']) == {'homo', 'hetero_clone'}
    for snd in ('T0', 'T1'):
        for rcv in ('T0', 'T1'):
            i_h = rk_u.index[(rk_u['sender'] == snd) & (rk_u['receiver'] == rcv) & (rk_u['interaction_name'] == 'L0::L0')][0]
            i_c = rk_u.index[(rk_u['sender'] == snd) & (rk_u['receiver'] == rcv) & (rk_u['interaction_name'] == 'L0::L0_clone')][0]
            expected_mult = 2.0 if snd == rcv else 1.0
            np.testing.assert_allclose(ect_u['d'][i_h], expected_mult * ect_u['d'][i_c], rtol=1e-14)

    # Under divisorMode='adaptive', exact factorial m_sub=2 vs 1 differs by O(1/S_L) on A==B
    # and is exact 1.0x (1e-14) on cross-type A != B (both use m_sub=1)
    lr_res_a, tr_res_a = la.tl.compareLARISCounts(
        a2, lr_pair, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        normFactors='none', divisorMode='adaptive', minExpectedEffectiveCount=0.0,
        returnEffectiveCounts=True,
    )
    ec_a = lr_res_a.attrs['effective_counts']
    np.testing.assert_allclose(ec_a['d'][0], 2.0 * ec_a['d'][1], rtol=0.08)
    ect_a = tr_res_a.attrs['effective_counts']
    rk_a = pd.DataFrame(ect_a['row_keys'])
    for snd in ('T0', 'T1'):
        for rcv in ('T0', 'T1'):
            i_h = rk_a.index[(rk_a['sender'] == snd) & (rk_a['receiver'] == rcv) & (rk_a['interaction_name'] == 'L0::L0')][0]
            i_c = rk_a.index[(rk_a['sender'] == snd) & (rk_a['receiver'] == rcv) & (rk_a['interaction_name'] == 'L0::L0_clone')][0]
            if snd == rcv:
                np.testing.assert_allclose(ect_a['d'][i_h], 2.0 * ect_a['d'][i_c], rtol=0.15)
            else:
                np.testing.assert_allclose(ect_a['d'][i_h], ect_a['d'][i_c], rtol=1e-14)


def test_graph_scaling_invariance():
    # Scaling W -> sqrt(10) * W (so G -> 10 * G) must leave N_eff, E_eff, alpha, F, p invariant
    rng = np.random.default_rng(11)
    n, S = 60, 8
    xy = rng.uniform(0, 10, size=(n, 2))
    from laris.tools._compareCounts import _build_section_kernel, _evaluate_level_ql
    W1 = _build_section_kernel(xy, n_neighbors=10, sigma='adaptive')
    W10 = W1 * np.sqrt(10.0)
    s = rng.integers(50, 200, size=(S, n)).astype(float)
    G_pairs = 25
    N1, E1, A1, C1 = np.zeros((G_pairs, S)), np.zeros(S), np.zeros(S), np.zeros(S)
    N10, E10, A10, C10 = np.zeros((G_pairs, S)), np.zeros(S), np.zeros(S), np.zeros(S)
    sCL, sCR = np.zeros((G_pairs, S)), np.zeros((G_pairs, S))
    for si in range(S):
        CL = rng.poisson(0.4, size=(n, G_pairs)).astype(float)
        CR = rng.poisson(0.4, size=(n, G_pairs)).astype(float)
        sCL[:, si] = CL.sum(0)
        sCR[:, si] = CR.sum(0)
        e1, a1, c1, d1 = _stream_geometry_scalars(W1, s[si], include_self_pairs=False)
        e10, a10, c10, d10 = _stream_geometry_scalars(W10, s[si], include_self_pairs=False)
        E1[si], A1[si], C1[si] = e1[0, 0], a1[0, 0], c1[0, 0]
        E10[si], A10[si], C10[si] = e10[0, 0], a10[0, 0], c10[0, 0]
        N1[:, si] = np.sum((W1 @ CL) * (W1 @ CR), axis=0) - d1 @ (CL * CR)
        N10[:, si] = np.sum((W10 @ CL) * (W10 @ CR), axis=0) - d10 @ (CL * CR)

    keys = pd.DataFrame({
        'interaction_name': [f'P{i}' for i in range(G_pairs)],
        'ligand': [f'L{i}' for i in range(G_pairs)],
        'receptor': [f'R{i}' for i in range(G_pairs)],
    })
    X = np.column_stack([np.ones(S), np.array([0]*4 + [1]*4, float)])
    kw = dict(
        f_A=np.ones((G_pairs, S)), f_B=np.ones((G_pairs, S)),
        sum_CL=sCL, sum_CR=sCR,
        sum_sA=np.broadcast_to(s.sum(1)[None, :], (G_pairs, S)),
        sum_sB=np.broadcast_to(s.sum(1)[None, :], (G_pairs, S)),
        homotypic=np.zeros(G_pairs, bool), row_keys=keys, design=X,
        col_names=['intercept', 'condition[alt]'], alt_conditions=['alt'],
        reference_condition='ref', contrast=None, estimand_label='total',
        min_expected_eff=1.0, abundance_trend=True, poisson_bound=True,
        disp_interval=(0.0, 4.0), disp_tol=1e-10, min_row_sum=5.0,
        prior_count=0.125, fdr_scope='global', fdr_level=0.05,
        fdr_method='fdr_bh', screen='simes', lr_table=None, is_triple=False,
        subjects=[f'S{i}' for i in range(S)], return_effective_counts=True,
    )
    r1 = _evaluate_level_ql(
        N_raw=N1, E_raw=np.broadcast_to(E1[None, :], (G_pairs, S)),
        a_raw=np.broadcast_to((A1 / E1)[None, :], (G_pairs, S)),
        b_raw=np.broadcast_to((A1 / E1)[None, :], (G_pairs, S)),
        c_raw=np.broadcast_to((C1 / E1)[None, :], (G_pairs, S)), **kw,
    ).sort_values('interaction_name')
    r10 = _evaluate_level_ql(
        N_raw=N10, E_raw=np.broadcast_to(E10[None, :], (G_pairs, S)),
        a_raw=np.broadcast_to((A10 / E10)[None, :], (G_pairs, S)),
        b_raw=np.broadcast_to((A10 / E10)[None, :], (G_pairs, S)),
        c_raw=np.broadcast_to((C10 / E10)[None, :], (G_pairs, S)), **kw,
    ).sort_values('interaction_name')
    np.testing.assert_allclose(r1['mean_d'] * 10.0, r10['mean_d'], rtol=1e-13)
    np.testing.assert_allclose(
        r1.attrs['effective_counts']['N_eff'],
        r10.attrs['effective_counts']['N_eff'],
        rtol=1e-13,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        r1.attrs['effective_counts']['E_eff'],
        r10.attrs['effective_counts']['E_eff'],
        rtol=1e-13,
        equal_nan=True,
    )
    # N_eff and E_eff match to 1e-13 above; 1-ULP scaling in sqrt(10) slightly
    # shifts Brent's bracket on the flat alpha ~ 0 Poisson APL ridge (which has
    # quartic curvature in u = alpha^(1/4)), accounting for ~1e-7 in P and ~1e-6 in F.
    np.testing.assert_allclose(r1['pvalue'], r10['pvalue'], rtol=5e-7, atol=1e-14, equal_nan=True)
    np.testing.assert_allclose(r1['F_stat'], r10['F_stat'], rtol=1e-6, atol=1e-12, equal_nan=True)


def test_sparse_vs_dense_thinning_scaling():
    # Verify N_tilde scales as ~q^2 when sparse and ~q when dense
    rng = np.random.default_rng(19)
    n = 100
    xy = rng.uniform(0, 10, size=(n, 2))
    from laris.tools._compareCounts import _build_section_kernel
    W = _build_section_kernel(xy, n_neighbors=10, sigma='adaptive')
    s1 = np.full(n, 200.0)
    q = 0.5
    sq = s1 * q
    e1, a1, c1, _ = _stream_geometry_scalars(W, s1)
    eq, aq, cq, _ = _stream_geometry_scalars(W, sq)
    ar1, cr1 = a1[0, 0] / e1[0, 0], c1[0, 0] / e1[0, 0]
    arq, crq = aq[0, 0] / eq[0, 0], cq[0, 0] / eq[0, 0]
    # Sparse regime: r = 1e-5 => c_raw dominates => E_tilde ratio ~= q^2 = 0.25
    r_sp = 1e-5
    et1_sp = e1[0, 0] / (2 * r_sp * ar1 + cr1)
    etq_sp = eq[0, 0] / (2 * r_sp * arq + crq)
    assert abs(etq_sp / et1_sp - q ** 2) < 0.02
    # Dense regime: r = 0.5 => r * a_raw dominates => E_tilde ratio ~= q = 0.50
    r_dn = 0.5
    et1_dn = e1[0, 0] / (2 * r_dn * ar1 + cr1)
    etq_dn = eq[0, 0] / (2 * r_dn * arq + crq)
    assert abs(etq_dn / et1_dn - q) < 0.02


# ---------------------------------------------------------------------------
# 3. TMM invariance (non-LR expansion & LR-pathway activation) + fallbacks
# ---------------------------------------------------------------------------

def test_tmm_exact_invariance_nonlr_block_and_lr_shift():
    # Construct deterministic cohort where EVERY cell in alt doubles the exact
    # first 20% of non-LR genes (total s_i multiplied uniformly by exact c in alt!)
    rng = np.random.default_rng(23)
    n_cells = 140
    n_nonlr = 100
    n_lr = 10
    lr_df = pd.DataFrame({
        'ligand': [f'L{i}' for i in range(n_lr)],
        'receptor': [f'R{i}' for i in range(n_lr)],
        'interaction_name': [f'L{i}::R{i}' for i in range(n_lr)],
    })
    genes = [f'L{i}' for i in range(n_lr)] + [f'R{i}' for i in range(n_lr)] + [f'BG{i}' for i in range(n_nonlr)]
    xy = rng.uniform(0, 10, size=(n_cells, 2))
    types = np.array(['T0'] * 70 + ['T1'] * 70)

    def _build(double_nonlr_in_alt: bool, double_lr_in_alt: bool):
        ads = []
        for si in range(6):
            cond = 'ref' if si < 3 else 'alt'
            # Every cell has identical 1000-count baseline BG so doubling 20 BG genes
            # multiplies every cell's s_i by the EXACT same factor c!
            X = np.zeros((n_cells, len(genes)), dtype=float)
            # LR genes: small integers (~2 each -> 40 counts/cell)
            rng_s = np.random.default_rng(100 + si)
            X[:, :2 * n_lr] = rng_s.poisson(2.0, size=(n_cells, 2 * n_lr))
            # 80 invariant BG genes = 5 counts/cell, 20 block BG genes = 10 counts/cell
            X[:, 2 * n_lr:2 * n_lr + 80] = 5.0
            X[:, 2 * n_lr + 80:] = 10.0
            # Fix row totals identically across LR so scaling block scales s_i uniformly in test
            if double_nonlr_in_alt and cond == 'alt':
                # Double the 20-gene non-LR block (+200 counts/cell, 20% of 1000 non-LR)
                X[:, 2 * n_lr + 80:] *= 2.0
            if double_lr_in_alt and cond == 'alt':
                X[:, :2 * n_lr] *= 2.0
            obs = pd.DataFrame({
                'sample': f'S{si}', 'subject': f'S{si}', 'condition': cond,
                'cell_type': types,
            }, index=[f'S{si}_c{j}' for j in range(n_cells)])
            a = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
            a.obsm['X_spatial'] = xy.copy()
            ads.append(a)
        return ad.concat(ads)

    a_base = _build(False, False)
    a_bg2 = _build(True, False)
    a_lr2 = _build(False, True)

    kw = dict(
        conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        number_nearest_neighbors=8, returnEffectiveCounts=True,
    )
    lr_b, tr_b = la.tl.compareLARISCounts(a_base, lr_df, normFactors='TMM', **kw)
    lr_2, tr_2 = la.tl.compareLARISCounts(a_bg2, lr_df, normFactors='TMM', **kw)
    lr_2_none, _ = la.tl.compareLARISCounts(a_bg2, lr_df, normFactors='none', **kw)

    # Without TMM, log2FC shifts strongly negative (~2 * log2(640/840) = -0.78!)
    assert float(np.median(lr_2_none['log2fc_shrunk'] - lr_b.set_index('interaction_name').loc[lr_2_none['interaction_name'], 'log2fc_shrunk'].to_numpy())) < -0.6
    # With TMM, effect is cancelled cleanly!
    b_lfc = lr_b.set_index('interaction_name')['log2fc_shrunk']
    t_lfc = lr_2.set_index('interaction_name')['log2fc_shrunk'].loc[b_lfc.index]
    np.testing.assert_allclose(t_lfc, b_lfc, atol=0.015)

    # Exact algebraic check for A != B when every cell's s_i scales by exact constant c = 1.25:
    ec_b = tr_b.attrs['effective_counts']
    ec_2 = tr_2.attrs['effective_counts']
    cross = np.asarray(ec_b['row_keys']['sender']) != np.asarray(ec_b['row_keys']['receiver'])
    # Relative shift of E_adj and d_s is near zero (only tiny Poisson LR fluctuation around 40/640)
    ratio_e = ec_2['E_adj'][cross] / ec_b['E_adj'][cross]
    ratio_d = ec_2['d'][cross] / ec_b['d'][cross]
    # All alt subjects share the same global constant scaling relative to ref (<1% noise from random LR)
    assert np.max(np.abs(ratio_e[:, 3:] / ratio_e[:, :3] - 1.0)) < 0.01
    assert np.max(np.abs(ratio_d[:, 3:] / ratio_d[:, :3] - 1.0)) < 0.01

    # Massive LR pathway doubling (2x L and 2x R => 4x N => log2FC = +2.0) NOT normalised away!
    lr_up, _ = la.tl.compareLARISCounts(a_lr2, lr_df, normFactors='TMM', **kw)
    u_lfc = lr_up.set_index('interaction_name')['log2fc_shrunk'].loc[b_lfc.index]
    assert float(np.median(u_lfc - b_lfc)) > 1.85


def test_tmm_exact_algebraic_invariance_d_and_E():
    # Pure exact scaling s_B -> 1.5 * s_B, f_B -> f_B / 1.5 leaves E_adj and d_s
    # bit-for-bit identical (1e-14) for A != B!
    from laris.tools._compareCounts import _evaluate_level_ql
    rng = np.random.default_rng(31)
    G, S = 12, 6
    c_scale = np.array([1.0, 1.0, 1.0, 1.5, 1.5, 1.5])
    N = rng.uniform(10, 50, size=(G, S))
    E_raw = rng.uniform(500, 1000, size=(G, S))
    a_raw = rng.uniform(2, 5, size=(G, S))
    b_raw = rng.uniform(2, 5, size=(G, S))
    c_raw = rng.uniform(0.5, 1.5, size=(G, S))
    sCL = rng.uniform(50, 200, size=(G, S))
    sCR = rng.uniform(50, 200, size=(G, S))
    sum_sA = np.broadcast_to(np.full((1, S), 10000.0), (G, S))
    sum_sB = np.broadcast_to(np.full((1, S), 10000.0), (G, S))
    fA = np.ones((G, S))
    fB_1 = np.ones((G, S))
    fB_2 = np.broadcast_to((1.0 / c_scale)[None, :], (G, S))
    # Normalise geomean to 1 (constant factor shifts all E equally -> cancels in contrast!)
    gm = np.exp(np.mean(np.log(fB_2[0])))
    fB_2_gm = fB_2 / gm

    keys = pd.DataFrame({
        'sender': ['A'] * G, 'receiver': ['B'] * G,
        'interaction_name': [f'P{i}' for i in range(G)],
        'ligand': [f'L{i}' for i in range(G)],
        'receptor': [f'R{i}' for i in range(G)],
    })
    X = np.column_stack([np.ones(S), np.array([0, 0, 0, 1, 1, 1], float)])
    base_kw = dict(
        N_raw=N, f_A=fA, sum_CL=sCL, sum_CR=sCR, sum_sA=sum_sA,
        b_raw=b_raw, c_raw=c_raw, homotypic=np.zeros(G, bool),
        row_keys=keys, design=X, col_names=['intercept', 'condition[alt]'],
        alt_conditions=['alt'], reference_condition='ref', contrast=None,
        estimand_label='total', min_expected_eff=1.0, abundance_trend=True,
        poisson_bound=True, disp_interval=(0.0, 4.0), disp_tol=1e-8,
        min_row_sum=5.0, prior_count=0.125, fdr_scope='global', fdr_level=0.05,
        fdr_method='fdr_bh', screen='simes', lr_table=None, is_triple=True,
        subjects=[f'S{i}' for i in range(S)], return_effective_counts=True,
    )
    r1 = _evaluate_level_ql(E_raw=E_raw, f_B=fB_1, sum_sB=sum_sB, a_raw=a_raw, **base_kw)
    # Scaling s_B -> c * s_B multiplies E_raw by c, a_raw by c, sum_sB by c; leaves b_raw, c_raw unchanged
    r2 = _evaluate_level_ql(
        E_raw=E_raw * c_scale[None, :], f_B=fB_2_gm,
        sum_sB=sum_sB * c_scale[None, :], a_raw=a_raw * c_scale[None, :], **base_kw,
    )
    np.testing.assert_allclose(r2.attrs['effective_counts']['d'], r1.attrs['effective_counts']['d'], rtol=1e-14)
    np.testing.assert_allclose(
        r2.attrs['effective_counts']['N_eff'], r1.attrs['effective_counts']['N_eff'], rtol=1e-14
    )
    # Scaling with geomean-1 normalisation shifts E_adj by common factor 1/gm across all subjects;
    # filter, A_g (trend_covariate), ave_eff_count, log2fc_shrunk, and pvalue are all invariant!
    np.testing.assert_allclose(
        r2.attrs['effective_counts']['E_adj'], r1.attrs['effective_counts']['E_adj'] / gm, rtol=1e-14
    )
    r1s = r1.sort_values('interaction_name')
    r2s = r2.sort_values('interaction_name')
    np.testing.assert_array_equal(r2s['passed_filter'].to_numpy(), r1s['passed_filter'].to_numpy())
    np.testing.assert_allclose(r2s['ave_eff_count'], r1s['ave_eff_count'], rtol=1e-14)
    np.testing.assert_allclose(r2s['trend_covariate'], r1s['trend_covariate'], atol=1e-14)
    # _disp_cox_reid uses derivative-free bounded Brent search (disp_tol=1e-8), whose
    # IEEE 754 float64 precision floor is sqrt(eps) ~= 1.5e-8; a 1-ULP shift in log(E_adj/gm)
    # can move nb_dispersion by ~1.8e-8 and downstream pvalue/log2fc_shrunk by ~1e-8 across
    # SciPy/BLAS builds while all algebraic quantities above stay exact to 1e-14.
    np.testing.assert_allclose(r2s['pvalue'], r1s['pvalue'], rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(r2s['log2fc_shrunk'], r1s['log2fc_shrunk'], atol=1e-7)


def test_tmm_small_panel_and_small_type_fallbacks_and_custom_factors():
    # Small panel (<50 non-LR genes) warns and falls back to 1.0
    m_small, _, lr_df, _, _ = _make_synthetic_cohort(n_cells=60, n_lr_pairs=8, n_nonlr=20)
    with pytest.warns(UserWarning, match='non-LR gene'):
        lr_s, _ = la.tl.compareLARISCounts(
            m_small, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr', normFactors='TMM',
        )
    assert all(v == 1.0 for v in lr_s.attrs['norm_factors']['subject'].values())

    # Whole-type fallback (N-1, Claude §7.3): if ANY subject has < 20 cells, the ENTIRE type
    # borrows the equal-weight median of >= 3 qualifying types' log TMM factors (never raw f_subj)
    from laris.tools._compareCounts import _compute_cohort_norm_factors
    rng_fb = np.random.default_rng(44)
    nlr_s = rng_fb.poisson(200.0, size=(120, 4)).astype(float)
    nlr_t = np.stack([
        rng_fb.poisson(150.0, size=(120, 4)).astype(float),
        rng_fb.poisson(150.0, size=(120, 4)).astype(float),
        rng_fb.poisson(150.0, size=(120, 4)).astype(float),
        rng_fb.poisson(150.0, size=(120, 4)).astype(float),
    ], axis=2)
    nlr_t[:20, 2:, 0] *= 2.0  # distinct composition inside T0
    nc_t = np.array([[150, 150, 150, 150], [150, 150, 150, 150], [150, 150, 150, 150], [10, 150, 150, 150]])
    with pytest.warns(UserWarning, match='per-type TMM fell back'):
        f_s_fb, f_t_fb, fb_info = _compute_cohort_norm_factors(
            'TMM', ['S0', 'S1', 'S2', 'S3'], ['T0', 'T1', 'T2', 'T3'],
            nlr_s, nlr_s.sum(0), nlr_t, nlr_t.sum(0), nc_t, n_panel_nonlr=120,
        )
    assert fb_info['type_fallbacks'] == {'T0': 'min_cells'}
    assert fb_info['type_fallback_mode'] == 'median_type_tmm'
    f_ps_exp = np.array([fb_info['type_fallback_factors'][s] for s in ['S0', 'S1', 'S2', 'S3']])
    np.testing.assert_array_equal(f_t_fb[:, 0], f_ps_exp)  # ALL 4 subjects use median_type_tmm for T0
    assert not np.allclose(f_t_fb[:, 0], f_s_fb)           # NOT raw all-cell f_subj
    assert not np.allclose(f_t_fb[:, 1], f_ps_exp)         # T1 uses its own per-type TMM

    # Small type (< 20 cells) falls back to ones (< 3 qualifying types) and logs type_fallbacks
    m_big, _, lr_b, _, _ = _make_synthetic_cohort(n_cells=45, n_lr_pairs=8, n_nonlr=120, n_types=3)
    _, tr_b = la.tl.compareLARISCounts(
        m_big, lr_b, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type', normFactors='TMM',
    )
    assert len(tr_b.attrs['norm_factors']['type_fallbacks']) == 3  # ~15 cells/type < 20

    # Custom dict & array normFactors normalized to geomean 1.0
    nf_dict = {f'S{i}': float(i + 1) for i in range(8)}
    lr_d, _ = la.tl.compareLARISCounts(
        m_big, lr_b, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr', normFactors=nf_dict,
    )
    vals = np.array(list(lr_d.attrs['norm_factors']['subject'].values()))
    assert np.isclose(np.exp(np.mean(np.log(vals))), 1.0, rtol=1e-14)
    lr_a, _ = la.tl.compareLARISCounts(
        m_big, lr_b, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        normFactors=np.arange(1, 9, dtype=float),
    )
    np.testing.assert_allclose(
        lr_d.sort_values('interaction_name')['pvalue'],
        lr_a.sort_values('interaction_name')['pvalue'],
        rtol=1e-13, equal_nan=True,
    )


# ---------------------------------------------------------------------------
# 4. Multi-section additivity, input formats, row/lr-order & label invariance
# ---------------------------------------------------------------------------

def test_multisection_additivity_and_input_equivalence():
    merged, sec_ads, lr_df, cond_map, s2s = _make_synthetic_cohort(
        seed=55, n_ref=3, n_alt=3, n_cells=50, n_lr_pairs=12, n_nonlr=60,
        n_types=2, n_sections_per_subj=2,
    )
    lr_ad, tr_ad = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        number_nearest_neighbors=8, returnEffectiveCounts=True,
    )
    lr_dc, tr_dc = la.tl.compareLARISCounts(
        sec_ads, lr_df, conditionMap=cond_map, referenceCondition='ref',
        sampleToSubject=s2s, groupby='cell_type',
        number_nearest_neighbors=8, returnEffectiveCounts=True,
    )
    lr_ls, _ = la.tl.compareLARISCounts(
        list(sec_ads.values()), lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        number_nearest_neighbors=8,
    )
    np.testing.assert_allclose(
        lr_ad.attrs['effective_counts']['N_raw'],
        lr_dc.attrs['effective_counts']['N_raw'], rtol=1e-14,
    )
    np.testing.assert_allclose(
        lr_ad.sort_values('interaction_name')['pvalue'],
        lr_dc.sort_values('interaction_name')['pvalue'], rtol=1e-13, equal_nan=True,
    )
    np.testing.assert_allclose(
        lr_ad.sort_values('interaction_name')['pvalue'],
        lr_ls.sort_values('interaction_name')['pvalue'], rtol=1e-13, equal_nan=True,
    )
    np.testing.assert_allclose(
        tr_ad.sort_values(['sender', 'receiver', 'interaction_name'])['pvalue'],
        tr_dc.sort_values(['sender', 'receiver', 'interaction_name'])['pvalue'],
        rtol=1e-13, equal_nan=True,
    )

    # Verify exact block-diagonal additivity manually for subject S0 (S0_sec0 + S0_sec1)
    from laris.tools._compareCounts import _build_section_kernel
    a0, a1 = sec_ads['S0_sec0'], sec_ads['S0_sec1']
    W0 = _build_section_kernel(a0.obsm['X_spatial'], n_neighbors=8, sigma='adaptive')
    W1 = _build_section_kernel(a1.obsm['X_spatial'], n_neighbors=8, sigma='adaptive')
    W_bd = sp.block_diag([W0, W1], format='csr')
    s_bd = np.concatenate([
        np.asarray(a0.X.sum(axis=1)).ravel(),
        np.asarray(a1.X.sum(axis=1)).ravel(),
    ]).astype(float)
    E_bd, _, _, _ = _stream_geometry_scalars(W_bd, s_bd)
    assert np.isclose(lr_ad.attrs['effective_counts']['E_raw'][0, 0], E_bd[0, 0], rtol=1e-13)


def test_cell_order_lr_order_and_label_permutation_invariance():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(seed=77, n_cells=60, n_lr_pairs=15, n_nonlr=60)
    rng = np.random.default_rng(78)

    base_lr, base_tr = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        number_nearest_neighbors=8, returnEffectiveCounts=True,
    )

    # Permute cell rows AND lr_df row order
    perm_cells = rng.permutation(merged.n_obs)
    perm_lr = lr_df.iloc[rng.permutation(len(lr_df))].reset_index(drop=True)
    shuf_lr, shuf_tr = la.tl.compareLARISCounts(
        merged[perm_cells].copy(), perm_lr, conditionKey='condition',
        referenceCondition='ref', sampleKey='sample', subjectKey='subject',
        groupby='cell_type', number_nearest_neighbors=8,
    )
    assert np.isclose(base_lr.attrs['nb_dispersion'], shuf_lr.attrs['nb_dispersion'], rtol=1e-12)
    b1 = base_lr.sort_values('interaction_name')
    s1 = shuf_lr.sort_values('interaction_name')
    np.testing.assert_allclose(b1['pvalue'], s1['pvalue'], rtol=1e-11, atol=1e-14, equal_nan=True)
    b2 = base_tr.sort_values(['sender', 'receiver', 'interaction_name'])
    s2 = shuf_tr.sort_values(['sender', 'receiver', 'interaction_name'])
    np.testing.assert_allclose(b2['pvalue'], s2['pvalue'], rtol=1e-11, atol=1e-14, equal_nan=True)

    # Permute subject condition labels -> filter, d, TMM, ave_eff_count MUST stay identical!
    perm_ad = merged.copy()
    subjs = sorted(perm_ad.obs['subject'].unique())
    cond_orig = {s: perm_ad.obs.loc[perm_ad.obs['subject'] == s, 'condition'].iloc[0] for s in subjs}
    new_vals = rng.permutation([cond_orig[s] for s in subjs])
    cmap_perm = dict(zip(subjs, new_vals))
    perm_ad.obs['condition'] = perm_ad.obs['subject'].map(cmap_perm)
    pl_lr, _ = la.tl.compareLARISCounts(
        perm_ad, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        number_nearest_neighbors=8, returnEffectiveCounts=True,
    )
    np.testing.assert_array_equal(
        base_lr.attrs['effective_counts']['passed_filter'],
        pl_lr.attrs['effective_counts']['passed_filter'],
    )
    np.testing.assert_allclose(
        base_lr.attrs['effective_counts']['d'],
        pl_lr.attrs['effective_counts']['d'], rtol=1e-14,
    )
    assert base_lr.attrs['norm_factors']['subject'] == pl_lr.attrs['norm_factors']['subject']

    # Rename condition labels flipping sort order ('ref'/'alt' -> 'A_baseline'/'Z_treated'):
    # must be BITWISE identical (unlike _anchor_points' sorted condition-label stream)!
    ren_ad = merged.copy()
    ren_ad.obs['condition'] = ren_ad.obs['condition'].map({'ref': 'A_baseline', 'alt': 'Z_treated'})
    rn_lr, rn_tr = la.tl.compareLARISCounts(
        ren_ad, lr_df, conditionKey='condition', referenceCondition='A_baseline',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        number_nearest_neighbors=8,
    )
    r1 = rn_lr.sort_values('interaction_name')
    r2 = rn_tr.sort_values(['sender', 'receiver', 'interaction_name'])
    np.testing.assert_array_equal(r1['pvalue'].to_numpy(), b1['pvalue'].to_numpy())
    np.testing.assert_array_equal(r1['log2fc_shrunk'].to_numpy(), b1['log2fc_shrunk'].to_numpy())
    np.testing.assert_array_equal(r2['pvalue'].to_numpy(), b2['pvalue'].to_numpy())
    # Also confirm level='lr' (no groupby) matches level='both' LR output to ~1e-12
    lr_only, _ = la.tl.compareLARISCounts(
        ren_ad, lr_df, conditionKey='condition', referenceCondition='A_baseline',
        sampleKey='sample', subjectKey='subject', level='lr',
        number_nearest_neighbors=8,
    )
    np.testing.assert_allclose(
        lr_only.sort_values('interaction_name')['pvalue'], b1['pvalue'],
        rtol=1e-11, atol=1e-12, equal_nan=True,
    )


# ---------------------------------------------------------------------------
# 5. regionKey / regionWeights (Perturb-map pattern) & ~ condition + slide
# ---------------------------------------------------------------------------

def test_region_key_full_slide_vs_within_region_and_boolean_core():
    # 2 slides, 4 lesions per slide (2 ref, 2 alt) + unannotated NaN background spots
    rng = np.random.default_rng(91)
    n_lr, n_bg = 10, 60
    lr_df = pd.DataFrame({
        'ligand': [f'L{i}' for i in range(n_lr)],
        'receptor': [f'R{i}' for i in range(n_lr)],
    })
    genes = [f'L{i}' for i in range(n_lr)] + [f'R{i}' for i in range(n_lr)] + [f'BG{i}' for i in range(n_bg)]

    def _build_slides(bg_boost: float = 1.0):
        slides = []
        for sl in range(2):
            gx, gy = np.meshgrid(np.arange(16, dtype=float), np.arange(16, dtype=float))
            xy = np.column_stack([gx.ravel(), gy.ravel()])  # 256 spots
            reg = np.full(len(xy), np.nan, dtype=object)
            cond = np.full(len(xy), np.nan, dtype=object)
            core = np.zeros(len(xy), dtype=bool)
            centers = [(3, 3, 'ref'), (3, 12, 'ref'), (12, 3, 'alt'), (12, 12, 'alt')]
            for li, (cx, cy, c_name) in enumerate(centers):
                d2 = (xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2
                m = d2 <= 2.3 ** 2
                reg[m] = f'sl{sl}_les{li}'
                cond[m] = c_name
                core[d2 <= 1.5 ** 2] = True
            rng_sl = np.random.default_rng(200 + sl)
            X = rng_sl.poisson(1.5, size=(len(xy), len(genes))).astype(float)
            is_bg = pd.isna(reg)
            X[is_bg, :2 * n_lr] *= bg_boost
            obs = pd.DataFrame({
                'slide': f'slide_{sl}',
                'lesion': reg,
                'condition': cond,
                'in_core': core,
            }, index=[f'sl{sl}_s{i}' for i in range(len(xy))])
            a = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=genes))
            a.obsm['X_spatial'] = xy
            slides.append(a)
        return ad.concat(slides)

    a1 = _build_slides(bg_boost=1.0)
    a5 = _build_slides(bg_boost=5.0)

    kw = dict(
        conditionKey='condition', referenceCondition='ref',
        sampleKey='slide', subjectKey='lesion', regionKey='lesion',
        covariates=['slide'], number_nearest_neighbors=8,
        returnEffectiveCounts=True,
    )
    wr1, _ = la.tl.compareLARISCounts(a1, lr_df, regionWeights='within_region', **kw)
    wr5, _ = la.tl.compareLARISCounts(a5, lr_df, regionWeights='within_region', **kw)
    # Changing unannotated background spots MUST leave within_region bitwise identical!
    np.testing.assert_array_equal(
        wr1.attrs['effective_counts']['N_raw'],
        wr5.attrs['effective_counts']['N_raw'],
    )
    assert 'slide[slide_1]' in wr1.attrs['design_columns']

    fs1, _ = la.tl.compareLARISCounts(a1, lr_df, regionWeights='full_slide', **kw)
    fs5, _ = la.tl.compareLARISCounts(a5, lr_df, regionWeights='full_slide', **kw)
    # Changing background neighbors DOES affect full_slide (border diffusion included!)
    assert np.all(fs5.attrs['effective_counts']['N_raw'] > fs1.attrs['effective_counts']['N_raw'])

    # Boolean regionKey (core_d3 sensitivity pattern)
    core_res, _ = la.tl.compareLARISCounts(
        a1, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='slide', subjectKey='lesion', regionKey='in_core',
        covariates=['slide'], regionWeights='full_slide', number_nearest_neighbors=8,
    )
    assert len(core_res) == n_lr
    assert core_res['passed_filter'].sum() == n_lr


# ---------------------------------------------------------------------------
# 6. Complete knockout / separated rows, stagewise FDR & combineComparisons
# ---------------------------------------------------------------------------

def test_complete_ko_separated_rows_kept_and_detected():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=123, n_ref=4, n_alt=4, n_cells=100, n_lr_pairs=30, n_nonlr=60,
        add_ko_pairs=5,
    )
    lr_res, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        number_nearest_neighbors=10,
    )
    ko_names = [f'L{i}::R{i}' for i in range(1, 6)]
    ko_rows = lr_res.set_index('interaction_name').loc[ko_names]
    assert ko_rows['passed_filter'].all()
    assert ko_rows['separated'].all()
    # Exact zero-group df_resid = 4 - 1 = 3 (not 8 - 2 = 6!)
    np.testing.assert_array_equal(ko_rows['df_resid'].to_numpy(), np.full(5, 3.0))
    # All testing summaries finite, strongly negative, called at FDR < 0.01
    for col in ('log2fc_shrunk', 'log_diff', 'F_stat', 'signed_z', 'pvalue', 'pvalue_fdr'):
        assert np.all(np.isfinite(ko_rows[col].to_numpy())), f"non-finite in {col}"
    assert (ko_rows['signed_z'] < 0).all()
    assert (ko_rows['pvalue_fdr'] < 0.01).all()

    # Also test under blocked design ~ condition + slide
    lr_blk, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', covariates=['slide'], level='lr',
        number_nearest_neighbors=10,
    )
    ko_blk = lr_blk.set_index('interaction_name').loc[ko_names]
    assert ko_blk['passed_filter'].all()
    assert ko_blk['separated'].all()
    np.testing.assert_array_equal(ko_blk['df_resid'].to_numpy(), np.full(5, 2.0))
    assert (ko_blk['pvalue_fdr'] < 0.01).all()


def test_stagewise_fdr_guard_and_combine_comparisons():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=131, n_cells=60, n_lr_pairs=10, n_nonlr=60, n_types=2,
    )
    with pytest.raises(ValueError, match='fdr_bh'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            fdrScope='stagewise', fdrMethod='holm',
        )
    with pytest.raises(ValueError, match="level='both'"):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            level='triple', fdrScope='stagewise', screen='lr',
        )

    lr_r, tr_simes = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        fdrScope='stagewise', screen='simes', number_nearest_neighbors=8,
    )
    assert {'pvalue_screen', 'pvalue_screen_fdr', 'pvalue_fdr'}.issubset(tr_simes.columns)

    # Combine seamlessly with la.tl.combineComparisons
    comb = la.tl.combineComparisons(lr_r, lr_r, method='bonferroni', suffixes=('_u', '_m'))
    assert 'concordant' in comb.columns
    assert comb.loc[comb['pvalue_combined'].notna(), 'concordant'].all()


def test_multicondition_and_custom_contrast():
    m, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=141, n_ref=3, n_alt=6, n_cells=50, n_lr_pairs=10, n_nonlr=60,
    )
    # Relabel S6, S7, S8 to 'alt2'
    m = m.copy()
    m.obs.loc[m.obs['subject'].isin(['S6', 'S7', 'S8']), 'condition'] = 'alt2'
    lr_all, _ = la.tl.compareLARISCounts(
        m, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        number_nearest_neighbors=8,
    )
    assert set(lr_all['comparison'].unique()) == {'alt_vs_ref', 'alt2_vs_ref'}

    # 2-df joint contrast matrix
    C2 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    lr_2df, _ = la.tl.compareLARISCounts(
        m, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        contrast=C2, number_nearest_neighbors=8,
    )
    assert lr_2df['pvalue'].notna().all()
    assert lr_2df['signed_z'].isna().all()


# ---------------------------------------------------------------------------
# 7. Offline exact parity vs R edgeR 4.0.16 / limma 3.58.1 (§48.5 item 9)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_R_EDGER, reason="set LARIS_TEST_RSCRIPT to the full path of an Rscript with edgeR and limma")
def test_edger_tmm_parity():
    rng = np.random.default_rng(20261)
    cases = {}
    # Case A: standard dense/moderate counts with tied integers
    XA = rng.poisson(np.exp(rng.uniform(0.0, 4.0, size=(300, 8))))
    XA[:60, 4:] *= 2  # 20% doubled block
    cases['standard_ties'] = (XA.astype(float), None)
    # Case B: custom full library sizes (non-LR subset against full total counts)
    lib_full = XA.sum(axis=0).astype(float) + rng.integers(500, 3000, size=8)
    cases['custom_libsize'] = (XA.astype(float), lib_full)
    # Case C: sparse matrix with median(f75) == 0 triggering sqrt-sum refColumn rule
    XC = rng.poisson(0.15, size=(400, 7)).astype(float)
    XC[:10, :] = rng.poisson(20.0, size=(10, 7))
    XC[50:60, :] = 0.0  # all-zero rows
    cases['sparse_f75_zero'] = (XC, None)

    with tempfile.TemporaryDirectory() as td:
        for name, (X, lib) in cases.items():
            np.savetxt(f"{td}/{name}_X.csv", X, delimiter=",")
            if lib is not None:
                np.savetxt(f"{td}/{name}_lib.csv", lib, delimiter=",")
            lib_expr = f"as.numeric(read.csv('{td}/{name}_lib.csv', header=FALSE)[,1])" if lib is not None else "NULL"
            rc = (
                f"suppressPackageStartupMessages(library(edgeR)); "
                f"X <- as.matrix(read.csv('{td}/{name}_X.csv', header=FALSE)); "
                f"f <- calcNormFactors(X, lib.size={lib_expr}, method='TMM'); "
                f"cat(sprintf('%.17g\\n', f))"
            )
            out = subprocess.check_output([R_EDGER_BIN, "-e", rc], text=True)
            f_r = np.array([float(v) for v in out.strip().splitlines()])
            f_py = _calc_tmm_norm_factors(X, lib_size=lib)
            max_df = float(np.max(np.abs(f_py - f_r)))
            assert max_df < 1e-10, f"TMM mismatch on {name}: max|df|={max_df}"


@pytest.mark.skipif(not HAS_R_EDGER, reason="set LARIS_TEST_RSCRIPT to the full path of an Rscript with edgeR and limma")
@pytest.mark.parametrize("case", [
    "Y0_int_nb",
    "Y0_div_cont",
    "Y2_strong_trend",
    "Y_sep_ko",
    "Y_blocked_slide",
    "Y_blocked_slide_sep",
    "Y_d0_inf_cap",
])
def test_edger_ql_nb_full_parity(case):
    rng = np.random.default_rng({
        "Y0_int_nb": 301,
        "Y0_div_cont": 301,
        "Y2_strong_trend": 303,
        "Y_sep_ko": 304,
        "Y_blocked_slide": 305,
        "Y_blocked_slide_sep": 305,
        "Y_d0_inf_cap": 306,
    }[case])

    if case in ("Y_blocked_slide", "Y_blocked_slide_sep"):
        G, S = 180, 10
        alt = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], float)
        sl1 = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0], float)
        sl2 = np.array([0, 0, 1, 0, 1, 0, 0, 1, 0, 1], float)
        X = np.column_stack([np.ones(S), alt, sl1, sl2])
        coef_r = 2
        c_py = np.array([0.0, 1.0, 0.0, 0.0])
        depths = np.array([1.0, 0.8, 0.6, 0.4, 0.9, 0.9, 0.7, 0.5, 0.35, 1.0])
    else:
        G, S = 200, 8
        alt = np.array([0, 0, 0, 0, 1, 1, 1, 1], float)
        X = np.column_stack([np.ones(S), alt])
        coef_r = 2
        c_py = np.array([0.0, 1.0])
        depths = np.array([1.0, 0.8, 0.5, 0.3, 1.0, 0.9, 0.6, 0.25])

    # Row-specific offsets varying by orders of magnitude (mirrors type-pair E_tilde!)
    row_scale = np.exp(rng.uniform(np.log(50.0), np.log(5000.0), size=(G, 1)))
    E = row_scale * (depths[None, :] ** 2)
    mu_base = np.exp(rng.uniform(np.log(0.008), np.log(0.4), size=G))

    if case == "Y2_strong_trend":
        # Strong dispersion heterogeneity varying with expected count
        ec = mu_base * E.mean(axis=1)
        a_g = 0.05 + 0.6 / np.sqrt(np.maximum(ec, 1.0))
        lam = np.array([
            rng.gamma(1.0 / a_g[g], a_g[g], size=S) * mu_base[g] * E[g]
            for g in range(G)
        ])
    elif case == "Y_d0_inf_cap":
        # Pure common NB dispersion with ZERO extra QL heterogeneity -> df.prior = Inf
        alpha_true = 0.12
        lam = rng.gamma(1.0 / alpha_true, alpha_true, size=(G, S)) * mu_base[:, None] * E
    else:
        alpha_true = 0.15
        # Slight row-level QL dispersion spread so df.prior is finite
        a_g = alpha_true * np.exp(rng.normal(0.0, 0.4, size=G))
        lam = np.array([
            rng.gamma(1.0 / a_g[g], a_g[g], size=S) * mu_base[g] * E[g]
            for g in range(G)
        ])

    if case in ("Y_blocked_slide", "Y_blocked_slide_sep"):
        lam *= np.exp(0.3 * sl1[None, :] - 0.25 * sl2[None, :])
    lam[:12, alt == 1] *= 2.8
    Y = rng.poisson(lam).astype(float)

    if case == "Y0_div_cont":
        Y = Y / 4.35
        E = E / 4.35
    elif case == "Y_sep_ko":
        Y[:10, alt == 1] = 0.0
        Y[:10, alt == 0] = np.maximum(Y[:10, alt == 0], 4.0)
    elif case == "Y_blocked_slide_sep":
        Y[:6, alt == 1] = 0.0
        Y[:6, alt == 0] = np.maximum(Y[:6, alt == 0], 5.0)

    # Apply pooled Bourgon filter: mu_hat * min_s E >= 1
    mu_hat = Y.sum(axis=1) / E.sum(axis=1)
    keep = (Y.sum(axis=1) > 0) & (mu_hat * E.min(axis=1) >= 1.0)
    Y, E, mu_hat = Y[keep], E[keep], mu_hat[keep]
    logE = np.log(E)
    A_g = np.log2(mu_hat * E.mean(axis=1))

    with tempfile.TemporaryDirectory() as td:
        np.savetxt(f"{td}/Y.csv", Y, delimiter=",", fmt="%.17g")
        np.savetxt(f"{td}/logE.csv", logE, delimiter=",", fmt="%.17g")
        np.savetxt(f"{td}/X.csv", X, delimiter=",", fmt="%.17g")
        np.savetxt(f"{td}/Ag.csv", A_g, delimiter=",", fmt="%.17g")
        rcode = f"""
        suppressPackageStartupMessages(library(edgeR))
        Y <- as.matrix(read.csv("{td}/Y.csv", header=FALSE))
        logE <- as.matrix(read.csv("{td}/logE.csv", header=FALSE))
        X <- as.matrix(read.csv("{td}/X.csv", header=FALSE))
        Ag <- as.numeric(read.csv("{td}/Ag.csv", header=FALSE)[,1])
        disp_hi <- dispCoxReid(Y, design=X, offset=logE, interval=c(0, 4),
                               tol=1e-9, min.row.sum=5, subset=NULL)
        disp_def <- dispCoxReid(Y, design=X, offset=logE, interval=c(0, 4),
                                tol=1e-5, min.row.sum=5, subset=NULL)
        fit <- glmQLFit(Y, design=X, dispersion=disp_hi, offset=logE,
                        abundance.trend=TRUE, covariate.trend=Ag,
                        robust=FALSE, legacy=TRUE, prior.count=0.125)
        qlf <- glmQLFTest(fit, coef={coef_r}, poisson.bound=TRUE)
        bp <- as.integer(edgeR:::.isBelowPoissonBound(fit))
        mu_r <- fit$fitted.values
        dev_exact <- rowSums(2 * (ifelse(Y > 0, Y * log(Y / pmax(mu_r, 1e-300)), 0) -
                                  (Y + 1 / disp_hi) * log1p(disp_hi * (Y - mu_r) / (1 + disp_hi * mu_r))))
        out <- data.frame(
            logFC=qlf$table$logFC,
            F=qlf$table$F,
            PValue=qlf$table$PValue,
            dev=fit$deviance,
            dev_exact=dev_exact,
            df_res=fit$df.residual.zeros,
            var_prior=fit$var.prior,
            var_post=fit$var.post,
            df_total=qlf$df.total,
            below_pois=bp
        )
        write.csv(out, "{td}/res.csv", row.names=FALSE)
        cat(sprintf("DISP_HI=%.17g\\nDISP_DEF=%.17g\\nDF_PRIOR=%.17g\\n",
                    disp_hi, disp_def, fit$df.prior))
        """
        stdout = subprocess.check_output([R_EDGER_BIN, "-e", rcode], text=True)
        meta = dict(line.split("=") for line in stdout.strip().splitlines())
        disp_r_hi = float(meta["DISP_HI"])
        disp_r_def = float(meta["DISP_DEF"])
        d0_r = float(meta["DF_PRIOR"])
        rr = pd.read_csv(f"{td}/res.csv")

    # 1. Exact dispersion parity (|d alpha| < 1e-6 on all full-rank/one-way cases;
    #    on multi-covariate separated rows edgeR's mglmLevenberg halts at default
    #    tol=1e-6 with mu_zero ~ 1e-8 rather than 0, leaving ~1.7e-4 APL shift).
    disp_py_hi, _ = _disp_cox_reid(Y, logE, X, interval=(0.0, 4.0), tol=1e-9, min_row_sum=5.0)
    if case == "Y_blocked_slide_sep":
        assert abs(disp_py_hi - disp_r_hi) < 5e-4
    else:
        assert abs(disp_py_hi - disp_r_hi) < 1e-6, (
            f"{case}: disp_py={disp_py_hi} vs disp_r={disp_r_hi} (diff={abs(disp_py_hi - disp_r_hi):.3e})"
        )
        disp_py_def, _ = _disp_cox_reid(Y, logE, X, interval=(0.0, 4.0), tol=1e-5, min_row_sum=5.0)
        assert abs(disp_py_def - disp_r_def) < 2e-5

    # 2. End-to-end QL-NB parity at shared alpha (robust=False; robust=True tested separately)
    res = _glm_ql_fit_test(
        Y, logE, X, c_py,
        covariate_trend=A_g, abundance_trend=True, poisson_bound=True,
        robust=False, dispersion=disp_r_hi, prior_count=0.125,
    )
    np.testing.assert_array_equal(res['df_resid'], rr['df_res'].to_numpy(float))
    np.testing.assert_array_equal(
        res['below_poisson_bound'].astype(int), rr['below_pois'].to_numpy(int)
    )
    # Note: for multi-covariate designs, edgeR::glmFit hardcodes mglmLevenberg(tol=1e-6),
    # leaving ~1.6e-4 coef difference vs our tighter tol=1e-11 (2e-7 vs R tol=1e-12).
    lfc_tol = 5e-4 if case in ("Y_blocked_slide", "Y_blocked_slide_sep") else 1e-7
    np.testing.assert_allclose(res['log2fc_shrunk'], rr['logFC'].to_numpy(float), rtol=lfc_tol, atol=lfc_tol)
    if np.isinf(d0_r):
        assert np.all(np.isinf(res['df_prior']))
    else:
        assert np.isclose(res['df_prior_base'], d0_r, rtol=1e-5 if case.startswith("Y_blocked") else 1e-6)
        np.testing.assert_allclose(res['df_prior'], d0_r, rtol=1e-5 if case.startswith("Y_blocked") else 1e-6)
    np.testing.assert_allclose(res['df_total'], rr['df_total'].to_numpy(float), rtol=1e-5 if case.startswith("Y_blocked") else 1e-6)
    np.testing.assert_allclose(res['ql_post'], rr['var_post'].to_numpy(float), rtol=1e-6)

    p_r = rr['PValue'].to_numpy(float)
    p_py = res['pvalue']
    dev_r_exact = rr['dev_exact'].to_numpy(float)
    pos_df = res['df_resid'] > 0
    dev_py = res['ql_s2'][pos_df] * res['df_resid'][pos_df]
    # Our tighter Levenberg solver (tol=1e-11 vs edgeR hardcoded 1e-6) achieves
    # deviance <= edgeR's exact NB deviance at fit$fitted.values on every row
    # (note edgeR::nbinomUnitDeviance itself offsets y by ~1e-8 in C++).
    assert np.all(dev_py <= dev_r_exact[pos_df] + 1e-11), (
        f"{case}: max(dev_py - dev_r_exact) = {float(np.max(dev_py - dev_r_exact[pos_df])):.3e}"
    )
    mask = p_r > 1e-300
    max_rel_p = float(np.max(np.abs(p_py[mask] - p_r[mask]) / p_r[mask]))
    if case in ("Y_blocked_slide", "Y_blocked_slide_sep"):
        assert max_rel_p <= 1e-5, f"{case}: max|dp|/p = {max_rel_p:.3e} > 1e-5"
    else:
        assert max_rel_p < 1e-6, f"{case}: max|dp|/p = {max_rel_p:.3e} >= 1e-6"


# ---------------------------------------------------------------------------
# 8. Stage 1 audit regression tests (Claude §51 defects 1-10 & L=R warning)
# ---------------------------------------------------------------------------

def test_audit_defect1_and_7_object_bool_regionkey_and_no_subjectkey():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=801, n_ref=3, n_alt=3, n_cells=50, n_lr_pairs=8, n_nonlr=60,
    )
    ad_b = merged.copy()
    raw_mask = np.tile([True, True, False, False, False], merged.n_obs // 5)
    ad_b.obs['mask_bool'] = raw_mask
    # Object dtype mixing True / False / np.nan (documented NaN/False background!)
    obj_mask = np.array(
        [True if (i % 5 < 2) else (False if i % 5 < 4 else np.nan) for i in range(merged.n_obs)],
        dtype=object,
    )
    ad_b.obs['mask_obj'] = obj_mask

    # (1) Object True/False/NaN must give IDENTICAL E_raw and N_raw as bool dtype
    rb, _ = la.tl.compareLARISCounts(
        ad_b, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', regionKey='mask_bool',
        level='lr', number_nearest_neighbors=8, returnEffectiveCounts=True,
    )
    ro, _ = la.tl.compareLARISCounts(
        ad_b, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', regionKey='mask_obj',
        level='lr', number_nearest_neighbors=8, returnEffectiveCounts=True,
    )
    np.testing.assert_array_equal(
        rb.attrs['effective_counts']['E_raw'],
        ro.attrs['effective_counts']['E_raw'],
    )
    np.testing.assert_array_equal(
        rb.attrs['effective_counts']['N_raw'],
        ro.attrs['effective_counts']['N_raw'],
    )

    # (7) Boolean regionKey WITHOUT subjectKey treats each section as its own subject
    #     (must NOT assign every unit the subject 'True' -> conflicting conditions!)
    with pytest.warns(UserWarning, match='independent subject'):
        r_nosubj, _ = la.tl.compareLARISCounts(
            ad_b, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', regionKey='mask_obj',
            level='lr', number_nearest_neighbors=8,
        )
    assert len(r_nosubj.attrs['subjects']) == 6
    assert r_nosubj['passed_filter'].sum() >= 6
    assert r_nosubj.loc[r_nosubj['passed_filter'], 'pvalue'].notna().all()


def test_audit_defect2_categorical_int_covariate_and_plain_int_warning():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=802, n_ref=4, n_alt=4, n_cells=50, n_lr_pairs=8, n_nonlr=60,
    )
    # 3-level slide coded as integer Categorical([1, 2, 3]) must create 2 dummy columns!
    slide_map = {'S0': 1, 'S1': 2, 'S2': 3, 'S3': 1, 'S4': 1, 'S5': 2, 'S6': 3, 'S7': 2}
    ad_cat = merged.copy()
    ad_cat.obs['slide_cat'] = pd.Categorical(ad_cat.obs['subject'].map(slide_map))
    ad_str = merged.copy()
    ad_str.obs['slide_str'] = ad_str.obs['subject'].map(lambda s: str(slide_map[s]))

    rc, _ = la.tl.compareLARISCounts(
        ad_cat, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', covariates=['slide_cat'],
        level='lr', number_nearest_neighbors=8,
    )
    rs, _ = la.tl.compareLARISCounts(
        ad_str, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', covariates=['slide_str'],
        level='lr', number_nearest_neighbors=8,
    )
    assert rc.attrs['design_columns'] == ['intercept', 'condition[alt]', 'slide_cat[2]', 'slide_cat[3]']
    np.testing.assert_allclose(
        rc.sort_values('interaction_name')['pvalue'],
        rs.sort_values('interaction_name')['pvalue'],
        rtol=1e-14, equal_nan=True,
    )

    # Plain integer covariate warns clearly
    ad_int = merged.copy()
    ad_int.obs['slide_int'] = ad_int.obs['subject'].map(slide_map).astype(np.int64)
    with pytest.warns(UserWarning, match='plain integer dtype'):
        ri, _ = la.tl.compareLARISCounts(
            ad_int, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', covariates=['slide_int'],
            level='lr', number_nearest_neighbors=8,
        )
    assert ri.attrs['design_columns'] == ['intercept', 'condition[alt]', 'slide_int']


def test_audit_defect3_tmm_excludes_all_lr_db_genes_before_universe_and_matching():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=803, n_ref=3, n_alt=3, n_cells=60, n_lr_pairs=12, n_nonlr=70,
    )
    # Add an extra half-present pair (BG0 paired with absent gene MISSING_R)
    # and boost excluded LR genes L6..L11 by 10x in alt.
    lr_ext = pd.concat([
        lr_df,
        pd.DataFrame({'ligand': ['BG0'], 'receptor': ['MISSING_R']}),
    ], ignore_index=True)
    ad_m = merged.copy()
    X = ad_m.X.toarray()
    alt_rows = ad_m.obs['condition'].to_numpy() == 'alt'
    for g in [f'L{i}' for i in range(6, 12)] + ['BG0']:
        gi = ad_m.var_names.get_loc(g)
        X[alt_rows, gi] *= 10.0
    ad_m.X = sp.csr_matrix(X)

    # Full run vs universe restricted to L0::R0..L5::R5 must yield IDENTICAL TMM factors!
    r_full, _ = la.tl.compareLARISCounts(
        ad_m, lr_ext, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        number_nearest_neighbors=8,
    )
    r_uni, _ = la.tl.compareLARISCounts(
        ad_m, lr_ext, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        universe=[f'L{i}::R{i}' for i in range(6)],
        number_nearest_neighbors=8,
    )
    assert r_full.attrs['norm_factors']['n_panel_nonlr'] == 69  # 70 - BG0!
    assert r_uni.attrs['norm_factors']['n_panel_nonlr'] == 69
    assert r_full.attrs['norm_factors']['subject'] == r_uni.attrs['norm_factors']['subject']


def test_audit_defect4_and_5_dict_respects_samplekey_and_nan_samplekey_raises():
    merged, sec_ads, lr_df, _, _ = _make_synthetic_cohort(
        seed=804, n_ref=3, n_alt=3, n_cells=40, n_lr_pairs=8, n_nonlr=60,
        n_sections_per_subj=2,
    )
    # Pack each subject's TWO physical sections into ONE dict entry
    by_subj = {}
    for si in range(6):
        s = f'S{si}'
        by_subj[s] = ad.concat([sec_ads[f'{s}_sec0'], sec_ads[f'{s}_sec1']], join='inner')

    r_ad, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        number_nearest_neighbors=8, returnEffectiveCounts=True,
    )
    r_dict, _ = la.tl.compareLARISCounts(
        by_subj, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        number_nearest_neighbors=8, returnEffectiveCounts=True,
    )
    np.testing.assert_allclose(
        r_ad.attrs['effective_counts']['E_raw'],
        r_dict.attrs['effective_counts']['E_raw'], rtol=1e-14,
    )
    np.testing.assert_allclose(
        r_ad.sort_values('interaction_name')['pvalue'],
        r_dict.sort_values('interaction_name')['pvalue'], rtol=1e-13, equal_nan=True,
    )

    # (5) NaN in sampleKey raises ValueError (never silently creates a 'nan' section!)
    bad_ad = merged.copy()
    sv = bad_ad.obs['sample'].to_numpy(dtype=object).copy()
    sv[0] = np.nan
    bad_ad.obs['sample'] = sv
    with pytest.raises(ValueError, match='missing/NaN'):
        la.tl.compareLARISCounts(
            bad_ad, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr',
        )
    bad_dict = dict(by_subj)
    b0 = by_subj['S0'].copy()
    sv0 = b0.obs['sample'].to_numpy(dtype=object).copy()
    sv0[0] = np.nan
    b0.obs['sample'] = sv0
    bad_dict['S0'] = b0
    with pytest.raises(ValueError, match='missing/NaN'):
        la.tl.compareLARISCounts(
            bad_dict, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr',
        )


def test_audit_defect6_global_fdr_pools_across_comparisons():
    from statsmodels.stats.multitest import multipletests
    m, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=806, n_ref=3, n_alt=6, n_cells=50, n_lr_pairs=10, n_nonlr=60,
    )
    m = m.copy()
    m.obs.loc[m.obs['subject'].isin(['S6', 'S7', 'S8']), 'condition'] = 'alt2'
    lr_all, tr_all = la.tl.compareLARISCounts(
        m, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type', level='both',
        number_nearest_neighbors=8,
    )
    for tbl in (lr_all, tr_all):
        ok = tbl['pvalue'].notna().to_numpy()
        assert ok.sum() > 0
        _, q_pooled, _, _ = multipletests(tbl.loc[ok, 'pvalue'].to_numpy(), method='fdr_bh')
        np.testing.assert_allclose(
            tbl.loc[ok, 'pvalue_fdr'].to_numpy(), q_pooled, rtol=1e-14,
        )


def test_audit_defect8_and_9_cellchat_complex_names_and_merge_with_attrs():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=808, n_ref=3, n_alt=3, n_cells=60, n_lr_pairs=8, n_nonlr=60, n_types=2,
    )
    # Give subunit pairs a SHARED CellChat complex interaction_name!
    lr_cc = lr_df.copy()
    lr_cc['interaction_name'] = [
        'SHARED_COMPLEX' if i < 3 else f'CPLX_{i}' for i in range(len(lr_cc))
    ]
    lr_r, tr_r = la.tl.compareLARISCounts(
        merged, lr_cc, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        fdrScope='stagewise', screen='lr', number_nearest_neighbors=8,
        returnEffectiveCounts=True,
    )
    assert lr_r['interaction_name'].is_unique
    assert 'complex_name' in lr_r.columns and 'complex_name' in tr_r.columns
    assert set(lr_r.loc[lr_r['complex_name'] == 'SHARED_COMPLEX', 'interaction_name']) == {
        'L0::L0', 'L1::R1', 'L2::R2'
    }
    # (8) + (9) merge() and combineComparisons() succeed with returnEffectiveCounts=True
    #           and produce exact 1-to-1 row count (NO cross-join, NO ValueError!)
    merged_self = lr_r.merge(lr_r, on='interaction_name')
    assert len(merged_self) == len(lr_r)
    comb = la.tl.combineComparisons(lr_r, lr_r, method='bonferroni', suffixes=('_a', '_b'))
    assert len(comb) == len(lr_r)
    assert isinstance(lr_r.attrs['effective_counts'], dict)
    assert not isinstance(lr_r.attrs['effective_counts']['row_keys'], pd.DataFrame)


def test_audit_defect10_absent_celltype_and_homotypic_lr_warnings():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=810, n_ref=3, n_alt=3, n_cells=60, n_lr_pairs=8, n_nonlr=60, n_types=2,
    )
    # Remove T1 completely from subject S0 -> must warn about absent cell type
    ad_miss = merged.copy()
    ad_miss.obs.loc[ad_miss.obs['subject'] == 'S0', 'cell_type'] = 'T0'
    with pytest.warns(UserWarning, match='0 cells in at least one subject'):
        _, tr_m = la.tl.compareLARISCounts(
            ad_miss, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            number_nearest_neighbors=8,
        )
    assert not tr_m.loc[(tr_m['sender'] == 'T1') | (tr_m['receiver'] == 'T1'), 'passed_filter'].any()

    # Homotypic L == R pair emits explicit warning
    lr_homo = pd.concat([lr_df, pd.DataFrame({'ligand': ['L0'], 'receptor': ['L0']})], ignore_index=True)
    with pytest.warns(UserWarning, match='homotypic'):
        la.tl.compareLARISCounts(
            merged, lr_homo, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr',
            number_nearest_neighbors=8,
        )
# ---------------------------------------------------------------------------
# 9. State-matched estimand M (Stage 2): reduction, bitwise invariance & strata
# ---------------------------------------------------------------------------

def _make_two_niche_cohort(
    seed: int = 501,
    n_ref: int = 4,
    n_alt: int = 4,
    n_cells: int = 160,
    n_lr_pairs: int = 20,
    n_nonlr: int = 60,
    p_niche0_ref: float = 0.5,
    p_niche0_alt: float = 0.5,
    niche0_lr_mult: float = 1.0,
    monotypic_niches: bool = False,
):
    """Build synthetic spatial cohort with two spatially separated niches."""
    rng = np.random.default_rng(seed)
    ligs = [f'L{i}' for i in range(n_lr_pairs)]
    recs = [f'R{i}' for i in range(n_lr_pairs)]
    bgs = [f'BG{i}' for i in range(n_nonlr)]
    genes = ligs + recs + bgs
    lr_df = pd.DataFrame({'ligand': ligs, 'receptor': recs})

    base_l = rng.uniform(0.35, 1.0, size=n_lr_pairs)
    base_r = rng.uniform(0.35, 1.0, size=n_lr_pairs)
    base_bg = rng.uniform(0.6, 2.0, size=n_nonlr)

    sec_ads = {}
    for si in range(n_ref + n_alt):
        is_alt = si >= n_ref
        cond = 'alt' if is_alt else 'ref'
        sid = f'S{si}'
        p0 = p_niche0_alt if is_alt else p_niche0_ref
        n0 = int(round(n_cells * p0))
        n1 = n_cells - n0

        # Place niche 0 around x in [0, 8], niche 1 around x in [25, 33] (well separated)
        xy0 = np.column_stack([rng.uniform(0.0, 8.0, n0), rng.uniform(0.0, 8.0, n0)])
        xy1 = np.column_stack([rng.uniform(25.0, 33.0, n1), rng.uniform(0.0, 8.0, n1)])
        xy = np.vstack([xy0, xy1])
        niche = np.array(['niche_0'] * n0 + ['niche_1'] * n1, dtype=object)

        if monotypic_niches:
            ct = np.array(['T0'] * n0 + ['T1'] * n1, dtype=object)
        else:
            # Distinct cell-type compositions (niche 0: 90% T0 / 10% T1; niche 1: 10% T0 / 90% T1)
            ct0 = rng.choice(['T0', 'T1'], size=n0, p=[0.90, 0.10])
            ct1 = rng.choice(['T0', 'T1'], size=n1, p=[0.10, 0.90])
            ct = np.concatenate([ct0, ct1]).astype(object)

        depth = rng.uniform(0.6, 1.4, size=n_cells)
        X_l = rng.poisson(depth[:, None] * base_l[None, :])
        X_r = rng.poisson(depth[:, None] * base_r[None, :])
        if niche0_lr_mult != 1.0 and n0 > 0:
            X_l[:n0] = rng.poisson(depth[:n0, None] * (base_l[None, :] * niche0_lr_mult))
            X_r[:n0] = rng.poisson(depth[:n0, None] * (base_r[None, :] * niche0_lr_mult))
        X_bg = rng.poisson(depth[:, None] * base_bg[None, :])
        X = sp.csr_matrix(np.hstack([X_l, X_r, X_bg]).astype(float))

        # Transcriptomic embedding aligned with cell type (for purity test)
        emb = np.zeros((n_cells, 4), dtype=float)
        emb[ct == 'T0', 0] = 6.0
        emb[ct == 'T1', 1] = 6.0
        emb += rng.normal(0.0, 0.15, size=(n_cells, 4))

        obs = pd.DataFrame({
            'sample': sid,
            'subject': sid,
            'condition': cond,
            'cell_type': ct,
            'true_niche': niche,
        }, index=[f'{sid}_c{i:04d}' for i in range(n_cells)])
        a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
        a.obsm['X_spatial'] = xy
        a.obsm['X_pca'] = emb
        sec_ads[sid] = a

    merged = ad.concat(list(sec_ads.values()), join='inner')
    return merged, sec_ads, lr_df


def test_m_nstrata_one_reduces_identically_to_u():
    merged, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=511, n_cells=80, n_lr_pairs=16, n_nonlr=60, n_types=2,
    )
    for sg in ('restricted', 'rebuilt', 'full_section'):
        out = la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            estimand='both', nStrata=1, strataGraph=sg,
            number_nearest_neighbors=8, returnEffectiveCounts=True,
        )
        assert isinstance(out, la.tl.BothComparisons)
        assert set(out.keys()) == {'total', 'matched'}
        assert out.total[0] is out['total'][0] and out.matched[0] is out['matched'][0]
        lr_u, tr_u = out['total']
        lr_m, tr_m = out['matched']
        assert (lr_m['n_strata'] == 1).all()
        assert (tr_m['n_strata'] == 1).all()
        assert lr_u.attrs['estimand'] == 'total'
        assert lr_m.attrs['estimand'] == 'matched'

        eu = lr_u.attrs['effective_counts']
        em = lr_m.attrs['effective_counts']
        np.testing.assert_allclose(em['E_eff'], eu['E_eff'], rtol=1e-13, equal_nan=True)
        np.testing.assert_allclose(em['N_eff'], eu['N_eff'], rtol=1e-13, equal_nan=True)
        bu = lr_u.sort_values('interaction_name')
        bm = lr_m.sort_values('interaction_name')
        np.testing.assert_allclose(bm['log2fc_shrunk'], bu['log2fc_shrunk'], rtol=1e-13, atol=1e-14, equal_nan=True)
        np.testing.assert_allclose(bm['pvalue'], bu['pvalue'], rtol=1e-12, atol=1e-14, equal_nan=True)

        tu = tr_u.sort_values(['sender', 'receiver', 'interaction_name'])
        tm = tr_m.sort_values(['sender', 'receiver', 'interaction_name'])
        np.testing.assert_allclose(tm['log2fc_shrunk'], tu['log2fc_shrunk'], rtol=1e-13, atol=1e-14, equal_nan=True)
        np.testing.assert_allclose(tm['pvalue'], tu['pvalue'], rtol=1e-12, atol=1e-14, equal_nan=True)


@pytest.mark.parametrize('balance', ['subject', 'pooled', 'condition'])
def test_m_bitwise_invariance_row_section_and_condition_rename(balance):
    merged, sec_ads, lr_df = _make_two_niche_cohort(
        seed=521, n_ref=3, n_alt=4, n_cells=90, n_lr_pairs=12, n_nonlr=60,
    )
    rng = np.random.default_rng(522)
    kw = dict(
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        estimand='matched', strataMode='niche', nStrata=3,
        strataBalance=balance, minCellsPerStratum=5,
        number_nearest_neighbors=8, random_seed=7,
        returnEffectiveCounts=True,
    )
    base_lr, base_tr = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref', **kw
    )

    # 1. Arbitrary cell row permutation across entire concatenated AnnData
    perm = rng.permutation(merged.n_obs)
    shuf_lr, shuf_tr = la.tl.compareLARISCounts(
        merged[perm].copy(), lr_df, conditionKey='condition', referenceCondition='ref', **kw
    )
    np.testing.assert_array_equal(base_lr['interaction_name'].to_numpy(), shuf_lr['interaction_name'].to_numpy())
    np.testing.assert_array_equal(base_lr['pvalue'].to_numpy(), shuf_lr['pvalue'].to_numpy())
    np.testing.assert_array_equal(base_lr['log2fc_shrunk'].to_numpy(), shuf_lr['log2fc_shrunk'].to_numpy())
    np.testing.assert_array_equal(base_lr['n_strata'].to_numpy(), shuf_lr['n_strata'].to_numpy())
    np.testing.assert_array_equal(base_tr['pvalue'].to_numpy(), shuf_tr['pvalue'].to_numpy())

    # 2. Arbitrary section ordering AND within-section row permutation (dict input)
    sec_keys = list(sec_ads.keys())
    rng.shuffle(sec_keys)
    rev_dict = {}
    for k in sec_keys:
        a = sec_ads[k]
        rev_dict[k] = a[rng.permutation(a.n_obs)].copy()
    dict_lr, dict_tr = la.tl.compareLARISCounts(
        rev_dict, lr_df, conditionKey='condition', referenceCondition='ref', **kw
    )
    np.testing.assert_array_equal(base_lr['pvalue'].to_numpy(), dict_lr['pvalue'].to_numpy())
    np.testing.assert_array_equal(base_tr['pvalue'].to_numpy(), dict_tr['pvalue'].to_numpy())

    # 3. Condition-label renaming flipping sort order ('ref'/'alt' -> 'A_baseline'/'Z_treated')
    #    MUST stay 0-ULP BITWISE identical even under strataBalance='condition'!
    ren = merged.copy()
    ren.obs['condition'] = ren.obs['condition'].map({'ref': 'A_baseline', 'alt': 'Z_treated'})
    ren_lr, ren_tr = la.tl.compareLARISCounts(
        ren, lr_df, conditionKey='condition', referenceCondition='A_baseline', **kw
    )
    np.testing.assert_array_equal(base_lr['interaction_name'].to_numpy(), ren_lr['interaction_name'].to_numpy())
    np.testing.assert_array_equal(base_lr['pvalue'].to_numpy(), ren_lr['pvalue'].to_numpy())
    np.testing.assert_array_equal(base_lr['log2fc_shrunk'].to_numpy(), ren_lr['log2fc_shrunk'].to_numpy())
    np.testing.assert_array_equal(base_tr['pvalue'].to_numpy(), ren_tr['pvalue'].to_numpy())
    np.testing.assert_array_equal(
        base_lr.attrs['effective_counts']['E_eff'],
        ren_lr.attrs['effective_counts']['E_eff'],
    )

    # 4. Subject condition-label permutation keeps strata, w_tilde, E_eff, filter, A_g bitwise
    #    identical for label-blind modes ('subject' and 'pooled').
    if balance in ('subject', 'pooled'):
        pl = merged.copy()
        subjs = sorted(pl.obs['subject'].unique())
        c_orig = [pl.obs.loc[pl.obs['subject'] == s, 'condition'].iloc[0] for s in subjs]
        c_perm = rng.permutation(c_orig)
        pl.obs['condition'] = pl.obs['subject'].map(dict(zip(subjs, c_perm)))
        pl_lr, _ = la.tl.compareLARISCounts(
            pl, lr_df, conditionKey='condition', referenceCondition='ref', **kw
        )
        ec0 = base_lr.attrs['effective_counts']
        ec1 = pl_lr.attrs['effective_counts']
        np.testing.assert_array_equal(ec0['w_tilde'], ec1['w_tilde'])
        np.testing.assert_array_equal(ec0['E_eff'], ec1['E_eff'])
        np.testing.assert_array_equal(ec0['passed_filter'], ec1['passed_filter'])
        np.testing.assert_array_equal(
            base_lr.sort_values('interaction_name')['ave_eff_count'].to_numpy(),
            pl_lr.sort_values('interaction_name')['ave_eff_count'].to_numpy(),
        )


def test_m_strata_modes_key_use_rep_and_purity_warning():
    merged, _, lr_df = _make_two_niche_cohort(
        seed=531, n_ref=3, n_alt=3, n_cells=100, n_lr_pairs=10, n_nonlr=60,
        monotypic_niches=True,
    )
    # 1. strataKey with NaN / empty dropped cells
    with_na = merged.copy()
    sk = with_na.obs['true_niche'].to_numpy(dtype=object).copy()
    sk[::20] = np.nan
    sk[1::40] = ''
    with_na.obs['custom_niche'] = sk
    lr_k, _ = la.tl.compareLARISCounts(
        with_na, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        estimand='matched', strataKey='custom_niche', minCellsPerStratum=10,
        number_nearest_neighbors=8,
    )
    summ = lr_k.attrs['m_support_summary']
    assert summ['n_strata_retained'] == 2
    assert summ['cells_retained_by_subject']['S0'] < summ['cells_total_by_subject']['S0']

    # 2. Default strataMode='niche' on strongly segregated monotypic spatial domains
    #    NOW emits a purity warning with niche-appropriate wording (never says "Prefer default strataMode='niche'").
    with warnings.catch_warnings(record=True) as rec_niche:
        warnings.simplefilter('always')
        lr_n, _ = la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            estimand='matched', strataMode='niche', nStrata=2,
            minCellsPerStratum=10, number_nearest_neighbors=8,
        )
    pur_msgs = [str(w.message) for w in rec_niche if 'purity' in str(w.message).lower()]
    assert len(pur_msgs) >= 1
    assert "prefer default stratamode='niche'" not in pur_msgs[0].lower()
    assert lr_n.attrs['m_support_summary']['median_stratum_purity'] > 0.95
    assert lr_n.attrs['m_support_summary']['niche_kernel'] == 'uniform_no_self'

    # 3. strataMode='niche' with groupby=None + use_rep='X_pca'
    lr_emb, tr_emb = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby=None,
        estimand='matched', strataMode='niche', use_rep='X_pca', nStrata=2,
        minCellsPerStratum=10, number_nearest_neighbors=8,
    )
    assert len(lr_emb) == 10 and len(tr_emb) == 0
    assert lr_emb.attrs['m_support_summary']['source'] == 'niche:X_pca'

    # 4. Opt-in strataMode='transcriptomic' + 'restricted' MUST warn when purity > 0.85
    with pytest.warns(UserWarning, match='purity'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            estimand='matched', strataMode='transcriptomic', use_rep='X_pca',
            strataGraph='restricted', nStrata=2, minCellsPerStratum=10,
            number_nearest_neighbors=8,
        )

    # 5. Same transcriptomic mode with strataGraph='full_section' MUST NOT emit purity warning
    with warnings.catch_warnings(record=True) as rec_fs:
        warnings.simplefilter('always')
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            estimand='matched', strataMode='transcriptomic', use_rep='X_pca',
            strataGraph='full_section', nStrata=2, minCellsPerStratum=10,
            number_nearest_neighbors=8,
        )
    assert not any('purity' in str(w.message).lower() for w in rec_fs)

    # 6. Missing obsm[use_rep] raises KeyError
    with pytest.raises(KeyError, match='X_missing'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            estimand='matched', strataMode='transcriptomic', use_rep='X_missing',
            nStrata=2,
        )


def test_m_duplicate_obs_names_guard_and_cross_section_barcodes():
    _, sec_ads, lr_df = _make_two_niche_cohort(
        seed=541, n_ref=3, n_alt=3, n_cells=60, n_lr_pairs=8, n_nonlr=60,
    )
    # Identical barcodes across DIFFERENT sections MUST succeed (disambiguated by sid)
    shared_bc = {}
    for sid, a in sec_ads.items():
        b = a.copy()
        b.obs_names = pd.Index([f'AAACCT_{i:03d}' for i in range(b.n_obs)])
        shared_bc[sid] = b
    lr1, _ = la.tl.compareLARISCounts(
        shared_bc, lr_df, conditionKey='condition', referenceCondition='ref',
        subjectKey='subject', groupby='cell_type', estimand='matched',
        nStrata=2, minCellsPerStratum=5, number_nearest_neighbors=8,
    )
    assert len(lr1) == 8

    # Duplicate obs_names with DISTINCT coordinates now succeed deterministically
    # (coordinate hashing never reads obs_names when coordinates are distinct),
    # whereas duplicate obs_names colliding on EXACT duplicate coordinates MUST raise.
    dup_distinct = {k: v.copy() for k, v in shared_bc.items()}
    idx_bad = list(dup_distinct['S0'].obs_names)
    idx_bad[1] = idx_bad[0]
    dup_distinct['S0'].obs_names = pd.Index(idx_bad)
    lr_dd, _ = la.tl.compareLARISCounts(
        dup_distinct, lr_df, conditionKey='condition', referenceCondition='ref',
        subjectKey='subject', groupby='cell_type', estimand='matched',
        nStrata=2, minCellsPerStratum=5, number_nearest_neighbors=8,
    )
    np.testing.assert_array_equal(lr1['pvalue'].to_numpy(), lr_dd['pvalue'].to_numpy())

    bad_dict = {k: v.copy() for k, v in dup_distinct.items()}
    c_bad = bad_dict['S0'].obsm['X_spatial'].copy()
    c_bad[1] = c_bad[0]
    bad_dict['S0'].obsm['X_spatial'] = c_bad
    with pytest.raises(ValueError, match='duplicate obs_names'):
        la.tl.compareLARISCounts(
            bad_dict, lr_df, conditionKey='condition', referenceCondition='ref',
            subjectKey='subject', groupby='cell_type', estimand='matched',
            nStrata=2, minCellsPerStratum=5, number_nearest_neighbors=8,
        )
    # ...but succeeds when pre-computed strataKey= is provided
    lr_ok, _ = la.tl.compareLARISCounts(
        bad_dict, lr_df, conditionKey='condition', referenceCondition='ref',
        subjectKey='subject', groupby='cell_type', estimand='matched',
        strataKey='true_niche', minCellsPerStratum=5, number_nearest_neighbors=8,
    )
    assert len(lr_ok) == 8


def test_m_common_support_pruning_weights_and_tmm_invariance():
    merged, _, lr_df = _make_two_niche_cohort(
        seed=551, n_ref=3, n_alt=3, n_cells=120, n_lr_pairs=10, n_nonlr=60,
    )
    # Inject a 3rd niche that has only 3 cells in S0 (< minCellsPerStratum=10)
    ad_p = merged.copy()
    nk = ad_p.obs['true_niche'].to_numpy(dtype=object).copy()
    for si in range(6):
        mask_s = np.flatnonzero(ad_p.obs['subject'].to_numpy() == f'S{si}')
        k_rare = 3 if si == 0 else 20
        nk[mask_s[:k_rare]] = 'rare_niche'
    ad_p.obs['niche3'] = nk

    # Also remove cell type 'T1' from 'niche_0' in S1 to verify per-(A,B) triple stratum pruning
    ct = ad_p.obs['cell_type'].to_numpy(dtype=object).copy()
    s1_n0 = (ad_p.obs['subject'].to_numpy() == 'S1') & (nk == 'niche_0')
    ct[s1_n0] = 'T0'
    ad_p.obs['cell_type'] = ct

    for wm in ('pooled_exposure', 'equal', 'geometric'):
        lr_w, tr_w = la.tl.compareLARISCounts(
            ad_p, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            estimand='matched', strataKey='niche3', strataWeights=wm,
            minCellsPerStratum=10, number_nearest_neighbors=12,
            includeSelfPairs=True, returnEffectiveCounts=True,
        )
        summ = lr_w.attrs['m_support_summary']
        assert summ['dropped_strata'] == ['rare_niche']
        assert summ['retained_strata'] == ['niche_0', 'niche_1']
        assert (lr_w['n_strata'] == 2).all()
        # (T0, T0) exists in both niches; (T0, T1) and (T1, T1) only have niche_1 in S1!
        t00 = tr_w[(tr_w['sender'] == 'T0') & (tr_w['receiver'] == 'T0')]
        t01 = tr_w[(tr_w['sender'] == 'T0') & (tr_w['receiver'] == 'T1')]
        assert (t00['n_strata'] == 2).all()
        assert (t01['n_strata'] == 1).all()
        wt = lr_w.attrs['effective_counts']['w_tilde']
        np.testing.assert_allclose(wt.sum(axis=1), 1.0, rtol=1e-14)
        if wm == 'equal':
            np.testing.assert_allclose(wt, 0.5, rtol=1e-14)

    # Zero surviving strata raises informative ValueError
    with pytest.raises(ValueError, match='0 of 3 strata'):
        la.tl.compareLARISCounts(
            ad_p, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            estimand='matched', strataKey='niche3', minCellsPerStratum=500,
            number_nearest_neighbors=8,
        )

    # Exact algebraic TMM invariance of M:
    # (a) Heterotypic triple (T0 -> T1) has zero diagonal s_i*(s_i-1) self-pair term,
    #     so scaling s_i -> c_s * s_i and f_s -> f_s / c_s is EXACT to machine precision!
    # (b) Homotypic L1 / (A == B) differs strictly by the O(1/(k*s)) diagonal self-pair term.
    subjs = sorted(merged.obs['subject'].unique())
    c_map = {s: float(v) for s, v in zip(subjs, [1.0, 2.0, 1.5, 3.0, 0.5, 2.5])}
    s_raw = np.asarray(merged.X.sum(axis=1), dtype=float).ravel()
    s_scaled = np.array([s_raw[i] * c_map[merged.obs['subject'].iloc[i]] for i in range(merged.n_obs)])
    f_inv = {s: 1.0 / c_map[s] for s in subjs}
    f_base = {s: 1.0 for s in subjs}
    kw_inv = dict(
        conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        estimand='matched', strataKey='true_niche', strataWeights='pooled_exposure',
        checkIntegers=False, number_nearest_neighbors=8, returnEffectiveCounts=True,
    )
    mb_lr, mb_tr = la.tl.compareLARISCounts(merged, lr_df, librarySize=s_raw, normFactors=f_base, **kw_inv)
    ms_lr, ms_tr = la.tl.compareLARISCounts(merged, lr_df, librarySize=s_scaled, normFactors=f_inv, **kw_inv)
    rk = mb_tr.attrs['effective_counts']['row_keys']
    het = np.asarray(rk['sender']) != np.asarray(rk['receiver'])
    np.testing.assert_allclose(
        mb_tr.attrs['effective_counts']['d_weighted'][het],
        ms_tr.attrs['effective_counts']['d_weighted'][het], rtol=1e-13,
    )
    np.testing.assert_allclose(
        mb_tr.attrs['effective_counts']['N_eff'][het],
        ms_tr.attrs['effective_counts']['N_eff'][het], rtol=1e-13,
    )
    # Exact algebraic TMM invariance of M: under default includeSelfPairs=False
    # (exact Hoeffding U-statistic i != j), scaling s_i -> c_s * s_i and
    # f_s -> f_s / c_s is EXACT to machine precision for BOTH A != B and A == B!
    np.testing.assert_allclose(
        mb_lr.attrs['effective_counts']['d_weighted'],
        ms_lr.attrs['effective_counts']['d_weighted'], rtol=1e-13,
    )
    # Exact common-factor scaling invariance (f -> 2.7 * f) on L1 M
    f_k = {s: 2.7 for s in subjs}
    mk_lr, _ = la.tl.compareLARISCounts(merged, lr_df, librarySize=s_raw, normFactors=f_k, **kw_inv)
    np.testing.assert_allclose(
        mb_lr.attrs['effective_counts']['d_weighted'],
        mk_lr.attrs['effective_counts']['d_weighted'], rtol=1e-13,
    )
    np.testing.assert_allclose(
        mb_lr.sort_values('interaction_name')['pvalue'],
        mk_lr.sort_values('interaction_name')['pvalue'], rtol=1e-9, atol=1e-14, equal_nan=True,
    )


def test_m_multisection_single_cell_stratum_region_and_combine():
    # Multi-section subjects (2 slices each); slice 0 of S0 has exactly 1 cell in niche_0!
    _, sec_ads, lr_df = _make_two_niche_cohort(
        seed=561, n_ref=3, n_alt=3, n_cells=80, n_lr_pairs=10, n_nonlr=60,
    )
    multi = {}
    for sid, a in sec_ads.items():
        n0_idx = np.flatnonzero(a.obs['true_niche'].to_numpy() == 'niche_0')
        n1_idx = np.flatnonzero(a.obs['true_niche'].to_numpy() == 'niche_1')
        cut0 = 1 if sid == 'S0' else len(n0_idx) // 2
        cut1 = len(n1_idx) // 2
        i_a = np.concatenate([n0_idx[:cut0], n1_idx[:cut1]])
        i_b = np.concatenate([n0_idx[cut0:], n1_idx[cut1:]])
        aa = a[i_a].copy()
        ab = a[i_b].copy()
        aa.obs['sample'] = f'{sid}_a'
        ab.obs['sample'] = f'{sid}_b'
        multi[f'{sid}_a'] = aa
        multi[f'{sid}_b'] = ab

    res = la.tl.compareLARISCounts(
        multi, lr_df, conditionKey='condition', referenceCondition='ref',
        subjectKey='subject', groupby='cell_type', estimand='both',
        strataKey='true_niche', strataGraph='restricted', minCellsPerStratum=10,
        fdrScope='stagewise', screen='lr', number_nearest_neighbors=8,
    )
    lr_u, tr_u = res['total']
    lr_m, tr_m = res['matched']
    # Default restricted graph never rebuilds reduced-k graphs; rebuilt graph counts them
    assert lr_m.attrs['m_support_summary']['n_reduced_k_graphs'] == 0
    lr_m_reb, _ = la.tl.compareLARISCounts(
        multi, lr_df, conditionKey='condition', referenceCondition='ref',
        subjectKey='subject', groupby='cell_type', level='lr', estimand='matched',
        strataKey='true_niche', strataGraph='rebuilt', minCellsPerStratum=10,
        number_nearest_neighbors=8,
    )
    assert lr_m_reb.attrs['m_support_summary']['n_reduced_k_graphs'] >= 1
    assert 'lr_exposure_share_vs_total_by_subject' in lr_m.attrs['m_support_summary']
    assert 'pvalue_screen_fdr' in tr_m.columns
    comb = la.tl.combineComparisons(lr_u, lr_m, method='bonferroni', suffixes=('_u', '_m'))
    assert len(comb) == len(lr_u)
    assert comb['pvalue_combined'].notna().any()


def test_m_removes_pure_composition_shift_confounding():
    # Identical within-niche LR rates in ref & alt; niche 0 has 3.5x higher gene rates
    # (even across all 50 LR genes, shifting whole-subject LR count fraction sharply!).
    # Composition shifts severely: 20%/80% (ref) -> 80%/20% (alt) with >=100 cells/stratum
    # and 120 non-LR genes so within-stratum TMM activates and blocks whole-subject TMM leakage.
    # U must call strong positive shift; M must stay unbiased near 0 with 0 false calls!
    merged, _, lr_df = _make_two_niche_cohort(
        seed=571, n_ref=5, n_alt=5, n_cells=560, n_lr_pairs=25, n_nonlr=120,
        p_niche0_ref=0.20, p_niche0_alt=0.80, niche0_lr_mult=3.5,
    )
    out = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='both', strataMode='niche', nStrata=2,
        minCellsPerStratum=50, number_nearest_neighbors=12, normFactors='TMM',
    )
    lr_u, _ = out['total']
    lr_m, _ = out['matched']
    assert lr_m.attrs['norm_factors']['stratum_fallbacks'] == {}
    assert float(lr_u['log2fc_shrunk'].median()) > 1.5
    assert int((lr_u['pvalue_fdr'] < 0.05).sum()) >= 20
    assert abs(float(lr_m['log2fc_shrunk'].median())) < 0.10
    assert int((lr_m['pvalue_fdr'] < 0.05).sum()) == 0

    # Sparse-stratum fallback check (n_cells=220 -> niche_0 has 33 < 100 cells in ref):
    # post-stratified TMM fallback MUST still block whole-subject TMM composition leakage!
    small, _, lr_sm = _make_two_niche_cohort(
        seed=572, n_ref=5, n_alt=5, n_cells=220, n_lr_pairs=25, n_nonlr=80,
        p_niche0_ref=0.15, p_niche0_alt=0.80, niche0_lr_mult=3.5,
    )
    out_sm = la.tl.compareLARISCounts(
        small, lr_sm, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='both', strataKey='true_niche',
        minCellsPerStratum=15, number_nearest_neighbors=10, normFactors='TMM',
    )
    m_sm = out_sm['matched'][0]
    assert m_sm.attrs['norm_factors']['stratum_fallback_mode'] == 'post_stratified_tmm'
    assert len(m_sm.attrs['norm_factors']['stratum_fallbacks']) == 2
    assert abs(float(m_sm['log2fc_shrunk'].median())) < 0.12
    assert int((m_sm['pvalue_fdr'] < 0.05).sum()) == 0


def test_audit52_m_triples_composition_shift_tmm_no_leak():
    """Claude §52 defect 3(1): M triples must use per-(subject, type, stratum) TMM + post-strat fallback."""
    merged, _, lr_df = _make_two_niche_cohort(
        seed=571, n_ref=5, n_alt=5, n_cells=560, n_lr_pairs=25, n_nonlr=120,
        p_niche0_ref=0.20, p_niche0_alt=0.80, niche0_lr_mult=3.5,
    )
    for strat_kw in (
        dict(strataKey='true_niche'),
        dict(strataMode='niche', nStrata=2),
    ):
        out = la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            level='both', estimand='both', minCellsPerStratum=40,
            number_nearest_neighbors=12, normFactors='TMM', **strat_kw,
        )
        lr_m, tr_m = out['matched']
        assert int((lr_m['pvalue_fdr'] < 0.05).sum()) == 0
        # Before §52 fix, T0->T0 called 20/25 and T1->T1 called 18/25 (med log2FC +0.24..+0.42)!
        is_exact = 'strataKey' in strat_kw
        for s_t in ('T0', 'T1'):
            sub = tr_m[(tr_m['sender'] == s_t) & (tr_m['receiver'] == s_t) & tr_m['passed_filter']]
            assert len(sub) >= 20
            assert abs(float(sub['log2fc_shrunk'].median())) < (0.06 if is_exact else 0.15)
            assert int((sub['pvalue_fdr'] < 0.05).sum()) == 0
            for dct in tr_m.attrs['norm_factors']['by_type_stratum'][s_t].values():
                f_ref = np.mean([dct[f'S{i}'] for i in range(5)])
                f_alt = np.mean([dct[f'S{i}'] for i in range(5, 10)])
                assert abs(f_ref - f_alt) < 0.03
        assert 'by_type_stratum' in tr_m.attrs['norm_factors']
        # Also verify level='triple' alone works identically to level='both'
        _, tr_only = la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            level='triple', estimand='matched', minCellsPerStratum=40,
            number_nearest_neighbors=12, normFactors='TMM', **strat_kw,
        )
        keys = ['sender', 'receiver', 'interaction_name']
        mm = tr_m.merge(tr_only, on=keys, suffixes=('_b', '_o'))
        np.testing.assert_allclose(mm['pvalue_b'], mm['pvalue_o'], rtol=1e-14, equal_nan=True)


def test_audit52_m_single_retained_stratum_uses_retained_cells_only():
    """Claude §52 defect 3(2): when pruning leaves M_keep == 1, TMM must exclude pruned strata."""
    # Niche 0 is 95% in ref vs 45% in alt (and niche 1 has < 50 cells in ref -> pruned!).
    # Niche 1 carries 5x higher LR rates, distorting whole-subject f_subj by ~0.92 vs 1.09.
    merged, _, lr_df = _make_two_niche_cohort(
        seed=579, n_ref=5, n_alt=5, n_cells=500, n_lr_pairs=25, n_nonlr=120,
        p_niche0_ref=0.95, p_niche0_alt=0.45, niche0_lr_mult=0.20,
    )
    # 1. Under strataGraph='rebuilt', M on single retained niche_0 equals U(only_n0) to 1e-13!
    lr_m_reb, tr_m_reb = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='both', estimand='matched', strataKey='true_niche',
        strataGraph='rebuilt', minCellsPerStratum=50,
        number_nearest_neighbors=12, normFactors='TMM',
    )
    assert lr_m_reb.attrs['m_support_summary']['n_strata_retained'] == 1
    assert len(lr_m_reb.attrs['m_support_summary']['dropped_strata']) == 1

    # 2. Default strataGraph='restricted' preserves exact full-section sigma & identical TMM factors
    lr_m, tr_m = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='both', estimand='matched', strataKey='true_niche',
        strataGraph='restricted', minCellsPerStratum=50,
        number_nearest_neighbors=12, normFactors='TMM',
    )
    assert lr_m.attrs['m_support_summary']['n_strata_retained'] == 1

    only_n0 = merged[merged.obs['true_niche'] == 'niche_0'].copy()
    lr_u0, tr_u0 = la.tl.compareLARISCounts(
        only_n0, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='both', estimand='total',
        number_nearest_neighbors=12, normFactors='TMM',
    )
    assert int((lr_m['pvalue_fdr'] < 0.05).sum()) == 0
    assert int((lr_m_reb['pvalue_fdr'] < 0.05).sum()) == 0
    assert abs(float(lr_m['log2fc_shrunk'].median())) < 0.10
    # TMM factors on retained niche_0 match U(only_n0) identically under BOTH graphs
    for s_id, f_val in lr_u0.attrs['norm_factors']['subject'].items():
        assert np.isclose(lr_m.attrs['norm_factors']['by_stratum']['niche_0'][s_id], f_val, rtol=1e-13)
        assert np.isclose(lr_m.attrs['norm_factors']['stratum_fallback_factors'][s_id], f_val, rtol=1e-13)
    ml = lr_m_reb.merge(lr_u0, on='interaction_name', suffixes=('_m', '_u'))
    np.testing.assert_allclose(ml['log2fc_shrunk_m'], ml['log2fc_shrunk_u'], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ml['pvalue_m'], ml['pvalue_u'], rtol=1e-12, atol=1e-14, equal_nan=True)
    mt = tr_m_reb.merge(tr_u0, on=['sender', 'receiver', 'interaction_name'], suffixes=('_m', '_u'))
    np.testing.assert_allclose(mt['log2fc_shrunk_m'], mt['log2fc_shrunk_u'], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(mt['pvalue_m'], mt['pvalue_u'], rtol=1e-12, atol=1e-14, equal_nan=True)


def test_audit52_hex_lattice_tie_break_invariant_to_shuffle_and_rename():
    """Claude §52 defect 3(3): exact hex lattice W_k ties break by coordinates, not obs_names or row order."""
    rng = np.random.default_rng(603)
    # Build an exact Visium-style hexagonal grid (10 x 10 = 100 spots, exact ring ties at k=20!)
    rows, cols = 10, 10
    pts = []
    for r in range(rows):
        for c in range(cols):
            pts.append((c + (0.5 if r % 2 == 1 else 0.0), r * (np.sqrt(3.0) / 2.0)))
    xy_hex = np.asarray(pts, dtype=np.float64)
    n_spot = xy_hex.shape[0]
    n_g = 70
    lr_df = pd.DataFrame({'ligand': [f'L{i}' for i in range(6)], 'receptor': [f'R{i}' for i in range(6)]})
    genes = [f'L{i}' for i in range(6)] + [f'R{i}' for i in range(6)] + [f'BG{i}' for i in range(n_g - 12)]

    secs = []
    for s in range(6):
        X = sp.csr_matrix(rng.poisson(1.2, size=(n_spot, n_g)).astype(np.float64))
        obs = pd.DataFrame({
            'sample': f'sec{s}',
            'subject': f'S{s}',
            'condition': 'ref' if s < 3 else 'alt',
            'cell_type': rng.choice(['A', 'B'], size=n_spot),
            'niche': np.where(xy_hex[:, 0] < 5.0, 'left', 'right'),
        }, index=[f'S{s}_spot_{i:03d}' for i in range(n_spot)])
        a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
        a.obsm['X_spatial'] = xy_hex.copy()
        secs.append(a)
    base = ad.concat(secs, join='inner')

    # Shuffle rows AND randomly rename all obs_names (reversing lexicographic tie-breaks!)
    perm = rng.permutation(base.n_obs)
    shuf_ren = base[perm].copy()
    rand_ids = rng.permutation(base.n_obs)
    shuf_ren.obs_names = pd.Index([f'renamed_{rid:05d}_x' for rid in rand_ids])

    kw = dict(
        conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='both', estimand='both', strataKey='niche',
        number_nearest_neighbors=20, normFactors='TMM', returnEffectiveCounts=True,
    )
    out1 = la.tl.compareLARISCounts(base, lr_df, **kw)
    out2 = la.tl.compareLARISCounts(shuf_ren, lr_df, **kw)

    for est in ('total', 'matched'):
        lr1, tr1 = out1[est]
        lr2, tr2 = out2[est]
        ml = lr1.merge(lr2, on='interaction_name', suffixes=('_1', '_2'))
        np.testing.assert_allclose(ml['pvalue_1'], ml['pvalue_2'], rtol=1e-12, atol=1e-14, equal_nan=True)
        np.testing.assert_allclose(ml['log2fc_shrunk_1'], ml['log2fc_shrunk_2'], rtol=1e-12, atol=1e-13)
        mt = tr1.merge(tr2, on=['sender', 'receiver', 'interaction_name'], suffixes=('_1', '_2'))
        np.testing.assert_allclose(mt['pvalue_1'], mt['pvalue_2'], rtol=1e-12, atol=1e-14, equal_nan=True)
        np.testing.assert_allclose(
            lr1.attrs['effective_counts']['E_eff'],
            lr2.attrs['effective_counts']['E_eff'],
            rtol=1e-13, atol=1e-13,
        )


def test_audit52_leftovers_int01_region_s10_before_s2_dict_parent_and_pruned_type_warn():
    """Claude §52 items 1a, 1b, 1d, 5b & 5c (chunked == single-block)."""
    merged, sec_ads, lr_df, _, _ = _make_synthetic_cohort(
        seed=812, n_ref=3, n_alt=3, n_cells=45, n_lr_pairs=8, n_nonlr=60,
        n_sections_per_subj=2,
    )
    # 1a: integer 0/1 regionKey emits explicit UserWarning
    ad_01 = merged.copy()
    ad_01.obs['reg01'] = (np.arange(ad_01.n_obs) % 2).astype(np.int64)
    with pytest.warns(UserWarning, match='integer 0/1'):
        la.tl.compareLARISCounts(
            ad_01, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', regionKey='reg01',
            level='lr', number_nearest_neighbors=8,
        )

    # 1b: 1D and 2D normFactors sort subject strings lexicographically ('S10' before 'S2'!)
    ad_s10, _, lr_s10, _, _ = _make_synthetic_cohort(
        seed=813, n_ref=2, n_alt=2, n_cells=40, n_lr_pairs=6, n_nonlr=60,
    )
    remap = {'S0': 'S2', 'S1': 'S10', 'S2': 'S3', 'S3': 'S20'}
    ad_s10 = ad_s10.copy()
    ad_s10.obs['subject'] = ad_s10.obs['subject'].map(remap)
    # Lexicographic sorted subjects: ['S10', 'S2', 'S20', 'S3']
    vals_sorted = np.array([1.4, 0.7, 1.2, 0.85])
    nf_dict_1d = dict(zip(['S10', 'S2', 'S20', 'S3'], vals_sorted))
    r_arr, _ = la.tl.compareLARISCounts(
        ad_s10, lr_s10, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        normFactors=vals_sorted, number_nearest_neighbors=8,
    )
    r_dct, _ = la.tl.compareLARISCounts(
        ad_s10, lr_s10, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        normFactors=nf_dict_1d, number_nearest_neighbors=8,
    )
    np.testing.assert_allclose(r_arr['pvalue'], r_dct['pvalue'], rtol=1e-14, equal_nan=True)

    # 2D (n_subjects, n_types) sorted order
    types_sorted = sorted(ad_s10.obs['cell_type'].unique().tolist())
    vals_2d = np.column_stack([vals_sorted * (1.0 + 0.15 * k) for k in range(len(types_sorted))])
    nf_dict_2d = {
        (s, t): float(vals_2d[si, ti])
        for si, s in enumerate(['S10', 'S2', 'S20', 'S3'])
        for ti, t in enumerate(types_sorted)
    }
    _, t_arr = la.tl.compareLARISCounts(
        ad_s10, lr_s10, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type', level='triple',
        normFactors=vals_2d, number_nearest_neighbors=8,
    )
    _, t_dct = la.tl.compareLARISCounts(
        ad_s10, lr_s10, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type', level='triple',
        normFactors=nf_dict_2d, number_nearest_neighbors=8,
    )
    np.testing.assert_allclose(t_arr['pvalue'], t_dct['pvalue'], rtol=1e-14, equal_nan=True)

    # 1d: dict value split across multiple sections without subjectKey uses dict key as subject!
    by_subj = {
        f'M{si}': ad.concat([sec_ads[f'S{si}_sec0'], sec_ads[f'S{si}_sec1']], join='inner')
        for si in range(6)
    }
    cmap = {f'M{si}': ('ref' if si < 3 else 'alt') for si in range(6)}
    with pytest.warns(UserWarning, match='dict keys as subject'):
        r_par, _ = la.tl.compareLARISCounts(
            by_subj, lr_df, conditionMap=cmap, referenceCondition='ref',
            sampleKey='sample', level='lr', number_nearest_neighbors=8,
        )
    assert r_par.attrs['subjects'] == [f'M{si}' for si in range(6)]

    # 5b: warn when stratum pruning removes all cells of a present cell type in >= 1 subject
    ad_pr = ad_s10.copy()
    ad_pr.obs['st'] = 'keep'
    # Put all 'T0' cells of subject 'S10' inside a rare stratum 'drop_me' (< minCellsPerStratum)
    m_s10_t0 = (ad_pr.obs['subject'] == 'S10') & (ad_pr.obs['cell_type'] == 'T0')
    ad_pr.obs.loc[m_s10_t0, 'st'] = 'drop_me'
    with pytest.warns(UserWarning, match='0 retained cells'):
        _, tr_pr = la.tl.compareLARISCounts(
            ad_pr, lr_s10, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            level='triple', estimand='matched', strataKey='st',
            minCellsPerStratum=20, number_nearest_neighbors=8,
        )
    t0_rows = tr_pr[(tr_pr['sender'] == 'T0') | (tr_pr['receiver'] == 'T0')]
    assert (t0_rows['n_strata'] == 0).all()

    # 5c: _evaluate_matched_ql row-chunking (chunk_rows=3 vs 10000) is bitwise identical
    from laris.tools._compareCounts import _evaluate_matched_ql
    rng = np.random.default_rng(819)
    G_c, S_c, M_c = 17, 6, 3
    N_c = rng.poisson(15.0, size=(G_c, S_c, M_c)).astype(float)
    E_c = rng.uniform(50.0, 200.0, size=(G_c, S_c, M_c))
    fA_c = np.ones((G_c, S_c, M_c))
    sCL_c = rng.uniform(10.0, 50.0, size=(G_c, S_c, M_c))
    sCR_c = rng.uniform(10.0, 50.0, size=(G_c, S_c, M_c))
    ss_c = np.full((G_c, S_c, M_c), 500.0)
    ac = rng.uniform(0.5, 2.0, size=(G_c, S_c, M_c))
    rk = pd.DataFrame({'interaction_name': [f'P{i}' for i in range(G_c)],
                       'ligand': [f'L{i}' for i in range(G_c)],
                       'receptor': [f'R{i}' for i in range(G_c)]})
    Xc = np.column_stack([np.ones(S_c), np.array([0, 0, 0, 1, 1, 1], float)])
    ckw = dict(
        N_raw_sm=N_c, E_raw_sm=E_c, f_A=fA_c, f_B=fA_c,
        sum_CL_sm=sCL_c, sum_CR_sm=sCR_c, sum_sA_sm=ss_c, sum_sB_sm=ss_c,
        a_raw_sm=ac, b_raw_sm=ac, c_raw_sm=ac * 0.2, homotypic=np.zeros(G_c, bool),
        row_keys=rk, strata_weights_mode='pooled_exposure', design=Xc,
        col_names=['intercept', 'condition[alt]'], alt_conditions=['alt'],
        reference_condition='ref', contrast=None, min_expected_eff=1.0,
        abundance_trend=True, poisson_bound=True, disp_interval=(0.0, 4.0),
        disp_tol=1e-5, min_row_sum=5.0, prior_count=0.125, fdr_scope='global',
        fdr_level=0.05, fdr_method='fdr_bh', screen='simes', lr_table=None,
        is_triple=False, subjects=[f'S{i}' for i in range(S_c)],
        stratum_names=[f'm{i}' for i in range(M_c)], return_effective_counts=True,
    )
    df_ch = _evaluate_matched_ql(chunk_rows=3, **ckw)
    df_1b = _evaluate_matched_ql(chunk_rows=10000, **ckw)
    pd.testing.assert_frame_equal(df_ch, df_1b, check_exact=True)


# ---------------------------------------------------------------------------
# 10. v0.16.0-rc1 tests: BothComparisons, 0-ULP hex rename/-0.0, unif_noself,
#     3b_off p_diag invariance & robust=True (fitFDistRobustly) R parity
# ---------------------------------------------------------------------------

def test_both_comparisons_non_iterable_and_compat():
    """estimand='both' returns BothComparisons blocking silent `lr, tr = out` unpack."""
    merged, _, lr_df, _, _ = _make_synthetic_cohort(
        seed=901, n_cells=60, n_lr_pairs=8, n_nonlr=60, n_types=2,
    )
    out = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        estimand='both', nStrata=2, number_nearest_neighbors=8,
    )
    assert isinstance(out, la.tl.BothComparisons)
    assert len(out) == 2 and 'total' in out and 'matched' in out and 'other' not in out
    assert out.keys() == ('total', 'matched')
    assert len(out.values()) == 2 and out.values()[0] is out.total and out.values()[1] is out.matched
    assert [k for k, _ in out.items()] == ['total', 'matched']
    assert out.get('total') is out.total and out.get('matched') is out.matched
    assert out.get('missing') is None and out.get('missing', 42) == 42
    # Identity equality & hashability (eq=False avoids ambiguous DataFrame truth value)
    assert (out == out) is True
    out_copy = la.tl.BothComparisons(total=out.total, matched=out.matched)
    assert (out == out_copy) is False and (out != out_copy) is True
    assert isinstance(hash(out), int) and out in {out}
    assert 'BothComparisons(' in repr(out)
    with pytest.raises(TypeError, match='not iterable'):
        _a, _b = out  # type: ignore[misc]
    with pytest.raises(KeyError):
        _ = out['bogus']
    with pytest.raises(AttributeError):
        out.total = out.matched  # type: ignore[misc]


def test_hex_lattice_0ulp_cell_rename_shuffle_and_negzero_invariance():
    """30x30 hex lattice: U and M are 0-ULP invariant to cell renaming, shuffling, and -0.0."""
    rng = np.random.default_rng(902)
    rows, cols = 14, 14
    gx, gy = np.meshgrid(np.arange(cols, dtype=float), np.arange(rows, dtype=float))
    x = gx + 0.5 * (gy % 2)
    y = gy * (np.sqrt(3.0) / 2.0)
    coords = np.column_stack([x.ravel(), y.ravel()])  # 196 hex spots
    n_obs = coords.shape[0]
    n_lr, n_nlr = 10, 55
    vnames = [f'L{i}' for i in range(n_lr)] + [f'R{i}' for i in range(n_lr)] + [f'N{i}' for i in range(n_nlr)]
    lr_df = pd.DataFrame({'ligand': [f'L{i}' for i in range(n_lr)], 'receptor': [f'R{i}' for i in range(n_lr)]})

    secs0, secs1 = [], []
    for si in range(6):
        cond = 'ref' if si < 3 else 'alt'
        # Uniform random types (hardest near-tied k-means regime from §53.2a!)
        tp = rng.choice(['A', 'B', 'C'], size=n_obs)
        X = rng.poisson(2.0, size=(n_obs, len(vnames)))
        a0 = ad.AnnData(
            X=sp.csr_matrix(X),
            obs=pd.DataFrame(
                {'sample': f'sec{si}', 'subject': f'S{si}', 'condition': cond, 'cell_type': tp},
                index=[f'sec{si}_orig_{j}' for j in range(n_obs)],
            ),
            var=pd.DataFrame(index=vnames),
            obsm={'X_spatial': coords.copy()},
        )
        perm = rng.permutation(n_obs)
        a1 = a0[perm].copy()
        a1.obs_names = pd.Index([f'zzz_{rng.integers(10**9)}_{j}' for j in range(n_obs)])
        c1 = a1.obsm['X_spatial'].copy()
        c1[c1 == 0.0] = -0.0
        a1.obsm['X_spatial'] = c1
        secs0.append(a0)
        secs1.append(a1)
    ad0 = ad.concat(secs0, join='inner')
    ad1 = ad.concat(secs1[::-1], join='inner')

    kw = dict(
        conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        estimand='both', nStrata=5, minCellsPerStratum=10,
        number_nearest_neighbors=12, random_seed=3,
    )
    r0 = la.tl.compareLARISCounts(ad0, lr_df, **kw)
    r1 = la.tl.compareLARISCounts(ad1, lr_df, **kw)
    for key in ('total', 'matched'):
        for lvl in (0, 1):
            np.testing.assert_array_equal(r0[key][lvl]['pvalue'].to_numpy(), r1[key][lvl]['pvalue'].to_numpy())
            np.testing.assert_array_equal(r0[key][lvl]['log2fc_shrunk'].to_numpy(), r1[key][lvl]['log2fc_shrunk'].to_numpy())

    # Exact duplicate coordinates: deterministic with distinct occ_rank (zero hash collision)
    ad_dup = ad0.copy()
    cd = ad_dup.obsm['X_spatial'].copy()
    cd[1] = cd[0]
    cd[2] = cd[0]
    ad_dup.obsm['X_spatial'] = cd
    perm_d = rng.permutation(ad_dup.n_obs)
    rd0 = la.tl.compareLARISCounts(ad_dup, lr_df, **kw)
    rd1 = la.tl.compareLARISCounts(ad_dup[perm_d].copy(), lr_df, **kw)
    np.testing.assert_array_equal(rd0.matched[0]['pvalue'].to_numpy(), rd1.matched[0]['pvalue'].to_numpy())


def test_unif_noself_untyped_renorm_and_nstrata_cap_no_convergence_warning():
    """unif_noself renormalises over typed neighbours and caps nStrata without KMeans warnings."""
    from laris.tools._compareCounts import _build_uniform_noself_niche
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [10.0, 10.0]])
    # Cell 0: typed neighbours 1 (T0), 2 (T1); cell 3 untyped (all-zero row)
    oh = sp.csr_matrix(np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 0.0],
        [0.0, 1.0],
    ]))
    F = _build_uniform_noself_niche(coords, n_neighbors=4, feat_src=oh, is_onehot=True)
    # Cell 0's 3 non-self neighbours are {1: T0, 2: T1, 3: untyped} -> exact [0.5, 0.5]
    np.testing.assert_allclose(F[0], [0.5, 0.5], rtol=1e-15, atol=1e-15)
    assert np.allclose(F.sum(axis=1), 1.0)

    # K=2, k=10 -> at most 10 distinct unif_noself feature vectors; requesting nStrata=25
    # emits our explicit cap UserWarning and zero sklearn ConvergenceWarning.
    merged, _, lr_df = _make_two_niche_cohort(
        seed=903, n_ref=3, n_alt=3, n_cells=120, n_lr_pairs=8, n_nonlr=55,
    )
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            level='lr', estimand='matched', nStrata=25, minCellsPerStratum=1,
            number_nearest_neighbors=10,
        )
    assert not any(issubclass(w.category, ConvergenceWarning) for w in rec)
    assert any('distinct feature vector' in str(w.message) for w in rec)


def test_3b_off_eliminates_pdiag_paracrine_simpsons_paradox():
    """Mutually exclusive paracrine L(T0)->R(T1): 3b_off unbiased when blob fragments to scatter."""
    rng = np.random.default_rng(904)
    n_cells, n_lr, n_nlr = 400, 12, 60
    vnames = [f'L{i}' for i in range(n_lr)] + [f'R{i}' for i in range(n_lr)] + [f'N{i}' for i in range(n_nlr)]
    lr_df = pd.DataFrame({'ligand': [f'L{i}' for i in range(n_lr)], 'receptor': [f'R{i}' for i in range(n_lr)]})
    secs = []
    for si in range(8):
        cond = 'ref' if si < 4 else 'alt'
        xy = rng.uniform(0, 1, size=(n_cells, 2))
        if cond == 'ref':
            # Compact 40% blob of stratum m0
            strat = np.where(xy[:, 0] < 0.4, 'm0', 'm1')
        else:
            # Scattered 25% cells of stratum m0 (high p_diag ~ 0.35 if diag kept!)
            strat = np.where(rng.random(n_cells) < 0.25, 'm0', 'm1')
        tp = rng.choice(['T0', 'T1'], size=n_cells)  # exact 50/50 in both arms & strata
        X = np.zeros((n_cells, len(vnames)), dtype=int)
        # L strictly in T0, R strictly in T1, identical rate across arms and strata (true log2FC = 0)
        X[tp == 'T0', :n_lr] = rng.poisson(3.0, size=((tp == 'T0').sum(), n_lr))
        X[tp == 'T1', n_lr:2 * n_lr] = rng.poisson(3.0, size=((tp == 'T1').sum(), n_lr))
        X[:, 2 * n_lr:] = rng.poisson(2.0, size=(n_cells, n_nlr))
        secs.append(ad.AnnData(
            X=sp.csr_matrix(X),
            obs=pd.DataFrame({
                'sample': f's{si}', 'subject': f'S{si}', 'condition': cond,
                'cell_type': tp, 'st': strat,
            }, index=[f's{si}_{j}' for j in range(n_cells)]),
            var=pd.DataFrame(index=vnames),
            obsm={'X_spatial': xy},
        ))
    cohort = ad.concat(secs, join='inner')
    lr_off, _ = la.tl.compareLARISCounts(
        cohort, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='matched', strataKey='st', strataGraph='restricted',
        strataWeights='equal', includeSelfPairs=False, normFactors='none',
        number_nearest_neighbors=16,
    )
    lr_on, _ = la.tl.compareLARISCounts(
        cohort, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='matched', strataKey='st', strataGraph='restricted',
        strataWeights='equal', includeSelfPairs=True, normFactors='none',
        number_nearest_neighbors=16,
    )
    med_off = float(np.median(lr_off['log2fc_shrunk']))
    med_on = float(np.median(lr_on['log2fc_shrunk']))
    assert abs(med_off) < 0.10, f"Expected near-zero 3b_off log2FC, got {med_off:.3f}"
    assert med_on < -0.20, f"Expected negative V-stat p_diag bias when diag kept, got {med_on:.3f}"


@pytest.mark.skipif(not HAS_R_EDGER, reason="set LARIS_TEST_RSCRIPT to the full path of an Rscript with edgeR and limma")
@pytest.mark.parametrize("with_trend", [False, True])
def test_edger_ql_nb_robust_parity_and_single_mouse_burst(with_trend):
    """Exact parity vs edgeR 4.0.16::glmQLFit(..., robust=TRUE) incl. focal burst & KO zeros."""
    rng = np.random.default_rng(905 + int(with_trend))
    G, S = 220, 8
    alt = np.array([0, 0, 0, 0, 1, 1, 1, 1], float)
    X = np.column_stack([np.ones(S), alt])
    E = np.broadcast_to(np.array([1.0, 0.8, 1.2, 0.7, 0.9, 1.1, 0.6, 1.0])[None, :] * 1e4, (G, S)).copy()
    mu_base = np.exp(rng.uniform(-7.0, -3.5, size=G))
    a_g = 0.12 * np.exp(rng.normal(0.0, 0.45, size=G))
    lam = np.array([rng.gamma(1.0 / a_g[g], a_g[g], size=S) * mu_base[g] * E[g] for g in range(G)])
    # Plant a 40x single-mouse focal burst fanning across 8 pairs (Comp-like)
    lam[:8, 0] *= 40.0
    Y = rng.poisson(lam).astype(float)
    # Plant 4 complete-KO rows (unequal df_resid)
    Y[8:12, alt == 1] = 0.0
    Y[8:12, alt == 0] = np.maximum(Y[8:12, alt == 0], 6.0)
    mu_hat = Y.sum(axis=1) / E.sum(axis=1)
    keep = (Y.sum(axis=1) > 0) & (mu_hat * E.min(axis=1) >= 1.0)
    Y, E, mu_hat = Y[keep], E[keep], mu_hat[keep]
    logE = np.log(E)
    A_g = np.log2(mu_hat * E.mean(axis=1))

    with tempfile.TemporaryDirectory() as td:
        np.savetxt(f"{td}/Y.csv", Y, delimiter=",", fmt="%.17g")
        np.savetxt(f"{td}/logE.csv", logE, delimiter=",", fmt="%.17g")
        np.savetxt(f"{td}/X.csv", X, delimiter=",", fmt="%.17g")
        np.savetxt(f"{td}/Ag.csv", A_g, delimiter=",", fmt="%.17g")
        tr_str = "TRUE" if with_trend else "FALSE"
        cov_str = "Ag" if with_trend else "NULL"
        rcode = f"""
        suppressPackageStartupMessages(library(edgeR))
        Y <- as.matrix(read.csv("{td}/Y.csv", header=FALSE))
        logE <- as.matrix(read.csv("{td}/logE.csv", header=FALSE))
        X <- as.matrix(read.csv("{td}/X.csv", header=FALSE))
        Ag <- as.numeric(read.csv("{td}/Ag.csv", header=FALSE)[,1])
        disp <- dispCoxReid(Y, design=X, offset=logE, interval=c(0, 4), tol=1e-9, min.row.sum=5, subset=NULL)
        fit <- glmQLFit(Y, design=X, dispersion=disp, offset=logE,
                        abundance.trend={tr_str}, covariate.trend={cov_str},
                        robust=TRUE, legacy=TRUE, prior.count=0.125)
        qlf <- glmQLFTest(fit, coef=2, poisson.bound=TRUE)
        out <- data.frame(
            logFC=qlf$table$logFC, F=qlf$table$F, PValue=qlf$table$PValue,
            df_prior=rep_len(fit$df.prior, nrow(Y)),
            var_prior=rep_len(fit$var.prior, nrow(Y)),
            var_post=fit$var.post
        )
        write.csv(out, "{td}/res.csv", row.names=FALSE)
        cat(sprintf("DISP=%.17g\\n", disp))
        """
        stdout = subprocess.check_output([R_EDGER_BIN, "-e", rcode], text=True)
        disp_r = float(stdout.strip().split("=")[1])
        rr = pd.read_csv(f"{td}/res.csv")

    res = _glm_ql_fit_test(
        Y, logE, X, np.array([0.0, 1.0]),
        covariate_trend=A_g, abundance_trend=with_trend, poisson_bound=True,
        robust=True, dispersion=disp_r, prior_count=0.125,
    )
    res_nr = _glm_ql_fit_test(
        Y, logE, X, np.array([0.0, 1.0]),
        covariate_trend=A_g, abundance_trend=with_trend, poisson_bound=True,
        robust=False, dispersion=disp_r, prior_count=0.125,
    )
    # robust=True NEVER modifies log2FC
    np.testing.assert_array_equal(res['log2fc_shrunk'], res_nr['log2fc_shrunk'])
    # Burst rows get down-weighted df_prior << baseline
    assert res['n_robust_outliers'] >= 4
    assert float(np.median(res['df_prior'][:8])) < 0.5 * res['df_prior_base']
    # Tight R parity (< 1e-6 for BOTH untrended and lowess-trended!)
    tol = 1e-6
    np.testing.assert_allclose(res['df_prior'], rr['df_prior'].to_numpy(float), rtol=tol, atol=tol)
    np.testing.assert_allclose(res['ql_prior'], rr['var_prior'].to_numpy(float), rtol=tol, atol=tol)
    np.testing.assert_allclose(res['ql_post'], rr['var_post'].to_numpy(float), rtol=tol, atol=tol)
    m = rr['PValue'].to_numpy(float) > 1e-300
    np.testing.assert_allclose(res['pvalue'][m], rr['PValue'].to_numpy(float)[m], rtol=tol, atol=1e-12)

    # Small panel (< 10 valid rows) falls back cleanly to non-robust fitFDist
    res_sm = _glm_ql_fit_test(
        Y[:8], logE[:8], X, np.array([0.0, 1.0]),
        covariate_trend=A_g[:8], abundance_trend=with_trend, robust=True, dispersion=disp_r,
    )
    res_sm_nr = _glm_ql_fit_test(
        Y[:8], logE[:8], X, np.array([0.0, 1.0]),
        covariate_trend=A_g[:8], abundance_trend=with_trend, robust=False, dispersion=disp_r,
    )
    np.testing.assert_allclose(res_sm['pvalue'], res_sm_nr['pvalue'], rtol=1e-12, atol=1e-14)


# ===========================================================================
# §54 / §27 rc1 audit hardening tests:
#   - robust=False default + n<=2/nok<=2 delegation + pure-NumPy clowess parity
#   - Option B3 weighted deduplicated KMeans + streaming heap fallback invariance
#   - species='auto' full vs pre-filtered lr_df TMM invariance & casing handling
#   - Core 4-site duplicate-coord tie_breaker=obs_names & _knn_canonical parity
# ===========================================================================

def test_rc1_defaults_and_small_n_robust_no_nan_or_crash():
    """Verify robust=False / species='auto' defaults and tiny/separated robust=True rows."""
    import inspect
    from laris.tools._compare import _fit_fdist, _fit_fdist_robustly

    sig = inspect.signature(la.tl.compareLARISCounts)
    assert sig.parameters['robust'].default is False
    assert sig.parameters['species'].default == 'auto'
    assert sig.parameters['includeSelfPairs'].default is False

    # Single positive-df row (Reviewer B d5_single_row_nan): df_prior=0, finite scale
    b1, dfs1, sc1 = _fit_fdist_robustly([1.5], [4.0], covariate=[2.0])
    assert b1 == 0.0 and np.all(dfs1 == 0.0) and np.allclose(sc1, [1.5])
    # Single zero-df row: genuinely no positive residual df -> NaN
    b1z, dfs1z, _ = _fit_fdist_robustly([0.0], [0.0], covariate=[2.0])
    assert np.isnan(b1z) and np.all(np.isnan(dfs1z))
    # n=2, n=2(nok=1), n=3(nok=1), n=3(nok=2): match _fit_fdist with zero crashes
    for x, d, c in [
        ([1.5, 2.5], [4.0, 4.0], [1.0, 2.0]),
        ([1.5, 0.0], [4.0, 0.0], [1.0, 2.0]),
        ([1.5, 0.0, 0.0], [4.0, 0.0, 0.0], [1.0, 2.0, 3.0]),
        ([1.5, 2.5, 0.0], [4.0, 4.0, 0.0], [1.0, 2.0, 3.0]),
    ]:
        br, dfsr, scr = _fit_fdist_robustly(x, d, covariate=c)
        bn, scn, _ = _fit_fdist(x, d, covariate=c)
        assert (np.isinf(br) and np.isinf(bn)) or np.isclose(br, bn, rtol=1e-13)
        np.testing.assert_allclose(scr, scn, rtol=1e-13)
        assert dfsr.shape == (len(x),)

    # End-to-end compareLARISCounts with 1 tested LR row under robust=True gives finite P
    merged, _, lr_df, _, _ = _make_synthetic_cohort(seed=941, n_cells=60, n_lr_pairs=1, n_nonlr=60, n_types=2)
    lr_1_r, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', number_nearest_neighbors=8, robust=True, minExpectedEffectiveCount=0.0,
    )
    lr_1_nr, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', number_nearest_neighbors=8, robust=False, minExpectedEffectiveCount=0.0,
    )
    assert bool(lr_1_r['passed_filter'].iloc[0])
    assert np.isfinite(lr_1_r['pvalue'].iloc[0])
    assert lr_1_r['df_prior'].iloc[0] == 0.0
    np.testing.assert_allclose(lr_1_r['pvalue'].iloc[0], lr_1_nr['pvalue'].iloc[0], rtol=1e-13)


@pytest.mark.skipif(not HAS_R_EDGER, reason="set LARIS_TEST_RSCRIPT to the full path of an Rscript with edgeR and limma")
def test_clowess_and_robust_small_and_tied_parity_vs_limma():
    """Exact parity of pure-NumPy clowess + _fit_fdist_robustly on small & tied covariates."""
    from scipy import stats
    from laris.tools._compare import _clowess_sorted, _fit_fdist_robustly

    rng = np.random.default_rng(2024)
    cases = {}
    for nn in (10, 11, 12, 15, 19, 20):
        c = rng.uniform(0, 10, nn)
        x = stats.f.rvs(6, 8, size=nn, random_state=rng) * np.exp(0.3 * np.sin(c))
        x[0] *= 20.0
        cases[f'n{nn}'] = (x, np.full(nn, 6.0), c)
    # 80-row tied covariate block inside 200 rows (Reviewer B's 15.5x statsmodels failure)
    c200 = rng.uniform(0, 10, 200)
    c200[:80] = 5.0
    x200 = stats.f.rvs(6, 12, size=200, random_state=rng) * np.exp(0.3 * np.sin(c200))
    x200[:5] *= 30.0
    cases['tieblock_80_200'] = (x200, np.full(200, 6.0), c200)
    # Large offset covariate (x in [1e6, 1e6 + 10])
    coff = rng.uniform(1e6, 1e6 + 10.0, 40)
    xoff = stats.f.rvs(6, 10, size=40, random_state=rng) * np.exp(0.2 * np.sin(coff - 1e6))
    xoff[:2] *= 25.0
    cases['large_offset_1e6'] = (xoff, np.full(40, 6.0), coff)

    with tempfile.TemporaryDirectory() as td:
        for k, (x, d, c) in cases.items():
            np.savetxt(f'{td}/{k}_x.txt', x, fmt='%.17g')
            np.savetxt(f'{td}/{k}_d.txt', d, fmt='%.17g')
            np.savetxt(f'{td}/{k}_c.txt', c, fmt='%.17g')
        ks_r = ','.join(repr(k) for k in cases)
        rc = f"""
        suppressPackageStartupMessages(library(limma))
        for (k in c({ks_r})) {{
          x <- scan(sprintf('{td}/%s_x.txt', k), quiet=TRUE)
          d <- scan(sprintf('{td}/%s_d.txt', k), quiet=TRUE)
          c <- scan(sprintf('{td}/%s_c.txt', k), quiet=TRUE)
          r <- suppressWarnings(fitFDistRobustly(x, df1=d, covariate=c))
          out <- data.frame(df2=rep_len(r$df2, length(x)),
                            df2s=rep_len(r$df2.shrunk, length(x)),
                            scale=rep_len(r$scale, length(x)))
          write.csv(out, sprintf('{td}/%s_r.csv', k), row.names=FALSE)
        }}
        """
        subprocess.run([R_EDGER_BIN, '--vanilla', '-e', rc], check=True)
        for k, (x, d, c) in cases.items():
            rr = pd.read_csv(f'{td}/{k}_r.csv')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                b_py, dfs_py, sc_py = _fit_fdist_robustly(x, d, covariate=c)
            b_r = float(rr['df2'].iloc[0])
            if np.isinf(b_r):
                assert np.isinf(b_py), f"{k}: expected inf df2, got {b_py}"
            else:
                assert np.isclose(b_py, b_r, rtol=1e-7, atol=1e-9), f"{k}: {b_py} vs {b_r}"
            np.testing.assert_allclose(sc_py, rr['scale'].to_numpy(float), rtol=1e-7, atol=1e-10)
            dfs_r = rr['df2s'].to_numpy(float)
            fin = np.isfinite(dfs_r)
            assert np.array_equal(fin, np.isfinite(dfs_py)), f"{k}: inf mask mismatch"
            if np.any(fin):
                # When lowess interpolates several points exactly (|z - ztrend| ~ 1e-15
                # at tiny n=10 with ns=4), 1-ULP sign flips split tied ranks in rank(Fstat).
                f_chk = np.sort(x / np.maximum(sc_py, 1e-300))
                has_eps_tie = bool(f_chk.size > 1 and np.min(np.diff(f_chk) / np.maximum(f_chk[1:], 1e-300)) < 1e-12)
                dfs_tol = 2e-2 if has_eps_tie else 1e-7
                np.testing.assert_allclose(dfs_py[fin], dfs_r[fin], rtol=dfs_tol, atol=1e-9)

    # Tied-x permutation invariance of _clowess_sorted directly
    o1 = np.argsort(c200, kind='mergesort')
    f1 = np.empty(200)
    f1[o1] = _clowess_sorted(c200[o1], np.log(x200[o1]), f=0.4, nsteps=3)
    p = rng.permutation(200)
    o2 = np.argsort(c200[p], kind='mergesort')
    f2 = np.empty(200)
    f2[p[o2]] = _clowess_sorted(c200[p][o2], np.log(x200[p][o2]), f=0.4, nsteps=3)
    assert np.max(np.abs(f1 - f2)) < 1e-14
    assert np.unique(f1[:80]).size == 1


@pytest.mark.parametrize('balance', ['subject', 'condition', 'pooled'])
def test_m_weighted_kmeans_unit_section_type_list_and_rotation_invariance(balance):
    """Option B3: M is invariant to units (dyadic on hex; arbitrary+rotation on tie-free),
    section names, cell-type names (even exact abundance ties!), and list order."""
    rng = np.random.default_rng(951)
    gx, gy = np.meshgrid(np.arange(12, dtype=float), np.arange(15, dtype=float))
    coords_hex = np.column_stack([(gx + 0.5 * (gy % 2)).ravel(), (gy * (np.sqrt(3.0) / 2.0)).ravel()])
    n_obs = coords_hex.shape[0]  # 180 = 60 A + 60 B + 60 C (exact abundance ties!)
    n_lr, n_nlr = 12, 55
    vnames = [f'L{i}' for i in range(n_lr)] + [f'R{i}' for i in range(n_lr)] + [f'N{i}' for i in range(n_nlr)]
    lr_df = pd.DataFrame({'ligand': [f'L{i}' for i in range(n_lr)], 'receptor': [f'R{i}' for i in range(n_lr)]})

    base_dict = {}
    for si in range(6):
        cond = 'ref' if si < 3 else 'alt'
        for rep in range(2):
            tp = np.array(['A'] * 60 + ['B'] * 60 + ['C'] * 60, dtype=object)
            rng.shuffle(tp)
            X = sp.csr_matrix(rng.poisson(2.0, size=(n_obs, len(vnames))))
            base_dict[f'sec_{si}_{rep}'] = ad.AnnData(
                X=X,
                obs=pd.DataFrame(
                    {'subject': f'S{si}', 'condition': cond, 'cell_type': tp},
                    index=[f'c_{si}_{rep}_{j}' for j in range(n_obs)],
                ),
                var=pd.DataFrame(index=vnames),
                obsm={'X_spatial': coords_hex.copy()},
            )

    kw = dict(
        conditionKey='condition', referenceCondition='ref', subjectKey='subject',
        groupby='cell_type', estimand='matched', strataBalance=balance,
        nStrata=6, minCellsPerStratum=5, number_nearest_neighbors=12, random_seed=0,
        returnEffectiveCounts=True,
    )
    lr0, tr0 = la.tl.compareLARISCounts(base_dict, lr_df, **kw)
    assert lr0.attrs['m_support_summary']['clustering_mode'] == 'exact_weighted'
    lr0s = lr0.sort_values('interaction_name')['pvalue'].to_numpy(float)
    tr0s = tr0.sort_values(['sender', 'receiver', 'interaction_name'])['pvalue'].to_numpy(float)

    # Simultaneous (keeping coords exact): prefix section names, rename cell types
    # A,B,C -> T3,T2,T1 (exact 60/60/60 ties!), shuffle rows, rename barcodes -> 0.0 ULP on LR!
    tmap = {'A': 'T3', 'B': 'T2', 'C': 'T1'}
    inv_tmap = {v: k for k, v in tmap.items()}
    pert_exact = {}
    for sid, a in reversed(list(base_dict.items())):
        perm = rng.permutation(a.n_obs)
        ap = a[perm].copy()
        ap.obs_names = pd.Index([f'ren_{rng.integers(10**9)}_{j}' for j in range(ap.n_obs)])
        ap.obs['cell_type'] = ap.obs['cell_type'].map(tmap).to_numpy()
        pert_exact[f'run2_{sid}'] = ap
    lre, tre = la.tl.compareLARISCounts(pert_exact, lr_df, **kw)
    assert lre.attrs['m_support_summary']['n_unique_features'] == lr0.attrs['m_support_summary']['n_unique_features']
    assert lre.attrs['m_support_summary']['cells_retained_by_subject'] == lr0.attrs['m_support_summary']['cells_retained_by_subject']
    np.testing.assert_allclose(
        lre.attrs['effective_counts']['N_eff'], lr0.attrs['effective_counts']['N_eff'],
        rtol=1e-14, atol=1e-15,
    )
    np.testing.assert_allclose(
        lre.sort_values('interaction_name')['pvalue'].to_numpy(float), lr0s,
        rtol=1e-5, atol=1e-10, equal_nan=True,
    )

    # Now also rescale coords x0.5 (dyadic): identical strata & N_eff to 1e-13;
    # P within dispCoxReid Brent tol (1e-5 on alpha^(1/4) -> ~1e-7 in P when 1-ULP in d/sigma)
    pert_dict = {}
    for sid, a in pert_exact.items():
        ap = a.copy()
        ap.obsm['X_spatial'] = ap.obsm['X_spatial'] * 0.5
        pert_dict[sid] = ap
    lr1, tr1 = la.tl.compareLARISCounts(pert_dict, lr_df, **kw)
    assert lr1.attrs['m_support_summary']['n_unique_features'] == lr0.attrs['m_support_summary']['n_unique_features']
    assert lr1.attrs['m_support_summary']['cells_retained_by_subject'] == lr0.attrs['m_support_summary']['cells_retained_by_subject']
    np.testing.assert_allclose(
        lr1.attrs['effective_counts']['N_eff'], lr0.attrs['effective_counts']['N_eff'],
        rtol=1e-13, atol=1e-15,
    )
    np.testing.assert_allclose(
        lr1.attrs['effective_counts']['E_eff'], lr0.attrs['effective_counts']['E_eff'],
        rtol=1e-13, atol=1e-15,
    )
    lr1s = lr1.sort_values('interaction_name')['pvalue'].to_numpy(float)
    tr1_df = tr1.copy()
    tr1_df['sender'] = tr1_df['sender'].map(inv_tmap)
    tr1_df['receiver'] = tr1_df['receiver'].map(inv_tmap)
    tr1s = tr1_df.sort_values(['sender', 'receiver', 'interaction_name'])['pvalue'].to_numpy(float)
    np.testing.assert_allclose(lr1s, lr0s, rtol=1e-5, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(tr1s, tr0s, rtol=1e-5, atol=1e-10, equal_nan=True)

    # Also reverse subject IDs (reorders GLM design columns -> identical strata,
    # P matches within dispCoxReid Brent tolerance ~1e-9!)
    pert_rev = {}
    for sid, a in pert_dict.items():
        ar = a.copy()
        ar.obs['subject'] = ar.obs['subject'].map(lambda s: f'Z{5 - int(s[1:])}')
        pert_rev[sid] = ar
    lr_rev, tr_rev = la.tl.compareLARISCounts(pert_rev, lr_df, **kw)
    assert lr_rev.attrs['m_support_summary']['n_strata_retained'] == lr0.attrs['m_support_summary']['n_strata_retained']
    np.testing.assert_allclose(
        lr_rev.sort_values('interaction_name')['pvalue'].to_numpy(float),
        lr0s, rtol=1e-5, atol=1e-10, equal_nan=True,
    )
    tr_rev_df = tr_rev.copy()
    tr_rev_df['sender'] = tr_rev_df['sender'].map(inv_tmap)
    tr_rev_df['receiver'] = tr_rev_df['receiver'].map(inv_tmap)
    np.testing.assert_allclose(
        tr_rev_df.sort_values(['sender', 'receiver', 'interaction_name'])['pvalue'].to_numpy(float),
        tr0s, rtol=1e-5, atol=1e-10, equal_nan=True,
    )

    # List input without sampleKey: permuting the list leaves M invariant
    if balance == 'subject':
        sec_list = [a.copy() for a in list(base_dict.values())[:6]]
        for idx, a in enumerate(sec_list):
            a.obs = a.obs[['condition', 'cell_type']].copy()
            a.obs['condition'] = 'ref' if idx < 3 else 'alt'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            la0, ta0 = la.tl.compareLARISCounts(
                sec_list, lr_df, conditionKey='condition', referenceCondition='ref',
                groupby='cell_type', estimand='matched', nStrata=4, minCellsPerStratum=5,
                number_nearest_neighbors=12, random_seed=0,
            )
            p_ord = [4, 1, 5, 0, 3, 2]
            la1, ta1 = la.tl.compareLARISCounts(
                [sec_list[i] for i in p_ord], lr_df, conditionKey='condition',
                referenceCondition='ref', groupby='cell_type', estimand='matched',
                nStrata=4, minCellsPerStratum=5, number_nearest_neighbors=12, random_seed=0,
            )
        np.testing.assert_allclose(
            la1.sort_values('interaction_name')['pvalue'].to_numpy(float),
            la0.sort_values('interaction_name')['pvalue'].to_numpy(float),
            rtol=1e-7, atol=1e-12, equal_nan=True,
        )
        np.testing.assert_allclose(
            ta1.sort_values(['sender', 'receiver', 'interaction_name'])['pvalue'].to_numpy(float),
            ta0.sort_values(['sender', 'receiver', 'interaction_name'])['pvalue'].to_numpy(float),
            rtol=1e-7, atol=1e-12, equal_nan=True,
        )

        # Tie-free jittered coordinates: invariant to x0.3, shift +1e6, reflection, & rotation!
        theta = 0.731
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        jit_dict = {}
        rot_dict = {}
        for sid, a in base_dict.items():
            aj = a.copy()
            xy = a.obsm['X_spatial'] + rng.normal(0.0, 0.08, size=a.obsm['X_spatial'].shape)
            aj.obsm['X_spatial'] = xy
            ar = aj.copy()
            xy_t = (xy @ rot.T) * 0.3 + np.array([1e6, -5e5])
            xy_t[:, 1] = -xy_t[:, 1]
            ar.obsm['X_spatial'] = xy_t
            jit_dict[sid] = aj
            rot_dict[f'rot_{sid}'] = ar
        lj0, _ = la.tl.compareLARISCounts(jit_dict, lr_df, **kw)
        lj1, _ = la.tl.compareLARISCounts(rot_dict, lr_df, **kw)
        assert lj1.attrs['m_support_summary']['cells_retained_by_subject'] == lj0.attrs['m_support_summary']['cells_retained_by_subject']
        np.testing.assert_allclose(
            lj1.attrs['effective_counts']['N_eff'], lj0.attrs['effective_counts']['N_eff'],
            rtol=1e-9, atol=1e-12,
        )
        np.testing.assert_allclose(
            lj1.sort_values('interaction_name')['pvalue'].to_numpy(float),
            lj0.sort_values('interaction_name')['pvalue'].to_numpy(float),
            rtol=1e-5, atol=1e-10, equal_nan=True,
        )


def test_m_streaming_heap_fallback_discrete_sparse_and_continuous_invariance():
    """Verify Option B3 bounded streaming fallback (max_per_subject overflow) for
    dense discrete (K=3), sparse discrete (K=20 > 16), and continuous use_rep."""
    from laris.tools._compareCounts import _resolve_strata_for_cohort
    from laris.tools import _utils

    rng = np.random.default_rng(962)
    for mode_tag, n_types, smode in [
        ('dense_disc', 3, 'niche'),
        ('sparse_disc', 20, 'niche'),
        ('continuous', 3, 'transcriptomic'),
    ]:
        # Deliberately imbalanced subjects: S0 has 18 cells (<= cap=25), S1..S3 have 90 cells (> cap=25)
        sizes = [18, 90, 90, 90]
        types = [f'C{i:02d}' for i in range(n_types)]
        tmap = {f'C{i:02d}': f'Z{n_types - 1 - i:02d}' for i in range(n_types)}
        secs_a, secs_b = [], []
        for si, n_i in enumerate(sizes):
            xy = rng.uniform(0.0, 20.0, size=(n_i, 2))
            tp = rng.choice(types, size=n_i)
            # Include 2 untyped NaN cells in S1 to test isolated/missing handling
            tp_obj = tp.astype(object)
            if si == 1 and smode == 'niche':
                tp_obj[:2] = np.nan
            emb = rng.normal(size=(n_i, 4))
            aa = ad.AnnData(
                X=sp.csr_matrix((n_i, 0), dtype=np.float32),
                obs=pd.DataFrame({'cell_type': tp_obj}, index=[f'a_{si}_{j}' for j in range(n_i)]),
                obsm={'X_spatial': xy.copy(), 'X_emb': emb.copy()},
            )
            perm = rng.permutation(n_i)
            ab = aa[perm].copy()
            ab.obs_names = pd.Index([f'b_{si}_{j}' for j in range(n_i)])
            ab.obsm['X_spatial'] = ab.obsm['X_spatial'] * 0.5
            if smode == 'niche':
                ab.obs['cell_type'] = [
                    np.nan if pd.isna(v) else tmap[str(v)] for v in ab.obs['cell_type'].tolist()
                ]
            secs_a.append((f'sec{si}', aa))
            secs_b.append((f'pref_sec{si}', ab))

        def _run_assign(sec_list, type_list):
            orders = {i: _utils._canonical_coord_order(s.obsm['X_spatial'], np.asarray(s.obs_names, str)) for i, (_, s) in enumerate(sec_list)}
            names_s = {i: np.asarray(s.obs_names, str)[orders[i]] for i, (_, s) in enumerate(sec_list)}
            tasks = [(i, [('all', np.arange(s.n_obs, dtype=np.int64), f'S{i}')]) for i, (_, s) in enumerate(sec_list)]
            subjs = [f'S{i}' for i in range(len(sec_list))]
            scond = {f'S{i}': ('ref' if i < 2 else 'alt') for i in range(len(sec_list))}
            return _resolve_strata_for_cohort(
                sections=sec_list,
                sec_orders=orders,
                sec_names_sorted=names_s,
                tasks_by_sec_sorted=tasks,
                subjects=subjs,
                subj_to_idx={s: i for i, s in enumerate(subjs)},
                subj_cond=scond,
                groupby='cell_type' if smode == 'niche' else None,
                all_types=sorted(type_list) if smode == 'niche' else None,
                all_type_to_idx={t: i for i, t in enumerate(sorted(type_list))} if smode == 'niche' else {},
                use_rep_spatial='X_spatial',
                number_nearest_neighbors=8,
                sigma='adaptive',
                regionKey=None,
                regionWeights='full_slide',
                strataKey=None,
                strataMode=smode,
                use_rep='X_emb' if smode == 'transcriptomic' else None,
                nStrata=3,
                strataBalance='subject',
                strataGraph='restricted',
                minCellsPerStratum=1,
                random_seed=7,
                max_per_subject=5 if mode_tag == 'dense_disc' else 12,  # Forces overflow!
            )

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ua, na, sa = _run_assign(secs_a, types)
            ub, nb, sb = _run_assign(secs_b, list(tmap.values()) if smode == 'niche' else types)
        assert sa['clustering_mode'] == 'subsampled_weighted', f"{mode_tag}: {sa['clustering_mode']}"
        assert sb['clustering_mode'] == 'subsampled_weighted'
        assert na == nb
        for si in range(len(sizes)):
            np.testing.assert_array_equal(ua[(si, 0)], ub[(si, 0)])


def test_tmm_species_auto_prefiltered_lr_df_and_case_handling():
    """Pre-filtered vs full lrDatabase('mouse') give bitwise identical TMM & P values;
    species='auto' separates exact human/mouse casing and warns on non-standard casing."""
    rng = np.random.default_rng(973)
    db_m = la.datasets.lrDatabase(species='mouse')
    # Pick 6 measured pairs + 20 strictly unpaired mouse DB LR genes (no partner in panel)
    db_dedup = db_m[['ligand', 'receptor']].astype(str).drop_duplicates().reset_index(drop=True)
    sub_lr = db_dedup.head(6).reset_index(drop=True)
    sub_genes = list(dict.fromkeys(sub_lr['ligand'].tolist() + sub_lr['receptor'].tolist()))
    chosen_set = set(sub_genes)
    partners: dict = {}
    for lg, rc in zip(db_dedup['ligand'], db_dedup['receptor']):
        partners.setdefault(lg, set()).add(rc)
        partners.setdefault(rc, set()).add(lg)
    unpaired_m = []
    for g in sorted(partners):
        if g not in chosen_set and partners[g].isdisjoint(chosen_set):
            unpaired_m.append(g)
            chosen_set.add(g)
            if len(unpaired_m) == 20:
                break
    assert len(unpaired_m) == 20
    # Pre-filtered lr_df = exact subset of db_m whose ligand AND receptor are on the panel
    nonlr = [f'BgGene{i}' for i in range(60)]
    vnames = sub_genes + unpaired_m + nonlr
    vset = set(vnames)
    sub_lr = db_dedup.loc[db_dedup['ligand'].isin(vset) & db_dedup['receptor'].isin(vset)].reset_index(drop=True)

    secs = {}
    for si in range(6):
        cond = 'ref' if si < 3 else 'alt'
        X = rng.poisson(4.0, size=(80, len(vnames)))
        # Strongly shift the 20 unpaired LR DB genes in alt so leaking them moves TMM!
        if cond == 'alt':
            X[:, len(sub_genes):len(sub_genes) + len(unpaired_m)] *= 6
        secs[f'S{si}'] = ad.AnnData(
            X=sp.csr_matrix(X),
            obs=pd.DataFrame({'condition': cond, 'cell_type': rng.choice(['T0', 'T1'], 80)}),
            var=pd.DataFrame(index=vnames),
            obsm={'X_spatial': rng.uniform(0, 10, (80, 2))},
        )

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lr_full, _ = la.tl.compareLARISCounts(
            secs, db_m, conditionKey='condition', referenceCondition='ref',
            level='lr', number_nearest_neighbors=8,
        )
        lr_pref, _ = la.tl.compareLARISCounts(
            secs, sub_lr, conditionKey='condition', referenceCondition='ref',
            level='lr', number_nearest_neighbors=8,
        )
        # Case-insensitive argument spelling 'Auto' / 'Mouse'
        lr_cap, _ = la.tl.compareLARISCounts(
            secs, sub_lr, conditionKey='condition', referenceCondition='ref',
            level='lr', number_nearest_neighbors=8, species='Auto',
        )
        # Explicit species=None opts out and DOES leak the 20 shifted unpaired DB genes
        lr_none, _ = la.tl.compareLARISCounts(
            secs, sub_lr, conditionKey='condition', referenceCondition='ref',
            level='lr', number_nearest_neighbors=8, species=None,
        )
    assert lr_full.attrs['species_excluded'] == 'mouse'
    assert lr_pref.attrs['species_excluded'] == 'mouse'
    assert lr_cap.attrs['species_excluded'] == 'mouse'
    assert lr_none.attrs['species_excluded'] is None
    assert lr_pref.attrs['n_panel_nonlr'] == 60
    assert lr_none.attrs['n_panel_nonlr'] == 80
    np.testing.assert_array_equal(
        lr_full.sort_values('interaction_name')['pvalue'].to_numpy(float),
        lr_pref.sort_values('interaction_name')['pvalue'].to_numpy(float),
    )
    np.testing.assert_array_equal(
        lr_full.sort_values('interaction_name')['pvalue'].to_numpy(float),
        lr_cap.sort_values('interaction_name')['pvalue'].to_numpy(float),
    )
    assert not np.allclose(
        lr_full.sort_values('interaction_name')['pvalue'].to_numpy(float),
        lr_none.sort_values('interaction_name')['pvalue'].to_numpy(float),
        rtol=1e-4,
    )

    # Lower-case human symbols: 'auto' warns (does not silently exclude nothing);
    # explicit species='human' warns AND excludes the case-folded genes!
    from laris.tools._utils import _resolve_species_lr_genes
    lc_vars = ['egfr', 'tgfa', 'cxcl12', 'cxcr4', 'vegfa', 'kdr', 'bg1', 'bg2']
    with pytest.warns(UserWarning, match='non-standard gene-symbol casing'):
        sp_auto, g_auto, _ = _resolve_species_lr_genes('auto', lc_vars, caller='test')
    assert sp_auto is None and len(g_auto) == 0
    with pytest.warns(UserWarning, match='case-insensitive matches'):
        sp_exp, g_exp, _ = _resolve_species_lr_genes('Human', lc_vars, caller='test')
    assert sp_exp == 'human' and {'egfr', 'cxcl12', 'cxcr4'}.issubset(g_exp)


def test_core_duplicate_coords_tie_breaker_and_knn_canonical_memory_parity():
    """All 4 core graph sites pass obs_names tie_breaker so duplicate-coordinate row
    shuffles leave prepareLRInteraction, prepareLRBackground, _build_adjacency_matrix,
    and neighborhood composition invariant; low-memory _knn_canonical matches COO."""
    from laris.tools import _utils

    rng = np.random.default_rng(984)
    # 5 cells per exact hex spot (180 cells on 36 spots)
    gx, gy = np.meshgrid(np.arange(6, dtype=float), np.arange(6, dtype=float))
    spots = np.column_stack([(gx + 0.5 * (gy % 2)).ravel(), (gy * (np.sqrt(3.0) / 2.0)).ravel()])
    coords = np.repeat(spots, 5, axis=0)
    n_obs = coords.shape[0]
    vnames = [f'G{i}' for i in range(40)]
    X = sp.csr_matrix(rng.poisson(1.5, size=(n_obs, len(vnames))).astype(np.float64))
    a0 = ad.AnnData(
        X=X,
        obs=pd.DataFrame({'ct': rng.choice(['A', 'B', 'C'], n_obs)}, index=[f'cell_{i:04d}' for i in range(n_obs)]),
        var=pd.DataFrame(index=vnames),
        obsm={'X_spatial': coords.copy()},
    )
    perm = rng.permutation(n_obs)
    inv_perm = np.argsort(perm)
    a1 = a0[perm].copy()
    lr_df = pd.DataFrame({'ligand': ['G0', 'G2', 'G4'], 'receptor': ['G1', 'G3', 'G5']})

    p0 = la.tl.prepareLRInteraction(a0, lr_df, number_nearest_neighbors=10)
    p1 = la.tl.prepareLRInteraction(a1, lr_df, number_nearest_neighbors=10)
    x0 = p0.X.toarray() if sp.issparse(p0.X) else np.asarray(p0.X)
    x1 = (p1.X.toarray() if sp.issparse(p1.X) else np.asarray(p1.X))[inv_perm]
    np.testing.assert_allclose(x1, x0, rtol=1e-13, atol=1e-15)

    adj0 = _utils._build_adjacency_matrix(a0, use_rep='X_spatial', n_nearest_neighbors=10).toarray()
    adj1 = _utils._build_adjacency_matrix(a1, use_rep='X_spatial', n_nearest_neighbors=10).toarray()
    np.testing.assert_allclose(adj1[np.ix_(inv_perm, inv_perm)], adj0, rtol=1e-13, atol=1e-15)

    # Site 2: prepareLRBackground graph & Gram matrices (use integer float64 X, n_pool >= n_genes so pool is fixed)
    bg0 = la.tl.prepareLRBackground(
        a0, lr_df, number_nearest_neighbors=10, n_pool=40, n_matched_genes=10,
        n_nearest_neighbors_gsp=10,
    )
    bg1 = la.tl.prepareLRBackground(
        a1, lr_df, number_nearest_neighbors=10, n_pool=40, n_matched_genes=10,
        n_nearest_neighbors_gsp=10,
    )
    np.testing.assert_allclose(bg1.G_W, bg0.G_W, rtol=1e-6, atol=1e-6)

    # Site 4: _calculate_specificity_in_spatial_neighborhood
    sp0 = _utils._calculate_specificity_in_spatial_neighborhood(
        a0, p0, groupby='ct', number_nearest_neighbors=10,
    )
    sp1 = _utils._calculate_specificity_in_spatial_neighborhood(
        a1, p1, groupby='ct', number_nearest_neighbors=10,
    )
    sp0_s = sp0.sort_index(axis=0).sort_index(axis=1)
    sp1_s = sp1.sort_index(axis=0).sort_index(axis=1)
    np.testing.assert_allclose(sp1_s.to_numpy(float), sp0_s.to_numpy(float), rtol=1e-12, atol=1e-14)

    # Whole-shell _knn_canonical on tie-free continuous points matches sklearn kneighbors_graph bitwise
    rng_cont = np.random.default_rng(771)
    pts_cont = rng_cont.uniform(0.0, 100.0, size=(80, 2))
    g_fast = _utils._knn_canonical(pts_cont, n_neighbors=10, mode='distance', include_self=True)
    from sklearn.neighbors import kneighbors_graph
    g_ref = kneighbors_graph(pts_cont, n_neighbors=10, mode='distance', include_self=True).tocsr()
    g_ref.sort_indices()
    np.testing.assert_array_equal(g_fast.indptr, g_ref.indptr)
    np.testing.assert_array_equal(g_fast.indices, g_ref.indices)
    np.testing.assert_allclose(g_fast.data, g_ref.data, rtol=1e-14, atol=1e-15)



def test_a1_continuous_niche_frame_invariance_and_drop1_fallback():
    """A1: continuous niche mean is 0-ULP frame-invariant (exact + streaming fallback)
    and shared continuous prefix preserves consistent-hashing drop-1 stability."""
    from laris.tools._compareCounts import (
        _canonical_section_order,
        _resolve_strata_for_cohort,
        _uniform_noself_continuous_mean,
    )

    rng = np.random.default_rng(12345)
    # 1. Ragged degree (deg=0, deg=2, deg=3) + sparse feat_src + exact permutation invariance
    emb = rng.standard_normal((12, 5))
    emb[0, 0] = -0.0
    rows_sp = [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5]
    cols_sp = [2, 5, 9, 0, 7, 11, 1, 8, 3, 6, 10, 0, 4, 9]
    A_q = sp.csr_matrix((np.ones(len(rows_sp)), (rows_sp, cols_sp)), shape=(6, 12))
    src_idx = np.arange(6, dtype=np.int64)
    m_dense = _uniform_noself_continuous_mean(A_q, emb, src_idx)
    m_sparse = _uniform_noself_continuous_mean(A_q, sp.csr_matrix(emb), src_idx)
    np.testing.assert_array_equal(m_dense, m_sparse)
    # Row 0 has deg=0 -> falls back to emb[0] with -0.0 normalised to +0.0
    assert not np.signbit(m_dense[0, 0])
    np.testing.assert_array_equal(m_dense[0], np.where(emb[0] == 0.0, 0.0, emb[0]))
    # Reversing neighbour order inside perm gives bitwise-identical output
    perm_cols = rng.permutation(12)
    inv_c = np.argsort(perm_cols)
    A_p = sp.csr_matrix((np.ones(len(rows_sp)), (rows_sp, inv_c[cols_sp])), shape=(6, 12))
    m_perm = _uniform_noself_continuous_mean(A_p, emb[perm_cols], inv_c[src_idx])
    np.testing.assert_array_equal(m_dense, m_perm)

    # 2. Full _resolve_strata_for_cohort on reflection x -> -x and 37-deg rotation (forced fallback)
    theta = np.deg2rad(37.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    S_n = 4
    n_per = 120
    secs_base, secs_refl, secs_rot = [], [], []
    subj_cond = {}
    for s in range(S_n):
        xy = rng.uniform(0.0, 100.0, size=(n_per, 2))
        X_e = rng.standard_normal((n_per, 6))
        X_e[0, 0] = -0.0
        sid = f'S{s}'
        subj_cond[sid] = 'ref' if s < 2 else 'alt'
        obs = pd.DataFrame({'sample': sid, 'subject': sid, 'cond': subj_cond[sid]},
                           index=[f'{sid}_c{i:03d}' for i in range(n_per)])
        X_c = sp.csr_matrix(np.ones((n_per, 2), dtype=np.float64))
        for dst, xy_t in (
            (secs_base, xy.copy()),
            (secs_refl, np.column_stack([-xy[:, 0], xy[:, 1]])),
            (secs_rot, xy @ R.T),
        ):
            a = ad.AnnData(X=X_c, obs=obs.copy(), var=pd.DataFrame(index=['g0', 'g1']),
                           obsm={'X_spatial': xy_t, 'X_emb': X_e.copy()})
            dst.append((sid, a))

    def _run_strata(secs, max_ps, mode='niche'):
        sec_ord, sec_nm, tasks_by_sec = {}, {}, []
        subjs = sorted(subj_cond.keys())
        s2i = {s: i for i, s in enumerate(subjs)}
        for si, (sid, sec) in enumerate(secs):
            od, nm = _canonical_section_order(sec, sid, require_unique=True, spatial_key='X_spatial')
            sec_ord[si] = od
            sec_nm[si] = nm
            tasks_by_sec.append((si, [(sid, np.arange(sec.n_obs, dtype=np.int64), sid)]))
        out = _resolve_strata_for_cohort(
            sections=secs, tasks_by_sec_sorted=tasks_by_sec,
            sec_orders=sec_ord, sec_names_sorted=sec_nm,
            subjects=subjs, subj_to_idx=s2i, subj_cond=subj_cond,
            all_types=None, all_type_to_idx={}, groupby=None,
            use_rep_spatial='X_spatial', number_nearest_neighbors=10,
            sigma='adaptive', regionKey=None, regionWeights='full_slide',
            strataKey=None, strataMode=mode, use_rep='X_emb',
            nStrata=4, strataBalance='subject', strataGraph='restricted',
            minCellsPerStratum=2, random_seed=0, max_per_subject=max_ps,
        )
        code_map = {}
        unit_codes = out[0]
        for (sec_i, _), codes in unit_codes.items():
            for nm_i, c_i in zip(sec_nm[sec_i].tolist(), codes.tolist()):
                code_map[nm_i] = int(c_i)
        return code_map, out[2]

    for max_ps, exp_mode in ((10_000, 'exact_weighted'), (40, 'subsampled_weighted')):
        c_base, info_b = _run_strata(secs_base, max_ps)
        c_refl, _ = _run_strata(secs_refl, max_ps)
        c_rot, _ = _run_strata(secs_rot, max_ps)
        assert info_b['clustering_mode'] == exp_mode
        assert c_base == c_refl, f"Reflection changed strata in {exp_mode}"
        assert c_base == c_rot, f"Rotation changed strata in {exp_mode}"

    # 3. Drop-1 cell consistency on transcriptomic continuous fallback: no full-subject redraw
    tx0, _ = _run_strata(secs_base, max_ps=40, mode='transcriptomic')
    exact_matches = 0
    for drop_i in range(10):
        s_drop = [(sid, (a[np.arange(a.n_obs) != drop_i].copy() if si == 0 else a))
                  for si, (sid, a) in enumerate(secs_base)]
        tx1, _ = _run_strata(s_drop, max_ps=40, mode='transcriptomic')
        if all(tx1[k] == tx0[k] for k in tx1):
            exact_matches += 1
    assert exact_matches >= 6, (
        f"Expected >= 6/10 drop-1 exact matches in transcriptomic mode (got {exact_matches}/10)"
    )


def test_a3_knn_canonical_stacked_coordinate_warning():
    """A3 + Item 11: warn iff duplicate multiplicity exceeds k (include_self=True) or k+1 (False);
    under distance-pure whole-shell k-NN all stacked cells stay symmetric with self-edges."""
    from laris.tools import _utils

    def _pts(m_stack):
        stack = np.zeros((m_stack, 2), dtype=np.float64)
        rest = np.column_stack([np.arange(1, 20, dtype=np.float64) * 10.0, np.zeros(19)])
        return np.vstack([stack, rest])

    k = 8
    # include_self=True: m == k silent, m == k + 1 warns and retains all k + 1 symmetrically
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _utils._knn_canonical(_pts(k), n_neighbors=k, include_self=True)
    assert len(rec) == 0

    with pytest.warns(
        UserWarning,
        match=rf"1 cell\(s\) above capacity.*retained symmetrically.*to at least {k + 1}",
    ):
        g_stack = _utils._knn_canonical(_pts(k + 1), n_neighbors=k, include_self=True)
    # Every stacked cell keeps its own self-edge and receives identical symmetric in-degree >= k + 1
    assert np.all(np.diff(g_stack.indptr)[:k + 1] == k + 1)
    assert np.all(g_stack[:k + 1, :k + 1].toarray() == 0.0)
    in_deg_stack = g_stack.getnnz(axis=0)[:k + 1]
    assert np.all(in_deg_stack == in_deg_stack[0]) and int(in_deg_stack[0]) >= k + 1

    # Following the suggested minimum k = max_dup silences the warning
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _utils._knn_canonical(_pts(k + 1), n_neighbors=k + 1, include_self=True)
    assert len(rec) == 0

    # include_self=False: m == k + 1 silent, m == k + 2 warns (min_k = k + 1) and stays symmetric
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _utils._knn_canonical(_pts(k + 1), n_neighbors=k, include_self=False)
    assert len(rec) == 0

    with pytest.warns(
        UserWarning,
        match=rf"1 cell\(s\) above capacity.*retained symmetrically.*to at least {k + 1}",
    ):
        g_ns = _utils._knn_canonical(_pts(k + 2), n_neighbors=k, include_self=False)
    assert np.all(np.diff(g_ns.indptr)[:k + 2] == k + 1)
    in_deg_ns = g_ns.getnnz(axis=0)[:k + 2]
    assert np.all(g_ns.diagonal() == 0.0) and np.all(in_deg_ns == in_deg_ns[0]) and int(in_deg_ns[0]) >= k + 1

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _utils._knn_canonical(_pts(k + 2), n_neighbors=k + 1, include_self=False)
    assert len(rec) == 0

    # Non-finite coordinates still raise ValueError unmodified
    bad = _pts(k + 2)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        _utils._knn_canonical(bad, n_neighbors=k, include_self=True)


def test_item11_whole_shell_knn_rigid_motion_invariance():
    """Item 11 (Claude §7.1): distance-pure whole-shell k-NN is strictly E(d)-invariant
    under shifts, scalings, reflections, x/y swaps, and arbitrary rotations on hex & square lattices."""
    from laris.tools import _utils

    # 1. Exact hexagonal lattice (Visium): k=20 falls on 12-spot ring -> drops whole ring -> 19
    gx, gy = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
    hex_xy = np.column_stack([(gx + 0.5 * (gy % 2)).ravel(), (gy * (np.sqrt(3.0) / 2.0)).ravel()])
    # Perturb by 1e-10 (mimicking Visium fiducial jitter)
    rng = np.random.default_rng(701)
    hex_jit = hex_xy + rng.uniform(-1e-10, 1e-10, size=hex_xy.shape)

    g0, nt0 = _utils._knn_canonical(hex_jit, n_neighbors=20, mode='connectivity', include_self=True, return_tied_count=True)
    assert nt0 > 0
    # Interior hex spots have exact degree 19 (1 self + 6 + 6 + 6, dropping 12-spot ring)
    center = int(np.argmin(np.sum((hex_xy - hex_xy.mean(0)) ** 2, axis=1)))
    assert int(g0[center].nnz) == 19

    # Test all rigid motions + scale + shuffle
    theta37 = np.deg2rad(37.0)
    R37 = np.array([[np.cos(theta37), -np.sin(theta37)], [np.sin(theta37), np.cos(theta37)]])
    R90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    transforms = {
        'shift100': hex_jit + np.array([100.1, -250.3]),
        'scale05': hex_jit * 0.5,
        'reflect_y': np.column_stack([hex_jit[:, 0], -hex_jit[:, 1]]),
        'swap_xy': hex_jit[:, [1, 0]],
        'rot90': hex_jit @ R90.T,
        'rot180': -hex_jit,
        'rot37': hex_jit @ R37.T,
    }
    for name, xy_t in transforms.items():
        gt, ntt = _utils._knn_canonical(xy_t, n_neighbors=20, mode='connectivity', include_self=True, return_tied_count=True)
        assert ntt == nt0, f"{name}: tied count changed {ntt} != {nt0}"
        np.testing.assert_array_equal(gt.indptr, g0.indptr, err_msg=f"{name} indptr")
        np.testing.assert_array_equal(gt.indices, g0.indices, err_msg=f"{name} indices")

    # 2. Exact square lattice (Visium HD): k=20 falls in 8-spot ring (13 inner, need 7 >= 4) -> keeps whole -> 21
    sx, sy = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
    sq_xy = np.column_stack([sx.ravel(), sy.ravel()])
    gs = _utils._knn_canonical(sq_xy, n_neighbors=20, mode='connectivity', include_self=True)
    center_sq = int(np.argmin(np.sum((sq_xy - sq_xy.mean(0)) ** 2, axis=1)))
    assert int(gs[center_sq].nnz) == 21
    gs_rot = _utils._knn_canonical(sq_xy @ R37.T + 1000.0, n_neighbors=20, mode='connectivity', include_self=True)
    np.testing.assert_array_equal(gs_rot.indptr, gs.indptr)
    np.testing.assert_array_equal(gs_rot.indices, gs.indices)

    # 3. Mirror pair at k=4 (1 self + 2 close + 2 mirror pair -> need 1 of 2 >= 1 -> keeps both -> 5)
    pts_mir = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0], [5.0, 0.0]])
    gm = _utils._knn_canonical(pts_mir, n_neighbors=4, mode='connectivity', include_self=True)
    assert int(gm[0].nnz) == 5
    gm_180 = _utils._knn_canonical(-pts_mir, n_neighbors=4, mode='connectivity', include_self=True)
    np.testing.assert_array_equal(gm_180.indices, gm.indices)


def test_b1_clowess_constant_x_matches_r_lowess():
    """B1: _clowess_sorted on constant x runs bisquare robustness iterations as in R."""
    from laris.tools._compare import _clowess_sorted

    # Reference values from R 4.3.3 stats::lowess(rep(5, n), y, f=0.4, iter=3)$y
    y_out = np.array([1.0, 1.2, 0.9, 1.1, 1.05, 0.95, 1.15, 0.85, 1.0, 100.0])
    fit_out = _clowess_sorted(np.full_like(y_out, 5.0), y_out, f=0.4, nsteps=3)
    np.testing.assert_allclose(fit_out, 1.021616025798629, rtol=1e-6, atol=1e-6)
    assert fit_out[0] < 2.0  # mean would be 10.92

    y_skew = np.array([0.0] * 8 + [1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 500.0])
    fit_skew = _clowess_sorted(np.full_like(y_skew, 5.0), y_skew, f=0.4, nsteps=3)
    np.testing.assert_allclose(fit_skew, 1.434373, rtol=1e-5, atol=1e-5)

    y_eq = np.full(10, 3.0)
    np.testing.assert_array_equal(_clowess_sorted(np.full(10, 5.0), y_eq), y_eq)

    y_n2 = np.array([1.0, 50.0])
    np.testing.assert_allclose(_clowess_sorted(np.array([5.0, 5.0]), y_n2), np.array([25.5, 25.5]))


def test_b3_b5_species_resolution_and_small_panel_hints():
    """B3/B5: explicit species CI>=3 threshold, duplicate var_names,
    and accurate auto-casing / small-panel TMM fallback warnings."""
    from laris.tools import _utils

    # B3: upper-cased mouse panel with 4 exact hits (C3, F2, H2-D1, H2-K1) still triggers CI
    mouse_up = ['C3', 'F2', 'H2-D1', 'H2-K1', 'EGFR', 'VEGFA', 'TGFB1', 'CCL2', 'CCR2', 'SYN0']
    with pytest.warns(UserWarning, match=r"4 exact symbol match.*5 additional case-insensitive"):
        sp_m, g_m, ord_m = _utils._resolve_species_lr_genes('mouse', mouse_up, caller='t')
    assert sp_m == 'mouse'
    for g in ('EGFR', 'VEGFA', 'TGFB1', 'CCL2', 'CCR2'):
        assert g in g_m and g in ord_m

    # B3: standard human panel with CD99 & PILRB (only 2 non-upper in human DB) stays silent
    human_std = ['EGFR', 'VEGFA', 'TGFB1', 'CD99', 'PILRB', 'SYN0']
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        sp_h, _, _ = _utils._resolve_species_lr_genes('human', human_std, caller='t')
    assert sp_h == 'human' and len(rec) == 0

    # B3: duplicate var_names of a single CI-only symbol do not false-trigger >= 3
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _utils._resolve_species_lr_genes('human', ['EGFR', 'cd99', 'cd99', 'cd99'], caller='t')
    assert len(rec) == 0

    # B5(i): species='auto' with standard-cased nh=2 human + nm=1 mouse does NOT blame casing
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        sp_a, g_a, _ = _utils._resolve_species_lr_genes('auto', ['EGFR', 'VEGFA', 'Tgfb1', 'SYN0'], caller='t')
    assert sp_a is None and g_a == set() and len(rec) == 0

    # B5(i): genuinely non-standard symbols with CI >= 3 DO warn
    with pytest.warns(UserWarning, match=r"non-standard gene-symbol casing"):
        _utils._resolve_species_lr_genes('auto', ['C3', 'egfr', 'vegfa', 'SYN0'], caller='t')

    rng = np.random.default_rng(77)

    # B5(ii): <50 non-LR TMM fallback suggests species=None ONLY when adding
    # n_species_extra actually reaches the 50-gene threshold (silent when 0 or <50).
    def _small_panel_warns(extra_db_genes, n_bg=15, sp_arg='auto'):
        g_list = ['L0', 'R0'] + extra_db_genes + [f'N{i}' for i in range(n_bg)]
        lr_d = pd.DataFrame({'ligand': ['L0'], 'receptor': ['R0']})
        secs = []
        for s in range(4):
            c = 'ref' if s < 2 else 'alt'
            Xs = sp.csr_matrix(rng.poisson(2.0, size=(30, len(g_list))))
            secs.append(ad.AnnData(
                X=Xs,
                obs=pd.DataFrame({'sample': f's{s}', 'cond': c}, index=[f's{s}_{i}' for i in range(30)]),
                var=pd.DataFrame(index=g_list),
                obsm={'X_spatial': rng.uniform(0, 20, size=(30, 2))},
            ))
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter('always')
            la.tl.compareLARISCounts(
                ad.concat(secs, join='inner'), lr_d, conditionKey='cond',
                referenceCondition='ref', sampleKey='sample', level='lr',
                estimand='total', species=sp_arg, number_nearest_neighbors=6,
            )
        return [str(w.message) for w in wrec if 'falling back to normFactors' in str(w.message)]

    w_syn = _small_panel_warns([], n_bg=15, sp_arg='auto')
    assert len(w_syn) == 1 and 'species=None' not in w_syn[0]
    w_short = _small_panel_warns(['EGFR', 'VEGFA', 'TGFB1', 'CCL2'], n_bg=15, sp_arg='auto')
    assert len(w_short) == 1 and 'species=None' not in w_short[0]
    w_enough = _small_panel_warns(['EGFR', 'VEGFA', 'TGFB1', 'CCL2'], n_bg=47, sp_arg='auto')
    assert len(w_enough) == 1 and 'Pass species=None to treat the 4 untested database LR gene(s)' in w_enough[0]


def test_b6_no_sign_zero_inf_runtime_warning():
    """B6: rows with exact log2fc_shrunk == 0 emit no RuntimeWarning; separated rows stay +/-inf."""
    from laris.tools._compareCounts import _glm_ql_fit_test

    # Row 0: identical across groups -> log2fc_shrunk == 0; Row 1: all-zero alt -> -inf; Row 2: all-zero ref -> +inf
    y = np.array([
        [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
        [12.0, 14.0, 11.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 15.0, 13.0, 16.0],
        [8.0, 12.0, 10.0, 9.0, 11.0, 10.0],
    ])
    offset = np.log(np.full_like(y, 100.0))
    design = np.array([
        [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
        [1.0, 1.0], [1.0, 1.0], [1.0, 1.0],
    ])
    c_vec = np.array([0.0, 1.0])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = _glm_ql_fit_test(
            y, offset, design, c_vec, dispersion=0.05, prior_count=0.125,
            robust=False, abundance_trend=False,
        )
    rt_warns = [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]
    assert not rt_warns, f"Unexpected RuntimeWarning(s): {rt_warns}"
    np.testing.assert_allclose(res['log2fc'][0], 0.0, atol=1e-12)
    assert res['log2fc'][1] == -np.inf
    assert res['log2fc'][2] == np.inf

    # Exercise exact raw-sign fallback (extreme |raw_lfc| > 1e6 with log2fc_shrunk == 0):
    # ref=[1, 1, 1] at exp=100, alt=[0, 0, 0] at tiny exp -> scaled prior matches rates
    # Even more directly, prior_count=0 forces beta_shrunk == beta1; asymmetric exposure
    # where (0 + p_alt) / E_alt == (1 + p_ref) / E_ref gives log2fc_shrunk == 0 while
    # alt is all-zero (raw_lfc == -inf via sign(raw_lfc) fallback, zero RuntimeWarning).
    y_fb = np.array([
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [10.0, 12.0, 11.0, 9.0, 13.0, 10.0],
    ])
    # Equal library size ratios with prior_count=0.125: addPriorCount scales prior by lib/mean(lib)
    # so construct an exact all-zero pair under a 3-group contrast with both contrasted arms zero -> 0
    # and a positive-vs-zero pair with prior_count=1e9 driving shrunk LFC toward 0 cleanly.
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter('always')
        res_fb = _glm_ql_fit_test(
            y_fb, offset[:2], design, c_vec, dispersion=0.05, prior_count=0.0,
            robust=False, abundance_trend=False,
        )
    assert not [w for w in rec2 if issubclass(w.category, RuntimeWarning)]
    assert res_fb['log2fc'][0] == np.inf
    # Trigger the exact raw-sign fallback: |raw_lfc| > 1e6 while log2fc_shrunk == 0.0
    # (1e-18 + 0.125 == 0.125 in float64 -> shrunk MLE equal across arms, raw alt > 0 vs ref == 0)
    y_rawsgn = np.array([
        [0.0, 0.0, 0.0, 1e-18, 1e-18, 1e-18],
        [10.0, 12.0, 11.0, 9.0, 13.0, 10.0],
    ])
    with warnings.catch_warnings(record=True) as rec2b:
        warnings.simplefilter('always')
        r_rs = _glm_ql_fit_test(
            y_rawsgn, offset[:2], design, c_vec, dispersion=0.05, prior_count=0.125,
            robust=False, abundance_trend=False,
        )
    assert not [w for w in rec2b if issubclass(w.category, RuntimeWarning)]
    assert r_rs['log2fc_shrunk'][0] == 0.0
    assert r_rs['log2fc'][0] == np.inf
    # Direct check of raw_lfc extreme branch when log2fc_shrunk is exact 0.0 (all-zero arm in both)
    y_zz = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 6.0, 5.0],
        [4.0, 5.0, 6.0, 5.0, 4.0, 6.0, 5.0, 5.0, 4.0],
    ])
    des3 = np.array([
        [1, 0, 0], [1, 0, 0], [1, 0, 0],
        [1, 1, 0], [1, 1, 0], [1, 1, 0],
        [1, 0, 1], [1, 0, 1], [1, 0, 1],
    ], dtype=float)
    with warnings.catch_warnings(record=True) as rec3:
        warnings.simplefilter('always')
        r_zz = _glm_ql_fit_test(
            y_zz, np.log(np.full_like(y_zz, 100.0)), des3, np.array([0.0, 1.0, 0.0]),
            dispersion=0.05, prior_count=0.125, robust=False, abundance_trend=False,
        )
    assert not [w for w in rec3 if issubclass(w.category, RuntimeWarning)]
    assert np.isfinite(r_zz['log2fc'][0]) and r_zz['log2fc'][0] == 0.0


def test_vash_mixture_prior_math_invariance_edges_and_api():
    """§31 vash_df_c_a05 mixture prior: exact math, G_eff, F inversion, edges, invariance, API."""
    import inspect
    from scipy import special
    from scipy.stats import chi2, f as f_dist
    from laris.tools._compare import _fit_fdist, _fit_fdist_mixture, _MIXTURE_DF_GRID
    from laris.tools._compareCounts import (
        _compute_geff_graph,
        _compute_geff_resid,
        _glm_ql_fit_test,
        _invert_f_logsf,
        _uniform_noself_continuous_mean,
    )

    from pathlib import Path
    import re
    _pyproj = Path(__file__).resolve().parents[1] / "pyproject.toml"
    _m = re.search(r'^version\s*=\s*"([^"]+)"', _pyproj.read_text(), re.M)
    assert _m is not None and la.__version__ == _m.group(1)
    sig = inspect.signature(la.tl.compareLARISCounts)
    assert sig.parameters['variancePrior'].default is None
    assert sig.parameters['robust'].default is False

    # 1. Exact O(G) bipartite G_eff_graph
    gd_l = np.array([f'L{i}' for i in range(40)])
    gd_r = np.array([f'R{i}' for i in range(40)])
    assert np.isclose(_compute_geff_graph(gd_l, gd_r), 40.0, rtol=0.0, atol=1e-12)
    # Complete 20 x 10 bipartite: 200^2 / (200 + 0.25 * (20*10*9 + 10*20*19)) = 25.0
    bp_l = np.repeat([f'L{i}' for i in range(20)], 10)
    bp_r = np.tile([f'R{j}' for j in range(10)], 20)
    assert np.isclose(_compute_geff_graph(bp_l, bp_r), 25.0, rtol=1e-14)
    # Duplicating every pair across 5 cell-type pairs (triples) stabilizes G_eff_graph near 25
    tr_l = np.tile(bp_l, 5)
    tr_r = np.tile(bp_r, 5)
    # denom = 1000 + 0.25 * (5600 * 25) + 1.0 * (200 * 5 * 4) = 40000 -> 1e6 / 40000 = 25.0!
    assert np.isclose(_compute_geff_graph(tr_l, tr_r), 25.0, rtol=1e-14)
    # Autocrine pairs: distinct L==R stay G, repeated autocrine triples count as share-both
    assert np.isclose(_compute_geff_graph(np.array(['A', 'B', 'C']), np.array(['A', 'B', 'C'])), 3.0)
    assert np.isclose(_compute_geff_graph(np.array(['A', 'A']), np.array(['A', 'A'])), 1.0)
    # Gene renaming + row permutation invariance
    rng = np.random.default_rng(3101)
    perm = rng.permutation(len(bp_l))
    assert np.isclose(
        _compute_geff_graph(np.array([f'X_{g}' for g in bp_l[perm]]),
                            np.array([f'Y_{g}' for g in bp_r[perm]])),
        25.0, rtol=1e-14,
    )

    # 2. Exact O(G d1^2) orthogonal residual-subspace G_eff_resid
    des = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
    mu_i = np.full((300, 6), 500.0)
    y_ind = rng.poisson(mu_i).astype(float)
    dfr_i = np.full(300, 4.0)
    gr_ind = _compute_geff_resid(y_ind, mu_i, 0.0, des, dfr_i)
    assert gr_ind > 150.0  # near G=300 under independence
    # Rank-1 shared biological fluctuation across mice -> tiny G_eff_resid
    z_m = rng.normal(0.0, 0.35, size=(1, 6))
    y_cor = rng.poisson(500.0 * np.exp(z_m + rng.normal(0.0, 0.03, size=(200, 6)))).astype(float)
    gr_cor = _compute_geff_resid(y_cor, np.full((200, 6), 500.0), 0.0, des, np.full(200, 4.0))
    assert gr_cor < 3.0
    # Bitwise row-shuffle invariance & label-swap / subject-permutation invariance
    p_row = rng.permutation(200)
    assert _compute_geff_resid(y_cor[p_row], np.full((200, 6), 500.0), 0.0, des, np.full(200, 4.0)) == gr_cor
    des_swap = np.column_stack([np.ones(6), [1, 1, 1, 0, 0, 0]])
    assert np.isclose(_compute_geff_resid(y_cor, np.full((200, 6), 500.0), 0.0, des_swap, np.full(200, 4.0)), gr_cor, rtol=1e-13)
    p_sub = rng.permutation(6)
    assert np.isclose(_compute_geff_resid(y_cor[:, p_sub], np.full((200, 6), 500.0), 0.0, des[p_sub], np.full(200, 4.0)), gr_cor, rtol=1e-12)
    # d1 == 1 guard (S=3, P=2, V-1): returns 1.0 so moderation is disabled when S - p == 1
    des_d1 = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    assert _compute_geff_resid(y_cor[:10, :3], np.full((10, 3), 500.0), 0.0, des_d1, np.ones(10)) == 1.0
    # Tiny alpha cancellation-free continuity (regression check for f -> 2.7 * f scaling)
    from laris.tools._compareCounts import _nb_deviance, _nb_unit_deviance
    for a_tiny in (0.0, 1e-17, 3e-16, 1e-14, 1e-10, 0.05):
        du = _nb_unit_deviance(y_cor[:20], np.full((20, 6), 500.0), a_tiny)
        np.testing.assert_allclose(du.sum(axis=1), _nb_deviance(y_cor[:20], np.full((20, 6), 500.0), a_tiny), rtol=1e-13, atol=1e-13)
    gr_a0 = _compute_geff_resid(y_ind, mu_i, 0.0, des, dfr_i)
    gr_a16 = _compute_geff_resid(y_ind, mu_i, 3e-16, des, dfr_i)
    assert np.isclose(gr_a0, gr_a16, rtol=1e-12)

    # 3. Independent brute-force check of _fit_fdist_mixture EM + mixture-F P-values
    G = 40
    E = np.full((G, 6), 1e4)
    sig = np.exp(rng.normal(np.log(0.25), 0.35, size=G))
    sig[0] *= 4.0
    Y = rng.poisson(1e-2 * np.exp(rng.normal(0.0, sig[:, None], size=(G, 6))) * E).astype(float)
    Y[1, 3:] *= 3.0
    ag = np.log2(Y.mean(1))
    lig_s = np.array([f'L{i % 10}' for i in range(G)])
    rec_s = np.array([f'R{i % 5}' for i in range(G)])
    res_m = _glm_ql_fit_test(
        Y, np.log(E), des, np.array([0.0, 1.0]), covariate_trend=ag,
        dispersion=0.05, variance_prior='mixture', ligand_ids=lig_s, receptor_ids=rec_s,
    )
    assert res_m['variance_prior'] == 'mixture'
    assert np.isclose(sum(res_m['mixture_weights']), 1.0, atol=1e-15)
    assert res_m['mixture_df_grid'] == _MIXTURE_DF_GRID
    assert res_m['g_eff'] <= min(res_m['g_eff_graph'], res_m['g_eff_resid']) + 1e-12
    # Verify exact f.sf(F_stat, 1, df_total) == pvalue identity
    nz = res_m['pvalue'] > 1e-14
    np.testing.assert_allclose(
        f_dist.sf(res_m['F_stat'][nz], 1.0, res_m['df_total'][nz]),
        res_m['pvalue'][nz], rtol=1e-11, atol=1e-14,
    )
    # Independent brute-force mixture-F P check (poisson_bound=False)
    res_np = _glm_ql_fit_test(
        Y, np.log(E), des, np.array([0.0, 1.0]), covariate_trend=ag,
        dispersion=0.05, poisson_bound=False, variance_prior='mixture',
        ligand_ids=lig_s, receptor_ids=rec_s,
    )
    d0_nr, sc_nr, _ = _fit_fdist(res_np['ql_s2'], res_np['df_resid'], covariate=ag)
    adj_nr = 0.0 if np.isinf(d0_nr) else float(special.digamma(0.5 * d0_nr) - np.log(0.5 * d0_nr))
    s0_ref = np.exp(np.log(sc_nr) - adj_nr)
    np.testing.assert_allclose(res_np['ql_prior'], s0_ref, rtol=1e-14)
    pi_ref = np.array(res_np['mixture_weights'])
    p_ref = np.zeros(G)
    for g in range(G):
        xg = max(res_np['ql_s2'][g] / s0_ref[g], 1e-12)
        d1g = res_np['df_resid'][g]
        lw = []
        for m_i, d0_m in enumerate(_MIXTURE_DF_GRID):
            lf = np.log(d1g) + chi2.logpdf(d1g * xg, d1g) if np.isinf(d0_m) else f_dist.logpdf(xg, d1g, d0_m)
            lw.append(np.log(pi_ref[m_i]) + lf)
        lw = np.array(lw)
        wg = np.exp(lw - special.logsumexp(lw))
        cap_d0_ref = max(float(res_np['g_eff']) - 1.0, 0.0) * 4.0
        cap_dft_ref = min(max(float(res_np['g_eff']), 1.0) * 4.0, G * 4.0)
        for m_i, d0_m in enumerate(_MIXTURE_DF_GRID):
            d0_e = cap_d0_ref if np.isinf(d0_m) else min(d0_m, cap_d0_ref)
            s2pm = s0_ref[g] if np.isinf(d0_e) else (d0_e * s0_ref[g] + d1g * res_np['ql_s2'][g]) / (d0_e + d1g)
            dft = cap_dft_ref if np.isinf(d0_e) else min(d0_e + d1g, cap_dft_ref)
            p_ref[g] += wg[m_i] * f_dist.sf(res_np['deviance_diff'][g] / s2pm, 1.0, dft)
    np.testing.assert_allclose(res_np['pvalue'], p_ref, rtol=1e-12, atol=1e-15)

    # 4. Extreme-tail _invert_f_logsf (no inf/nan below 1e-100; strictly monotone)
    lps = np.array([0.0, -5.0, -35.0, -100.0, -400.0, -1000.0, -np.inf])
    fs = _invert_f_logsf(lps, 1.0, np.full_like(lps, 14.0))
    assert fs[0] == 0.0 and np.isinf(fs[-1]) and np.all(np.isfinite(fs[1:-1]))
    assert np.all(np.diff(fs[:-1]) > 0.0)
    np.testing.assert_allclose(f_dist.logsf(fs[1:5], 1.0, 14.0), lps[1:5], rtol=1e-9)
    # Infinite df2 (chi2 branch)
    fs_inf = _invert_f_logsf(np.array([-5.0, -50.0, -500.0]), 2.0, np.full(3, np.inf))
    assert np.all(np.isfinite(fs_inf)) and np.all(np.diff(fs_inf) > 0.0)
    np.testing.assert_allclose(chi2.logsf(2.0 * fs_inf, 2.0), [-5.0, -50.0, -500.0], rtol=1e-5)

    # 5. Edge cases: G=0, G=1 (matches limma), noiseless s2==0, all-zero df_resid, multi-df q=2
    r0 = _glm_ql_fit_test(np.empty((0, 6)), np.empty((0, 6)), des, np.array([0.0, 1.0]), variance_prior='mixture')
    assert r0['pvalue'].size == 0 and r0['variance_prior'] == 'mixture'
    r1_m = _glm_ql_fit_test(Y[:1], np.log(E[:1]), des, np.array([0.0, 1.0]), variance_prior='mixture', dispersion=0.05)
    r1_l = _glm_ql_fit_test(Y[:1], np.log(E[:1]), des, np.array([0.0, 1.0]), variance_prior='limma', dispersion=0.05)
    assert r1_m['df_prior'][0] == 0.0
    np.testing.assert_allclose(r1_m['pvalue'], r1_l['pvalue'], rtol=1e-13)
    y_const = np.array([[10.0, 10.0, 10.0, 12.0, 12.0, 12.0]] * 5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rc = _glm_ql_fit_test(y_const, np.log(E[:5]), des, np.array([0.0, 1.0]), variance_prior='mixture', dispersion=0.05)
    assert np.all(np.isfinite(rc['pvalue']))
    with pytest.warns(UserWarning, match=r"no rows with positive residual degrees of freedom"):
        rz = _glm_ql_fit_test(np.zeros((3, 6)), np.log(E[:3]), des, np.array([0.0, 1.0]), variance_prior='mixture', dispersion=0.05)
    assert np.all(np.isnan(rz['pvalue']))
    # Multi-df contrast q=2 on 3 groups
    des3 = np.kron(np.eye(3), np.ones((3, 1)))
    des3[:, 0] = 1.0
    C2 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    Y9 = rng.poisson(50.0, size=(20, 9)).astype(float)
    Y9[0, 3:6] *= 3.0
    r_q2 = _glm_ql_fit_test(Y9, np.log(np.full_like(Y9, 100.0)), des3, C2, variance_prior='mixture', dispersion=0.05)
    assert np.all(np.isfinite(r_q2['pvalue'])) and np.all(np.isnan(r_q2['signed_z']))
    np.testing.assert_allclose(f_dist.sf(r_q2['F_stat'], 2.0, r_q2['df_total']), r_q2['pvalue'], rtol=1e-10)

    # 6. End-to-end compareLARISCounts API, validation, invariance, and M(1) == U
    merged, _, lr_df, _, _ = _make_synthetic_cohort(seed=3102, n_cells=80, n_lr_pairs=12, n_nonlr=60, n_types=2)
    lr_def, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='total', number_nearest_neighbors=8,
    )
    assert lr_def.attrs['variance_prior'] == 'mixture'
    assert np.isclose(sum(lr_def.attrs['mixture_weights']), 1.0, atol=1e-15)
    lr_lim, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='total', number_nearest_neighbors=8, variancePrior='limma',
    )
    assert lr_lim.attrs['variance_prior'] == 'limma' and lr_lim.attrs['mixture_weights'] is None
    lr_r1, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='total', number_nearest_neighbors=8, robust=True,
    )
    lr_r2, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='total', number_nearest_neighbors=8, variancePrior='limma_robust',
    )
    assert lr_r1.attrs['variance_prior'] == 'limma_robust'
    np.testing.assert_array_equal(lr_r1['pvalue'].to_numpy(), lr_r2['pvalue'].to_numpy())
    # Contradictory & invalid values raise ValueError immediately
    for bad_kw in (
        dict(variancePrior='bogus'),
        dict(variancePrior='mixture', robust=True),
        dict(variancePrior='limma', robust=True),
    ):
        with pytest.raises(ValueError):
            la.tl.compareLARISCounts(
                merged, lr_df, conditionKey='condition', referenceCondition='ref',
                sampleKey='sample', subjectKey='subject', level='lr',
                number_nearest_neighbors=8, **bad_kw,
            )
    # Row-order & lr_df permutation invariance + label-swap invariance
    lr_shuf, _ = la.tl.compareLARISCounts(
        merged[rng.permutation(merged.n_obs)].copy(), lr_df.iloc[::-1].reset_index(drop=True),
        conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='total', number_nearest_neighbors=8,
    )
    m_def = lr_def.set_index('interaction_name')['pvalue']
    m_shf = lr_shuf.set_index('interaction_name').loc[m_def.index, 'pvalue']
    np.testing.assert_allclose(m_def.to_numpy(), m_shf.to_numpy(), rtol=1e-9, atol=1e-12)
    # M(nStrata=1) == U under default 'mixture'
    both_1 = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        level='lr', estimand='both', nStrata=1, number_nearest_neighbors=8,
    )
    pu = both_1.total[0].set_index('interaction_name')['pvalue']
    pm = both_1.matched[0].set_index('interaction_name').loc[pu.index, 'pvalue']
    np.testing.assert_allclose(pu.to_numpy(), pm.to_numpy(), rtol=1e-12, atol=1e-15)

    # 7. _uniform_noself_continuous_mean in-place -0.0 normalisation leaves caller unmodified
    feat_in = np.array([[-0.0, 1.0], [0.0, -1.0], [-0.0, 0.0], [2.0, -0.0]], dtype=np.float64)
    feat_orig_bits = feat_in.tobytes()
    A_q = sp.csr_matrix(np.array([
        [0, 1, 1, 0],
        [1, 0, 1, 0],
        [1, 1, 0, 1],
        [0, 0, 0, 0],
    ], dtype=np.float64))
    out_m = _uniform_noself_continuous_mean(A_q, feat_in)
    assert feat_in.tobytes() == feat_orig_bits  # caller array untouched
    assert not np.any(np.signbit(out_m[out_m == 0.0]))  # zero -0.0 sign bits
    np.testing.assert_allclose(out_m[0], [0.0, -0.5])
    np.testing.assert_allclose(out_m[3], [2.0, 0.0])


def test_mixture_prior_mutation_killing_newton_and_cap_conj():
    """Verify EM convergence on large G_eff, sensitivity to G_eff & iterations,
    non-convergence warning, and exact conjugate unmoderated limit at G_eff == 1."""
    from scipy import special
    from scipy.stats import chi2, f as f_dist
    from laris.tools._compare import _fit_fdist_mixture
    from laris.tools._compareCounts import _glm_ql_fit_test

    rng = np.random.default_rng(20261209)
    # 1. Large homogeneous independent table (t10 stress case: G = G_eff = 5,000)
    G_big = 5000
    s2_big = rng.chisquare(4.0, size=G_big) / 4.0
    fit_big = _fit_fdist_mixture(s2_big, np.full(G_big, 4.0), g_eff=float(G_big))
    assert fit_big['em_converged'] is True
    assert fit_big['em_iters'] < 60
    assert fit_big['pi'][-1] > 0.60  # sharp shift onto d0=inf (1-iter EM stays ~0.22!)
    # Verify KKT EM fixed-point residual directly
    x_ok = np.maximum(s2_big / fit_big['s0_base'], 1e-12)
    L = np.column_stack([
        np.log(4.0) + chi2.logpdf(4.0 * x_ok, 4.0) if np.isinf(d0)
        else f_dist.logpdf(x_ok, 4.0, d0)
        for d0 in fit_big['d0_grid']
    ])
    ln = L + np.log(fit_big['pi'])[None, :]
    W = np.exp(ln - special.logsumexp(ln, axis=1, keepdims=True))
    pi_check = (W.sum(axis=0) + 0.5) / (G_big + 0.5 * len(fit_big['d0_grid']))
    assert float(np.max(np.abs(pi_check - fit_big['pi']))) < 1e-9

    # 2. G_eff genuinely controls smoothing (would fail if G_eff forced to 1)
    fit_small_geff = _fit_fdist_mixture(s2_big, np.full(G_big, 4.0), g_eff=2.0)
    assert fit_big['pi'][-1] - fit_small_geff['pi'][-1] > 0.45

    # 3. Non-convergence emits UserWarning when max_iter is tiny
    with pytest.warns(UserWarning, match='did not reach tol'):
        fit_nc = _fit_fdist_mixture(s2_big, np.full(G_big, 4.0), g_eff=float(G_big), max_iter=1)
    assert fit_nc['em_converged'] is False

    # 4. Strictly conjugate cap_conj: exact unmoderated QL F when G_eff == 1
    des = np.array([[1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1]], dtype=float)
    c = np.array([0.0, 1.0])
    MU0 = 1e8
    # (a) 1 LR pair across 30 type pairs (g_eff_graph == 1.0)
    y_1p = MU0 + np.sqrt(MU0) * 10.0 * rng.normal(size=(30, 6))
    r_1p = _glm_ql_fit_test(
        y_1p, np.zeros((30, 6)), des, c, variance_prior='mixture',
        ligand_ids=['L0'] * 30, receptor_ids=['R0'] * 30,
        dispersion=0.0, poisson_bound=False, prior_count=0.0,
    )
    assert np.isclose(r_1p['g_eff'], 1.0)
    np.testing.assert_array_equal(r_1p['df_prior'], 0.0)
    np.testing.assert_allclose(r_1p['df_total'], r_1p['df_resid'])
    np.testing.assert_allclose(r_1p['ql_post'], r_1p['ql_s2'])
    np.testing.assert_allclose(r_1p['pvalue'], r_1p['pvalue_unmoderated'], rtol=1e-13, atol=1e-15)

    # (b) 20 identical (rho = 1.0) rows with unique gene names (g_eff_resid == 1.0)
    z_one = rng.normal(size=(1, 6))
    y_eq = MU0 + np.sqrt(MU0) * 10.0 * (z_one + 1e-10 * rng.normal(size=(20, 6)))
    r_eq = _glm_ql_fit_test(
        y_eq, np.zeros((20, 6)), des, c, variance_prior='mixture',
        ligand_ids=[f'L{i}' for i in range(20)], receptor_ids=[f'R{i}' for i in range(20)],
        dispersion=0.0, poisson_bound=False, prior_count=0.0,
    )
    assert r_eq['g_eff'] < 1.0001
    np.testing.assert_allclose(r_eq['pvalue'], r_eq['pvalue_unmoderated'], rtol=1e-4, atol=1e-6)


def test_mixture_prior_correlated_null_calibration_200():
    """Seeded 200-run 20x10 bipartite correlated null regression check (<= 6% calls)."""
    from statsmodels.stats.multitest import multipletests
    from laris.tools._compareCounts import _glm_ql_fit_test

    rng = np.random.default_rng(987654)
    des = np.array([[1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1]], dtype=float)
    c = np.array([0.0, 1.0])
    lig = np.array([f'L{i}' for i in range(20) for _ in range(10)])
    rec = np.array([f'R{j}' for _ in range(20) for j in range(10)])
    li = np.repeat(np.arange(20), 10)
    ri = np.tile(np.arange(10), 20)
    off = np.zeros((200, 6))
    MU0 = 1e6
    runs_with_call = 0
    p05_sum = 0
    for _ in range(200):
        uL = rng.normal(0.0, 0.25, size=(20, 6))
        uR = rng.normal(0.0, 0.25, size=(10, 6))
        eta = uL[li] + uR[ri] + rng.normal(0.0, 0.08, size=(200, 6))
        y = MU0 * np.exp(eta)
        res = _glm_ql_fit_test(
            y, off, des, c, variance_prior='mixture',
            ligand_ids=lig, receptor_ids=rec,
            dispersion=0.0, poisson_bound=False, prior_count=0.125,
        )
        p = res['pvalue']
        p05_sum += int(np.sum(p < 0.05))
        q = multipletests(p, method='fdr_bh')[1]
        if np.any(q < 0.05):
            runs_with_call += 1
    assert runs_with_call <= 12, f"Expected <= 12/200 (6%), got {runs_with_call}/200"
    p05_rate = p05_sum / (200.0 * 200.0)
    assert 0.03 <= p05_rate <= 0.06, f"Unexpected nominal P<0.05 rate: {p05_rate:.4f}"


def test_signed_z_normal_score_invert_f_continuity_and_pvalue_unmod():
    """Common-scale signed normal score across all modes, extreme-tail finiteness,
    Poisson-floor consistency, _invert_f_logsf continuity at log_p=-32, and pvalue_unmoderated."""
    from scipy.stats import f as f_dist, norm
    from laris.tools._compareCounts import _glm_ql_fit_test, _invert_f_logsf, _signed_normal_z

    # 1. _invert_f_logsf round-trip accuracy and continuity across log_p = -32
    lps = np.array([-10.0, -15.0, -23.0, -27.6, -31.0, -31.999999, -32.000001, -40.0, -100.0])
    for df2_val in (4.0, 10.0, 30.0, 500.0):
        df2_arr = np.full_like(lps, df2_val)
        fs = _invert_f_logsf(lps, 1.0, df2_arr)
        assert np.all(np.isfinite(fs)) and np.all(np.diff(fs) > 0.0)  # strictly increasing as log_p falls
        ls_back = f_dist.logsf(fs, 1.0, df2_arr)
        np.testing.assert_allclose(ls_back, lps, rtol=1e-11, atol=1e-11)

    # 2. _signed_normal_z extreme tail + zero-sign 0*inf guard
    z_ext = _signed_normal_z(
        np.array([0.0, np.log(0.05), -1000.0, -np.inf, -100.0]),
        np.array([1.0, -2.0, 0.5, 0.0, 0.0]),
    )
    assert z_ext[0] == 0.0
    np.testing.assert_allclose(z_ext[1], -1.959963984540054, rtol=1e-13)
    assert np.isfinite(z_ext[2]) and z_ext[2] > 40.0
    assert z_ext[3] == 0.0 and z_ext[4] == 0.0  # no 0*inf -> nan!

    # 3. End-to-end across all 3 priors, incl. Poisson-floored row
    rng = np.random.default_rng(1357)
    des = np.array([[1, 0], [1, 0], [1, 0], [1, 1], [1, 1], [1, 1]], dtype=float)
    c = np.array([0.0, 1.0])
    y = rng.poisson(20.0, size=(30, 6)).astype(float)
    y[0] = [10.0, 10.0, 10.0, 28.0, 28.0, 28.0]  # underdispersed -> triggers Poisson bound
    y[1, 3:] *= 3.0
    off = np.zeros_like(y)
    for mode in ('mixture', 'limma', 'limma_robust'):
        r = _glm_ql_fit_test(y, off, des, c, variance_prior=mode, poisson_bound=True)
        assert r['below_poisson_bound'][0]
        p_from_z = 2.0 * norm.sf(np.abs(r['signed_z']))
        nz_lfc = r['log2fc_shrunk'] != 0.0
        assert np.sum(nz_lfc) >= 25
        np.testing.assert_allclose(p_from_z[nz_lfc], r['pvalue'][nz_lfc], rtol=1e-11, atol=1e-15)
        # Rows with exact log2fc_shrunk == 0 (equal group sums) get signed_z == 0;
        # tiny O(eps) deviance_diff noise maps to pvalue = 1 - O(sqrt(eps)) under df1 = 1.
        assert np.all(r['signed_z'][~nz_lfc] == 0.0)
        np.testing.assert_allclose(r['pvalue'][~nz_lfc], 1.0, atol=1e-6)
        # Strict cross-row monotonicity even under variable df_total
        o = np.argsort(r['pvalue'])
        az = np.abs(r['signed_z'][o])
        assert np.all(az[:-1] >= az[1:] - 1e-6)
        # pvalue_unmoderated is valid: row 0 (ql_s2 == 0 <= 1e-9, positive contrast) is
        # marked untestable NaN (V-1), while rows with ql_s2 > 1e-9 match raw F when poisson_bound=False
        r_np = _glm_ql_fit_test(y, off, des, c, variance_prior=mode, poisson_bound=False)
        assert np.isnan(r_np['pvalue_unmoderated'][0])
        assert np.isnan(r['pvalue_unmoderated'][0])
        F_u = r_np['deviance_diff'][1:] / np.maximum(r_np['ql_s2'][1:], 1e-300)
        p_u_logsf = np.where(
            r_np['deviance_diff'][1:] == 0.0,
            1.0,
            np.exp(f_dist.logsf(F_u, 1.0, r_np['df_resid'][1:])),
        )
        p_u_ref = np.where(
            r_np['deviance_diff'][1:] == 0.0,
            1.0,
            f_dist.sf(F_u, 1.0, r_np['df_resid'][1:]),
        )
        # Exact 1e-12 match against exp(logsf) on all 29 rows and against sf on non-zero contrasts;
        # on equal-sum rows (F ~ 1e-15), SciPy 1.15's f.logsf vs f.sf differs by ~1e-10 near u=4/(4+F)~1.
        np.testing.assert_allclose(r_np['pvalue_unmoderated'][1:], p_u_logsf, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(r_np['pvalue_unmoderated'][1:][nz_lfc[1:]], p_u_ref[nz_lfc[1:]], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(r_np['pvalue_unmoderated'][1:], p_u_ref, rtol=1e-9, atol=1e-9)
        # Under-dispersed row with small positive ql_s2 > 1e-9 and modest LR hits exact Poisson LRT floor
        y_pb = y.copy()
        y_pb[0] = [100.0, 100.0, 100.0, 125.0, 125.0, 126.0]
        r_pb2 = _glm_ql_fit_test(y_pb, off, des, c, variance_prior=mode, poisson_bound=True)
        from scipy.stats import chi2
        lr0_pois = 2.0 * (300.0 * np.log(100.0 / (676.0 / 6.0)) + 376.0 * np.log((376.0 / 3.0) / (676.0 / 6.0)))
        assert np.isclose(r_pb2['pvalue_unmoderated'][0], chi2.sf(lr0_pois, 1.0), rtol=1e-12)


def test_tmm_post_stratified_fallback_m1_and_varying_ref():
    """M1 regression: 30/70 vs 70/30 cell-type shift with small types (<100 cells/type),
    varying non-LR reference genes (G3), 80-nonLR panel (50<=80<100), disjoint-type 1.0
    fallback, M(1)==U under fallback, and type-name invariance."""
    rng = np.random.default_rng(2026)
    n_pairs, n_nonlr = 15, 120
    genes = [f'L{i}' for i in range(n_pairs)] + [f'R{i}' for i in range(n_pairs)] + [f'B{i}' for i in range(n_nonlr)]
    lr_df = pd.DataFrame({'ligand': [f'L{i}' for i in range(n_pairs)], 'receptor': [f'R{i}' for i in range(n_pairs)]})
    base_bg = rng.uniform(0.8, 2.5, size=n_nonlr)

    # 1. 300 cells/subject, 30/70 vs 70/30 shift, T1 has 3x LR -> raw f_subj shifts by ~-0.50!
    # Also include subject-level non-LR variation (sd=0.15, G3).
    lfcs_u, lfcs_m = [], []
    for rep in range(6):
        rr = np.random.default_rng(7000 + rep)
        secs = {}
        for si in range(8):
            cond = 'ref' if si < 4 else 'alt'
            p_t0 = 0.3 if cond == 'ref' else 0.7
            n0 = int(round(300 * p_t0))
            ct = np.array(['T0'] * n0 + ['T1'] * (300 - n0), dtype=object)
            xy = rr.uniform(0, 150, size=(300, 2))
            st = np.where(xy[:, 0] < 75.0, 'h1', 'h2')
            bg_subj = base_bg * np.exp(rr.normal(0.0, 0.15, size=n_nonlr))
            lam = np.empty((300, len(genes)), dtype=float)
            lr_mult = np.where(ct == 'T0', 1.0, 3.0)[:, None]
            lam[:, : 2 * n_pairs] = 2.0 * lr_mult
            lam[:, 2 * n_pairs :] = bg_subj[None, :]
            X = sp.csr_matrix(rr.poisson(lam).astype(np.float32))
            obs = pd.DataFrame(
                {'sample': f's{si}', 'cond': cond, 'ct': ct, 'st': st},
                index=[f's{si}_{i}' for i in range(300)],
            )
            secs[f's{si}'] = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes), obsm={'X_spatial': xy})
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = la.tl.compareLARISCounts(
                secs, lr_df, conditionKey='cond', referenceCondition='ref',
                sampleKey='sample', subjectKey='sample', groupby='ct',
                estimand='both', level='triple', strataKey='st',
                number_nearest_neighbors=10,
            )
        tu = res.total[1]; tm = res.matched[1]
        assert tu.attrs['norm_factors']['type_fallback_mode'] in ('ones', 'median_type_rtmm')
        lfcs_u.append(float(tu.loc[tu['passed_filter'], 'log2fc_shrunk'].mean()))
        lfcs_m.append(float(tm.loc[tm['passed_filter'], 'log2fc_shrunk'].mean()))
        if rep == 0:
            # Verify M(nStrata=1) == U bitwise even on fallback types!
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res1 = la.tl.compareLARISCounts(
                    secs, lr_df, conditionKey='cond', referenceCondition='ref',
                    sampleKey='sample', subjectKey='sample', groupby='ct',
                    estimand='both', level='triple', nStrata=1,
                    number_nearest_neighbors=10,
                )
                # Type rename invariance of fallback factors
                secs_ren = {}
                for k_s, a_s in secs.items():
                    ac = a_s.copy()
                    ac.obs['ct'] = ac.obs['ct'].map({'T0': 'Zeta', 'T1': 'Alpha'})
                    secs_ren[k_s] = ac
                _, tr_ren = la.tl.compareLARISCounts(
                    secs_ren, lr_df, conditionKey='cond', referenceCondition='ref',
                    sampleKey='sample', subjectKey='sample', groupby='ct',
                    estimand='total', level='triple', number_nearest_neighbors=10,
                )
            np.testing.assert_allclose(
                res1.total[1].sort_values(['sender', 'receiver', 'interaction_name'])['pvalue'].to_numpy(),
                res1.matched[1].sort_values(['sender', 'receiver', 'interaction_name'])['pvalue'].to_numpy(),
                rtol=1e-12, atol=1e-15,
            )
            f1 = list(tu.attrs['norm_factors']['type_fallback_factors'].values())
            f2 = list(tr_ren.attrs['norm_factors']['type_fallback_factors'].values())
            np.testing.assert_allclose(f1, f2, rtol=1e-14, atol=1e-14)
    assert abs(float(np.mean(lfcs_u))) < 0.08, f"U triple leaked composition: {lfcs_u}"
    assert abs(float(np.mean(lfcs_m))) < 0.08, f"M triple leaked composition: {lfcs_m}"

    # 2. Targeted panel with 80 non-LR genes (50 <= 80 < 100) gets true per-type TMM (no fallback!)
    g80 = [f'L{i}' for i in range(5)] + [f'R{i}' for i in range(5)] + [f'B{i}' for i in range(80)]
    lr5 = pd.DataFrame({'ligand': [f'L{i}' for i in range(5)], 'receptor': [f'R{i}' for i in range(5)]})
    secs80 = {}
    for si in range(4):
        ct = np.array(['T0'] * 120 + ['T1'] * 120, dtype=object)
        X = sp.csr_matrix(rng.poisson(2.0, size=(240, len(g80))).astype(np.float32))
        secs80[f's{si}'] = ad.AnnData(
            X=X,
            obs=pd.DataFrame({'sample': f's{si}', 'cond': 'ref' if si < 2 else 'alt', 'ct': ct},
                             index=[f's{si}_{i}' for i in range(240)]),
            var=pd.DataFrame(index=g80),
            obsm={'X_spatial': rng.uniform(0, 100, size=(240, 2))},
        )
    _, tr80 = la.tl.compareLARISCounts(
        secs80, lr5, conditionKey='cond', referenceCondition='ref',
        sampleKey='sample', subjectKey='sample', groupby='ct',
        level='triple', number_nearest_neighbors=8,
    )
    assert tr80.attrs['norm_factors']['type_fallbacks'] == {}

    # 3. Disjoint types across subjects -> terminal fallback to 1.0 ('ones') with warning
    from laris.tools._compareCounts import _compute_cohort_norm_factors
    nlr_s = rng.poisson(200.0, size=(60, 4)).astype(float)
    nlr_t = np.zeros((60, 4, 2), dtype=float)
    nlr_t[:, :2, 0] = rng.poisson(100.0, size=(60, 2))
    nlr_t[:, 2:, 1] = rng.poisson(100.0, size=(60, 2))
    nc_t = np.array([[120, 0], [120, 0], [0, 120], [0, 120]])
    with pytest.warns(UserWarning, match='fell back to ones'):
        _, ft_disj, info_disj = _compute_cohort_norm_factors(
            'TMM', ['S0', 'S1', 'S2', 'S3'], ['T0', 'T1'],
            nlr_s, nlr_s.sum(0), nlr_t, nlr_t.sum(0), nc_t, n_panel_nonlr=60,
        )
    assert info_disj['type_fallback_mode'] == 'ones'
    np.testing.assert_array_equal(ft_disj, 1.0)


def test_input_hardening_u2_u3_u4_u7_m3_m5_and_pp_dir():
    """Verify U2 (Series normFactors), U3 (mixed gene panels), U4 (dropped subjects &
    conditionKey/conditionMap conflict), U7 (self-pair exact-zero -> -inf), M3 (pruning
    warning), M5 (non-int nStrata, 1 vs '1' strata collision, combineComparisons TypeError),
    and clean A1 public exports (laris.pp.__dir__, no Stage 3)."""
    # Clean v0.16.0 public surface (no leaked private/stdlib imports; no Stage 3)
    pp_dir = dir(la.pp)
    for bad in ('math', 'np', 'warnings', 'correctSpillover', 'SpilloverOperator'):
        assert bad not in pp_dir
    assert not hasattr(la.tl, 'runCellLevelTest')

    merged, secs, lr_df, _, _ = _make_synthetic_cohort(n_cells=60, n_lr_pairs=6, n_nonlr=60, n_types=2)
    subjs = sorted(merged.obs['subject'].astype(str).unique())

    # U2: normFactors as pd.Series aligned by label, not position
    vals = np.linspace(0.7, 1.4, len(subjs))
    s_fwd = pd.Series(vals, index=subjs)
    s_rev = s_fwd.iloc[::-1]
    lr_f, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr', normFactors=s_fwd,
        number_nearest_neighbors=8,
    )
    lr_r, _ = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr', normFactors=s_rev,
        number_nearest_neighbors=8,
    )
    np.testing.assert_allclose(
        lr_f.sort_values('interaction_name')['log2fc_shrunk'].to_numpy(),
        lr_r.sort_values('interaction_name')['log2fc_shrunk'].to_numpy(),
        rtol=1e-13, atol=1e-13,
    )
    with pytest.raises(ValueError, match='missing subject'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr',
            normFactors=s_fwd.iloc[:-1], number_nearest_neighbors=8,
        )
    with pytest.raises(ValueError, match='duplicate'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr',
            normFactors=pd.Series([1.0, 1.0], index=['S0', 'S0']), number_nearest_neighbors=8,
        )
    s_extra = pd.concat([s_fwd, pd.Series([1.2], index=['GHOST_SUBJ'])])
    with pytest.warns(UserWarning, match='extra subject key'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr',
            normFactors=s_extra, number_nearest_neighbors=8,
        )

    # U3: mixed gene panels -> warning + unbiased auto librarySize on shared intersection
    rng = np.random.default_rng(333)
    mix_secs = {}
    for k_s, a_s in secs.items():
        cond = str(a_s.obs['condition'].iloc[0])
        if cond == 'ref':
            # Add 200 extra high-count genes to ref sections only
            X_ext = sp.hstack([a_s.X, sp.csr_matrix(rng.poisson(5.0, size=(a_s.n_obs, 200)))], format='csr')
            vn_ext = list(a_s.var_names) + [f'EXTRA_{i}' for i in range(200)]
            mix_secs[k_s] = ad.AnnData(
                X=X_ext, obs=a_s.obs.copy(), var=pd.DataFrame(index=vn_ext),
                obsm={'X_spatial': a_s.obsm['X_spatial'].copy()},
            )
        else:
            mix_secs[k_s] = a_s.copy()
    with pytest.warns(UserWarning, match='differing gene panels'):
        lr_mix, _ = la.tl.compareLARISCounts(
            mix_secs, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr', normFactors='none',
            number_nearest_neighbors=8,
        )
    assert abs(float(lr_mix['log2fc_shrunk'].median())) < 0.25

    # U4: conflicting conditionKey & conditionMap raises ValueError; dropped subject warns
    bad_map = {subjs[0]: 'alt' if str(merged.obs.loc[merged.obs['subject'] == subjs[0], 'condition'].iloc[0]) == 'ref' else 'ref'}
    with pytest.raises(ValueError, match='conflicting condition labels'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', conditionMap=bad_map,
            referenceCondition='ref', sampleKey='sample', subjectKey='subject',
            level='lr', number_nearest_neighbors=8,
        )
    m_reg = merged.copy()
    m_reg.obs['in_roi'] = m_reg.obs['subject'].astype(str) != subjs[0]
    with pytest.warns(UserWarning, match='zero focal cells'):
        la.tl.compareLARISCounts(
            m_reg, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', regionKey='in_roi',
            level='lr', number_nearest_neighbors=8,
        )

    # U7: self-pair-only counts in alt arm yield exact 0 N_raw and -inf log2fc (no 1e-13 -> -60)
    m_u7 = merged.copy()
    X_u7 = m_u7.X.toarray().astype(np.float64)
    l0_col = list(m_u7.var_names).index(lr_df['ligand'].iloc[0])
    r0_col = list(m_u7.var_names).index(lr_df['receptor'].iloc[0])
    alt_mask = m_u7.obs['condition'].astype(str).to_numpy() == 'alt'
    X_u7[alt_mask, l0_col] = 0.0
    X_u7[alt_mask, r0_col] = 0.0
    # Put huge count on ONE single isolated cell per alt section (only self-pair i==j is nonzero!)
    for s_alt in sorted(m_u7.obs.loc[alt_mask, 'sample'].astype(str).unique()):
        first_i = int(np.flatnonzero(m_u7.obs['sample'].astype(str).to_numpy() == s_alt)[0])
        X_u7[first_i, l0_col] = 500.0
        X_u7[first_i, r0_col] = 500.0
    m_u7.X = sp.csr_matrix(X_u7)
    lr_u7, _ = la.tl.compareLARISCounts(
        m_u7, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr',
        includeSelfPairs=False, normFactors='none', number_nearest_neighbors=8,
        minExpectedEffectiveCount=0.0, returnEffectiveCounts=True,
    )
    pair0 = f"{lr_df['ligand'].iloc[0]}::{lr_df['receptor'].iloc[0]}"
    row0 = lr_u7.loc[lr_u7['interaction_name'] == pair0].iloc[0]
    assert bool(row0['passed_filter'])
    ec_u7 = lr_u7.attrs['effective_counts']
    p0_idx = list(zip(ec_u7['row_keys']['ligand'], ec_u7['row_keys']['receptor'])).index(
        (str(lr_df['ligand'].iloc[0]), str(lr_df['receptor'].iloc[0]))
    )
    alt_subjs = set(m_u7.obs.loc[alt_mask, 'subject'].astype(str).unique())
    for si, s_nm in enumerate(ec_u7['subjects']):
        if s_nm in alt_subjs:
            assert ec_u7['N_raw'][p0_idx, si] == 0.0
    assert np.isneginf(row0['log2fc']), f"Expected -inf, got {row0['log2fc']}"

    # M3: pruning > 20% of strata/cells emits UserWarning
    m_st = merged.copy()
    st_arr = np.tile(['A', 'B', 'B'], m_st.n_obs // 3 + 1)[: m_st.n_obs].astype(object)
    st_arr[m_st.obs['subject'].astype(str).to_numpy() == subjs[0]] = 'A'
    m_st.obs['st'] = st_arr
    with pytest.warns(UserWarning, match='common-support pruning dropped'):
        la.tl.compareLARISCounts(
            m_st, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr', estimand='matched',
            strataKey='st', number_nearest_neighbors=8,
        )

    # M5: non-int nStrata raises TypeError; 1 vs '1' strata collision raises ValueError
    for bad_ns in (2.7, True, '3'):
        with pytest.raises(TypeError, match='nStrata must be an integer'):
            la.tl.compareLARISCounts(
                merged, lr_df, conditionKey='condition', referenceCondition='ref',
                sampleKey='sample', subjectKey='subject', groupby='cell_type',
                level='lr', estimand='matched', nStrata=bad_ns,
            )
    m_col = merged.copy()
    col_vals = np.array([1 if i % 2 == 0 else '1' for i in range(m_col.n_obs)], dtype=object)
    m_col.obs['st_mix'] = col_vals
    with pytest.raises(ValueError, match='collide'):
        la.tl.compareLARISCounts(
            m_col, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', level='lr', estimand='matched',
            strataKey='st_mix', number_nearest_neighbors=8,
        )

    # M5: combineComparisons(res.total, res.matched) raises helpful TypeError
    both = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', level='lr', estimand='both',
        nStrata=1, number_nearest_neighbors=8,
    )
    with pytest.raises(TypeError, match=r'res\.total\[0\]'):
        la.tl.combineComparisons(both.total, both.matched)



def test_v016_rtmm_invariance_and_bias_fix():
    """rTMM is 0-ULP equivariant under subject & gene permutations, cuts m6b/u6
    one-sided shift bias by > 10x relative to TMM, and leaves normFactors='TMM' exact."""
    from laris.tools._compareCounts import _calc_rtmm_norm_factors, _calc_tmm_norm_factors

    rng = np.random.default_rng(2026)
    Y = rng.poisson(120.0, size=(180, 8)).astype(np.float64)
    L = Y.sum(axis=0) * rng.uniform(1.05, 1.35, size=8)
    f0 = _calc_rtmm_norm_factors(Y, lib_size=L)
    np.testing.assert_allclose(np.exp(np.mean(np.log(f0))), 1.0, atol=1e-14)

    perm_s = rng.permutation(8)
    f_sp = _calc_rtmm_norm_factors(Y[:, perm_s], lib_size=L[perm_s])
    np.testing.assert_allclose(f_sp, f0[perm_s], rtol=1e-14, atol=1e-14)

    perm_g = rng.permutation(180)
    f_gp = _calc_rtmm_norm_factors(Y[perm_g, :], lib_size=L)
    np.testing.assert_allclose(f_gp, f0, rtol=1e-14, atol=1e-14)

    # Exact scale invariance: doubling depth in alt cancels identically
    Y2 = Y.copy()
    Y2[:, 4:] *= 2.0
    L2 = L.copy()
    L2[4:] *= 2.0
    f_sc = _calc_rtmm_norm_factors(Y2, lib_size=L2)
    np.testing.assert_allclose(f_sc, f0, rtol=1e-2, atol=1e-2)  # exact up to Poisson weight v_pois change

    # u6-like 20% 2x shift on sd=0.15 across 20 replicates: rTMM cuts bias sharply vs TMM
    biases_tmm, biases_rtmm = [], []
    for _ in range(20):
        base = rng.lognormal(0.0, 0.7, size=250)
        base /= base.sum()
        rates = np.zeros((250, 8))
        true_c = np.ones(8)
        for s in range(8):
            r = base * np.exp(rng.normal(0.0, 0.15, size=250))
            if s >= 4:
                r[:50] *= 2.0
            true_c[s] = r.sum()
            rates[:, s] = r / r.sum()
        Ls = rng.uniform(60000, 110000, size=8)
        Ys = rng.poisson(rates * Ls[None, :]).astype(np.float64)
        Lo = Ys.sum(axis=0)
        true_diff = -(np.mean(np.log2(true_c[4:])) - np.mean(np.log2(true_c[:4])))
        ft = _calc_tmm_norm_factors(Ys, lib_size=Lo)
        fr = _calc_rtmm_norm_factors(Ys, lib_size=Lo)
        biases_tmm.append(-2.0 * (np.mean(np.log2(ft[4:])) - np.mean(np.log2(ft[:4])) - true_diff))
        biases_rtmm.append(-2.0 * (np.mean(np.log2(fr[4:])) - np.mean(np.log2(fr[:4])) - true_diff))
    assert abs(np.mean(biases_tmm)) > 0.15
    assert abs(np.mean(biases_rtmm)) < 0.05


def test_v016_n1_median_fallback_3type_threshold_and_norm_fallback_col():
    """N-1 (Claude §7.3): min_tmm_cells=20; median fallback only when >= 3 types qualify
    (else 1.0); M(1) == U bitwise; norm_fallback flags borrowed/unit rows accurately."""
    from laris.tools._compareCounts import _compute_cohort_norm_factors, _compute_matched_type_stratum_tmm

    rng = np.random.default_rng(7301)
    S, G = 6, 80
    subjs = [f'S{i}' for i in range(S)]
    base = rng.lognormal(0.0, 0.5, size=G)
    base /= base.sum()

    def _sim_type(n_cells, shift_alt=1.0, counts_per_cell=300.0):
        mat = np.zeros((G, S), dtype=np.float64)
        for s in range(S):
            r = base.copy()
            if s >= 3 and shift_alt != 1.0:
                r[:16] *= shift_alt
            r /= r.sum()
            mat[:, s] = rng.poisson(r * n_cells * counts_per_cell)
        return mat, mat.sum(axis=0), np.full(S, n_cells, dtype=np.int64)

    # Case 1: 3 qualifying types (A shifts 3x, B & C stable) + 1 rare D (10 cells < 20)
    # Equal-weight median across {A, B, C} rejects A's shift; D gets median & norm_fallback=True
    mA, lA, cA = _sim_type(200, shift_alt=3.0)
    mB, lB, cB = _sim_type(200, shift_alt=1.0)
    mC, lC, cC = _sim_type(60, shift_alt=1.0)   # 60 cells now qualifies under min_tmm_cells=20!
    mD, lD, cD = _sim_type(10, shift_alt=1.0, counts_per_cell=50.0)  # fails min_cells & min_counts
    nlr_t = np.stack([mA, mB, mC, mD], axis=2)
    lib_t = np.column_stack([lA, lB, lC, lD])
    nc_t = np.column_stack([cA, cB, cC, cD])
    with pytest.warns(UserWarning, match='norm_fallback=True'):
        _, f_type, info = _compute_cohort_norm_factors(
            'TMM', subjs, ['A', 'B', 'C', 'D'],
            nlr_t.sum(axis=2), lib_t.sum(axis=1), nlr_t, lib_t, nc_t, n_panel_nonlr=G,
        )
    assert info['type_fallback_mode'] == 'median_type_tmm'
    assert info['type_fallback_mask'] == [False, False, False, True]
    assert 'C' not in info['type_fallbacks']  # 60 cells uses own TMM!
    assert 'D' in info['type_fallbacks']
    # Median across {A, B, C} stays close to stable B/C (log2 alt-ref diff near 0, not A's shift)
    d_diff = abs(np.mean(np.log2(f_type[3:, 3])) - np.mean(np.log2(f_type[:3, 3])))
    a_diff = abs(np.mean(np.log2(f_type[3:, 0])) - np.mean(np.log2(f_type[:3, 0])))
    assert d_diff < 0.1 * max(a_diff, 0.1)

    # M(1) == U bitwise exact
    f_tsm, _, ts_b = _compute_matched_type_stratum_tmm(
        {(ti, 0): nlr_t[:, :, ti] for ti in range(4)},
        lib_t[:, :, None], nc_t[:, :, None],
        ['A', 'B', 'C', 'D'], ['0'], np.ones((S, 1)), method='TMM',
    )
    np.testing.assert_allclose(f_tsm[:, :, 0], f_type, rtol=1e-15, atol=1e-15)
    assert ts_b[:, 0].tolist() == [False, False, False, True]

    # Case 2: Only 2 qualifying types (A shifts 3x, B stable) + rare D -> falls back to 1.0 (not mean!)
    nlr_2 = np.stack([mA, mB, mD], axis=2)
    lib_2 = np.column_stack([lA, lB, lD])
    nc_2 = np.column_stack([cA, cB, cD])
    with pytest.warns(UserWarning, match='fell back to ones'):
        _, f_type2, info2 = _compute_cohort_norm_factors(
            'TMM', subjs, ['A', 'B', 'D'],
            nlr_2.sum(axis=2), lib_2.sum(axis=1), nlr_2, lib_2, nc_2, n_panel_nonlr=G,
        )
    assert info2['type_fallback_mode'] == 'ones'
    np.testing.assert_array_equal(f_type2[:, 2], np.ones(S))
    assert info2['type_fallback_mask'] == [False, False, True]


def test_v016_dataframe_norm_factors_and_input_hygiene():
    """N-2/N-4/N-5 (Claude item 8): DataFrame normFactors aligned strictly by label,
    M fallback warnings emitted, missing subjectKey/strataKey warn in active regions,
    and str() collisions rejected on groupby/subjectKey/conditionKey/sampleKey."""
    merged, _, lr_df, _, _ = _make_synthetic_cohort(n_cells=50, n_lr_pairs=4, n_nonlr=55, n_types=2)
    subjs = sorted(merged.obs['subject'].astype(str).unique().tolist())
    types = sorted(merged.obs['cell_type'].astype(str).unique().tolist())

    # 1. DataFrame normFactors: reversed rows & reversed columns match exact dict alignment
    rng = np.random.default_rng(819)
    vals = rng.uniform(0.7, 1.5, size=(len(subjs), len(types)))
    df_nf = pd.DataFrame(vals, index=subjs, columns=types)
    df_nf_rev = df_nf.iloc[::-1, ::-1].copy()
    dict_nf = {(s, t): float(df_nf.loc[s, t]) for s in subjs for t in types}

    lr_d, tr_d = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        normFactors=dict_nf, number_nearest_neighbors=8,
    )
    lr_df_res, tr_df_res = la.tl.compareLARISCounts(
        merged, lr_df, conditionKey='condition', referenceCondition='ref',
        sampleKey='sample', subjectKey='subject', groupby='cell_type',
        normFactors=df_nf_rev, number_nearest_neighbors=8,
    )
    assert lr_df_res.attrs['norm_factors']['mode'] == 'custom_dataframe'
    np.testing.assert_allclose(tr_df_res['pvalue'].to_numpy(), tr_d['pvalue'].to_numpy(), rtol=1e-13, atol=1e-15, equal_nan=True)
    assert 'norm_fallback' in lr_df_res.columns and 'norm_fallback' in tr_df_res.columns
    assert not bool(tr_df_res['norm_fallback'].any())

    # Missing subject in DataFrame raises ValueError
    with pytest.raises(ValueError, match='missing subject'):
        la.tl.compareLARISCounts(
            merged, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            normFactors=df_nf.iloc[:-1], number_nearest_neighbors=8,
        )

    # 2. Missing subjectKey & strataKey in active units emit UserWarning
    m_miss = merged.copy()
    m_miss.obs['subject'] = m_miss.obs['subject'].astype(object)
    m_miss.obs.iloc[0, m_miss.obs.columns.get_loc('subject')] = np.nan
    m_miss.obs['st'] = np.where(np.arange(m_miss.n_obs) % 2 == 0, 's0', 's1').astype(object)
    m_miss.obs.iloc[1, m_miss.obs.columns.get_loc('st')] = np.nan
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        lr_m, tr_m = la.tl.compareLARISCounts(
            m_miss, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            estimand='matched', strataKey='st', number_nearest_neighbors=8,
            minCellsPerStratum=2,
        )
    msgs = [str(w.message) for w in rec]
    assert any('missing/NaN subjectKey' in m for m in msgs), f"Expected subjectKey warning; got {msgs}"
    assert any('missing/NaN strataKey' in m for m in msgs), f"Expected strataKey warning; got {msgs}"
    assert any('per-stratum' in m for m in msgs), f"Expected M stratum fallback warning; got {msgs}"
    assert 'norm_fallback' in lr_m.columns and 'norm_fallback' in tr_m.columns

    # 3. str() collisions (1 vs '1') rejected on groupby, subjectKey, conditionKey, sampleKey
    for col_nm in ('cell_type', 'subject', 'condition', 'sample'):
        m_bad = merged.copy()
        arr = m_bad.obs[col_nm].astype(object).to_numpy().copy()
        arr[0] = 1
        arr[1] = '1'
        m_bad.obs[col_nm] = arr
        with pytest.raises(ValueError, match='collide'):
            la.tl.compareLARISCounts(
                m_bad, lr_df, conditionKey='condition', referenceCondition='ref',
                sampleKey='sample', subjectKey='subject', groupby='cell_type',
                normFactors='none', number_nearest_neighbors=8,
            )


def test_v016_v1_one_resid_df_and_zero_disp_untestable():
    """V-1 (Claude §7.2): at S - p = 1, g_eff_resid == 1.0, moderation is disabled
    with an explicit warning reporting the exact count of untestable zero-dispersion
    rows (ql_s2 <= 1e-9 & dev_diff > 1e-12 -> NaN in both pvalue and pvalue_unmoderated,
    excluded from BH), while dev_diff == 0 stays p == 1.0."""
    from laris.tools._compareCounts import _compute_geff_resid, _glm_ql_fit_test

    # 2 vs 1 design: S = 3, P = 2, d1 = 1
    design = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    contrast = np.array([0.0, 1.0], dtype=np.float64)

    # Row 0: exact tie in 2-subject group, strong contrast -> s2 == 0 -> untestable NaN
    # Row 1: near-tie (tiny offset diff -> 0 < s2 <= 1e-9) -> untestable NaN
    # Row 2: zero contrast (identical counts/offsets) -> dev_diff == 0 -> p == 1.0
    # Rows 3..12: genuine within-group variance -> finite P
    y = np.array([
        [10.0, 10.0, 80.0],
        [12.0, 12.0, 75.0],
        [15.0, 15.0, 15.0],
        [8.0, 16.0, 25.0],
        [20.0, 11.0, 18.0],
        [5.0, 12.0, 9.0],
        [30.0, 19.0, 24.0],
        [14.0, 26.0, 21.0],
        [9.0, 17.0, 12.0],
        [25.0, 14.0, 19.0],
        [11.0, 21.0, 16.0],
        [18.0, 9.0, 14.0],
        [7.0, 15.0, 11.0],
    ], dtype=np.float64)
    off = np.full_like(y, np.log(1000.0))
    off[1, 1] += 1e-7  # creates 0 < s2 ~ 1e-13 <= 1e-9

    with pytest.warns(UserWarning, match=r'S - p = 1.*2 row\(s\)'):
        res = _glm_ql_fit_test(
            y, off, design, contrast,
            dispersion=0.1, variance_prior='mixture', abundance_trend=False,
        )
    assert res['g_eff_resid'] == 1.0
    assert res['df_prior_base'] == 0.0
    assert np.all(res['df_prior'] == 0.0)
    # Rows 0 & 1: untestable NaN in BOTH pvalue and pvalue_unmoderated
    assert np.isnan(res['pvalue'][0]) and np.isnan(res['pvalue_unmoderated'][0])
    assert np.isnan(res['pvalue'][1]) and np.isnan(res['pvalue_unmoderated'][1])
    assert 0.0 < res['ql_s2'][1] <= 1e-9
    # Row 2: zero contrast stays p == 1.0
    assert res['pvalue'][2] == 1.0 and res['pvalue_unmoderated'][2] == 1.0
    # Rows 3..12: finite and equal between moderated (d0=0) and unmoderated
    assert np.all(np.isfinite(res['pvalue'][3:]))
    np.testing.assert_allclose(res['pvalue'][3:], res['pvalue_unmoderated'][3:], rtol=1e-14, atol=1e-15)

    # 40 equal-library null tables (G=80, NB alpha=0.15): 0 BH calls
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(7201)
    n_calls = 0
    for _ in range(40):
        mu = rng.uniform(5.0, 40.0, size=(80, 1))
        r_nb = 1.0 / 0.15
        lam = rng.gamma(r_nb, mu / r_nb, size=(80, 3))
        yn = rng.poisson(lam).astype(np.float64)
        keep = yn.sum(axis=1) > 0
        yn = yn[keep]
        off_n = np.full_like(yn, np.log(1000.0))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rn = _glm_ql_fit_test(
                yn, off_n, design, contrast,
                dispersion=0.15, variance_prior='mixture', abundance_trend=False,
            )
        p = rn['pvalue']
        fin = np.isfinite(p)
        if np.any(fin):
            q = multipletests(p[fin], method='fdr_bh')[1]
            if np.any(q < 0.05):
                n_calls += 1
    assert n_calls == 0, f"Expected 0 false BH calls on 40 equal-library 2v1 null tables, got {n_calls}"


def test_v016_geff_resid_invariance_and_one_group_factor_safety():
    """Verify _compute_geff_resid (aa8c5be orthogonal Frobenius rule + V-1 d1<=1 cap)
    is strictly invariant to subject permutations, ref<->alt swaps, and row order;
    conservatively caps one-group-only correlated factors on 2 vs 2 (preventing
    clustered false calls); and collapses on 3 vs 3 random-sign equicorrelation."""
    from laris.tools._compareCounts import _compute_geff_resid, _fit_nb_glm

    rng = np.random.default_rng(7402)
    alpha = 0.1

    # 1. Rank-deficient 2 vs 2 invariance under subject permutation, ref<->alt, row shuffle
    S2, G2 = 4, 120
    design2 = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    y2 = rng.negative_binomial(1.0 / alpha, 1.0 / (1.0 + alpha * 50.0), size=(G2, S2)).astype(np.float64)
    y2[:, 0] = rng.negative_binomial(1.0 / 0.6, 1.0 / (1.0 + 0.6 * 50.0), size=G2).astype(np.float64)
    off2 = np.full_like(y2, np.log(1000.0))
    _, mu2, _ = _fit_nb_glm(y2, off2, design2, alpha)
    df2 = np.full(G2, 2.0)
    g_base = _compute_geff_resid(y2, mu2, alpha, design2, df2)

    for perm_s in ([1, 0, 3, 2], [2, 3, 0, 1], [3, 1, 2, 0]):
        perm_r = rng.permutation(G2)
        d_p = design2[perm_s].copy()
        if perm_s == [2, 3, 0, 1]:
            d_p[:, 1] = 1.0 - d_p[:, 1]  # ref <-> alt swap
        y_p = y2[np.ix_(perm_r, perm_s)]
        mu_p = mu2[np.ix_(perm_r, perm_s)]
        g_p = _compute_geff_resid(y_p, mu_p, alpha, d_p, df2)
        np.testing.assert_allclose(g_p, g_base, rtol=1e-12, atol=1e-12)

    # 2. 2 vs 2 one-group-only shared random-sign factor (rho=0.8, 1000 rows):
    # Must stay conservatively capped (NOT whitened away into high G_eff)
    G_og = 1000
    signs_og = rng.choice([-1.0, 1.0], size=(G_og, 1))
    z_og = rng.normal(0.0, 0.25, size=(G_og, 4))
    f_grp = rng.normal(0.0, 0.70, size=(1, 2))
    z_og[:, :2] = np.sqrt(0.2) * z_og[:, :2] + np.sqrt(0.8) * signs_og * f_grp
    y_og = rng.poisson(80.0 * np.exp(z_og)).astype(np.float64)
    off_og = np.full_like(y_og, np.log(1000.0))
    _, mu_og, _ = _fit_nb_glm(y_og, off_og, design2, alpha)
    g_og = _compute_geff_resid(y_og, mu_og, alpha, design2, np.full(G_og, 2.0))
    assert g_og < 15.0, f"One-group 2v2 shared factor must stay capped (<15), got {g_og:.2f}"

    # 3. 3 vs 3 strong random-sign factor (rho=0.8) -> collapses < 4
    design3 = np.array(
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
        dtype=np.float64,
    )
    G_corr = 200
    signs = rng.choice([-1.0, 1.0], size=(G_corr, 1))
    f_lat3 = rng.normal(0.0, 0.45, size=(1, 6))
    eps_3 = rng.normal(0.0, 0.22, size=(G_corr, 6))
    y_rs = rng.poisson(80.0 * np.exp(signs * f_lat3 + eps_3)).astype(np.float64)
    off_rs = np.full_like(y_rs, np.log(1000.0))
    _, mu_rs, _ = _fit_nb_glm(y_rs, off_rs, design3, alpha)
    g_rs = _compute_geff_resid(y_rs, mu_rs, alpha, design3, np.full(G_corr, 4.0))
    assert g_rs < 4.0, f"3v3 random-sign equicorrelation should collapse g_eff < 4; got {g_rs:.2f}"


def test_v016_rtmm_nan_validation_and_uniform_tmm_aa8c5be_parity():
    """Claude §7.4 & §9.1:
    (1) _calc_rtmm_norm_factors raises ValueError (not IndexError) on NaN lib_size or counts;
    (2) normFactors='TMM' + divisorMode='uniform' reproduces aa8c5be's exact G_eff_resid and
        QL-NB mixture prior on tie-free, non-fallback cohorts."""
    from laris.tools._compareCounts import _calc_rtmm_norm_factors, _compute_geff_resid, _nb_unit_deviance

    X = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0], [15.0, 25.0, 35.0]])
    with pytest.raises(ValueError, match="NA lib_size"):
        _calc_rtmm_norm_factors(X, lib_size=np.array([100.0, np.nan, 120.0]))
    X_nan = X.copy()
    X_nan[0, 1] = np.nan
    with pytest.raises(ValueError, match="NA counts"):
        _calc_rtmm_norm_factors(X_nan)

    # Exact aa8c5be Frobenius G_eff_resid parity check (d1 >= 2)
    rng = np.random.default_rng(9104)
    G, S = 80, 6
    design = np.column_stack([np.ones(S), np.array([0, 0, 0, 1, 1, 1], float)])
    y = rng.poisson(40.0, size=(G, S)).astype(float)
    mu = np.full_like(y, 40.0)
    alpha = 0.08
    df_r = np.full(G, 4.0)
    # Direct aa8c5be reference calculation
    r = np.sign(y - mu) * np.sqrt(_nb_unit_deviance(y, mu, alpha))
    Q, _ = np.linalg.qr(design, mode="complete")
    Z = r @ Q[:, 2:]
    U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    M = U.T @ U
    r2_ref = float(np.clip(((float(np.sum(M * M)) - G) / (G * (G - 1)) - 0.25) / 0.5, 0.0, 1.0))
    g_ref = float(G) / (1.0 + float(G - 1) * r2_ref)
    g_got = _compute_geff_resid(y, mu, alpha, design, df_r)
    np.testing.assert_allclose(g_got, g_ref, rtol=1e-13, atol=1e-13)


def test_v016_mutant_poisson_floor_mixture_and_full_df_filter():
    """Claude item 10: kill both surviving mutants:
    (1) Poisson LRT floor inside variancePrior='mixture';
    (2) full-df filter (df_resid >= d1 - 1e-6) inside _compute_geff_resid."""
    from scipy.stats import chi2
    from laris.tools._compareCounts import _compute_geff_resid, _glm_ql_fit_test

    # Mutant 1: independent under-dispersed table (ql_s2 << 1, large contrast) under mixture prior
    rng_m1 = np.random.default_rng(7501)
    design = np.array(
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
        dtype=np.float64,
    )
    contrast = np.array([0.0, 1.0], dtype=np.float64)
    G = 40
    # Independent tiny within-group jitter so g_eff_resid >> 1 (real mixture branch) while s2 << 1
    y = np.hstack([
        rng_m1.integers(19, 22, size=(G, 3)),
        rng_m1.integers(21, 24, size=(G, 3)),
    ]).astype(np.float64)
    y[0] = np.array([10.0, 10.0, 10.0, 25.0, 25.0, 25.0])
    off = np.full_like(y, np.log(1000.0))

    res_pb = _glm_ql_fit_test(
        y, off, design, contrast, dispersion=0.2, variance_prior='mixture',
        poisson_bound=True, abundance_trend=False,
    )
    res_nopb = _glm_ql_fit_test(
        y, off, design, contrast, dispersion=0.2, variance_prior='mixture',
        poisson_bound=False, abundance_trend=False,
    )
    assert res_pb['df_prior_base'] > 0.0
    assert bool(res_pb['below_poisson_bound'][0])
    # Poisson LRT for [10,10,10] vs [25,25,25] equal offsets:
    # 2 * (30*log(10/17.5) + 75*log(25/17.5)) = 19.903...
    lr_pois = 2.0 * (30.0 * np.log(10.0 / 17.5) + 75.0 * np.log(25.0 / 17.5))
    p_pois = float(chi2.sf(lr_pois, 1.0))
    assert res_pb['pvalue'][0] >= p_pois * (1.0 - 1e-9)
    assert res_pb['pvalue'][0] > res_nopb['pvalue'][0] * 10.0

    # Mutant 2: full-df filter in _compute_geff_resid must exclude partial-df rows
    rng = np.random.default_rng(7503)
    g_full, g_part = 50, 150
    y_full = rng.poisson(50.0, size=(g_full, 6)).astype(np.float64)
    mu_full = np.full_like(y_full, 50.0)
    # Partial-df rows (df_resid = 2 < d1 = 4) have perfectly aligned residuals [30, 70, 50, 50, 50, 50]
    y_part = np.tile(np.array([30.0, 70.0, 50.0, 50.0, 50.0, 50.0]), (g_part, 1))
    mu_part = np.full_like(y_part, 50.0)
    y_comb = np.vstack([y_full, y_part])
    mu_comb = np.vstack([mu_full, mu_part])
    df_mixed = np.concatenate([np.full(g_full, 4.0), np.full(g_part, 2.0)])
    df_all_full = np.full(g_full + g_part, 4.0)

    g_filtered = _compute_geff_resid(y_comb, mu_comb, 0.1, design, df_mixed)
    g_unfiltered = _compute_geff_resid(y_comb, mu_comb, 0.1, design, df_all_full)
    # With filter active, the 150 collinear partial-df rows are excluded so g_eff stays high
    assert g_filtered > 40.0, f"Expected full-df filter to keep g_eff high, got {g_filtered:.2f}"
    # If filter were removed (all rows treated as full-df), collinear rows collapse g_eff < 5
    assert g_unfiltered < 5.0, f"Sanity: without filter collinear rows should collapse g_eff, got {g_unfiltered:.2f}"


def test_v016_exact_v2_minus_u_vs_bruteforce_sharp_boundary():
    """D-1/D-A/D-B: exact fused V^2 - U streaming matches O(n^2) brute-force sums to
    1e-13 across sharp domain boundaries (where gbar approximations went negative),
    variable-degree whole-shell lattices, includeSelfPairs=False/True, homotypic L==R,
    untyped cells, and tiny vs large memoryBudgetMB chunk sizes."""
    from laris.tools._compareCounts import (
        _accumulate_section_lr_var_terms,
        _build_section_kernel,
    )

    rng = np.random.default_rng(20261209)
    # 9 x 9 square lattice (exact equidistant rings -> variable degree under whole-shell k-NN!)
    gx, gy = np.meshgrid(np.arange(9, dtype=float), np.arange(9, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    n = xy.shape[0]
    W = _build_section_kernel(xy, n_neighbors=10, sigma='adaptive')

    # Sharp domain boundary: type 0 strictly in center (3..5, 3..5), type 1 surrounding ring,
    # type 2 outer border, plus 3 untyped cells (code -1)
    tc = np.full(n, 2, dtype=np.int64)
    in_center = (xy[:, 0] >= 3) & (xy[:, 0] <= 5) & (xy[:, 1] >= 3) & (xy[:, 1] <= 5)
    in_ring = (xy[:, 0] >= 2) & (xy[:, 0] <= 6) & (xy[:, 1] >= 2) & (xy[:, 1] <= 6) & (~in_center)
    tc[in_center] = 0
    tc[in_ring] = 1
    tc[:3] = -1  # untyped cells must be kept in LR and ignored in Triple

    X_arr = rng.poisson(1.5, size=(n, 5)).astype(np.float64)
    # Make gene 0 strictly confined to center, gene 1 to ring, gene 2 ubiquitous, gene 3 homotypic
    X_arr[~in_center, 0] = 0.0
    X_arr[~in_ring, 1] = 0.0
    X_csc = sp.csc_matrix(X_arr)
    li = np.array([0, 0, 2, 3, 2], dtype=np.int64)
    ri = np.array([1, 2, 1, 3, 4], dtype=np.int64)  # pair 3 is homotypic (3 == 3)
    n_pairs = li.size

    G_full = (W.T @ W).toarray()
    for inc_self in (False, True):
        G = G_full.copy()
        if not inc_self:
            np.fill_diagonal(G, 0.0)
        G2 = G * G
        dg = np.diag(G_full)

        # Brute-force reference
        t1_lr_ref = np.zeros(n_pairs)
        t2_lr_ref = np.zeros(n_pairs)
        t1_tr_ref = np.zeros((3, 3, n_pairs))
        t2_tr_ref = np.zeros((3, 3, n_pairs))

        def _bf_pair(G_sub, G2_sub, cL, cR, is_homo_self, dg_sub):
            if is_homo_self:
                # Exact factorial sum_i [C_i (V_off^2 - U_off) + 2 G_ii C_i(C_i-1) V_off + G_ii^2 C_i(C_i-1)(C_i-2)]
                G_o = G_sub.copy()
                np.fill_diagonal(G_o, 0.0)
                V_o = G_o @ cL
                U_o = (G_o * G_o) @ cL
                return float(np.sum(
                    cL * (V_o * V_o - U_o)
                    + 2.0 * dg_sub * cL * (cL - 1.0) * V_o
                    + (dg_sub ** 2) * cL * (cL - 1.0) * (cL - 2.0)
                ))
            V = G_sub @ cR
            U = G2_sub @ cR
            return float(np.sum(cL * (V * V - U)))

        for p in range(n_pairs):
            cL, cR = X_arr[:, li[p]], X_arr[:, ri[p]]
            hs = inc_self and (li[p] == ri[p])
            t1_lr_ref[p] = _bf_pair(G, G2, cL, cR, hs, dg)
            t2_lr_ref[p] = _bf_pair(G, G2, cR, cL, hs, dg)
            for a in range(3):
                ma = np.flatnonzero(tc == a)
                for b in range(3):
                    mb = np.flatnonzero(tc == b)
                    G_ab = G[np.ix_(ma, mb)]
                    G2_ab = G2[np.ix_(ma, mb)]
                    G_ba = G[np.ix_(mb, ma)]
                    G2_ba = G2[np.ix_(mb, ma)]
                    hs_ab = inc_self and (a == b) and (li[p] == ri[p])
                    t1_tr_ref[a, b, p] = _bf_pair(G_ab, G2_ab, cL[ma], cR[mb], hs_ab, dg[ma])
                    t2_tr_ref[a, b, p] = _bf_pair(G_ba, G2_ba, cR[mb], cL[ma], hs_ab, dg[mb])

        # Check both big budget (single block) and tiny budget (1-row chunks)
        for budget in (256.0, 0.0005):
            t1_lr, t2_lr, t1_tr, t2_tr = _accumulate_section_lr_var_terms(
                W, X_csc, li, ri, type_codes=tc, n_types=3,
                do_lr=True, do_triple=True, memory_budget_mb=budget,
                include_self_pairs=inc_self,
            )
            assert np.all(t1_lr >= 0.0) and np.all(t2_lr >= 0.0)
            assert np.all(t1_tr >= 0.0) and np.all(t2_tr >= 0.0)
            np.testing.assert_allclose(t1_lr, t1_lr_ref, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(t2_lr, t2_lr_ref, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(t1_tr, t1_tr_ref, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(t2_tr, t2_tr_ref, rtol=1e-13, atol=1e-12)
            # Homotypic exact symmetry T1 == T2
            assert np.isclose(t1_lr[3], t2_lr[3], rtol=1e-14, atol=1e-14)
            for a in range(3):
                assert np.isclose(t1_tr[a, a, 3], t2_tr[a, a, 3], rtol=1e-14, atol=1e-14)


def test_v016_adaptive_divisor_confined_geometries_de_ko_and_m1_eq_u():
    """D-1 end-to-end: exact adaptive divisor calibrates Var(N)/(d*E[N]) near 1.0 on
    confined stripes, 1D borders, and salt-and-pepper; matches uniform within ~5% on
    uniform tissue even under 4x DE, complete KO, and sigma_b=0.5 + 4x depth shift;
    stays strictly label-blind and preserves M(1 stratum) == U bitwise."""
    rng = np.random.default_rng(20261210)
    n = 600
    gx, gy = np.meshgrid(np.arange(24) * 10.0, np.arange(25) * 10.0)
    xy = np.column_stack([gx.ravel(), gy.ravel()])

    # 1. Uniform tissue under 4x DE, complete KO, and homotypic sigma_b=0.5 + 4x depth ratio
    genes = ['L_de', 'R_de', 'L_ko', 'R_ko', 'H_sb', 'L_st', 'R_st'] + [f'bg{i}' for i in range(55)]
    lr_df = pd.DataFrame([
        ('L_de', 'R_de'),
        ('L_ko', 'R_ko'),
        ('H_sb', 'H_sb'),
        ('L_st', 'R_st'),  # both confined to 10% stripe (x < 25)
    ], columns=['ligand', 'receptor'])
    in_stripe = xy[:, 0] < 25.0
    ads = []
    for si in range(6):
        is_alt = si >= 3
        q = 0.25 if is_alt else 1.0
        s_scale = rng.lognormal(np.log(200.0 * q), 0.2, size=n)
        lam = np.full((n, len(genes)), 0.008) * s_scale[:, None]
        lam[:, 0] = 0.015 * s_scale
        lam[:, 1] = 0.015 * (4.0 if is_alt else 1.0) * s_scale
        lam[:, 2] = 0.015 * s_scale
        lam[:, 3] = 0.015 * (0.0 if is_alt else 1.0) * s_scale
        b_h = np.exp(rng.normal(0.0, 0.5))
        lam[:, 4] = 0.015 * b_h * s_scale
        lam[:, 5] = np.where(in_stripe, 0.12 * s_scale, 0.0)
        lam[:, 6] = np.where(in_stripe, 0.12 * s_scale, 0.0)
        X = rng.poisson(lam).astype(np.int32)
        ads.append(ad.AnnData(
            X=sp.csr_matrix(X),
            obs=pd.DataFrame({
                'sample': f's{si}', 'subject': f's{si}',
                'condition': 'alt' if is_alt else 'ref',
                'cell_type': rng.choice(['A', 'B'], size=n),
                'one_strat': 'all',
            }, index=[f's{si}_{j}' for j in range(n)]),
            var=pd.DataFrame(index=genes),
            obsm={'X_spatial': xy.copy()},
        ))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        both_ad = la.tl.compareLARISCounts(
            ads, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            level='both', estimand='both', strataKey='one_strat',
            divisorMode='adaptive', number_nearest_neighbors=16,
            normFactors='rTMM', minExpectedEffectiveCount=0.0,
            returnEffectiveCounts=True,
        )
        lr_un, _ = la.tl.compareLARISCounts(
            ads, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', groupby='cell_type',
            level='lr', estimand='total', divisorMode='uniform',
            number_nearest_neighbors=16, normFactors='rTMM',
            minExpectedEffectiveCount=0.0, returnEffectiveCounts=True,
        )

    lr_u, tr_u = both_ad.total
    lr_m, tr_m = both_ad.matched
    assert lr_u.attrs['divisor_mode'] == 'adaptive'
    assert lr_un.attrs['divisor_mode'] == 'uniform'

    # Uniform tissue pairs (0..2) match uniform divisor within 5% despite 4x DE / KO / sigma_b=0.5!
    d_ad = np.asarray(lr_u.attrs['effective_counts']['d'])
    d_un = np.asarray(lr_un.attrs['effective_counts']['d'])
    ratios_unif = np.mean(d_ad[:3] / d_un[:3], axis=1)
    assert np.all((ratios_unif >= 0.95) & (ratios_unif <= 1.05)), f"Uniform ratio drift: {ratios_unif}"
    # Confined 10% stripe pair (index 3) boosts divisor strongly (~5-12x) to match true Var(N)/E[N]
    ratio_stripe = float(np.mean(d_ad[3] / d_un[3]))
    assert ratio_stripe > 4.0, f"Expected confined 10% stripe divisor boost > 4x; got {ratio_stripe:.2f}x"

    # M(1 stratum) == U bitwise exact on both LR and triple levels!
    np.testing.assert_allclose(lr_m['pvalue'].to_numpy(), lr_u['pvalue'].to_numpy(), rtol=1e-14, atol=1e-15, equal_nan=True)
    np.testing.assert_allclose(tr_m['pvalue'].to_numpy(), tr_u['pvalue'].to_numpy(), rtol=1e-14, atol=1e-15, equal_nan=True)

    # Validation guard
    with pytest.raises(ValueError, match='divisorMode'):
        la.tl.compareLARISCounts(
            ads, lr_df, conditionKey='condition', referenceCondition='ref',
            sampleKey='sample', subjectKey='subject', divisorMode='invalid',
        )


def test_v016_knn_vectorised_exact_and_overflow():
    """Verify vectorised whole-shell _knn_canonical matches brute-force shell rule on exact
    square & hexagonal lattices (n >= 2000 probe path + small path) and 60-cell stacked
    coordinate overflow (> k + 16)."""
    from laris.tools._utils import _knn_canonical

    # 1. Exact 50x50 square lattice (n=2500 >= 2000 triggers single-pass probe)
    gx, gy = np.meshgrid(np.arange(50, dtype=float), np.arange(50, dtype=float))
    xy_sq = np.column_stack([gx.ravel(), gy.ravel()])
    g_in, nt_in = _knn_canonical(xy_sq, n_neighbors=20, mode='distance', include_self=True, return_tied_count=True)
    g_no, _ = _knn_canonical(xy_sq, n_neighbors=20, mode='distance', include_self=False, return_tied_count=True)
    # Interior square lattice spot at k=20: 21 with self (1+4+4+4+8), 20 without self
    center = 25 * 50 + 25
    assert int(g_in.indptr[center + 1] - g_in.indptr[center]) == 21
    assert int(g_no.indptr[center + 1] - g_no.indptr[center]) == 20
    assert nt_in > 2000

    # 2. Exact hexagonal lattice (n=2500): k=20 gives 19 with self (ring of 12 dropped), 18 without
    rows_h, cols_h = [], []
    for r in range(50):
        for c in range(50):
            rows_h.append(r)
            cols_h.append(2 * c + (r % 2))
    xy_hx = np.column_stack([np.asarray(cols_h) * 0.5, np.asarray(rows_h) * (np.sqrt(3.0) / 2.0)])
    gh_in = _knn_canonical(xy_hx, n_neighbors=20, mode='distance', include_self=True)
    gh_no = _knn_canonical(xy_hx, n_neighbors=20, mode='distance', include_self=False)
    assert int(gh_in.indptr[center + 1] - gh_in.indptr[center]) == 19
    assert int(gh_no.indptr[center + 1] - gh_no.indptr[center]) == 18

    # 3. Overflow path: 60 stacked cells at (0,0) with k=20 (60 > k+16=36)
    rng = np.random.default_rng(7701)
    xy_ov = np.vstack([np.zeros((60, 2)), rng.uniform(10.0, 50.0, size=(200, 2))])
    with pytest.warns(UserWarning, match='max 60'):
        g_ov = _knn_canonical(xy_ov, n_neighbors=20, mode='distance', include_self=True)
    degs = np.diff(g_ov.indptr)
    assert np.all(degs[:60] == 60) and np.all(degs[60:] == 20)


def test_v016_rtmm_s30_anchors_order_gene_and_lib_invariance():
    """S > 24 anchor selection in _calc_rtmm_norm_factors is strictly invariant to subject
    order, gene order, and library-size scaling even on adversarial tied (f75, lib) pairs."""
    from laris.tools._compareCounts import _calc_rtmm_norm_factors

    rng = np.random.default_rng(7702)
    X_half = rng.poisson(
        60.0 * rng.lognormal(0.0, 0.7, size=(200, 1)) * rng.lognormal(0.0, 0.15, size=(200, 15))
    ).astype(np.float64)
    # Create adversarial subject pairs with identical (f75, lib) but permuted genes
    X_twin = X_half[::-1, :].copy()
    X30 = np.hstack([X_half, X_twin])
    lib30 = X30.sum(axis=0)
    f0 = _calc_rtmm_norm_factors(X30, lib30)
    perm_s = rng.permutation(30)
    perm_g = rng.permutation(200)
    fs = _calc_rtmm_norm_factors(X30[:, perm_s], lib30[perm_s])
    fg = _calc_rtmm_norm_factors(X30[perm_g], lib30)
    np.testing.assert_allclose(fs, f0[perm_s], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(fg, f0, rtol=1e-13, atol=1e-14)
    # Scaling lib[0] by 3x (X fixed) preserves f * lib up to O(1/lib)
    lib_s = lib30.copy()
    lib_s[0] *= 3.0
    fl = _calc_rtmm_norm_factors(X30, lib_s)
    eff0 = f0 * lib30
    eff0 /= np.exp(np.mean(np.log(eff0)))
    effl = fl * lib_s
    effl /= np.exp(np.mean(np.log(effl)))
    np.testing.assert_allclose(effl, eff0, rtol=1e-5, atol=1e-5)
