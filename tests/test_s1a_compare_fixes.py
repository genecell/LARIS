"""S1a fixes to compareLARIS / compareLARISMatched (pilot/V016_DESIGN.md).

1. The variance prior is fitted on the rows that keep the moderated t.
2a. 'sizefactor' normalisation: median-of-ratios size factors and one
    shared floor; exactly scale-invariant, and its scale does not move when
    depth empties a sample's low tail.
2b. Label-blind routing: the moderated t only for rows detected in every
    subject; partial detection goes to Fisher's exact.
3. Triple-level FDR scope: 'global' (default), 'stagewise' (Simes
    screen; fdr_bh only), 'per_lr_pair' (0.15.0).
4. Matched path: detection over the cells that enter the profile;
    anchor_balance='subject'.
5. Abundance-trended variance prior with limma semantics
    (variancePrior='trend'; limma 3.58.1 fitFDist/squeezeVar values below).
6. combineComparisons: 'bonferroni' (default), 'simes', 'cauchy'.
7. Tarone's margin-only pre-filter before every BH (discreteFilter).
8. variancePrior='auto': the trend only with size factors on the aggregate
    path; the constant prior on the fallback and on the matched path.
"""

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.stats import t as t_dist
from statsmodels.stats.multitest import multipletests

import laris as la
from laris.tools import _compare as C


def _tables(rng, n_samples=6, n_lr=300, n_joint=None, p_nonzero=1.0,
            pairs=(('CellA', 'CellB'), ('CellB', 'CellA'))):
    """Per-sample results tables; the first `n_joint` LR pairs are non-zero
    in every sample, the others with probability `p_nonzero`."""
    n_joint = n_lr if n_joint is None else n_joint
    results, cond_map, s2s = {}, {}, {}
    for i in range(n_samples):
        name = f'S{i}'
        rows = []
        for snd, rcv in pairs:
            for j in range(n_lr):
                if j < n_joint or rng.random() < p_nonzero:
                    score = float(rng.uniform(1.0, 5.0))
                else:
                    score = 0.0
                rows.append({'sender': snd, 'receiver': rcv,
                             'ligand': f'L{j}', 'receptor': f'R{j}',
                             'interaction_name': f'L{j}::R{j}',
                             'interaction_score': score})
        results[name] = pd.DataFrame(rows)
        cond_map[name] = 'A' if i < n_samples // 2 else 'B'
        s2s[name] = name
    return results, cond_map, s2s


def _run(results, cond_map, s2s, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return la.tl.compareLARIS(results, cond_map, referenceCondition='A',
                                  sampleToSubject=s2s, **kw)


# ---------------------------------------------------------------- fix 1 ---

class TestPriorOnModeratedRows:
    @staticmethod
    def _agg(rng):
        """30 rows detected in every subject; 10 rows where one subject
        sits at a floor far below (partial detection)."""
        rows = []
        sd = np.exp(rng.normal(np.log(0.3), 0.6, 40))  # row variances differ
        for k in range(40):
            for s in range(8):
                cond = 'A' if s < 4 else 'B'
                partial = k >= 30 and s == 0
                val = -8.0 if partial else float(rng.normal(0, sd[k]))
                rows.append((f'P{k}', f'm{s}', cond, val, not partial))
        return pd.DataFrame(rows, columns=['interaction_name', 'subject',
                                           'condition', 'centred',
                                           'detected'])

    def test_prior_equals_fit_on_moderated_rows_only(self, rng):
        agg = self._agg(rng)
        out = C._moderated_test_table(agg, ['interaction_name'], 'A', 'B', 2,
                                      variance_prior='constant')
        mod = out[out['test_method'] == 'moderated_t']
        assert len(mod) == 30
        assert (out['test_method'] == 'fisher_detection').sum() == 10
        # by hand: pooled variances, prior on the 30 moderated rows only
        g = agg.groupby(['interaction_name', 'condition'])['centred']
        mean, var = g.mean().unstack(), g.var(ddof=1).unstack()
        s2 = (3 * var['A'] + 3 * var['B']) / 6
        keys = mod['interaction_name'].to_numpy()
        d0, s2_0, _ = C._fit_fdist(s2[keys].to_numpy(), 6.0)
        assert np.isfinite(d0)
        # the 0.15.0 moments solver gives the same prior on these rows
        d0_old, s2_old = C._fit_variance_prior(s2[keys].to_numpy(), 6.0)
        assert np.isclose(d0, d0_old, rtol=1e-8)
        assert np.isclose(s2_0[0], s2_old, rtol=1e-8)
        post = (d0 * s2_0 + 6 * s2[keys]) / (d0 + 6)
        t = (mean['B'] - mean['A'])[keys] / np.sqrt(post * 0.5)
        p = 2 * t_dist.sf(np.abs(t), min(6 + d0, 6 * 30))
        np.testing.assert_allclose(mod['pvalue'].to_numpy(), np.asarray(p),
                                   rtol=1e-10)

    def test_floor_rows_move_the_legacy_prior(self, rng):
        agg = self._agg(rng)
        new = C._moderated_test_table(agg, ['interaction_name'], 'A', 'B', 2)
        old = C._moderated_test_table(agg, ['interaction_name'], 'A', 'B', 2,
                                      routing='one_sided',
                                      prior_rows='testable',
                                      variance_prior='constant',
                                      prior_engine='legacy')
        # 0.15.0 kept the partial rows on the t and let them into the prior
        assert (old['test_method'] == 'moderated_t').all()
        a = new.set_index('interaction_name')['pvalue']
        b = old.set_index('interaction_name')['pvalue']
        cont = [f'P{k}' for k in range(30)]
        assert np.max(np.abs(a[cont] - b[cont])) > 1e-3


# --------------------------------------------------------------- fix 2a ---

class TestSizeFactor:
    def test_centring_invariant_to_scale_at_99pct_sparsity(self, rng):
        results, cond_map, _ = _tables(rng, n_lr=5000, n_joint=60,
                                       p_nonzero=0.002, pairs=(('A', 'B'),))
        zeros = np.mean([(d['interaction_score'] == 0).mean()
                         for d in results.values()])
        assert zeros > 0.98
        base, _ = C._size_factor_centred(results, 'interaction_score')
        scaled = {s: d.assign(interaction_score=d['interaction_score'] * k)
                  for (s, d), k in zip(results.items(),
                                       (0.01, 1, 7, 0.3, 1e4, 2))}
        moved, _ = C._size_factor_centred(scaled, 'interaction_score')
        shift = [moved[s] - base[s] for s in results]
        # one shift shared by every entry of every sample, zeros included
        flat = np.concatenate(shift)
        assert np.ptp(flat) < 1e-10

    def test_end_to_end_scale_invariance(self, rng):
        results, cond_map, s2s = _tables(rng, n_lr=120, n_joint=60,
                                         p_nonzero=0.3)
        a_lr, a_tr = _run(results, cond_map, s2s)
        scaled = {s: d.assign(interaction_score=d['interaction_score']
                              * (0.2 if i % 2 else 9.0))
                  for i, (s, d) in enumerate(results.items())}
        b_lr, b_tr = _run(scaled, cond_map, s2s)
        for a, b in ((a_lr, b_lr), (a_tr, b_tr)):
            on = [c for c in ('sender', 'receiver', 'interaction_name',
                              'comparison') if c in a.columns]
            m = a.merge(b, on=on, suffixes=('_a', '_b'))
            assert np.allclose(m['pvalue_a'].fillna(-1),
                               m['pvalue_b'].fillna(-1), atol=1e-10)
            assert np.allclose(m['log_diff_a'].fillna(0),
                               m['log_diff_b'].fillna(0), atol=1e-10)

    def test_scale_does_not_move_when_the_low_tail_empties(self, rng):
        """Depth removes a sample's smallest scores. The 'auto' floor (half
        the sample's 5th percentile) rises with them and shifts the whole
        sample; the size factor, fitted on rows non-zero everywhere, does
        not."""
        results, _, _ = _tables(rng, n_samples=4, n_lr=400, n_joint=400,
                                pairs=(('A', 'B'),))
        for d in results.values():               # scores span decades
            d['interaction_score'] = np.exp(rng.normal(0, 2, len(d)))
        names = list(results)
        # sample S3 = S2 with its lowest 30% of scores set to zero
        s2 = results[names[2]]
        cut = s2['interaction_score'].quantile(0.3)
        results[names[3]] = s2.assign(interaction_score=np.where(
            s2['interaction_score'] > cut, s2['interaction_score'], 0.0))
        kept = (results[names[3]]['interaction_score'] > 0).to_numpy()
        sf, _ = C._size_factor_centred(results, 'interaction_score')
        diff_sf = sf[names[3]][kept] - sf[names[2]][kept]
        auto2, _ = C._equivariant_centred(s2['interaction_score'], 'auto')
        auto3, _ = C._equivariant_centred(
            results[names[3]]['interaction_score'], 'auto')
        diff_auto = auto3[kept] - auto2[kept]
        assert np.max(np.abs(diff_sf)) < 1e-12
        assert np.median(np.abs(diff_auto)) > 0.05

    def test_too_few_joint_rows_fall_back_with_warning(self, rng):
        results, cond_map, s2s = _tables(rng, n_lr=10)
        with pytest.warns(UserWarning, match="Falling back"):
            la.tl.compareLARIS(results, cond_map, referenceCondition='A',
                               sampleToSubject=s2s, level='lr')


# --------------------------------------------------------------- fix 2b ---

class TestLabelBlindRouting:
    def test_routing_unchanged_when_labels_are_permuted(self, rng):
        results, cond_map, s2s = _tables(rng, n_samples=8, n_lr=120,
                                         n_joint=60, p_nonzero=0.6)
        _, a = _run(results, cond_map, s2s)
        names = list(results)
        perm = {n: ('A' if n in names[::2] else 'B') for n in names}
        _, b = _run(results, perm, s2s)
        key = ['sender', 'receiver', 'interaction_name']
        m = a.merge(b, on=key, suffixes=('_a', '_b'))
        assert (m['test_method_a'] == m['test_method_b']).all()
        assert (m['test_method_a'] == 'fisher_detection').any()
        assert (m['test_method_a'] == 'moderated_t').any()

    def test_partial_detection_is_not_on_the_t(self, rng):
        results, cond_map, s2s = _tables(rng, n_samples=8, n_lr=120,
                                         n_joint=60, p_nonzero=0.6)
        _, tr = _run(results, cond_map, s2s)
        all_det = ((tr['n_detected_alt'] == tr['n_subjects_alt'])
                   & (tr['n_detected_ref'] == tr['n_subjects_ref']))
        assert (tr.loc[all_det, 'test_method'] == 'moderated_t').all()
        none = (tr['n_detected_alt'] == 0) & (tr['n_detected_ref'] == 0)
        assert (tr.loc[~all_det & ~none, 'test_method']
                == 'fisher_detection').all()


# ---------------------------------------------------------------- fix 3 ---

class TestFdrScope:
    @staticmethod
    def _data(rng):
        def tables():
            return _tables(rng, n_samples=8, n_lr=80, n_joint=80,
                           pairs=(('A', 'B'), ('B', 'A'), ('A', 'A')))
        results, cond_map, s2s = tables()
        for name, d in results.items():          # a real effect in L0, L1
            if cond_map[name] == 'B':
                hit = d['ligand'].isin(['L0', 'L1']) & (d['sender'] == 'A')
                d.loc[hit, 'interaction_score'] *= 6.0
        return results, cond_map, s2s

    def test_global_is_bh_over_estimable_triples(self, rng):
        results, cond_map, s2s = self._data(rng)
        _, tr = _run(results, cond_map, s2s, fdrScope='global',
                     discreteFilter='none')
        m = tr['pvalue'].notna() & tr['estimable']
        expect = multipletests(tr.loc[m, 'pvalue'], method='fdr_bh')[1]
        np.testing.assert_allclose(tr.loc[m, 'pvalue_fdr'], expect)
        assert (tr['fdr_scope'] == 'global').all()

    def test_per_lr_pair_reproduces_0150(self, rng):
        results, cond_map, s2s = self._data(rng)
        _, tr = _run(results, cond_map, s2s, fdrScope='per_lr_pair',
                     discreteFilter='none')
        legacy = C._apply_fdr(tr.drop(columns=['pvalue_fdr']),
                              group_col='interaction_name',
                              estimable_only=True)
        np.testing.assert_allclose(tr['pvalue_fdr'].fillna(-1),
                                   legacy['pvalue_fdr'].fillna(-1))

    def test_stagewise_hand_computation(self):
        df = pd.DataFrame({
            'comparison': 'B_vs_A',
            'interaction_name': ['LR1'] * 3 + ['LR2'] * 2 + ['LR3', 'LR4'],
            'pvalue': [0.001, 0.01, 0.5, 0.2, 0.3, 0.0001, 0.001],
            'estimable': [True] * 6 + [False],
        })
        out = C._apply_stagewise(df, fdrLevel=0.05)
        # Simes: LR1 0.003, LR2 0.3, LR3 0.0001; BH q: 0.0045, 0.3, 0.0003
        np.testing.assert_allclose(out['pvalue_screen'][:6],
                                   [0.003] * 3 + [0.3] * 2 + [0.0001])
        np.testing.assert_allclose(out['pvalue_screen_fdr'][:6],
                                   [0.0045] * 3 + [0.3] * 2 + [0.0003])
        # R = 2 of G = 3: Holm x 1.5, floored at the screen q
        np.testing.assert_allclose(out['pvalue_fdr'][:6],
                                   [0.0045, 0.03, 0.75, 1.0, 1.0, 0.0003])
        assert np.isnan(out['pvalue_fdr'].iloc[6])     # not estimable

    def test_global_is_the_default(self, rng):
        results, cond_map, s2s = self._data(rng)
        _, tr = _run(results, cond_map, s2s)
        assert (tr['fdr_scope'] == 'global').all()
        assert 'pvalue_screen' not in tr.columns

    def test_stagewise_rejects_other_corrections(self, rng):
        results, cond_map, s2s = self._data(rng)
        with pytest.raises(ValueError, match='fdr_bh'):
            _run(results, cond_map, s2s, fdrScope='stagewise',
                 fdrMethod='fdr_by')
        df = pd.DataFrame({'comparison': 'c', 'interaction_name': ['x'],
                           'pvalue': [0.01]})
        with pytest.raises(ValueError, match='fdr_bh'):
            C._apply_stagewise(df, fdrMethod='fdr_by')

    def test_stagewise_calls_and_columns(self, rng):
        results, cond_map, s2s = self._data(rng)
        _, tr = _run(results, cond_map, s2s, fdrScope='stagewise')
        assert (tr['fdr_scope'] == 'stagewise_simes').all()
        assert {'pvalue_screen', 'pvalue_screen_fdr'} <= set(tr.columns)
        called = tr[tr['pvalue_fdr'] <= 0.05]
        assert set(called['ligand']) <= {'L0', 'L1'}
        assert len(called) >= 2
        assert (tr['pvalue_fdr'].dropna() >= tr['pvalue'][
            tr['pvalue_fdr'].notna()] - 1e-12).all()

    def test_lr_screen_uses_the_level1_test(self, rng):
        results, cond_map, s2s = self._data(rng)
        lr, tr = _run(results, cond_map, s2s, fdrScope='stagewise',
                      screen='lr')
        lr_p = lr.set_index(['comparison', 'interaction_name'])['pvalue']
        m = tr['pvalue_screen'].notna()
        got = tr.loc[m].set_index(['comparison', 'interaction_name'])[
            'pvalue_screen']
        np.testing.assert_allclose(got.to_numpy(),
                                   lr_p.reindex(got.index).to_numpy())
        assert (tr['fdr_scope'] == 'stagewise_lr').all()

    def test_lr_screen_needs_both_levels(self, rng):
        results, cond_map, s2s = self._data(rng)
        with pytest.raises(ValueError, match="level='both'"):
            _run(results, cond_map, s2s, fdrScope='stagewise', screen='lr',
                 level='triple')

    def test_bad_scope_is_rejected(self, rng):
        results, cond_map, s2s = self._data(rng)
        with pytest.raises(ValueError, match='fdrScope'):
            _run(results, cond_map, s2s, fdrScope='per_pair')


# ---------------------------------------------------------------- fix 4 ---

def _matched_data(seed=0, n_subjects=3, cells=60, n_lr=20):
    """Each subject: a tight cluster at the origin plus one far cell. L0 is
    non-zero only in the far cell, which no anchor reaches."""
    rng = np.random.default_rng(seed)
    obs, embs, Xs = [], [], []
    for cond in ('ref', 'alt'):
        for s in range(n_subjects):
            emb = rng.normal(0, 0.2, (cells, 5))
            emb[-1] = 100.0
            X = rng.uniform(0.5, 2.0, (cells, n_lr))
            X[:, 0] = 0.0
            X[-1, 0] = 3.0
            obs.append(pd.DataFrame({'condition': cond,
                                     'sample': f'{cond}{s}'},
                                    index=[f'{cond}{s}_{i}'
                                           for i in range(cells)]))
            embs.append(emb)
            Xs.append(X)
    lr_data = ad.AnnData(X=sp.csr_matrix(np.vstack(Xs)), obs=pd.concat(obs),
                         var=pd.DataFrame(index=[f'L{i}::R{i}'
                                                 for i in range(n_lr)]))
    lr_data.obsm['X_pca'] = np.vstack(embs)
    return lr_data


class TestMatchedFixes:
    def _run(self, lr_data, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return la.tl.compareLARISMatched(
                lr_data, conditionKey='condition', referenceCondition='ref',
                sampleKey='sample', n_anchors=1, k_anchor=5, **kw)

    def test_detection_follows_the_profile_cells(self):
        cmp_, _ = self._run(_matched_data())
        row = cmp_[cmp_['interaction_name'] == 'L0::R0'].iloc[0]
        # 0.15.0 counted the far cell: 3/3 detected in each condition
        assert row['n_detected_ref'] == 0 and row['n_detected_alt'] == 0
        assert row['test_method'] == 'not_detected'
        other = cmp_[cmp_['interaction_name'] == 'L1::R1'].iloc[0]
        assert other['n_detected_ref'] == 3 and other['n_detected_alt'] == 3

    def test_anchor_balance_options(self):
        lr_data = _matched_data(seed=1)
        a, _ = self._run(lr_data, anchor_balance='subject')
        b, _ = self._run(lr_data, anchor_balance=False)
        assert len(a) == len(b) == lr_data.n_vars
        with pytest.raises(ValueError, match='anchor_balance'):
            self._run(lr_data, anchor_balance='mouse')

    def test_sizefactor_is_auto_on_the_matched_path(self):
        lr_data = _matched_data(seed=2)
        a, _ = self._run(lr_data, logPseudocount='sizefactor')
        b, _ = self._run(lr_data, logPseudocount='auto')
        np.testing.assert_allclose(a['pvalue'].fillna(-1),
                                   b['pvalue'].fillna(-1))


# ---------------------------------------------------------------- fix 5 ---

#: limma 3.58.1 squeezeVar(x, d, covariate = a) and squeezeVar(x, d), from the
#: read-only infog_bench R (see pilot/results/s1a/parity_trend_prior.py).
_X = np.array([0.84, 1.95, 0.33, 2.71, 0.58, 1.12, 0.41, 3.26, 0.97, 0.66,
               1.48, 0.29, 2.05, 0.77, 1.31, 0.52, 4.10, 0.88, 0.36, 1.67,
               0.94, 2.38, 0.45, 1.09, 0.61, 1.83, 0.71, 0.39, 2.92, 1.21])
_A = np.array([-2.9, -2.5, -2.2, -2.0, -1.7, -1.5, -1.2, -1.0, -0.8, -0.6,
               -0.4, -0.2, 0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7,
               1.9, 2.1, 2.3, 2.5, 2.7, 2.9, 3.1, 3.3])
_D = np.tile([3.0, 4.0, 5.0], 10)
_IDX = [0, 6, 12, 18, 29]


class TestTrendedPrior:
    def test_matches_limma_with_a_trend(self):
        x = _X ** 3 * np.exp(-0.6 * _A)
        d0, scale, _ = C._fit_fdist(x, _D, _A)
        np.testing.assert_allclose(d0, 1.0278677423380838, rtol=1e-10)
        np.testing.assert_allclose(
            scale[_IDX], [2.1964742442926353, 0.75854266173630402,
                          0.36077392436680528, 0.18986604203107083,
                          0.068404113148358731], rtol=1e-10)
        d0c, scalec, _ = C._fit_fdist(x, _D)
        np.testing.assert_allclose(d0c, 0.97161541063401025, rtol=1e-10)
        np.testing.assert_allclose(scalec, 0.28096411994685139, rtol=1e-10)

    def test_matches_limma_when_the_prior_df_is_infinite(self):
        d0, scale, _ = C._fit_fdist(_X, _D, _A)
        assert np.isinf(d0)
        np.testing.assert_allclose(
            scale[_IDX], [1.35209066944625, 1.3038655717561449,
                          1.2930111823279704, 1.30980875035085,
                          1.4197296598849984], rtol=1e-10)
        d0c, scalec, _ = C._fit_fdist(_X, _D)
        assert np.isinf(d0c)
        np.testing.assert_allclose(scalec, 1.2929999999999999, rtol=1e-12)

    @staticmethod
    def _agg(rng, n_rows=60, spread=1.0, centre_shift=True):
        """8 subjects (4 per condition); row k's values are symmetric
        around its own centre, so the mean centred value is exactly the
        centre (0 for every row when centre_shift is False)."""
        rows = []
        base = np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5])
        for k in range(n_rows):
            scale = 2.0 ** int(rng.integers(-3, 3)) * spread
            centre = float(k % 6) if centre_shift else 0.0
            vals = centre + scale * rng.permutation(base)
            for s in range(8):
                rows.append((f'P{k}', f'm{s}', 'A' if s < 4 else 'B',
                             float(vals[s]), True))
        return pd.DataFrame(rows, columns=['interaction_name', 'subject',
                                           'condition', 'centred',
                                           'detected'])

    def test_reduces_to_the_constant_prior_when_abundance_is_flat(self, rng):
        agg = self._agg(rng, centre_shift=False)
        tr = C._moderated_test_table(agg, ['interaction_name'], 'A', 'B', 2)
        co = C._moderated_test_table(agg, ['interaction_name'], 'A', 'B', 2,
                                     variance_prior='constant')
        assert (tr['mean_centred'] == 0).all()
        np.testing.assert_allclose(tr['pvalue'], co['pvalue'], rtol=1e-12)

    def test_infinite_prior_df_pools_fully(self):
        # identical within-row spread: the log-variances vary less than
        # chi-square noise, so limma's prior df is inf
        rows = []
        base = np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5])
        for k in range(40):
            vals = float(k % 5) + base[np.r_[k % 8:8, 0:k % 8]]
            for s in range(8):
                rows.append((f'P{k}', f'm{s}', 'A' if s < 4 else 'B',
                             float(vals[s]), True))
        agg = pd.DataFrame(rows, columns=['interaction_name', 'subject',
                                          'condition', 'centred', 'detected'])
        g = agg.groupby(['interaction_name', 'condition'])['centred']
        var = g.var(ddof=1).unstack()
        s2 = ((3 * var['A'] + 3 * var['B']) / 6).to_numpy()
        d0, scale, _ = C._fit_fdist(s2, 6.0)
        assert np.isinf(d0)
        out = C._moderated_test_table(agg, ['interaction_name'], 'A', 'B', 2,
                                      variance_prior='constant')
        assert out['pvalue'].notna().all() and np.isfinite(out['pvalue']).all()
        mean = g.mean().unstack()
        t = ((mean['B'] - mean['A']) / np.sqrt(scale[0] * 0.5)).to_numpy()
        expect = 2 * t_dist.sf(np.abs(t), 6 * 40)      # df capped at the pool
        got = out.set_index('interaction_name').loc[mean.index, 'pvalue']
        np.testing.assert_allclose(got.to_numpy(), expect, rtol=1e-10)
        # the 0.15.0 engine keeps the raw variances there (no shrinkage)
        leg = C._moderated_test_table(agg, ['interaction_name'], 'A', 'B', 2,
                                      variance_prior='constant',
                                      prior_engine='legacy')
        t_raw = ((mean['B'] - mean['A']) / np.sqrt(s2 * 0.5)).to_numpy()
        got_leg = leg.set_index('interaction_name').loc[mean.index, 'pvalue']
        np.testing.assert_allclose(got_leg.to_numpy(),
                                   2 * t_dist.sf(np.abs(t_raw), 6), rtol=1e-10)

    def test_trend_follows_a_variance_trend(self, rng):
        # variance halves per unit of abundance: the trend recovers it
        rows = []
        for k in range(300):
            centre = rng.uniform(-3, 3)
            sd = np.exp(-0.35 * centre)
            vals = centre + rng.normal(0, sd, 8)
            vals = vals - vals.mean() + centre
            for s in range(8):
                rows.append((f'P{k}', f'm{s}', 'A' if s < 4 else 'B',
                             float(vals[s]), True))
        agg = pd.DataFrame(rows, columns=['interaction_name', 'subject',
                                          'condition', 'centred', 'detected'])
        out = C._moderated_test_table(agg, ['interaction_name'], 'A', 'B', 2)
        g = agg.groupby(['interaction_name', 'condition'])['centred']
        var = g.var(ddof=1).unstack()
        s2 = ((3 * var['A'] + 3 * var['B']) / 6).reindex(out['interaction_name'])
        _, scale, _ = C._fit_fdist(s2.to_numpy(), 6.0,
                                   out['mean_centred'].to_numpy())
        slope = np.polyfit(out['mean_centred'], np.log(scale), 1)[0]
        assert -0.9 < slope < -0.5                        # true slope -0.7

    def test_options_are_validated_and_passed_through(self, rng):
        results, cond_map, s2s = _tables(rng, n_samples=6, n_lr=80)
        with pytest.raises(ValueError, match='variancePrior'):
            _run(results, cond_map, s2s, variancePrior='robust')
        a_lr, _ = _run(results, cond_map, s2s, level='lr')
        b_lr, _ = _run(results, cond_map, s2s, level='lr',
                       variancePrior='constant')
        assert 'mean_centred' in a_lr.columns
        assert not np.allclose(a_lr['pvalue'].fillna(-1),
                               b_lr['pvalue'].fillna(-1))
        with pytest.raises(ValueError, match='legacy'):
            C._moderated_test_table(self._agg(rng), ['interaction_name'],
                                    'A', 'B', 2, prior_engine='legacy')

    def test_matched_path_takes_the_option(self):
        lr_data = _matched_data(seed=3)
        kw = dict(conditionKey='condition', referenceCondition='ref',
                  sampleKey='sample', n_anchors=1, k_anchor=5)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a, _ = la.tl.compareLARISMatched(lr_data, **kw)
            b, _ = la.tl.compareLARISMatched(lr_data, variancePrior='constant',
                                             **kw)
        assert 'mean_centred' in a.columns and len(a) == len(b)


# ------------------------------------------------------- combineComparisons ---

class TestCombineMethods:
    @staticmethod
    def _t(p):
        return pd.DataFrame({'interaction_name': [f'L{i}::R{i}'
                                                  for i in range(len(p))],
                             'pvalue': p, 'log_diff': np.ones(len(p))})

    def test_values_by_hand_including_p_of_one(self):
        a = self._t([1.0, 0.01, 0.3, np.nan])
        b = self._t([1.35e-4, 0.01, 0.02, 0.5])
        bon = la.tl.combineComparisons(a, b)
        sim = la.tl.combineComparisons(a, b, method='simes')
        cau = la.tl.combineComparisons(a, b, method='cauchy')
        np.testing.assert_allclose(bon['pvalue_combined'][:3],
                                   [2.7e-4, 0.02, 0.04])
        np.testing.assert_allclose(sim['pvalue_combined'][:3],
                                   [2.7e-4, 0.01, 0.04])
        assert cau['pvalue_combined'][0] > 0.99     # the p = 1 veto
        np.testing.assert_allclose(cau['pvalue_combined'][1], 0.01)
        for out, m in ((bon, 'bonferroni'), (sim, 'simes'), (cau, 'cauchy')):
            assert np.isnan(out['pvalue_combined'].iloc[3])
            assert np.isnan(out['pvalue_fdr'].iloc[3])
            assert (out['combine_method'] == m).all()

    def test_bonferroni_is_valid_under_full_dependence(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 1, 20000)
        out = la.tl.combineComparisons(self._t(p), self._t(p))
        for alpha in (0.01, 0.05, 0.2):
            assert np.mean(out['pvalue_combined'] <= alpha) <= alpha

    def test_unknown_method_is_rejected(self):
        with pytest.raises(ValueError, match='independent'):
            la.tl.combineComparisons(self._t([0.5]), self._t([0.5]),
                                     method='stouffer')


# ------------------------------------------------- Tarone pre-filter (7) ---

def _partial(rng, n_samples=8, n_lr=150, n_joint=100, p_nonzero=0.6):
    return _tables(rng, n_samples=n_samples, n_lr=n_lr, n_joint=n_joint,
                   p_nonzero=p_nonzero)


class TestTaronePrefilter:
    def test_pvalue_min_by_hand(self):
        assert C._fisher_p_min(5, 5, 5) == pytest.approx(2 / 252, rel=1e-9)
        assert C._fisher_p_min(2, 3, 2) == pytest.approx(0.1, rel=1e-9)
        assert C._fisher_p_min(6, 3, 3) == pytest.approx(1 / 84, rel=1e-9)
        assert C._fisher_p_min(4, 4, 8) == 1.0          # a single table

    def test_agy_counterexample(self):
        """AGY's counterexample (2026-12-07): 5 v 5 subjects, 200
        continuous rows (20 at 1e-6, 180 at 0.5) and 30 detection rows at
        5/5 v 0/5 (p = 2/252). Plain BH calls 50; Tarone keeps the 200
        continuous rows (K = 200, 0.05/200 < 2/252) and calls 20. With 5 or
        more subjects per group the pre-filter can drop Fisher rows that
        plain BH would call at a high rank: use discreteFilter='none'."""
        df = pd.DataFrame({
            'pvalue': [1e-6] * 20 + [0.5] * 180 + [2 / 252] * 30,
            'test_method': ['moderated_t'] * 200 + ['fisher_detection'] * 30,
            'n_subjects_alt': 5, 'n_subjects_ref': 5,
            'n_detected_alt': 5, 'n_detected_ref': [5] * 200 + [0] * 30})
        plain = C._apply_fdr(df, discrete_filter='none')
        tarone = C._apply_fdr(df, discrete_filter='tarone')
        assert (plain['pvalue_fdr'] < 0.05).sum() == 50
        assert (tarone['pvalue_fdr'] < 0.05).sum() == 20
        assert tarone['pvalue_fdr'].iloc[200:].isna().all()

    def test_kept_set_is_invariant_to_permuting_labels(self, rng):
        results, cond_map, s2s = _partial(rng)
        a_lr, a_tr = _run(results, cond_map, s2s)
        names = list(results)
        perm = {n: ('A' if n in names[1::2] else 'B') for n in names}
        b_lr, b_tr = _run(results, perm, s2s)
        for a, b, key in ((a_lr, b_lr, ['interaction_name']),
                          (a_tr, b_tr, ['sender', 'receiver',
                                        'interaction_name'])):
            m = a.merge(b, on=key, suffixes=('_a', '_b'))
            np.testing.assert_array_equal(m['pvalue_min_a'].fillna(-1),
                                          m['pvalue_min_b'].fillna(-1))
            np.testing.assert_array_equal(m['pvalue_fdr_a'].notna(),
                                          m['pvalue_fdr_b'].notna())
        assert a_tr['pvalue'].notna().sum() > a_tr['pvalue_fdr'].notna().sum()

    def test_global_is_bh_on_the_kept_rows(self, rng):
        results, cond_map, s2s = _partial(rng)
        lr, tr = _run(results, cond_map, s2s)
        for t, est in ((tr, True), (lr, False)):
            m = t['pvalue'].notna() & (t['estimable'] if est else True)
            keep = C._tarone_keep(t.loc[m, 'pvalue_min'].to_numpy(), 0.05)
            idx = t.index[m][keep]
            np.testing.assert_allclose(
                t.loc[idx, 'pvalue_fdr'],
                multipletests(t.loc[idx, 'pvalue'], method='fdr_bh')[1])
            assert t.loc[t.index[m][~keep], 'pvalue_fdr'].isna().all()
            assert (t.loc[t.index[m][~keep], 'test_method']
                    == 'fisher_detection').all()

    def test_none_is_plain_bh(self, rng):
        results, cond_map, s2s = _partial(rng)
        lr, tr = _run(results, cond_map, s2s, discreteFilter='none')
        m = lr['pvalue'].notna()
        np.testing.assert_allclose(
            lr.loc[m, 'pvalue_fdr'],
            multipletests(lr.loc[m, 'pvalue'], method='fdr_bh')[1])
        with pytest.raises(ValueError, match='discreteFilter'):
            _run(results, cond_map, s2s, discreteFilter='gilbert')

    def test_stagewise_runs_on_the_kept_rows(self, rng):
        results, cond_map, s2s = _partial(rng)
        _, tr = _run(results, cond_map, s2s, fdrScope='stagewise')
        m = tr['pvalue'].notna() & tr['estimable']
        keep = C._tarone_keep(tr.loc[m, 'pvalue_min'].to_numpy(), 0.05)
        kept = tr.loc[tr.index[m][keep]]
        assert tr.loc[tr.index[m][~keep], 'pvalue_fdr'].isna().all()
        ref = C._apply_stagewise(kept.drop(columns=['pvalue_fdr']))
        np.testing.assert_allclose(kept['pvalue_fdr'], ref['pvalue_fdr'])

    def test_combine_uses_the_raw_pvalue(self, rng):
        results, cond_map, s2s = _partial(rng)
        lr, _ = _run(results, cond_map, s2s, level='lr')
        out = la.tl.combineComparisons(lr, lr)
        excluded = lr['pvalue'].notna() & lr['pvalue_fdr'].isna()
        assert excluded.any()
        got = out.set_index('interaction_name')['pvalue_combined']
        raw = lr.set_index('interaction_name')['pvalue']
        names = lr.loc[excluded, 'interaction_name']
        np.testing.assert_allclose(got[names], np.minimum(1, 2 * raw[names]))

    def test_matched_path_filters_and_reports(self):
        lr_data = _matched_data(seed=4)
        kw = dict(conditionKey='condition', referenceCondition='ref',
                  sampleKey='sample', n_anchors=1, k_anchor=5)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a, _ = la.tl.compareLARISMatched(lr_data, **kw)
            b, _ = la.tl.compareLARISMatched(lr_data, discreteFilter='none',
                                             **kw)
        assert 'pvalue_min' in a.columns
        np.testing.assert_allclose(a['pvalue'].fillna(-1),
                                   b['pvalue'].fillna(-1))


# ---------------------------------------------- variancePrior='auto' (8) ---

class TestAutoPrior:
    def test_trend_with_size_factors(self, rng):
        results, cond_map, s2s = _tables(rng, n_samples=6, n_lr=80)
        lr, tr = _run(results, cond_map, s2s)
        assert (lr['variance_prior'] == 'trend').all()
        assert (tr['variance_prior'] == 'trend').all()
        lr_t, _ = _run(results, cond_map, s2s, variancePrior='trend')
        np.testing.assert_allclose(lr['pvalue'].fillna(-1),
                                   lr_t['pvalue'].fillna(-1))

    def test_constant_on_the_fallback(self, rng):
        results, cond_map, s2s = _tables(rng, n_samples=6, n_lr=10)
        with pytest.warns(UserWarning, match='Falling back'):
            lr, _ = la.tl.compareLARIS(results, cond_map,
                                       referenceCondition='A',
                                       sampleToSubject=s2s, level='lr')
        assert (lr['variance_prior'] == 'constant').all()
        lr_c, _ = _run(results, cond_map, s2s, level='lr',
                       variancePrior='constant')
        np.testing.assert_allclose(lr['pvalue'].fillna(-1),
                                   lr_c['pvalue'].fillna(-1))
        lr_t, _ = _run(results, cond_map, s2s, level='lr',
                       variancePrior='trend')
        assert (lr_t['variance_prior'] == 'trend').all()

    def test_constant_on_the_matched_path_and_trend_warns(self):
        lr_data = _matched_data(seed=5)
        kw = dict(conditionKey='condition', referenceCondition='ref',
                  sampleKey='sample', n_anchors=1, k_anchor=5)
        a, _ = la.tl.compareLARISMatched(lr_data, **kw)
        assert (a['variance_prior'] == 'constant').all()
        c, _ = la.tl.compareLARISMatched(lr_data, variancePrior='constant',
                                         **kw)
        np.testing.assert_allclose(a['pvalue'].fillna(-1),
                                   c['pvalue'].fillna(-1))
        with pytest.warns(UserWarning, match='null splits'):
            t, _ = la.tl.compareLARISMatched(lr_data, variancePrior='trend',
                                             **kw)
        assert (t['variance_prior'] == 'trend').all()

    def test_bad_value_is_rejected(self, rng):
        results, cond_map, s2s = _tables(rng, n_samples=6, n_lr=60)
        with pytest.raises(ValueError, match='variancePrior'):
            _run(results, cond_map, s2s, variancePrior='robust')


class TestTiedKnots:
    """AGY's 14:11 audit: many covariate values tied at the maximum made
    the last interior knot equal the boundary knot, and the spline basis
    divided by zero. Knots now follow R 4.3 ns(): an interior knot equal to
    a boundary knot moves inside by 1/8 of the gap to the nearest other
    interior knot; if all interior knots equal it, fall back to the
    constant prior (R's ns() stops, so limma's fitFDist would fail)."""

    @staticmethod
    def _r_rule(cov, df):
        lo, hi = cov.min(), cov.max()
        inner = np.quantile(cov, np.linspace(0, 1, df)[1:-1])
        i = inner == lo
        if i.any():
            inner[i] += (inner[inner > lo].min() - lo) / 8
        i = inner == hi
        if i.any():
            inner[i] -= (hi - inner[inner < hi].max()) / 8
        return np.concatenate([[lo], inner, [hi]])

    def test_ties_at_the_maximum(self):
        rng = np.random.default_rng(3)
        cov = np.concatenate([rng.uniform(0, 1, 60), np.full(40, 1.0)])
        knots = C._ns_knots(cov, 4)
        np.testing.assert_allclose(knots, self._r_rule(cov, 4))
        assert knots[-2] < knots[-1]
        x = rng.chisquare(3, cov.size) / 3
        df2, scale, predict = C._fit_fdist(x, 3.0, cov)
        assert np.isfinite(scale).all() and not np.isnan(df2)

    def test_ties_at_the_minimum(self):
        rng = np.random.default_rng(4)
        cov = np.concatenate([np.full(40, 0.0), rng.uniform(0, 1, 60)])
        knots = C._ns_knots(cov, 4)
        np.testing.assert_allclose(knots, self._r_rule(cov, 4))
        assert knots[0] < knots[1]
        x = rng.chisquare(3, cov.size) / 3
        assert np.isfinite(C._fit_fdist(x, 3.0, cov)[1]).all()

    def test_all_interior_knots_at_a_boundary_fall_back(self):
        rng = np.random.default_rng(5)
        cov = np.concatenate([rng.uniform(0, 1, 30), np.full(70, 1.0)])
        x = rng.chisquare(3, cov.size) / 3
        with pytest.warns(UserWarning, match="too concentrated"):
            df2, scale, _ = C._fit_fdist(x, 3.0, cov)
        df2_c, scale_c, _ = C._fit_fdist(x, 3.0, None)
        assert df2 == df2_c
        np.testing.assert_allclose(scale, scale_c)

    def test_tarone_threshold_tolerates_rounding(self):
        # 0.3 / 3 is 0.09999999999999999 in binary floating point
        assert C._tarone_keep([0.1, 0.1, 0.1], alpha=0.3).all()
