"""
Count-based differential ligand-receptor analysis (:func:`compareLARISCounts`).

Complements score-level differential testing (:func:`compareLARIS`) when raw
integer counts are available, using a quasi-likelihood negative binomial
(QL-NB) generalized linear model on **divided effective counts**
``(N_tilde, E_tilde) = (N / d, E / d)`` derived directly from non-negative
integer UMI/transcript counts and exact spatial interaction geometry
``G = W^T W`` (with ``diag(G)`` excluded by default, ``includeSelfPairs=False``).

Why this model:

1. **Exact depth and binomial-thinning equivariance.** Under molecule capture
   thinning by factor ``q``, both the spatial co-expression count
   ``N_{g,s} = c_{L,A}^T G_s c_{R,B}`` (with ``diag(G_s) = 0`` by default for
   strictly intercellular distinct pairs ``i != j``, or ``- 1{L=R, A=B}
   diag(G_s)^T c_{L,A}`` when ``includeSelfPairs=True``) and the exact
   multinomial exposure ``E^{raw}_{A,B,s} = s_A^T G_s s_B`` (with ``diag(G_s)
   = 0``, or ``- 1{A=B} diag(G_s)^T s_A`` when ``includeSelfPairs=True``)
   scale by ``q^2`` (up to negligible ``O(1/sqrt(tot))`` TMM variance).
   Their ratio ``N / E`` has zero floor and zero depth bias.
2. **Exact TMM composition normalisation (non-LR genes only).** Default
   ``normFactors='TMM'`` estimates Robinson & Oshlack (2010) factors
   (matching ``edgeR 4.0.16::calcNormFactors``) from non-LR pseudobulk counts
   against total cell library sizes ``sum(s_i)``, excluding both all genes
   named in ``lr_df`` and (under default ``species='auto'``) the matched
   shipped LR database so pre-filtered and full ``lr_df`` inputs yield
   identical reference pools. This removes non-LR composition expansions
   (e.g. a doubled non-LR gene block) and prevents large LR-pathway shifts
   from normalising themselves away.
3. **Analytic quadratic overdispersion divisor (``d_{g,s}``).** Because
   ``N_{g,s}`` sums overlapping k-NN pairs, its Poisson variance exceeds its
   mean by ``d_{g,s} = r_{R,B} (f_{s,B} a^{raw}_s) + r_{L,A} (f_{s,A} b^{raw}_s) + c^{raw}_s``
   (multiplied by 2 when ``L = R`` and ``A = B``; pooled label-blind gene
   rates ``r``). Dividing ``(N, E)`` by ``d`` (Baldoni et al. 2024, NAR
   52:e13) matches unit Poisson variance in both the sparse (``N_tilde ~ q^2``)
   and dense (``N_tilde ~ q``) regimes **under spatially uniform per-molecule
   Poisson rates within each focal set** (it is invariant to rescaling
   ``G -> c G`` and to non-LR composition scaling). For genes confined to a
   fraction ``f`` of the focal set, true Poisson ``Var(N) / (d * E[N])`` is
   larger (up to ``~1/f``, e.g. ``1.9x`` to ``10.1x`` for ``f = 0.5`` to
   ``0.05``); QL dispersion absorbs this when depths are balanced or biological
   variance dominates, whereas extreme between-arm depth imbalance (e.g. ``4x``)
   on purely Poisson/low-dispersion confined genes leaves residual inflation.
4. **Label-blind pooled filtering and ``edgeR 4.0.16``-compatible QL-NB engine.**
   Agrees with ``edgeR 4.0.16`` to within ``edgeR``'s convergence tolerance.
   Rows pass iff ``mu_hat_g * min_s E_tilde_{g,s} >= minExpectedEffectiveCount``
   (Bourgon et al. 2010), retaining complete knockouts (all-zero arm) without
   label leakage. Common NB dispersion uses Cox-Reid APL (``dispCoxReid``
   parameterised on ``alpha^(1/4)`` over ``alpha in (0, 4)``, keeping *all*
   rows with ``sum(N_tilde) >= 5`` — documented departure from edgeR's 10k
   systematic subset above 20k rows so results are invariant to row order).
   QL empirical-Bayes shrinkage defaults in :func:`compareLARISCounts` to a
   6-component constant-mean-precision conjugate Inverse-chi2 mixture prior
   (``variancePrior='mixture'``; :func:`_fit_fdist_mixture`, ``d0`` grid
   ``{1, 3, 9, 27, 81, inf}`` with Jeffreys ``Dirichlet(0.5)`` smoothing scaled
   by ``G_eff = min(G_eff_graph, G_eff_resid)`` and exact log-space mixture-F
   posterior predictive P-values) to prevent over-shrinkage under shared-gene
   dependence, inter-subject co-expression, and heavy-tailed dispersions.
   Exact ``edgeR 4.0.16`` / ``limma 3.58.1`` priors remain selectable via
   ``variancePrior='limma'`` (:func:`_fit_fdist`, also the default of the
   low-level :func:`_glm_ql_fit_test` engine for direct R parity) and
   ``variancePrior='limma_robust'`` / ``robust=True`` (:func:`_fit_fdist_robustly`
   with pure-NumPy Cleveland ``clowess``). All modes use expected effective count
   ``A_g = log2(mu_hat_g * mean_s E_tilde_{g,s})`` as the trend covariate, exact
   ``df.residual.zeros``, ``edgeR``'s ``G_tested * (S - p)`` ``df.total`` cap,
   deviance F-tests, and exact ``poisson.bound=True``.

References
----------
- Robinson & Oshlack (2010), *Genome Biology* 11:R25 (TMM normalisation).
- Bourgon, Gentleman & Huber (2010), *PNAS* 107:9546 (independent filtering).
- Lun, Chen & Smyth (2016), *Methods Mol. Biol.* 1418:391 (QL-NB edgeR).
- Lu & Stephens (2016), *Biostatistics* 17:647 (``vash`` variance-mixture EB).
- Chandler & Bate (2007), *Biometrika* 94:167 (composite-likelihood adjustment).
- Baldoni et al. (2024), *Nucleic Acids Research* 52:e13 (divided counts).
"""

from __future__ import annotations

import hashlib
import heapq
import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import special
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, f as f_dist, rankdata
from sklearn.cluster import KMeans

from . import _utils
from ._compare import (
    _apply_fdr,
    _apply_stagewise,
    _fit_fdist,
    _fit_fdist_mixture,
    _fit_fdist_robustly,
)


@dataclass(frozen=True, eq=False)
class BothComparisons:
    """Result container returned by :func:`compareLARISCounts` for ``estimand='both'``.

    Supports attribute access (``res.total``, ``res.matched``) and backwards-
    compatible key lookup (``res['total']``, ``res['matched']``), while
    explicitly raising ``TypeError`` on iteration so accidental unpacking
    (``lr, tr = compareLARISCounts(..., estimand='both')``) fails loudly
    instead of silently binding the strings ``'total'`` and ``'matched'``.

    Parameters
    ----------
    total : tuple of (pd.DataFrame, pd.DataFrame)
        ``(lr_results, triple_results)`` for the total-rate estimand ``U``.
    matched : tuple of (pd.DataFrame, pd.DataFrame)
        ``(lr_results, triple_results)`` for the state-matched estimand ``M``.

    Attributes
    ----------
    total : tuple of (pd.DataFrame, pd.DataFrame)
        ``(lr_results, triple_results)`` for the total-rate estimand ``U``.
    matched : tuple of (pd.DataFrame, pd.DataFrame)
        ``(lr_results, triple_results)`` for the state-matched estimand ``M``.
    """

    total: Tuple[pd.DataFrame, pd.DataFrame]
    matched: Tuple[pd.DataFrame, pd.DataFrame]

    def __getitem__(self, key: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if key == 'total':
            return self.total
        if key == 'matched':
            return self.matched
        raise KeyError(f"BothComparisons key must be 'total' or 'matched'; got {key!r}.")

    def __contains__(self, key: object) -> bool:
        return key in ('total', 'matched')

    def keys(self) -> Tuple[str, str]:
        """Return ``('total', 'matched')``."""
        return ('total', 'matched')

    def values(self) -> Tuple[Tuple[pd.DataFrame, pd.DataFrame], Tuple[pd.DataFrame, pd.DataFrame]]:
        """Return ``(self.total, self.matched)``."""
        return (self.total, self.matched)

    def items(self) -> Tuple[Tuple[str, Tuple[pd.DataFrame, pd.DataFrame]], Tuple[str, Tuple[pd.DataFrame, pd.DataFrame]]]:
        """Return ``(('total', self.total), ('matched', self.matched))``."""
        return (('total', self.total), ('matched', self.matched))

    def get(self, key: str, default: Any = None) -> Any:
        """Return ``self[key]`` if ``key`` is ``'total'`` or ``'matched'``, else ``default``."""
        if key == 'total':
            return self.total
        if key == 'matched':
            return self.matched
        return default

    def __len__(self) -> int:
        return 2

    def __iter__(self) -> Any:
        raise TypeError(
            "BothComparisons is not iterable (preventing accidental "
            "`lr, tr = compareLARISCounts(..., estimand='both')` unpacking). "
            "Use res.total / res.matched or res['total'] / res['matched']."
        )

    def __repr__(self) -> str:
        lu, tu = self.total
        lm, tm = self.matched
        return (
            f"BothComparisons("
            f"total=(lr:{len(lu)} rows, triple:{len(tu)} rows), "
            f"matched=(lr:{len(lm)} rows, triple:{len(tm)} rows))"
        )

_LR_COLUMNS = [
    'interaction_name', 'ligand', 'receptor', 'comparison', 'estimand',
    'log2fc', 'log2fc_shrunk', 'log_diff',
    'ave_eff_count', 'trend_covariate', 'min_eff_exposure', 'mean_d',
    'nb_dispersion', 'ql_s2', 'ql_prior', 'ql_post',
    'df_resid', 'df_prior', 'df_total',
    'deviance_diff', 'F_stat', 'signed_z',
    'below_poisson_bound', 'separated', 'passed_filter', 'norm_fallback',
    'pvalue', 'pvalue_unmoderated', 'pvalue_fdr', 'fdr_scope',
]

_TRIPLE_COLUMNS = ['sender', 'receiver'] + _LR_COLUMNS

# Small-type / small-panel normalisation fallback thresholds (S1B_DESIGN_SPEC §1.3;
# v0.16.0 audit N-1 & N-2): counts >= 10,000 and >= 30 shared non-LR genes already
# guard factor stability, so _MIN_TMM_CELLS = 20 avoids unnecessary fallback cliffs
# while _MIN_TMM_SHARED_GENES = 30 gives 50-gene targeted panels 20 genes of slack.
_MIN_TMM_CELLS = 20
_MIN_TMM_COUNTS = 10_000.0
_MIN_TMM_SHARED_GENES = 30
_MIN_PANEL_NONLR_GENES = 50
_MIN_MEDIAN_FALLBACK_TYPES = 3
_MIN_PS_CELLS = 10
_MAX_STRATA_SUBSAMPLE_PER_SUBJ = 10_000
_PURITY_WARN_THRESHOLD = 0.85


# ---------------------------------------------------------------------------
# Exact edgeR 4.0.16 TMM normalisation
# ---------------------------------------------------------------------------

def _calc_factor_quantile(data: np.ndarray, lib_size: np.ndarray, p: float = 0.75) -> np.ndarray:
    """Mirror ``edgeR:::.calcFactorQuantile`` (R type-7 quantile == numpy default)."""
    f = np.quantile(data, p, axis=0)
    return f / lib_size


def _calc_factor_tmm_pair(
    obs: np.ndarray,
    ref: np.ndarray,
    libsize_obs: float,
    libsize_ref: float,
    logratio_trim: float = 0.3,
    sum_trim: float = 0.05,
    do_weighting: bool = True,
    a_cutoff: float = -1e10,
) -> float:
    """Mirror ``edgeR:::.calcFactorTMM`` line by line."""
    obs = np.asarray(obs, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    nO = float(obs.sum()) if libsize_obs is None else float(libsize_obs)
    nR = float(ref.sum()) if libsize_ref is None else float(libsize_ref)
    if nO <= 0.0 or nR <= 0.0:
        return 1.0

    with np.errstate(divide='ignore', invalid='ignore'):
        pO = obs / nO
        pR = ref / nR
        logR = np.log2(pO / pR)
        absE = 0.5 * (np.log2(pO) + np.log2(pR))
        v = (nO - obs) / nO / obs + (nR - ref) / nR / ref

    fin = np.isfinite(logR) & np.isfinite(absE) & (absE > a_cutoff)
    logR = logR[fin]
    absE = absE[fin]
    v = v[fin]

    if logR.size == 0:
        return 1.0
    if float(np.max(np.abs(logR))) < 1e-6:
        return 1.0

    n = logR.size
    loL = int(np.floor(n * logratio_trim)) + 1
    hiL = n + 1 - loL
    loS = int(np.floor(n * sum_trim)) + 1
    hiS = n + 1 - loS

    r_logR = rankdata(logR, method='average')
    r_absE = rankdata(absE, method='average')
    keep = (r_logR >= loL) & (r_logR <= hiL) & (r_absE >= loS) & (r_absE <= hiS)

    if not np.any(keep):
        return 1.0

    if do_weighting:
        with np.errstate(divide='ignore', invalid='ignore'):
            num = logR[keep] / v[keep]
            den = 1.0 / v[keep]
        num_sum = np.nansum(num)
        den_sum = np.nansum(den)
        if den_sum == 0.0 or not np.isfinite(num_sum / den_sum):
            f_val = 0.0
        else:
            f_val = float(num_sum / den_sum)
    else:
        val = np.nanmean(logR[keep])
        f_val = 0.0 if not np.isfinite(val) else float(val)

    return float(2.0 ** f_val)


def _calc_tmm_norm_factors(
    counts: np.ndarray,
    lib_size: Optional[np.ndarray] = None,
    ref_column: Optional[int] = None,
    logratio_trim: float = 0.3,
    sum_trim: float = 0.05,
    do_weighting: bool = True,
    a_cutoff: float = -1e10,
    return_ref: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, int]]:
    """Exact port of ``edgeR 4.0.16::calcNormFactors.default(..., method='TMM')``.

    Parameters
    ----------
    counts : np.ndarray, shape (n_genes, n_samples)
        Non-negative pseudobulk count matrix (e.g. non-LR genes).
    lib_size : np.ndarray, shape (n_samples,), optional
        Effective library sizes corresponding to the offset used in the GLM
        (defaults to ``counts.sum(axis=0)``).
    ref_column : int, optional
        0-based reference column index. If None, uses edgeR's upper-quartile
        mean rule (or ``argmax(sum(sqrt(x)))`` when ``median(f75) < 1e-20``).
    return_ref : bool, default=False
        If True, also return the chosen 0-based reference column index.

    Returns
    -------
    factors : np.ndarray, shape (n_samples,)
        TMM normalisation factors with geometric mean equal to 1.0.
    """
    x = np.asarray(counts, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"counts must be 2D (n_genes, n_samples), got shape {x.shape}")
    if np.isnan(x).any():
        raise ValueError("NA counts not permitted in TMM normalisation")
    nsamples = x.shape[1]
    if nsamples == 0:
        out = np.empty(0, dtype=np.float64)
        return (out, -1) if return_ref else out

    if lib_size is None:
        lib = x.sum(axis=0)
    else:
        lib = np.asarray(lib_size, dtype=np.float64).ravel()
        if np.isnan(lib).any():
            raise ValueError("NA lib_size not permitted in TMM normalisation")
        if lib.size != nsamples:
            raise ValueError(
                f"lib_size length ({lib.size}) must match n_samples ({nsamples})"
            )

    keep_rows = np.any(x > 0.0, axis=1)
    x = x[keep_rows, :]

    if x.shape[0] == 0 or nsamples == 1 or np.any(lib <= 0.0):
        f = np.ones(nsamples, dtype=np.float64)
        return (f, 0) if return_ref else f

    if ref_column is None:
        f75 = _calc_factor_quantile(x, lib, p=0.75)
        if float(np.median(f75)) < 1e-20:
            ref_idx = int(np.argmax(np.sum(np.sqrt(x), axis=0)))
        else:
            mean_f75 = math.fsum(f75.tolist()) / float(nsamples)
            ref_idx = int(np.argmin(np.abs(f75 - mean_f75)))
    else:
        ref_idx = int(ref_column)

    f = np.empty(nsamples, dtype=np.float64)
    ref_vec = x[:, ref_idx]
    lib_ref = float(lib[ref_idx])
    for j in range(nsamples):
        f[j] = _calc_factor_tmm_pair(
            obs=x[:, j],
            ref=ref_vec,
            libsize_obs=float(lib[j]),
            libsize_ref=lib_ref,
            logratio_trim=logratio_trim,
            sum_trim=sum_trim,
            do_weighting=do_weighting,
            a_cutoff=a_cutoff,
        )

    f = f / math.exp(math.fsum(np.log(f).tolist()) / float(nsamples))
    if return_ref:
        return f, ref_idx
    return f


def _normalise_geomean_one(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    if np.any(~np.isfinite(f)) or np.any(f <= 0.0):
        raise ValueError("normFactors must be finite and strictly positive.")
    return f / math.exp(math.fsum(np.log(f).tolist()) / float(f.size))


def _hsm_mode_sym(x: np.ndarray, _depth: int = 0) -> float:
    """Strictly antisymmetric ``O(n log n)`` Half-Sample Mode (``hsm(-x) == -hsm(x)``)."""
    s = np.sort(np.asarray(x, dtype=np.float64))
    while s.size > 3:
        n = s.size
        h = (n + 1) // 2
        w = s[h - 1:] - s[:n - h + 1]
        wmin = float(np.min(w))
        if wmin <= 1e-12:
            ties = np.flatnonzero(w <= 1e-12)
            return 0.5 * (float(s[ties[0]]) + float(s[ties[-1]]))
        ties = np.flatnonzero(w <= wmin + 1e-12 * max(wmin, 1.0))
        if ties.size == 1:
            i = int(ties[0])
            s = s[i:i + h]
        elif _depth < 2:
            lo, hi = int(ties[0]), int(ties[-1])
            return 0.5 * (
                _hsm_mode_sym(s[lo:lo + h], _depth + 1)
                + _hsm_mode_sym(s[hi:hi + h], _depth + 1)
            )
        else:
            lo, hi = int(ties[0]), int(ties[-1])
            return 0.25 * (
                float(s[lo]) + float(s[lo + h - 1])
                + float(s[hi]) + float(s[hi + h - 1])
            )
    if s.size == 3:
        d1 = float(s[1] - s[0])
        d2 = float(s[2] - s[1])
        if d1 < d2 - 1e-12 * max(d2, 1.0):
            return 0.5 * (float(s[0]) + float(s[1]))
        if d2 < d1 - 1e-12 * max(d1, 1.0):
            return 0.5 * (float(s[1]) + float(s[2]))
        return float(s[1])
    return float(np.mean(s)) if s.size > 0 else 0.0


def _calc_rtmm_norm_factors(
    data: np.ndarray,
    lib_size: Optional[np.ndarray] = None,
    c_loc: float = 3.5,
    c_var: float = 3.0,
    return_min_shared: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, int]]:
    """All-pairs Robust Housekeeping Redescending M-estimator (``normFactors='rTMM'``).

    Builds on the all-pairs GMPR structure (Chen et al. 2018, *PeerJ* 6:e4600:
    geometric mean of pairwise sample ratios, eliminating single-reference
    choice and tie dependence) and replaces the pairwise median with a
    variance-weighted redescending Tukey biweight M-estimator plus label-blind
    housekeeping weights. Eliminates Robinson-Oshlack TMM's symmetric
    rank-trimming bias under one-sided non-LR composition shifts with
    biological gene-level variance while lowering clean-null variance and
    preserving subject- and gene-permutation equivariance:

    1. **Exact all-pairs Hodge consensus** (``S <= 24``) — zero single-reference
       noise or tie dependence — switching to an exact **cohort median-profile
       M-estimator** for large cohorts (``S > 24``) that is ``O(S * G)`` and
       strictly invariant to subject order, gene order, and exact subject/gene
       automorphisms (zero anchor selection). Genes with zero counts in either
       sample of a pair (or absent from the cohort reference) are excluded from
       that ratio, matching TMM and GMPR zero handling.
    2. **Total-variance precision-weighted Tukey biweight** (``c_loc = 3.5``)
       initialised at the antisymmetric Half-Sample Mode with shortest-half
       biological scale ``sig_bio^2`` added to multinomial Poisson sampling
       variance ``v_pois = (L - x) / (L * x * ln(2)^2)``, so outlier genes
       redescend to weight ``0`` without shifting symmetry on the clean bulk.
    3. **Label-blind one-sided excess-variance housekeeping weights** (``S >= 4``,
       3 IRLS passes) calibrated to the 35th-percentile ``chi2`` baseline
       dispersion — never upweights lucky low-variance genes while smoothly
       downweighting condition-shifted non-LR blocks without using condition
       labels.
    """
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D matrix (genes x samples), got shape {x.shape}")
    if np.isnan(x).any():
        raise ValueError("NA counts not permitted in rTMM normalisation")
    nsamples = x.shape[1]
    if lib_size is None:
        lib = x.sum(axis=0)
    else:
        lib = np.asarray(lib_size, dtype=np.float64).ravel()
        if np.isnan(lib).any():
            raise ValueError("NA lib_size not permitted in rTMM normalisation")
        if lib.size != nsamples:
            raise ValueError(
                f"lib_size length ({lib.size}) must match n_samples ({nsamples})"
            )

    keep_rows = np.any(x > 0.0, axis=1)
    x = x[keep_rows, :]
    G = x.shape[0]
    if G == 0 or nsamples <= 1 or np.any(lib <= 0.0):
        f = np.ones(nsamples, dtype=np.float64)
        ms = int(np.sum(np.all(x > 0.0, axis=1))) if G > 0 else 0
        return (f, ms) if return_min_shared else f

    ln2_sq = math.log(2.0) ** 2
    pos_all = x > 0.0
    with np.errstate(divide='ignore', invalid='ignore'):
        log2p = np.where(pos_all, np.log2(x / lib[None, :]), np.nan)
        vp_one = np.where(
            pos_all,
            np.maximum(lib[None, :] - x, 0.0) / (lib[None, :] * x) / ln2_sq,
            np.nan,
        )

    # Exact pairwise minimum shared positive genes (strictly permutation-invariant)
    pos_f = pos_all.astype(np.float64)
    if nsamples <= 24:
        shared_mat = pos_f.T @ pos_f
        iu = np.triu_indices(nsamples, k=1)
        min_shared = int(np.min(shared_mat[iu])) if iu[0].size > 0 else G
        ref_pos_big: Optional[np.ndarray] = None
        ref_lp_big: Optional[np.ndarray] = None
        ref_vp_big: Optional[np.ndarray] = None
    else:
        n_pos_g = pos_all.sum(axis=1)
        ref_pos_big = n_pos_g >= max(2, int(math.ceil(0.2 * nsamples)))
        if int(np.sum(ref_pos_big)) < 5:
            ref_pos_big = n_pos_g >= 2
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            lp_rel = log2p - np.nanmedian(log2p, axis=0, keepdims=True)
            ref_lp_big = np.where(ref_pos_big, np.nanmedian(lp_rel, axis=1), np.nan)
            ref_vp_big = np.where(
                ref_pos_big,
                np.nanmedian(vp_one, axis=1) / np.maximum(n_pos_g.astype(np.float64), 1.0),
                np.nan,
            )
        shared_r = np.sum(pos_all & ref_pos_big[:, None], axis=0)
        min_shared = int(np.min(shared_r)) if shared_r.size > 0 else 0

    pair_cache: Dict[Tuple[int, int], Optional[Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]]] = {}

    def _biweight_from_entry(
        entry: Optional[Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]],
        gw_vec: np.ndarray,
    ) -> float:
        if entry is None:
            return 0.0
        ok, M, mu0, inv_var_base, inv_sd = entry
        inv_var = gw_vec[ok] * inv_var_base
        mu = mu0
        for _ in range(15):
            u = (M - mu) * inv_sd
            in_m = np.abs(u) < c_loc
            if not np.any(in_m):
                break
            um = u[in_m] / c_loc
            w = inv_var[in_m] * ((1.0 - um * um) ** 2)
            sw = float(w.sum())
            if sw <= 1e-18:
                break
            mu_new = float(np.dot(w, M[in_m]) / sw)
            if abs(mu_new - mu) < 1e-10:
                mu = mu_new
                break
            mu = mu_new
        return mu

    def _build_ratio_entry(
        ok: np.ndarray, M: np.ndarray, v_pois: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]]:
        n_ok = int(np.sum(ok))
        if n_ok < 5 or float(np.max(np.abs(M))) < 1e-6:
            return None
        s_sorted = np.sort(M)
        h = (n_ok + 1) // 2
        shorth_w = float(np.min(s_sorted[h - 1:] - s_sorted[:n_ok - h + 1]))
        sig = max(shorth_w / 1.34898, 1e-6)
        sig_bio2 = max(sig * sig - float(np.median(v_pois)), 0.0)
        mu0 = _hsm_mode_sym(M)
        var_g = np.maximum(v_pois + sig_bio2, 1e-12)
        return (ok, M, mu0, 1.0 / var_g, 1.0 / np.sqrt(var_g))

    def _pair_mu(j: int, r: int, gw_vec: np.ndarray) -> float:
        key = (j, r)
        if key not in pair_cache:
            ok = pos_all[:, j] & pos_all[:, r]
            if int(np.sum(ok)) < 5:
                pair_cache[key] = None
            else:
                pair_cache[key] = _build_ratio_entry(
                    ok, log2p[ok, j] - log2p[ok, r], vp_one[ok, j] + vp_one[ok, r]
                )
        return _biweight_from_entry(pair_cache[key], gw_vec)

    def _ref_mu(j: int, gw_vec: np.ndarray) -> float:
        key = (j, -1)
        if key not in pair_cache:
            assert ref_pos_big is not None and ref_lp_big is not None and ref_vp_big is not None
            ok = pos_all[:, j] & ref_pos_big
            if int(np.sum(ok)) < 5:
                pair_cache[key] = None
            else:
                pair_cache[key] = _build_ratio_entry(
                    ok, log2p[ok, j] - ref_lp_big[ok], vp_one[ok, j] + ref_vp_big[ok]
                )
        return _biweight_from_entry(pair_cache[key], gw_vec)

    def _consensus(gw_vec: np.ndarray) -> np.ndarray:
        if nsamples <= 24:
            mat = np.zeros((nsamples, nsamples), dtype=np.float64)
            for j in range(nsamples):
                for r in range(j + 1, nsamples):
                    m_jr = _pair_mu(j, r, gw_vec)
                    mat[j, r] = m_jr
                    mat[r, j] = -m_jr
            theta = np.array(
                [math.fsum(mat[j].tolist()) / float(nsamples) for j in range(nsamples)],
                dtype=np.float64,
            )
        else:
            theta = np.array(
                [_ref_mu(j, gw_vec) for j in range(nsamples)],
                dtype=np.float64,
            )
        theta -= math.fsum(theta.tolist()) / float(nsamples)
        return np.power(2.0, theta)

    f = _consensus(np.ones(G, dtype=np.float64))
    if nsamples >= 4:
        n_pos = pos_all.sum(axis=1)
        ok_g = n_pos >= max(4, (nsamples + 1) // 2)
        if int(np.sum(ok_g)) >= 10:
            df_g = np.maximum(n_pos[ok_g].astype(np.float64) - 1.0, 1.0)
            df_med = float(np.median(df_g))
            c_q35 = float(chi2.ppf(0.35, df_med) / df_med)
            vp_g = np.nanmean(vp_one[ok_g], axis=1)
            lp_ok = log2p[ok_g]
            for _ in range(3):
                lp_adj = lp_ok - np.log2(f)[None, :]
                g_mean = np.nanmean(lp_adj, axis=1, keepdims=True)
                s2_g = np.nanvar(lp_adj - g_mean, axis=1, ddof=1)
                q_lo = float(np.quantile(np.maximum(s2_g - vp_g, 0.0), 0.35))
                sig2_base = max(q_lo / max(c_q35, 1e-6), 1e-6)
                ratio = s2_g / np.maximum(sig2_base + vp_g, 1e-12)
                z_var = (np.sqrt(np.maximum(ratio, 0.0)) - 1.0) / np.sqrt(0.5 / df_g)
                u_v = np.clip((z_var - 1.5) / c_var, 0.0, 1.0)
                gene_w = np.ones(G, dtype=np.float64)
                gene_w[ok_g] = (1.0 - u_v * u_v) ** 2
                f = _consensus(gene_w)

    f = _normalise_geomean_one(f)
    if return_min_shared:
        return f, min_shared
    return f


def _calc_norm_factors_dispatch(
    data: np.ndarray,
    lib_size: np.ndarray,
    method: str = 'rTMM',
) -> Tuple[np.ndarray, int, Optional[int]]:
    """Compute normalisation factors under ``'rTMM'`` or exact edgeR ``'TMM'``.

    Returns ``(factors, min_shared_genes, ref_idx_or_none)``.
    """
    if method == 'rTMM':
        f_q, min_sh = _calc_rtmm_norm_factors(data, lib_size=lib_size, return_min_shared=True)
        return f_q, int(min_sh), None
    f_q, ref_local = _calc_tmm_norm_factors(data, lib_size=lib_size, return_ref=True)
    ref_pos = data[:, ref_local] > 0.0
    shared = np.sum((data > 0.0) & ref_pos[:, None], axis=0)
    return f_q, int(np.min(shared)), int(ref_local)


def _median_log_factors(factors_list: Sequence[np.ndarray]) -> np.ndarray:
    """Equal-weight coordinate-wise median of log factors, re-centred to geomean 1."""
    log_mat = np.log(np.column_stack(factors_list))  # (S, K_ok)
    return _normalise_geomean_one(np.exp(np.median(log_mat, axis=1)))


def _compute_grouped_tmm(
    nonlr_grp: np.ndarray,
    lib_grp: np.ndarray,
    ncells_grp: np.ndarray,
    group_names: Sequence[str],
    f_fallback: Optional[np.ndarray],
    min_tmm_cells: int = _MIN_TMM_CELLS,
    min_tmm_counts: float = _MIN_TMM_COUNTS,
    min_tmm_genes: int = _MIN_TMM_SHARED_GENES,
    method: str = 'rTMM',
    use_median_fallback: bool = False,
    min_median_groups: int = _MIN_MEDIAN_FALLBACK_TYPES,
) -> Tuple[np.ndarray, Dict[str, str], np.ndarray, str, np.ndarray]:
    """Compute per-group normalisation factors with whole-group fallback.

    If *any* subject fails ``min_tmm_cells``, ``min_tmm_counts``, or
    ``min_tmm_genes`` inside a group, the *entire* group switches to the
    fallback factor so two factor types are never mixed inside one contrast.
    When ``use_median_fallback=True`` (cell-type TMM, N-1 / Claude §7.3),
    failing types borrow the equal-weight median of qualifying per-type log
    factors iff at least ``min_median_groups`` (default 3) types qualify,
    otherwise falling back to unit factors ``1.0``.

    Returns ``(f_grp, fallbacks, used_fallback_mask, fb_mode, fb_factors)``.
    """
    S = lib_grp.shape[0]
    K = len(group_names)
    ones_s = np.ones(S, dtype=np.float64)
    f_grp = np.empty((S, K), dtype=np.float64)
    fallbacks: Dict[str, str] = {}
    used_fb = np.zeros(K, dtype=bool)
    ok_factors: List[np.ndarray] = []

    for ki, gname in enumerate(group_names):
        mat_k = nonlr_grp[:, :, ki]  # (G_nonlr, S)
        tot_k = mat_k.sum(axis=0)
        if np.any(ncells_grp[:, ki] < min_tmm_cells):
            fallbacks[gname] = 'min_cells'
            used_fb[ki] = True
            continue
        if np.any(tot_k < min_tmm_counts) or np.any(lib_grp[:, ki] <= 0.0):
            fallbacks[gname] = 'min_counts'
            used_fb[ki] = True
            continue
        f_q, min_sh, _ = _calc_norm_factors_dispatch(
            mat_k, lib_size=lib_grp[:, ki], method=method
        )
        if min_sh < min_tmm_genes:
            fallbacks[gname] = 'min_shared_genes'
            used_fb[ki] = True
            continue
        f_grp[:, ki] = f_q
        ok_factors.append(f_q)

    if use_median_fallback:
        if len(ok_factors) >= int(min_median_groups):
            fb_vec = _median_log_factors(ok_factors)
            fb_mode = f'median_type_{method.lower()}'
        else:
            fb_vec = ones_s
            fb_mode = 'ones'
    else:
        if f_fallback is not None:
            fb_vec = f_fallback
            fb_mode = f'post_stratified_{method.lower()}'
        else:
            fb_vec = ones_s
            fb_mode = 'ones'

    for ki in np.flatnonzero(used_fb):
        f_grp[:, ki] = fb_vec.copy()

    return f_grp, fallbacks, used_fb, fb_mode, fb_vec


def _compute_post_stratified_tmm(
    nonlr_sm: np.ndarray,
    lib_sm: np.ndarray,
    f_subj_fallback: np.ndarray,
    min_shared_genes: Optional[int] = None,
    min_counts: Optional[float] = None,
    ncells_sm: Optional[np.ndarray] = None,
    min_group_cells: int = 1,
    method: str = 'rTMM',
) -> Tuple[np.ndarray, bool]:
    """Label-blind post-stratified normalisation fallback across jointly occupied groups.

    Standardises each subject's non-LR pseudobulk composition to a shared
    label-blind reference group mix (harmonic-mean library weights across
    subjects, which uniquely minimise cohort-average inverse effective library
    size ``mean_s(1 / L_eff_s)`` among all subject-invariant mix weights)
    before computing ``method`` (``'rTMM'`` or ``'TMM'``). Prevents
    between-condition stratum proportion shifts and pruned strata from leaking
    into normalisation factors. Groups are summed in descending harmonic-library
    order so floating-point sums are invariant to group renaming.

    Returns ``(factors, used_post_stratified)``.
    """
    _, S, M = nonlr_sm.shape
    if M == 0:
        return f_subj_fallback.copy(), False
    ok_m = np.all(lib_sm > 0.0, axis=0) & np.all(nonlr_sm.sum(axis=0) > 0.0, axis=0)
    if ncells_sm is not None:
        ok_m = ok_m & np.all(ncells_sm >= int(min_group_cells), axis=0)
    if not np.any(ok_m):
        return f_subj_fallback.copy(), False
    ok_idx = np.flatnonzero(ok_m)
    if ok_idx.size == 1:
        m0 = int(ok_idx[0])
        Y_ps = nonlr_sm[:, :, m0]
        L_eff = lib_sm[:, m0]
    else:
        L_cand = lib_sm[:, ok_idx]
        w_cand = 1.0 / np.mean(1.0 / L_cand, axis=0)
        tot_cand = np.sum(L_cand, axis=0)
        # Label-free ordering by descending harmonic library size (then total)
        ord_g = np.lexsort((-tot_cand, -w_cand))
        ok_idx = ok_idx[ord_g]
        Y_ok = nonlr_sm[:, :, ok_idx]   # (G_nonlr, S, M_ok)
        L_ok = lib_sm[:, ok_idx]        # (S, M_ok)
        w_raw = w_cand[ord_g]
        w_sum = float(np.sum(w_raw))
        if w_sum <= 0.0 or not np.isfinite(w_sum):
            return f_subj_fallback.copy(), False
        w = w_raw / w_sum  # (M_ok,)
        # Standardised per-molecule rate p_hat_{g,s} = sum_m w_m * (Y_{g,s,m} / L_{s,m})
        p_gs = np.einsum("m,gsm->gs", w, Y_ok / L_ok[None, :, :])
        # Moment-matched effective total library size for asymptotic variance weights
        L_eff = 1.0 / np.sum((w[None, :] ** 2) / L_ok, axis=1)
        Y_ps = p_gs * L_eff[None, :]
    tot_ps = Y_ps.sum(axis=0)
    if np.any(tot_ps <= 0.0) or np.any(L_eff <= 0.0) or not np.all(np.isfinite(Y_ps)):
        return f_subj_fallback.copy(), False
    if min_counts is not None and np.any(tot_ps < float(min_counts)):
        return f_subj_fallback.copy(), False
    f_q, min_sh, _ = _calc_norm_factors_dispatch(Y_ps, lib_size=L_eff, method=method)
    if min_shared_genes is not None and min_sh < int(min_shared_genes):
        return f_subj_fallback.copy(), False
    return f_q, True


def _compute_matched_type_stratum_tmm(
    nonlr_type_strat: Dict[Tuple[int, int], np.ndarray],
    lib_type_strat: np.ndarray,
    ncells_type_strat: np.ndarray,
    types: Sequence[str],
    stratum_names: Sequence[str],
    f_strat_all: np.ndarray,
    min_tmm_cells: int = _MIN_TMM_CELLS,
    min_tmm_counts: float = _MIN_TMM_COUNTS,
    min_tmm_genes: int = _MIN_TMM_SHARED_GENES,
    min_ps_cells: int = _MIN_PS_CELLS,
    method: str = 'rTMM',
    min_median_types: int = _MIN_MEDIAN_FALLBACK_TYPES,
) -> Tuple[np.ndarray, Dict[str, Dict[str, str]], np.ndarray]:
    """Compute per-``(subject, type, stratum)`` normalisation factors ``(S, T, M)`` for ``M`` triples.

    Maintains the strict invariance that no type-specific factor ever depends on
    any subject's cell-type or stratum proportions. Within each ``(type, stratum)``:
    1. Exact within-``(type, stratum)`` factor if every subject meets
       ``(min_tmm_cells, min_tmm_counts, min_tmm_genes)`` (``norm_fallback=False``);
    2. Else type ``t``'s own harmonic post-stratified factor across jointly
       occupied retained strata (still strictly type ``t``'s own non-LR counts,
       ``norm_fallback=False``);
    3. Else within-stratum ``m`` equal-weight median of per-type log factors
       across qualifying types in stratum ``m`` when ``>= min_median_types``
       (default 3) types qualify (``norm_fallback=True``);
    4. Else cohort-wide equal-weight median across ``>= min_median_types``
       distinct types that qualified via Tier 1 or Tier 2 (``norm_fallback=True``);
    5. Else ``1.0`` (unit factors; ``norm_fallback=True``).

    Reduces bitwise identically to ``U``'s ``f_type`` when ``M == 1`` and no cells
    are pruned. Returns ``(f_tsm, fallbacks, borrowed_mask)`` where
    ``borrowed_mask`` has shape ``(T, M)`` bool (``True`` for Tiers 3-5).
    """
    S, T, M = lib_type_strat.shape
    ones_s = np.ones(S, dtype=np.float64)
    f_tsm = np.empty((S, T, M), dtype=np.float64)
    borrowed_mask = np.zeros((T, M), dtype=bool)
    fallbacks: Dict[str, Dict[str, str]] = {}

    # Pass 1: Tier 1 exact within-(type, stratum) factors
    own_ok = np.zeros((T, M), dtype=bool)
    own_reason: Dict[Tuple[int, int], str] = {}
    for ti in range(T):
        for mi in range(M):
            mat_tm = nonlr_type_strat.get((ti, mi))
            if mat_tm is None or np.any(ncells_type_strat[:, ti, mi] < min_tmm_cells):
                own_reason[(ti, mi)] = 'min_cells'
                continue
            tot_tm = mat_tm.sum(axis=0)
            if np.any(tot_tm < min_tmm_counts) or np.any(lib_type_strat[:, ti, mi] <= 0.0):
                own_reason[(ti, mi)] = 'min_counts'
                continue
            f_q, min_sh, _ = _calc_norm_factors_dispatch(
                mat_tm, lib_size=lib_type_strat[:, ti, mi], method=method
            )
            if min_sh < min_tmm_genes:
                own_reason[(ti, mi)] = 'min_shared_genes'
                continue
            f_tsm[:, ti, mi] = f_q
            own_ok[ti, mi] = True

    # Pass 2: Tier 2 own-type post-stratified across jointly occupied retained strata
    f_t_ps_list: List[Optional[np.ndarray]] = [None] * T
    for ti in range(T):
        if M == 1 and own_ok[ti, 0]:
            f_t_ps_list[ti] = f_tsm[:, ti, 0]
            continue
        ok_m_list: List[int] = []
        for mi in range(M):
            mat_tm = nonlr_type_strat.get((ti, mi))
            if (
                mat_tm is not None
                and np.all(ncells_type_strat[:, ti, mi] > 0)
                and np.all(lib_type_strat[:, ti, mi] > 0.0)
                and np.all(mat_tm.sum(axis=0) > 0.0)
            ):
                ok_m_list.append(mi)
        if ok_m_list:
            ok_arr = np.asarray(ok_m_list, dtype=np.int64)
            tot_cells_t = ncells_type_strat[:, ti, ok_arr].sum(axis=1)
            if np.all(tot_cells_t >= min_tmm_cells):
                Y_t_ok = np.stack([nonlr_type_strat[(ti, mi)] for mi in ok_m_list], axis=2)
                tot_nlr_t = Y_t_ok.sum(axis=(0, 2))
                if np.all(tot_nlr_t >= min_tmm_counts):
                    L_t_ok = lib_type_strat[:, ti, ok_arr]
                    f_cand, ok_ps = _compute_post_stratified_tmm(
                        Y_t_ok, L_t_ok, ones_s,
                        min_shared_genes=min_tmm_genes,
                        method=method,
                    )
                    if ok_ps:
                        f_t_ps_list[ti] = f_cand

    # Pass 3: Tier 3 within-stratum equal-weight median across >= min_median_types qualifying types
    f_m_med: List[Optional[np.ndarray]] = [None] * M
    for mi in range(M):
        ok_f_m = [f_tsm[:, ti, mi] for ti in range(T) if own_ok[ti, mi]]
        if len(ok_f_m) >= int(min_median_types):
            f_m_med[mi] = _median_log_factors(ok_f_m)

    # Tier 4: Cohort-wide equal-weight median across >= min_median_types distinct qualifying types
    # (one vote per qualifying type so an abundant type in many strata cannot outvote others)
    f_cohort_med: Optional[np.ndarray] = None
    if M > 1:
        qual_type_vecs: List[np.ndarray] = []
        for ti in range(T):
            if f_t_ps_list[ti] is not None:
                qual_type_vecs.append(f_t_ps_list[ti])  # type: ignore[arg-type]
            else:
                ok_ms = [mi for mi in range(M) if own_ok[ti, mi]]
                if ok_ms:
                    qual_type_vecs.append(
                        f_tsm[:, ti, ok_ms[0]] if len(ok_ms) == 1
                        else _median_log_factors([f_tsm[:, ti, mi] for mi in ok_ms])
                    )
        if len(qual_type_vecs) >= int(min_median_types):
            f_cohort_med = _median_log_factors(qual_type_vecs)

    # Pass 4: Populate fallback entries & borrowed mask
    for ti, tname in enumerate(types):
        t_fb: Dict[str, str] = {}
        for mi, sname in enumerate(stratum_names):
            if own_ok[ti, mi]:
                continue
            reason = own_reason[(ti, mi)]
            if f_t_ps_list[ti] is not None:
                f_tsm[:, ti, mi] = f_t_ps_list[ti]  # type: ignore[assignment]
                t_fb[sname] = 'type_post_stratified:' + reason
                borrowed_mask[ti, mi] = False
            elif f_m_med[mi] is not None:
                f_tsm[:, ti, mi] = f_m_med[mi]  # type: ignore[assignment]
                t_fb[sname] = 'stratum_median:' + reason
                borrowed_mask[ti, mi] = True
            elif f_cohort_med is not None:
                f_tsm[:, ti, mi] = f_cohort_med
                t_fb[sname] = 'cohort_median:' + reason
                borrowed_mask[ti, mi] = True
            else:
                f_tsm[:, ti, mi] = ones_s
                t_fb[sname] = 'ones:' + reason
                borrowed_mask[ti, mi] = True
        if t_fb:
            fallbacks[tname] = t_fb

    return f_tsm, fallbacks, borrowed_mask


def _compute_cohort_norm_factors(
    norm_factors: Union[str, Mapping, pd.Series, pd.DataFrame, np.ndarray],
    subjects: List[str],
    types: Optional[List[str]],
    nonlr_subj: np.ndarray,
    lib_subj: np.ndarray,
    nonlr_type: Optional[np.ndarray],
    lib_type: Optional[np.ndarray],
    ncells_type: Optional[np.ndarray],
    n_panel_nonlr: int,
    min_tmm_cells: int = _MIN_TMM_CELLS,
    min_tmm_counts: float = _MIN_TMM_COUNTS,
    min_tmm_genes: int = _MIN_TMM_SHARED_GENES,
    min_panel_nonlr: int = _MIN_PANEL_NONLR_GENES,
    n_species_extra: int = 0,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Compute subject-level ``f_subj`` (S,) and optional per-type ``f_type`` (S, T).

    Supports ``'rTMM'`` (default all-pairs robust housekeeping M-estimator),
    ``'TMM'`` (exact Robinson-Oshlack / ``edgeR 4.0.16`` TMM), ``'none'``,
    ``dict``, ``pd.Series``, label-aligned ``pd.DataFrame``, or ``np.ndarray``.
    """
    S = len(subjects)
    T = len(types) if types is not None else 0
    info: Dict[str, Any] = {
        'mode': None,
        'n_panel_nonlr': int(n_panel_nonlr),
        'cohort_fallback': False,
        'type_fallback_mask': np.zeros(T, dtype=bool).tolist() if T > 0 else [],
    }

    if isinstance(norm_factors, str):
        mode = norm_factors
        if mode == 'none':
            f_subj = np.ones(S, dtype=np.float64)
            f_type = np.ones((S, T), dtype=np.float64) if T > 0 else None
            info['mode'] = 'none'
            info['subject'] = {s: 1.0 for s in subjects}
            return f_subj, f_type, info
        if mode not in ('rTMM', 'TMM'):
            raise ValueError(
                f"normFactors must be 'rTMM', 'TMM', 'none', a dict, Series, DataFrame, or array; "
                f"got {norm_factors!r}."
            )
        info['mode'] = mode
        if n_panel_nonlr < min_panel_nonlr:
            hint = (
                f" Pass species=None to treat the {int(n_species_extra)} untested "
                f"database LR gene(s) as background."
                if (
                    int(n_species_extra) > 0
                    and (int(n_panel_nonlr) + int(n_species_extra)) >= int(min_panel_nonlr)
                )
                else ""
            )
            warnings.warn(
                f"compareLARISCounts: panel has only {n_panel_nonlr} non-LR "
                f"gene(s) (< {min_panel_nonlr}); falling back to "
                f"normFactors='none' (all factors = 1.0).{hint}",
                UserWarning,
                stacklevel=3,
            )
            f_subj = np.ones(S, dtype=np.float64)
            f_type = np.ones((S, T), dtype=np.float64) if T > 0 else None
            info['fallback_reason'] = 'small_panel'
            info['cohort_fallback'] = True
            info['type_fallback_mask'] = [True] * T
            info['subject'] = {s: 1.0 for s in subjects}
            return f_subj, f_type, info

        if np.any(nonlr_subj.sum(axis=0) <= 0.0) or np.any(lib_subj <= 0.0):
            warnings.warn(
                "compareLARISCounts: at least one subject has zero non-LR or "
                "total counts; falling back to normFactors='none' (1.0).",
                UserWarning,
                stacklevel=3,
            )
            f_subj = np.ones(S, dtype=np.float64)
            f_type = np.ones((S, T), dtype=np.float64) if T > 0 else None
            info['fallback_reason'] = 'zero_subject_counts'
            info['cohort_fallback'] = True
            info['type_fallback_mask'] = [True] * T
            info['subject'] = {s: 1.0 for s in subjects}
            return f_subj, f_type, info

        f_subj, min_sh_s, ref_s = _calc_norm_factors_dispatch(
            nonlr_subj, lib_size=lib_subj, method=mode
        )
        if min_sh_s < min_tmm_genes:
            warnings.warn(
                f"compareLARISCounts: at least one subject pair shares only "
                f"{int(min_sh_s)} expressed non-LR gene(s) (< {min_tmm_genes}; "
                f"targeted panels near {min_tmm_genes} genes have minimal zero-detection "
                f"slack); falling back to normFactors='none' (1.0).",
                UserWarning,
                stacklevel=3,
            )
            f_subj = np.ones(S, dtype=np.float64)
            f_type = np.ones((S, T), dtype=np.float64) if T > 0 else None
            info['fallback_reason'] = 'min_shared_genes'
            info['cohort_fallback'] = True
            info['type_fallback_mask'] = [True] * T
            info['subject'] = {s: 1.0 for s in subjects}
            return f_subj, f_type, info
        if ref_s is not None:
            info['subject_ref'] = subjects[ref_s]
        info['subject'] = {s: float(v) for s, v in zip(subjects, f_subj)}

        if T == 0 or nonlr_type is None or lib_type is None or ncells_type is None:
            return f_subj, None, info

        # N-1 (Claude §7.3): rare types borrow the equal-weight median of
        # qualifying per-type log factors iff >= 3 types qualify, else 1.0.
        f_type, type_fallbacks, used_fb_t, fb_mode, f_type_fb = _compute_grouped_tmm(
            nonlr_grp=nonlr_type,
            lib_grp=lib_type,
            ncells_grp=ncells_type,
            group_names=types,
            f_fallback=None,
            min_tmm_cells=min_tmm_cells,
            min_tmm_counts=min_tmm_counts,
            min_tmm_genes=min_tmm_genes,
            method=mode,
            use_median_fallback=True,
            min_median_groups=_MIN_MEDIAN_FALLBACK_TYPES,
        )

        info['type_fallback_mode'] = fb_mode
        info['type_fallback_factors'] = {s: float(v) for s, v in zip(subjects, f_type_fb)}
        info['type_fallbacks'] = type_fallbacks
        info['type_fallback_mask'] = [bool(v) for v in used_fb_t]
        info['by_type'] = {
            tname: {s: float(f_type[si, ti]) for si, s in enumerate(subjects)}
            for ti, tname in enumerate(types)
        }
        if type_fallbacks:
            shown = list(type_fallbacks.items())[:6]
            detail = ', '.join(f'{k} ({v})' for k, v in shown)
            if len(type_fallbacks) > 6:
                detail += f', ... (+{len(type_fallbacks) - 6} more)'
            warnings.warn(
                f"compareLARISCounts: per-type {mode} fell back to {fb_mode} for "
                f"{len(type_fallbacks)}/{T} cell type(s): {detail}. "
                f"Affected rows are flagged with norm_fallback=True; "
                f"see .attrs['norm_factors']['type_fallbacks'] for details.",
                UserWarning,
                stacklevel=3,
            )
        return f_subj, f_type, info

    # Explicit user-supplied pandas DataFrame (align strictly by index=subject, columns=type!)
    if isinstance(norm_factors, pd.DataFrame):
        if T == 0 or types is None:
            raise ValueError(
                "DataFrame normFactors (subjects x cell types) requires groupby."
            )
        info['mode'] = 'custom_dataframe'
        if norm_factors.index.has_duplicates:
            raise ValueError("normFactors DataFrame contains duplicate row (subject) labels.")
        if norm_factors.columns.has_duplicates:
            raise ValueError("normFactors DataFrame contains duplicate column (type) labels.")
        str_rows = [str(k) for k in norm_factors.index]
        if len(set(str_rows)) != len(str_rows):
            raise ValueError(
                "normFactors DataFrame index has distinct labels colliding under str()."
            )
        str_cols = [str(k) for k in norm_factors.columns]
        if len(set(str_cols)) != len(str_cols):
            raise ValueError(
                "normFactors DataFrame columns have distinct labels colliding under str()."
            )
        row_map = {k: i for i, k in enumerate(str_rows)}
        col_map = {k: j for j, k in enumerate(str_cols)}
        missing_s = [s for s in subjects if s not in row_map]
        if missing_s:
            raise ValueError(
                f"normFactors DataFrame missing subject row(s): {missing_s}. "
                f"Align index labels to subject IDs (DataFrame is matched by label, not position)."
            )
        missing_t = [t for t in types if t not in col_map]
        if missing_t:
            raise ValueError(
                f"normFactors DataFrame missing cell-type column(s): {missing_t}. "
                f"Align column labels to cell types (DataFrame is matched by label, not position)."
            )
        extra_s = sorted(set(str_rows) - set(subjects))
        if extra_s:
            warnings.warn(
                f"compareLARISCounts: ignoring {len(extra_s)} extra subject row(s) in "
                f"normFactors DataFrame not present in cohort: {extra_s[:5]}.",
                UserWarning,
                stacklevel=3,
            )
        extra_t = sorted(set(str_cols) - set(types))
        if extra_t:
            warnings.warn(
                f"compareLARISCounts: ignoring {len(extra_t)} extra cell-type column(s) in "
                f"normFactors DataFrame not present in cohort: {extra_t[:5]}.",
                UserWarning,
                stacklevel=3,
            )
        vals_df = norm_factors.to_numpy(dtype=np.float64)
        r_idx = [row_map[s] for s in subjects]
        c_idx = [col_map[t] for t in types]
        f_type = np.column_stack([
            _normalise_geomean_one(vals_df[r_idx, ci]) for ci in c_idx
        ])
        f_subj = _normalise_geomean_one(np.exp(np.mean(np.log(f_type), axis=1)))
        info['subject'] = {s: float(v) for s, v in zip(subjects, f_subj)}
        return f_subj, f_type, info

    # Explicit user-supplied pandas Series (align strictly by index label, never position!)
    if isinstance(norm_factors, pd.Series):
        info['mode'] = 'custom_series'
        idx_vals = norm_factors.index
        if idx_vals.has_duplicates:
            raise ValueError("normFactors Series contains duplicate index labels.")
        if isinstance(idx_vals, pd.MultiIndex) and idx_vals.nlevels == 2:
            if T == 0:
                raise ValueError(
                    "MultiIndex (subject, type) normFactors Series requires groupby."
                )
            ser_map = {(str(a), str(b)): float(v) for (a, b), v in norm_factors.items()}
            f_type = np.empty((S, T), dtype=np.float64)
            for si, s in enumerate(subjects):
                for ti, tname in enumerate(types):
                    if (s, tname) not in ser_map:
                        raise KeyError(
                            f"normFactors Series missing entry for ({s!r}, {tname!r})."
                        )
                    f_type[si, ti] = ser_map[(s, tname)]
            for ti in range(T):
                f_type[:, ti] = _normalise_geomean_one(f_type[:, ti])
            f_subj = _normalise_geomean_one(np.exp(np.mean(np.log(f_type), axis=1)))
        else:
            str_idx = [str(k) for k in idx_vals]
            if len(set(str_idx)) != len(str_idx):
                raise ValueError(
                    "normFactors Series index has distinct labels colliding under str()."
                )
            ser_map_s = {k: float(v) for k, v in zip(str_idx, norm_factors.to_numpy())}
            missing_s = [s for s in subjects if s not in ser_map_s]
            if missing_s:
                raise ValueError(
                    f"normFactors Series missing subject(s): {missing_s}. "
                    f"Align index labels to subject IDs (Series is matched by label, not position)."
                )
            extra_s = sorted(set(str_idx) - set(subjects))
            if extra_s:
                warnings.warn(
                    f"compareLARISCounts: ignoring {len(extra_s)} extra subject key(s) in "
                    f"normFactors Series not present in cohort: {extra_s[:5]}.",
                    UserWarning,
                    stacklevel=3,
                )
            f_subj = _normalise_geomean_one(
                np.array([ser_map_s[s] for s in subjects], dtype=np.float64)
            )
            f_type = np.repeat(f_subj[:, None], T, axis=1) if T > 0 else None
        info['subject'] = {s: float(v) for s, v in zip(subjects, f_subj)}
        return f_subj, f_type, info

    # Explicit user-supplied mapping or array
    if isinstance(norm_factors, Mapping):
        info['mode'] = 'custom_dict'
        # Check whether keys are (subject, type) tuples or subject strings
        sample_key = next(iter(norm_factors.keys()), None)
        if isinstance(sample_key, tuple) and len(sample_key) == 2:
            if T == 0:
                raise ValueError(
                    "Tuple (subject, type) keys in normFactors require groupby."
                )
            f_type = np.empty((S, T), dtype=np.float64)
            for si, s in enumerate(subjects):
                for ti, tname in enumerate(types):
                    if (s, tname) not in norm_factors:
                        raise KeyError(
                            f"normFactors missing entry for ({s!r}, {tname!r})."
                        )
                    f_type[si, ti] = float(norm_factors[(s, tname)])
            for ti in range(T):
                f_type[:, ti] = _normalise_geomean_one(f_type[:, ti])
            # Subject-level summary: geometric mean across types (or ones if unused)
            f_subj = _normalise_geomean_one(np.exp(np.mean(np.log(f_type), axis=1)))
        else:
            f_subj = np.empty(S, dtype=np.float64)
            for si, s in enumerate(subjects):
                if s not in norm_factors:
                    raise KeyError(f"normFactors missing subject {s!r}.")
                f_subj[si] = float(norm_factors[s])
            f_subj = _normalise_geomean_one(f_subj)
            f_type = np.repeat(f_subj[:, None], T, axis=1) if T > 0 else None
        info['subject'] = {s: float(v) for s, v in zip(subjects, f_subj)}
        return f_subj, f_type, info

    arr = np.asarray(norm_factors, dtype=np.float64)
    info['mode'] = 'custom_array'
    if arr.ndim == 1:
        if arr.size != S:
            raise ValueError(
                f"1D normFactors length ({arr.size}) must match n_subjects ({S})."
            )
        f_subj = _normalise_geomean_one(arr)
        f_type = np.repeat(f_subj[:, None], T, axis=1) if T > 0 else None
    elif arr.ndim == 2:
        if arr.shape != (S, T):
            raise ValueError(
                f"2D normFactors shape {arr.shape} must match (n_subjects, n_types) = ({S}, {T})."
            )
        f_type = np.column_stack([_normalise_geomean_one(arr[:, ti]) for ti in range(T)])
        f_subj = _normalise_geomean_one(np.exp(np.mean(np.log(f_type), axis=1)))
    else:
        raise ValueError(f"normFactors array must be 1D or 2D, got {arr.ndim}D.")
    info['subject'] = {s: float(v) for s, v in zip(subjects, f_subj)}
    return f_subj, f_type, info


# ---------------------------------------------------------------------------
# NB / Poisson GLM fitting, Cox-Reid APL & exact edgeR 4.0.16 QL-F test
# ---------------------------------------------------------------------------

def _nb_deviance(y: np.ndarray, mu: np.ndarray, alpha: float) -> np.ndarray:
    """Row-wise NB (or Poisson when ``alpha <= 1e-15``) unit deviance, cancellation-free."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    pos_y = y > 0.0
    t1 = np.zeros_like(y, dtype=np.float64)
    if np.any(pos_y):
        t1[pos_y] = y[pos_y] * np.log(y[pos_y] / np.maximum(mu[pos_y], 1e-300))

    if alpha <= 1e-15:
        dev = 2.0 * np.sum(t1 - (y - mu), axis=-1)
    else:
        r = 1.0 / alpha
        # log((1 + a*y) / (1 + a*mu)) = log1p(a*(y - mu) / (1 + a*mu))
        denom = 1.0 + alpha * mu
        ratio = alpha * (y - mu) / denom
        # ratio > -1 always since y >= 0, mu >= 0
        t2 = (y + r) * np.log1p(np.maximum(ratio, -1.0 + 1e-15))
        dev = 2.0 * np.sum(t1 - t2, axis=-1)
    return np.maximum(dev, 0.0)


def _design_as_factor(design: np.ndarray, tol: float = 1e-12) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Mirror ``edgeR::designAsFactor``.

    Returns ``(group_codes, unique_rows)`` when the number of distinct rows of
    ``design`` equals ``ncol(design)`` (saturated one-way layout); else None.
    """
    S, P = design.shape
    if P == 0:
        return None
    # Group rows equal within tol deterministically
    unique_rows: List[np.ndarray] = []
    codes = np.empty(S, dtype=np.int64)
    for i in range(S):
        row = design[i]
        found = -1
        for k, u in enumerate(unique_rows):
            if np.max(np.abs(row - u)) <= tol:
                found = k
                break
        if found < 0:
            found = len(unique_rows)
            unique_rows.append(row)
            if len(unique_rows) > P:
                return None
        codes[i] = found
    if len(unique_rows) != P:
        return None
    U = np.vstack(unique_rows)
    if np.linalg.matrix_rank(U) < P:
        return None
    return codes, U


def _fit_nb_oneway(
    y: np.ndarray,
    offset: np.ndarray,
    codes: np.ndarray,
    unique_rows: np.ndarray,
    alpha: float,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorised NB / Poisson GLM MLE for saturated one-way designs.

    Because the 1-D log-rate NB likelihood is globally strictly concave
    (observed negative Hessian ``sum(mu * (1 + alpha*y) / (1 + alpha*mu)^2) > 0``),
    damped Newton converges quadratically to machine precision in ~4 steps,
    and all-zero groups receive exact ``mu = 0.0`` (matching ``edgeR::mglmOneWay``).
    """
    G, S = y.shape
    K = unique_rows.shape[0]
    mu = np.zeros((G, S), dtype=np.float64)
    eta_grp = np.full((G, K), -1e8, dtype=np.float64)

    # Shift per row so exp(offset - shift) stays O(1) for arbitrarily large/small E
    shift = np.mean(offset, axis=1, keepdims=True)
    E_sc = np.exp(offset - shift)
    shift_1d = shift[:, 0]

    for k in range(K):
        idx = np.flatnonzero(codes == k)
        yk = y[:, idx]
        ek = E_sc[:, idx]
        sy = yk.sum(axis=1)
        se = ek.sum(axis=1)
        pos = (sy > 0.0) & (se > 0.0)
        if not np.any(pos):
            continue
        r0 = sy[pos] / se[pos]
        if alpha <= 1e-15:
            mu[np.ix_(pos, idx)] = r0[:, None] * ek[pos]
            eta_grp[pos, k] = np.log(r0) - shift_1d[pos]
            continue

        yp = yk[pos]
        ep = ek[pos]
        lk = np.log(r0)
        act = np.arange(yp.shape[0])
        for _ in range(max_iter):
            if act.size == 0:
                break
            ya = yp[act]
            ea = ep[act]
            lka = lk[act]
            ma = ea * np.exp(np.clip(lka[:, None], -60.0, 60.0))
            den = 1.0 + alpha * ma
            grad = np.sum((ya - ma) / den, axis=1)
            # Exact observed negative Hessian wrt log-rate (strictly positive!)
            hess = np.sum(ma * (1.0 + alpha * ya) / (den * den), axis=1)
            step = np.clip(grad / np.maximum(hess, 1e-300), -5.0, 5.0)
            lkn = lka + step
            # Safeguard backtracking only for rows where deviance does not decrease
            dev_old = _nb_deviance(ya, ma, alpha)
            mn = ea * np.exp(np.clip(lkn[:, None], -60.0, 60.0))
            dev_new = _nb_deviance(ya, mn, alpha)
            bad = dev_new > dev_old + 1e-13 * np.maximum(dev_old, 1.0)
            if np.any(bad):
                bi = np.flatnonzero(bad)
                sb = step[bi].copy()
                for _bt in range(25):
                    sb *= 0.5
                    lkt = lka[bi] + sb
                    mt = ea[bi] * np.exp(np.clip(lkt[:, None], -60.0, 60.0))
                    dt = _nb_deviance(ya[bi], mt, alpha)
                    ok_b = dt <= dev_old[bi] + 1e-13 * np.maximum(dev_old[bi], 1.0)
                    if np.any(ok_b):
                        lkn[bi[ok_b]] = lkt[ok_b]
                        step[bi[ok_b]] = sb[ok_b]
                        bi = bi[~ok_b]
                        sb = sb[~ok_b]
                        if bi.size == 0:
                            break
                if bi.size > 0:
                    lkn[bi] = lka[bi]
                    step[bi] = 0.0
            lk[act] = lkn
            act = act[np.abs(step) > tol]

        mu[np.ix_(pos, idx)] = ep * np.exp(np.clip(lk[:, None], -60.0, 60.0))
        eta_grp[pos, k] = lk - shift_1d[pos]

    # Map group log-rates back to regression coefficients
    beta = np.linalg.solve(unique_rows, eta_grp.T).T
    dev = _nb_deviance(y, mu, alpha)
    return beta, mu, dev


def _fit_nb_levenberg(
    y: np.ndarray,
    offset: np.ndarray,
    design: np.ndarray,
    alpha: float,
    start: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: int = 250,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised Levenberg-Marquardt NB / Poisson GLM solver for arbitrary full-rank designs."""
    G, S = y.shape
    P = design.shape[1]
    X = np.asarray(design, dtype=np.float64)

    if P == 0:
        mu = np.exp(offset)
        return np.zeros((G, 0), dtype=np.float64), mu, _nb_deviance(y, mu, alpha)

    row_sum_y = y.sum(axis=1)
    beta = np.zeros((G, P), dtype=np.float64)
    mu = np.zeros((G, S), dtype=np.float64)
    dev = np.zeros(G, dtype=np.float64)

    pos_rows = np.flatnonzero(row_sum_y > 0.0)
    if pos_rows.size == 0:
        return beta, mu, dev

    # Work in offset-shifted scale only for safe initialization
    if start is not None:
        beta[pos_rows] = np.asarray(start, dtype=np.float64)[pos_rows]
    else:
        shift = np.mean(offset[pos_rows], axis=1, keepdims=True)
        e_sc = np.exp(offset[pos_rows] - shift)
        log_rate = np.log(row_sum_y[pos_rows] / np.maximum(e_sc.sum(axis=1), 1e-300)) - shift[:, 0]
        # Project constant 1 vector onto column space of X once
        proj_one = np.linalg.lstsq(X, np.ones(S, dtype=np.float64), rcond=None)[0]
        beta[pos_rows] = log_rate[:, None] * proj_one[None, :]

    eta0 = np.clip(offset[pos_rows] + beta[pos_rows] @ X.T, -60.0, 60.0)
    mu[pos_rows] = np.exp(eta0)
    dev[pos_rows] = _nb_deviance(y[pos_rows], mu[pos_rows], alpha)

    lam = np.full(G, 1e-6, dtype=np.float64)
    eye_p = np.eye(P, dtype=np.float64)
    act = pos_rows.copy()

    for _ in range(max_iter):
        if act.size == 0:
            break
        ya = y[act]
        oa = offset[act]
        ba = beta[act]
        ma = mu[act]
        da = dev[act]
        la = lam[act]

        if alpha <= 1e-15:
            wa = ma
            resid = ya - ma
        else:
            den = 1.0 + alpha * ma
            wa = ma / den
            resid = (ya - ma) / den

        # Score u: (Ga, P), Fisher info H: (Ga, P, P)
        u = resid @ X
        H = np.einsum('sp,gs,sq->gpq', X, wa, X)
        diag_H = np.diagonal(H, axis1=1, axis2=2)
        dscale = np.maximum(diag_H, 1e-10)

        # Sub-iterations for Levenberg damping on rows where deviance does not decrease
        still = np.arange(act.size)
        bn_out = ba.copy()
        mn_out = ma.copy()
        dn_out = da.copy()
        step_norm = np.zeros(act.size, dtype=np.float64)
        mu_diff = np.zeros(act.size, dtype=np.float64)
        stalled = np.zeros(act.size, dtype=bool)

        for _sub in range(30):
            if still.size == 0:
                break
            Hs = H[still] + (la[still, None] * dscale[still])[:, :, None] * eye_p[None, :, :]
            us = u[still]
            try:
                ds = np.linalg.solve(Hs, us[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                ds = np.array([
                    np.linalg.lstsq(Hs[k], us[k], rcond=None)[0]
                    for k in range(still.size)
                ])
            # Guard extreme steps in log-space
            max_ds = np.max(np.abs(ds), axis=1)
            big = max_ds > 10.0
            if np.any(big):
                ds[big] *= (10.0 / max_ds[big])[:, None]

            bt = ba[still] + ds
            etat = np.clip(oa[still] + bt @ X.T, -60.0, 60.0)
            mt = np.exp(etat)
            dt = _nb_deviance(ya[still], mt, alpha)

            # Accept if deviance strictly non-increasing (within rounding)
            acc = np.isfinite(dt) & (dt <= da[still] + 1e-14 * np.maximum(da[still], 1.0))
            if np.any(acc):
                ai = still[acc]
                bn_out[ai] = bt[acc]
                mn_out[ai] = mt[acc]
                dn_out[ai] = dt[acc]
                step_norm[ai] = np.max(np.abs(ds[acc]), axis=1)
                mu_diff[ai] = np.max(np.abs(mt[acc] - ma[ai]), axis=1)
                la[ai] = np.maximum(la[ai] * 0.25, 1e-12)
            rej = ~acc
            if np.any(rej):
                ri = still[rej]
                la[ri] = la[ri] * 5.0
                too_big = la[ri] > 1e14
                if np.any(too_big):
                    stalled[ri[too_big]] = True
                still = ri[~too_big]
            else:
                still = np.empty(0, dtype=np.int64)
                break

        if still.size > 0:
            stalled[still] = True

        beta[act] = bn_out
        mu[act] = mn_out
        dev[act] = dn_out
        lam[act] = la

        rel_d = np.abs(da - dn_out) / np.maximum(da, 1.0)
        # Note: for NB with alpha > 0, score u = sum((y - mu)/(1 + alpha*mu)) X
        # is O(1/alpha), NOT O(sum(y)); never divide u by sum(y).
        max_u = np.max(np.abs(u), axis=1)
        converged = (
            stalled
            | (step_norm < tol)
            | ((rel_d < 1e-13) & (max_u < 1e-10))
            | ((np.abs(da - dn_out) < 1e-15) & (mu_diff < 1e-13) & (max_u < 1e-8))
        )
        act = act[~converged]

    # Snap exact-separated vanishing fitted values to 0.0 (y == 0 and mu < 1e-14)
    tiny = (y == 0.0) & (mu < 1e-14)
    if np.any(tiny):
        mu[tiny] = 0.0
        dev = _nb_deviance(y, mu, alpha)

    return beta, mu, dev


def _fit_nb_glm(
    y: np.ndarray,
    offset: np.ndarray,
    design: np.ndarray,
    alpha: float,
    start: Optional[np.ndarray] = None,
    oneway_info: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    tol: float = 1e-11,
    max_iter: int = 250,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit row-wise NB (or Poisson when ``alpha == 0``) GLM matching ``edgeR::glmFit``."""
    if oneway_info is None:
        oneway_info = _design_as_factor(design)
    if oneway_info is not None:
        codes, unique_rows = oneway_info
        return _fit_nb_oneway(y, offset, codes, unique_rows, alpha, tol=min(tol, 1e-12))
    return _fit_nb_levenberg(y, offset, design, alpha, start=start, tol=tol, max_iter=max_iter)


def _compute_apl(
    y: np.ndarray,
    mu: np.ndarray,
    alpha: float,
    design: np.ndarray,
    adjust: bool = True,
) -> np.ndarray:
    """Exact Cox-Reid adjusted profile log-likelihood (``edgeR::adjustedProfileLik``).

    Supports continuous non-negative counts ``y >= 0`` and handles the small-
    dispersion Poisson limit (``alpha < 1e-6``) via an analytical second-order
    expansion to avoid catastrophic cancellation in ``lgamma(y + 1/alpha)``.
    """
    G, S = y.shape
    P = design.shape[1]
    pos_y = y > 0.0
    mu_safe = np.maximum(mu, 1e-300)

    if alpha < 1e-6:
        # Poisson log-likelihood + O(alpha) + O(alpha^2) NB terms (smooth at alpha=0)
        ll_pois = -mu - special.gammaln(y + 1.0)
        if np.any(pos_y):
            ll_pois[pos_y] += y[pos_y] * np.log(mu_safe[pos_y])
        if alpha > 0.0:
            t1 = 0.5 * alpha * ((y - mu) ** 2 - y)
            t2 = -(alpha * alpha / 12.0) * (
                y * (y - 1.0) * (2.0 * y - 1.0)
                + 4.0 * (mu ** 3)
                - 6.0 * y * (mu ** 2)
            )
            ll = np.sum(ll_pois + t1 + t2, axis=1)
        else:
            ll = np.sum(ll_pois, axis=1)
    else:
        r = 1.0 / alpha
        log1p_am = np.log1p(alpha * mu)
        ll_mat = (
            special.gammaln(y + r)
            - special.gammaln(r)
            - special.gammaln(y + 1.0)
            - r * log1p_am
        )
        if np.any(pos_y):
            ll_mat[pos_y] += y[pos_y] * (
                np.log(alpha * mu_safe[pos_y]) - log1p_am[pos_y]
            )
        ll = np.sum(ll_mat, axis=1)

    if not adjust or P == 0:
        return ll

    W = mu / (1.0 + alpha * mu) if alpha > 0.0 else mu
    if P == 1:
        h = np.sum(W * (design[:, 0] ** 2)[None, :], axis=1)
        cr = 0.5 * np.log(np.maximum(h, 1e-10))
        return ll - cr

    # Fast batched slogdet for full-rank rows; QR diagonal floor (1e-5 => 1e-10)
    # matching edgeR's .cxx_compute_apl for rank-deficient / separated rows.
    H = np.einsum('sp,gs,sq->gpq', design, W, design)
    sign, logdet = np.linalg.slogdet(H)
    has_zero = np.any(mu < 1e-12, axis=1)
    need_qr = has_zero | (sign <= 0) | (~np.isfinite(logdet))
    cr = 0.5 * logdet
    if np.any(need_qr):
        for g in np.flatnonzero(need_qr):
            sw = np.sqrt(np.maximum(W[g], 0.0))[:, None] * design
            R = np.linalg.qr(sw, mode='r')
            cr[g] = float(np.sum(np.log(np.maximum(np.abs(np.diag(R)), 1e-5))))
    return ll - cr


def _disp_cox_reid(
    y: np.ndarray,
    offset: np.ndarray,
    design: np.ndarray,
    interval: Tuple[float, float] = (0.0, 4.0),
    tol: float = 1e-5,
    min_row_sum: float = 5.0,
) -> Tuple[float, int]:
    """Mirror ``edgeR 4.0.16::dispCoxReid``, keeping ALL qualifying rows.

    Optimises ``par = alpha^(1/4)`` over ``(interval[0]^0.25, interval[1]^0.25)``
    via Brent's bounded search, refitting the NB GLM MLE ``mu_hat(alpha)`` at
    each evaluation. Unlike ``edgeR::dispCoxReid`` (which takes a 10,000-row
    systematic subset when ``>= 20,000`` rows remain), every qualifying row
    with ``sum(y) >= min_row_sum`` is retained so the dispersion estimate is
    strictly invariant to row ordering.

    Returns ``(alpha, n_rows_used)``.
    """
    if interval[0] < 0.0 or interval[1] <= interval[0]:
        raise ValueError(f"dispInterval must satisfy 0 <= lo < hi, got {interval!r}")
    keep = y.sum(axis=1) >= min_row_sum
    if not np.any(keep):
        warnings.warn(
            f"compareLARISCounts: no filtered rows have sum(N_tilde) >= {min_row_sum:g} "
            f"for Cox-Reid dispersion estimation; using all {y.shape[0]} filtered row(s).",
            UserWarning,
            stacklevel=3,
        )
        yk, ok = y, offset
    else:
        yk, ok = y[keep], offset[keep]

    oneway = _design_as_factor(design)
    lo_u = float(interval[0]) ** 0.25
    hi_u = float(interval[1]) ** 0.25
    last_beta: List[Optional[np.ndarray]] = [None]

    def neg_total_apl(u: float) -> float:
        a = float(u) ** 4
        beta_fit, mu_fit, _ = _fit_nb_glm(
            yk, ok, design, a, start=last_beta[0], oneway_info=oneway, tol=1e-11
        )
        if oneway is None:
            last_beta[0] = beta_fit
        return -float(np.sum(_compute_apl(yk, mu_fit, a, design, adjust=True)))

    res = minimize_scalar(
        neg_total_apl,
        bounds=(lo_u, hi_u),
        method='bounded',
        options={'xatol': float(tol)},
    )
    return float(res.x ** 4), int(yk.shape[0])


def _resid_df_zeros(zerofit: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Mirror ``edgeR 4.0.16:::.residDF`` exactly."""
    G, S = zerofit.shape
    P = design.shape[1]
    nzero = zerofit.sum(axis=1)
    df = np.full(G, S - P, dtype=np.float64)
    df[nzero == S] = 0.0
    some = np.flatnonzero((nzero > 0) & (nzero < S))
    if some.size > 0:
        # Group by identical binary zero pattern
        patterns: Dict[bytes, List[int]] = {}
        for g in some:
            key = zerofit[g].tobytes()
            patterns.setdefault(key, []).append(int(g))
        for g_list in patterns.values():
            z = zerofit[g_list[0]]
            nz = int(np.sum(~z))
            rk = int(np.linalg.matrix_rank(design[~z, :]))
            df[g_list] = float(max(nz - rk, 0))
    return df


def _add_prior_count(
    y: np.ndarray, offset: np.ndarray, prior_count: float = 0.125
) -> Tuple[np.ndarray, np.ndarray]:
    """Mirror ``edgeR 4.0.16::addPriorCount`` (exact to machine precision)."""
    # Shift per row so E / mean(E) never overflows/underflows
    shift = np.mean(offset, axis=1, keepdims=True)
    e_sc = np.exp(offset - shift)
    ave_sc = np.mean(e_sc, axis=1, keepdims=True)
    adj = prior_count * (e_sc / np.maximum(ave_sc, 1e-300))
    y_adj = y + adj
    # log(E + 2*adj) = offset + log1p(2*adj / E)
    # 2*adj / E = 2*prior_count / ave_E = 2*prior_count * exp(-shift) / ave_sc
    log_e = offset
    # Compute stably via logaddexp(log_e, log(2*adj))
    with np.errstate(divide='ignore'):
        log_2adj = np.log(2.0 * adj)
    off_adj = np.logaddexp(log_e, log_2adj)
    return y_adj, off_adj


def _null_space_design(design: np.ndarray, contrast: np.ndarray) -> Tuple[np.ndarray, int]:
    """Build reduced design ``X_0`` for ``H_0: contrast^T beta = 0``.

    Parameters
    ----------
    design : (S, P) full-rank design matrix.
    contrast : (P,) or (P, q) contrast vector/matrix.

    Returns
    -------
    X0 : (S, P - q) reduced design matrix spanning ``{X b : C^T b = 0}``.
    q : int, rank (degrees of freedom) of the contrast.
    """
    C = np.asarray(contrast, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    P = design.shape[1]
    if C.shape[0] != P:
        raise ValueError(
            f"contrast has {C.shape[0]} rows, expected {P} (ncol of design)."
        )
    U, s, _ = np.linalg.svd(C, full_matrices=True)
    tol = max(C.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 1.0)
    q = int(np.sum(s > tol))
    if q == 0:
        raise ValueError("contrast is identically zero.")
    Z = U[:, q:]  # (P, P - q)
    return design @ Z, q


_VALID_VARIANCE_PRIORS = ('mixture', 'limma', 'limma_robust')


def _resolve_variance_prior(
    variance_prior: Optional[str],
    robust: bool,
    default_mode: str = 'limma',
) -> str:
    """Resolve and validate ``(variance_prior, robust)`` consistently."""
    if variance_prior is None:
        return 'limma_robust' if bool(robust) else default_mode
    if not isinstance(variance_prior, str) or variance_prior not in _VALID_VARIANCE_PRIORS:
        raise ValueError(
            f"variancePrior must be one of {_VALID_VARIANCE_PRIORS} or None; "
            f"got {variance_prior!r}."
        )
    if bool(robust) and variance_prior != 'limma_robust':
        raise ValueError(
            f"Cannot combine robust=True with variancePrior={variance_prior!r}; "
            f"pass variancePrior='limma_robust' (or omit variancePrior with robust=True)."
        )
    return variance_prior


def _compute_geff_graph(
    ligand_ids: np.ndarray,
    receptor_ids: np.ndarray,
) -> float:
    """Exact ``O(G)`` label-invariant bipartite gene-sharing effective sample size.

    Counts ordered pairs ``(i, j)`` with weight ``1.0`` for ``i == j`` or identical
    unordered gene sets (including triples sharing the same ``(ligand, receptor)``)
    and weight ``0.25`` (``= 0.5^2``, additive gene log-variance squared
    correlation) for sharing exactly one gene. Equals ``G`` identically when all
    rows are gene-disjoint.
    """
    G = int(ligand_ids.size)
    if G <= 1:
        return float(G)
    all_g = np.concatenate([ligand_ids, receptor_ids])
    _, inv = np.unique(all_g, return_inverse=True)
    li = inv[:G]
    ri = inv[G:]
    n_genes = int(inv.max()) + 1
    same_lr = li == ri
    cnt = np.bincount(li, minlength=n_genes) + np.bincount(ri[~same_lr], minlength=n_genes)
    sum_sh = int(np.sum(cnt.astype(np.int64) * (cnt - 1)))

    lo = np.minimum(li, ri).astype(np.int64)
    hi = np.maximum(li, ri).astype(np.int64)
    pair_key = lo * np.int64(n_genes) + hi
    _, p_first, pcnt = np.unique(pair_key, return_index=True, return_counts=True)
    two_g = lo[p_first] != hi[p_first]
    n_share2 = int(np.sum(pcnt[two_g].astype(np.int64) * (pcnt[two_g] - 1)))
    n_auto_dup = int(np.sum(pcnt[~two_g].astype(np.int64) * (pcnt[~two_g] - 1)))
    n_share1 = sum_sh - 2 * n_share2 - n_auto_dup
    n_share_both = n_share2 + n_auto_dup
    denom = float(G) + 0.25 * float(n_share1) + float(n_share_both)
    return (float(G) ** 2) / max(denom, 1.0)


def _nb_unit_deviance(y: np.ndarray, mu: np.ndarray, alpha: float) -> np.ndarray:
    """Cancellation-free per-observation NB (or Poisson) unit deviance ``>= 0``."""
    mu_s = np.maximum(mu, 1e-300)
    pos_y = y > 0.0
    t1 = np.zeros_like(y, dtype=np.float64)
    if np.any(pos_y):
        t1[pos_y] = y[pos_y] * np.log(y[pos_y] / mu_s[pos_y])
    if alpha <= 1e-15:
        d = 2.0 * (t1 - (y - mu_s))
    else:
        inv_a = 1.0 / float(alpha)
        ratio = float(alpha) * (y - mu_s) / (1.0 + float(alpha) * mu_s)
        t2 = (y + inv_a) * np.log1p(np.maximum(ratio, -1.0 + 1e-15))
        d = 2.0 * (t1 - t2)
    return np.maximum(d, 0.0)


_ZERO_DISP_TOL: float = 1e-9


def _compute_geff_resid(
    y: np.ndarray,
    mu1: np.ndarray,
    alpha: float,
    design: np.ndarray,
    df_resid: np.ndarray,
) -> float:
    """Exact ``O(G d1^2)`` orthogonal residual-subspace effective sample size.

    Computes signed NB deviance residuals on full-df rows (``df_resid == S - P``),
    projects onto an orthonormal basis ``Q_perp`` of ``col(design)^perp``,
    normalises rows onto ``S^{d1 - 1}``, and estimates mean squared residual
    correlation via the Frobenius norm of ``U^T U`` using the first-order exact
    slope ``(d1 - 1) / (d1 + 2)``. Strictly orthogonal to the contrast vector
    under the null, invariant to ``ref <-> alt`` label swaps, subject order
    (orthogonally invariant), gene/pair renaming, and row ordering (via
    lexicographic row sorting before ``U^T U``).

    At ``d1 = S - P <= 1`` (V-1), returns ``1.0`` because cross-row residual
    correlation cannot be estimated from a single residual degree of freedom.
    """
    G, S = y.shape
    P = design.shape[1]
    d1 = S - P
    if G <= 1:
        return float(G)
    if d1 <= 1:
        return 1.0
    full = df_resid >= (float(d1) - 1e-6)
    if int(np.sum(full)) <= 1:
        return float(G)
    yf = y[full]
    mf = mu1[full]
    r = np.sign(yf - mf) * np.sqrt(_nb_unit_deviance(yf, mf, alpha))
    Q, _ = np.linalg.qr(design, mode='complete')
    Qp = Q[:, P:]
    Z = r @ Qp
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    ok = norms[:, 0] > 1e-12
    g_ok = int(np.sum(ok))
    if g_ok <= 1:
        return float(G)
    U = Z[ok] / norms[ok]
    U += 0.0  # normalise -0.0 -> +0.0 before canonical row sort
    ord_u = np.lexsort(U.T[::-1])
    Us = U[ord_u]
    M = Us.T @ Us  # (d1, d1)
    frob2 = float(np.sum(M * M))
    off_mean = (frob2 - float(g_ok)) / (float(g_ok) * float(g_ok - 1))
    slope = float(d1 - 1) / float(d1 + 2)
    r2_bar = float(np.clip((off_mean - 1.0 / float(d1)) / slope, 0.0, 1.0))
    return float(G) / (1.0 + float(G - 1) * r2_bar)


def _invert_f_logsf(
    log_p: np.ndarray,
    q: float,
    df2: np.ndarray,
) -> np.ndarray:
    """Invert ``f_dist.logsf(F, q, df2) == log_p`` stably even below ``1e-300``."""
    lp = np.asarray(log_p, dtype=np.float64)
    d2 = np.asarray(df2, dtype=np.float64)
    out = np.full_like(lp, np.nan, dtype=np.float64)
    zero_m = np.isfinite(lp) & (lp >= 0.0)
    out[zero_m] = 0.0
    inf_m = np.isneginf(lp)
    out[inf_m] = np.inf

    # Standard precision regime: scipy.stats.f.isf loses digits below p ~ 1e-10
    # (log_p < -23); polish with log-space Newton whenever log_p < -10 so there is
    # zero branch discontinuity around log_p = -32.
    mid_m = np.isfinite(lp) & (lp < 0.0) & (lp >= -32.0) & (d2 > 0.0)
    if np.any(mid_m):
        p_mid = np.exp(lp[mid_m])
        d2_m = d2[mid_m]
        lp_m = lp[mid_m]
        is_inf_d2 = np.isinf(d2_m) | (d2_m > 1e9)
        f_mid = np.empty_like(p_mid)
        if np.any(is_inf_d2):
            f_mid[is_inf_d2] = chi2.isf(p_mid[is_inf_d2], q) / q
        if np.any(~is_inf_d2):
            fin_d = d2_m[~is_inf_d2]
            fx_m = f_dist.isf(p_mid[~is_inf_d2], q, fin_d)
            pol = np.isfinite(fx_m) & (fx_m > 0.0) & (lp_m[~is_inf_d2] < -10.0)
            if np.any(pol):
                x_r = fx_m[pol].copy()
                d_r = fin_d[pol]
                t_r = lp_m[~is_inf_d2][pol]
                for _ in range(6):
                    ls = f_dist.logsf(x_r, q, d_r)
                    ld = f_dist.logpdf(x_r, q, d_r)
                    ok_n = np.isfinite(ls) & np.isfinite(ld)
                    if not np.any(ok_n):
                        break
                    err = ls[ok_n] - t_r[ok_n]
                    slope_n = -np.exp(np.clip(np.log(x_r[ok_n]) + ld[ok_n] - ls[ok_n], -50.0, 50.0))
                    step = np.clip(-err / slope_n, -2.0, 2.0)
                    x_r[ok_n] = x_r[ok_n] * np.exp(step)
                    if np.all(np.abs(step) <= 1e-14):
                        break
                fx_m[pol] = np.maximum(x_r, 0.0)
            f_mid[~is_inf_d2] = fx_m
        out[mid_m] = f_mid

    # Extreme tail regime (lp < -32): asymptotic inversion + Newton polish on logsf
    tail_m = np.isfinite(lp) & (lp < -32.0) & (d2 > 0.0)
    if np.any(tail_m):
        lp_t = lp[tail_m]
        d2_t = d2[tail_m]
        f_t = np.empty_like(lp_t)
        is_chi = np.isinf(d2_t) | (d2_t > 1e7)
        if np.any(is_chi):
            # chi2 tail: log sf(x, q) ~ -x/2 + (q/2 - 1) log(x/2) - gammaln(q/2)
            lpc = lp_t[is_chi]
            gl = float(special.gammaln(0.5 * q))
            xc = np.maximum(-2.0 * lpc, 1.0)
            for _ in range(3):
                xc = np.maximum(-2.0 * (lpc + gl - (0.5 * q - 1.0) * np.log(0.5 * xc)), 1.0)
            f_t[is_chi] = xc / q
        if np.any(~is_chi):
            lpf = lp_t[~is_chi]
            df_f = d2_t[~is_chi]
            logc = -special.betaln(0.5 * q, 0.5 * df_f) - np.log(0.5 * df_f)
            expo = 2.0 * (logc - lpf) / df_f
            with np.errstate(over='ignore', invalid='ignore'):
                fx = np.where(
                    expo > 700.0,
                    np.inf,
                    (df_f / q) * np.expm1(np.minimum(expo, 700.0)),
                )
            # Two damped log-space Newton refinements where logsf & logpdf are finite
            ref = np.isfinite(fx) & (fx > 0.0) & (lpf > -680.0)
            if np.any(ref):
                x_r = fx[ref].copy()
                d_r = df_f[ref]
                t_r = lpf[ref]
                for _ in range(5):
                    ls = f_dist.logsf(x_r, q, d_r)
                    ld = f_dist.logpdf(x_r, q, d_r)
                    ok_n = np.isfinite(ls) & np.isfinite(ld)
                    if not np.any(ok_n):
                        break
                    # d(logsf)/d(log x) = -x * pdf / sf = -exp(log(x) + ld - ls)
                    err = ls[ok_n] - t_r[ok_n]
                    slope_n = -np.exp(np.clip(np.log(x_r[ok_n]) + ld[ok_n] - ls[ok_n], -50.0, 50.0))
                    step = np.clip(-err / slope_n, -2.0, 2.0)
                    x_r[ok_n] = x_r[ok_n] * np.exp(step)
                fx[ref] = x_r
            f_t[~is_chi] = np.maximum(fx, 0.0)
        out[tail_m] = f_t
    return out


def _signed_normal_z(log_p: np.ndarray, lfc: np.ndarray) -> np.ndarray:
    """Two-sided signed standard normal score ``sign(lfc) * Phi^{-1}(1 - p / 2)``.

    Evaluated directly from ``log_p`` via :func:`scipy.special.ndtri_exp` so
    extreme tail P-values (even ``p < 1e-308``) stay finite, strictly monotone
    with ``pvalue`` across variable per-row ``df_total``, and immune to
    ``0 * inf -> nan``.
    """
    lp = np.asarray(log_p, dtype=np.float64)
    lf = np.asarray(lfc, dtype=np.float64)
    out = np.full_like(lp, np.nan, dtype=np.float64)
    ok_sign = ~np.isnan(lf)
    fin = np.isfinite(lp) & ok_sign
    if np.any(fin):
        lpf = lp[fin]
        sgn = np.sign(lf[fin])
        abs_z = np.zeros_like(lpf, dtype=np.float64)
        neg = lpf < 0.0
        if np.any(neg):
            abs_z[neg] = np.maximum(-special.ndtri_exp(lpf[neg] - math.log(2.0)), 0.0)
        with np.errstate(invalid='ignore'):
            out[fin] = np.where(sgn == 0.0, 0.0, sgn * abs_z)
    neginf = np.isneginf(lp) & ok_sign
    if np.any(neginf):
        sgn_i = np.sign(lf[neginf])
        out[neginf] = np.where(sgn_i > 0.0, np.inf, np.where(sgn_i < 0.0, -np.inf, 0.0))
    return out


def _glm_ql_fit_test(
    y: np.ndarray,
    offset: np.ndarray,
    design: np.ndarray,
    contrast: np.ndarray,
    covariate_trend: Optional[np.ndarray] = None,
    abundance_trend: bool = True,
    poisson_bound: bool = True,
    robust: bool = False,
    winsor_tail_p: Tuple[float, float] = (0.05, 0.10),
    dispersion: Optional[float] = None,
    disp_interval: Tuple[float, float] = (0.0, 4.0),
    disp_tol: float = 1e-5,
    min_row_sum: float = 5.0,
    prior_count: float = 0.125,
    variance_prior: Optional[str] = None,
    ligand_ids: Optional[Sequence[Any]] = None,
    receptor_ids: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Core QL-NB engine supporting ``'limma'``, ``'limma_robust'``, and ``'mixture'``.

    Operates on the filtered rows ``(G_tested, S)`` directly. When called
    directly with ``variance_prior=None``, defaults to ``'limma'`` (matching
    ``edgeR 4.0.16::glmQLFit(legacy=TRUE, robust=FALSE) + glmQLFTest``) or
    ``'limma_robust'`` when ``robust=True`` (porting ``limma
    3.58.1::fitFDistRobustly``, Phipson et al. 2016, with pure-NumPy Cleveland
    ``clowess``). When ``variance_prior='mixture'`` (the default of
    :func:`compareLARISCounts`), fits the 6-component constant-mean-precision
    conjugate Inverse-chi2 mixture prior (:func:`_fit_fdist_mixture`,
    ``d0 in {1, 3, 9, 27, 81, inf}``, Jeffreys ``Dirichlet(0.5)`` scaled by
    ``G_eff = min(G_eff_graph, G_eff_resid)``) and computes exact log-space
    mixture-F posterior predictive P-values with per-component Poisson variance
    flooring. In ``'mixture'`` mode, component prior degrees of freedom are
    capped conjugately at ``d0_eff = min(d0_m, max(G_eff - 1, 0) * (S - P))``
    inside both ``s2_post`` and ``df_total`` so moderation vanishes smoothly to
    the exact unmoderated QL F-test as ``G_eff -> 1``. ``ql_post`` is the
    posterior mean precision inverse ``1 / sum_m (w_{g,m} / s^2_{g,m})``,
    ``df_prior`` matches the posterior mean shrinkage weight on the capped grid,
    and ``F_stat`` inverts the exact (Poisson-bounded) ``log_p`` on
    ``(q, df_total)`` so ``f.sf(F_stat, q, df_total) == pvalue`` (not
    ``deviance_diff / ql_post``). In **all** modes (``'mixture'``, ``'limma'``,
    ``'limma_robust'``),
    ``signed_z = sign(log2fc_shrunk) * Phi^{-1}(1 - pvalue / 2)`` is the
    common-scale two-sided signed normal score evaluated from the Poisson-bounded
    ``log_p`` via ``scipy.special.ndtri_exp``, and ``pvalue_unmoderated`` holds
    the per-row unmoderated QL F-test P-value (respecting ``poisson_bound``).
    """
    vp_mode = _resolve_variance_prior(variance_prior, robust, default_mode='limma')
    y = np.asarray(y, dtype=np.float64)
    offset = np.asarray(offset, dtype=np.float64)
    design = np.asarray(design, dtype=np.float64)
    G, S = y.shape
    P = design.shape[1]
    if S <= P:
        raise ValueError(
            f"Design matrix requires more subjects ({S}) than parameters ({P})."
        )
    if np.linalg.matrix_rank(design) < P:
        raise ValueError("Design matrix is not full column rank.")

    C = np.asarray(contrast, dtype=np.float64)
    is_vec = C.ndim == 1
    X0, q = _null_space_design(design, C)

    if G == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.empty(0, dtype=bool)
        return dict(
            alpha=np.nan, n_disp_rows=0,
            variance_prior=vp_mode,
            g_eff=np.nan, g_eff_graph=np.nan, g_eff_resid=np.nan,
            mixture_weights=None, mixture_df_grid=None,
            log2fc=empty_f, log2fc_shrunk=empty_f,
            ql_s2=empty_f, ql_prior=empty_f, ql_post=empty_f,
            df_resid=empty_f, df_prior=empty_f, df_prior_base=np.nan,
            n_robust_outliers=0, df_total=empty_f,
            deviance_diff=empty_f, F_stat=empty_f, signed_z=empty_f,
            below_poisson_bound=empty_b, separated=empty_b,
            pvalue=empty_f, pvalue_unmoderated=empty_f,
        )

    if dispersion is None:
        alpha, n_disp_rows = _disp_cox_reid(
            y, offset, design,
            interval=disp_interval, tol=disp_tol, min_row_sum=min_row_sum,
        )
    else:
        alpha = float(dispersion)
        if alpha < 0.0 or not np.isfinite(alpha):
            raise ValueError(f"dispersion must be finite and >= 0, got {dispersion!r}")
        n_disp_rows = G

    # Full and reduced NB GLM MLE fits
    oneway_full = _design_as_factor(design)
    oneway_null = _design_as_factor(X0)
    beta1, mu1, dev1 = _fit_nb_glm(y, offset, design, alpha, oneway_info=oneway_full)
    _, _, dev0 = _fit_nb_glm(y, offset, X0, alpha, oneway_info=oneway_null)

    # Shrunk log2FC via exact edgeR::predFC (prior.count = 0.125)
    if is_vec:
        c_vec = C
        if prior_count > 0.0:
            y_adj, off_adj = _add_prior_count(y, offset, prior_count=prior_count)
            beta_shrunk, _, _ = _fit_nb_glm(
                y_adj, off_adj, design, alpha, oneway_info=oneway_full
            )
            log2fc_shrunk = (beta_shrunk @ c_vec) / np.log(2.0)
        else:
            log2fc_shrunk = (beta1 @ c_vec) / np.log(2.0)
        raw_lfc = (beta1 @ c_vec) / np.log(2.0)
    else:
        raw_lfc = np.full(G, np.nan, dtype=np.float64)
        log2fc_shrunk = np.full(G, np.nan, dtype=np.float64)

    # Residual df with exact zero-fitted adjustment (edgeR::glmQLFit legacy=TRUE)
    zerofit = (mu1 < 1e-4) & (y < 1e-4)
    df_resid = _resid_df_zeros(zerofit, design)
    s2 = np.where(df_resid > 0.0, dev1 / np.maximum(df_resid, 1.0), 0.0)
    df_for_prior = np.where(df_resid < 0.99, 0.0, df_resid)

    # Mark separated rows cleanly (zero-fitted cell reducing df or extreme unshrunk MLE)
    separated = df_resid < (S - P)
    if is_vec:
        # In one-way designs, an all-zero group has beta_k == -1e8 -> |raw_lfc| >> 1e6
        extreme = np.abs(raw_lfc) > 1e6
        separated = separated | (np.abs(raw_lfc) > 20.0)
        if np.any(extreme):
            raw_lfc = raw_lfc.copy()
            sgn = np.sign(log2fc_shrunk[extreme])
            sgn = np.where(sgn == 0.0, np.sign(raw_lfc[extreme]), sgn)
            raw_lfc[extreme] = sgn * np.inf

    # Empirical-Bayes variance prior ('mixture', 'limma', or 'limma_robust')
    cov = covariate_trend if abundance_trend else None
    df_base = float(max(S - P, 0))
    max_df_total = float(G) * df_base
    dev_diff = np.maximum(dev0 - dev1, 0.0)
    g_eff_graph = np.nan
    g_eff_resid = np.nan
    g_eff_used = np.nan
    mix_weights: Optional[Tuple[float, ...]] = None
    mix_grid: Optional[Tuple[float, ...]] = None

    # Cached Poisson LRT log-survival probability (computed lazily per requested row)
    min_fac = np.min(1.0 + alpha * mu1, axis=1)
    _pois_cache: Dict[str, Any] = {'fitted': np.zeros(G, dtype=bool), 'logp': np.full(G, -np.inf, dtype=np.float64)}

    def _ensure_pois_logp(mask: np.ndarray) -> np.ndarray:
        need = mask & (~_pois_cache['fitted'])
        if np.any(need):
            bi = np.flatnonzero(need)
            _, _, d1_p = _fit_nb_glm(
                y[bi], offset[bi], design, 0.0,
                start=None if oneway_full is not None else beta1[bi],
                oneway_info=oneway_full,
            )
            _, _, d0_p = _fit_nb_glm(
                y[bi], offset[bi], X0, 0.0, oneway_info=oneway_null,
            )
            lr_p = np.maximum(d0_p - d1_p, 0.0)
            _pois_cache['logp'][bi] = np.where(lr_p == 0.0, 0.0, chi2.logsf(lr_p, float(q)))
            _pois_cache['fitted'][bi] = True
        return _pois_cache['logp']

    # Unmoderated QL F-test P-value (always returned for direct sensitivity checks;
    # V-1 / Claude §7.2: rows with near-zero residual dispersion s2 <= 1e-9 and
    # positive contrast deviance carry no biological dispersion estimate and are
    # marked untestable (NaN) rather than falling back to the raw Poisson LRT).
    zero_disp_untest = (df_resid > 0.0) & (s2 <= _ZERO_DISP_TOL) & (dev_diff > 1e-12)
    zero_diff_unmod = (dev_diff == 0.0) | ((s2 <= _ZERO_DISP_TOL) & (dev_diff <= 1e-12))
    with np.errstate(divide='ignore', invalid='ignore'):
        F_unmod = np.where(
            (df_resid > 0.0) & (~zero_disp_untest),
            np.where(zero_diff_unmod, 0.0, (dev_diff / float(q)) / s2),
            np.nan,
        )
    log_p_unmod = np.where(
        (df_resid > 0.0) & (~zero_disp_untest),
        np.where(zero_diff_unmod, 0.0, f_dist.logsf(F_unmod, float(q), df_resid)),
        np.nan,
    )
    if poisson_bound:
        below_unmod = (df_resid > 0.0) & (~zero_disp_untest) & ((s2 * min_fac) < 1.0)
        if np.any(below_unmod):
            lp_pois_u = _ensure_pois_logp(below_unmod)
            log_p_unmod[below_unmod] = np.maximum(log_p_unmod[below_unmod], lp_pois_u[below_unmod])
    p_unmod = np.where(
        np.isfinite(log_p_unmod),
        np.clip(np.exp(np.minimum(log_p_unmod, 0.0)), 0.0, 1.0),
        np.where(np.isneginf(log_p_unmod), 0.0, np.nan),
    )

    if vp_mode == 'mixture':
        ok_prior = np.isfinite(s2) & (s2 >= 0.0) & np.isfinite(df_for_prior) & (df_for_prior > 1e-6)
        n_ok_prior = int(np.sum(ok_prior))
        if n_ok_prior > 0:
            if ligand_ids is not None and receptor_ids is not None:
                lig_arr = np.asarray(ligand_ids)
                rec_arr = np.asarray(receptor_ids)
                if lig_arr.size != G or rec_arr.size != G:
                    raise ValueError(
                        f"ligand_ids/receptor_ids length must match G={G}; "
                        f"got {lig_arr.size} and {rec_arr.size}."
                    )
                g_eff_graph = _compute_geff_graph(lig_arr[ok_prior], rec_arr[ok_prior])
            else:
                g_eff_graph = float(n_ok_prior)
            g_eff_resid = _compute_geff_resid(y, mu1, alpha, design, df_resid)
            g_eff_cand = min(g_eff_graph, g_eff_resid)
        else:
            g_eff_cand = None

        mix_fit = _fit_fdist_mixture(s2, df_for_prior, covariate=cov, g_eff=g_eff_cand)
        df_prior_base_raw = float(mix_fit['df_prior_base'])
        df_prior_vec_raw = np.asarray(mix_fit['df_prior_eff'], dtype=np.float64)
        s2_prior = np.asarray(mix_fit['s0_base'], dtype=np.float64)
        if np.isnan(df_prior_base_raw) or np.all(np.isnan(df_prior_vec_raw)):
            warnings.warn(
                "compareLARISCounts: no rows with positive residual degrees of "
                "freedom were available to fit the QL variance prior; returning NaN p-values.",
                UserWarning,
                stacklevel=3,
            )
            nan_f = np.full(G, np.nan, dtype=np.float64)
            return dict(
                alpha=alpha, n_disp_rows=n_disp_rows,
                variance_prior=vp_mode,
                g_eff=np.nan, g_eff_graph=g_eff_graph, g_eff_resid=g_eff_resid,
                mixture_weights=None, mixture_df_grid=None,
                log2fc=raw_lfc, log2fc_shrunk=log2fc_shrunk,
                ql_s2=s2, ql_prior=s2_prior, ql_post=nan_f,
                df_resid=df_resid, df_prior=nan_f, df_prior_base=np.nan,
                n_robust_outliers=0, df_total=nan_f,
                deviance_diff=dev_diff, F_stat=nan_f, signed_z=nan_f,
                below_poisson_bound=np.zeros(G, dtype=bool),
                separated=separated, pvalue=nan_f, pvalue_unmoderated=p_unmod,
            )

        g_eff_used = float(mix_fit['g_eff_used'])
        grid_m = tuple(float(d) for d in mix_fit['d0_grid'])
        pi_m = np.asarray(mix_fit['pi'], dtype=np.float64)
        logW = np.asarray(mix_fit['log_weights'], dtype=np.float64)
        W_all = np.exp(logW)
        mix_weights = tuple(float(v) for v in pi_m)
        mix_grid = grid_m
        n_robust_outliers = 0

        # Strictly conjugate effective-row df cap: at G_eff effective rows, the
        # remaining (G_eff - 1) rows carry at most (G_eff - 1) * (S - P) prior df.
        # Applying d0_eff = min(d0_m, (G_eff - 1) * (S - P)) in BOTH s2_post and
        # df_total preserves exact Smyth (2004) conjugacy and makes moderation vanish
        # smoothly to the exact unmoderated QL F test as G_eff -> 1.
        cap_df_tot = min(max(g_eff_used, 1.0) * df_base, max_df_total)
        cap_d0 = max(g_eff_used - 1.0, 0.0) * df_base

        if (len(grid_m) == 1 and grid_m[0] == 0.0) or cap_d0 <= 0.0:
            # Single effective positive-df row or S - P == 1: exact unmoderated QL F test
            if df_base == 1.0:
                n_untest_1df = int(np.sum(zero_disp_untest))
                warnings.warn(
                    f"compareLARISCounts: design has only S - p = 1 residual degree of "
                    f"freedom; cross-row residual correlation cannot be estimated so "
                    f"empirical-Bayes moderation is disabled (g_eff_resid = 1.0, exact "
                    f"unmoderated QL F). {n_untest_1df} row(s) with near-zero residual "
                    f"dispersion (ql_s2 <= {_ZERO_DISP_TOL:g}) and positive contrast "
                    f"deviance were marked untestable (NaN in pvalue and pvalue_unmoderated). "
                    f"A 1-df design (e.g. 2 vs 1) has almost no statistical power and "
                    f"isolated calls there are not reliable.",
                    UserWarning,
                    stacklevel=3,
                )
            df_prior_base = 0.0
            df_prior_vec = np.zeros(G, dtype=np.float64)
            df_total = np.minimum(df_resid, cap_df_tot)
            s2_post = np.where(df_for_prior > 0.0, s2, s2_prior)
            untest_unmod = (df_total > 0.0) & (s2_post <= _ZERO_DISP_TOL) & (dev_diff > 1e-12)
            zero_diff_cap = (dev_diff == 0.0) | ((s2_post <= _ZERO_DISP_TOL) & (dev_diff <= 1e-12))
            with np.errstate(divide='ignore', invalid='ignore'):
                F_stat = np.where(
                    untest_unmod,
                    np.nan,
                    np.where(zero_diff_cap, 0.0, (dev_diff / float(q)) / s2_post),
                )
            log_p = np.where(
                np.isfinite(df_total) & (df_total > 0.0) & (~untest_unmod),
                np.where(zero_diff_cap, 0.0, f_dist.logsf(F_stat, float(q), df_total)),
                np.nan,
            )
            below_pois = (df_total > 0.0) & (~untest_unmod) & ((s2_post * min_fac) < 1.0)
            if poisson_bound and np.any(below_pois):
                lp_pois = _ensure_pois_logp(below_pois)
                log_p[below_pois] = np.maximum(log_p[below_pois], lp_pois[below_pois])
            log_p = np.where(untest_unmod, np.nan, np.where(zero_diff_cap, 0.0, np.minimum(log_p, 0.0)))
            p_val = np.where(
                np.isfinite(log_p),
                np.clip(np.exp(log_p), 0.0, 1.0),
                np.where(np.isneginf(log_p), 0.0, np.nan),
            )
            p_val = np.where(np.isfinite(df_resid) & (df_resid >= 0.0) & (~untest_unmod), p_val, np.nan)
        else:
            M_comp = len(grid_m)
            eff_grid = tuple(cap_d0 if np.isinf(d0_m) else min(d0_m, cap_d0) for d0_m in grid_m)
            s2_post_mats = np.empty((G, M_comp), dtype=np.float64)
            df_tot_mats = np.empty((G, M_comp), dtype=np.float64)
            for m_i, d0_e in enumerate(eff_grid):
                if np.isinf(d0_e):
                    s2_post_mats[:, m_i] = s2_prior
                    df_tot_mats[:, m_i] = cap_df_tot
                else:
                    denom_m = d0_e + df_for_prior
                    with np.errstate(invalid='ignore', divide='ignore'):
                        s2_post_mats[:, m_i] = np.where(
                            denom_m > 0.0,
                            (d0_e * s2_prior + df_for_prior * s2) / np.maximum(denom_m, 1e-300),
                            s2_prior,
                        )
                    df_tot_mats[:, m_i] = np.minimum(d0_e + df_resid, cap_df_tot)

            # Effective prior df matched via exact posterior-mean shrinkage weight on eff_grid
            d1_ok_vals = df_for_prior[df_for_prior > 1e-6]
            d1_med = float(np.median(d1_ok_vals)) if d1_ok_vals.size > 0 else df_base
            u_comp_base = np.array(
                [1.0 if np.isinf(d0_e) else d0_e / (d0_e + d1_med) for d0_e in eff_grid],
                dtype=np.float64,
            )
            u_base = float(np.sum(pi_m * u_comp_base))
            df_prior_base = (
                np.inf if u_base >= 1.0 - 1e-15 else d1_med * u_base / (1.0 - u_base)
            )
            d1_ref = np.where(df_for_prior > 1e-6, df_for_prior, d1_med)
            u_mat = np.empty((G, M_comp), dtype=np.float64)
            for m_i, d0_e in enumerate(eff_grid):
                u_mat[:, m_i] = 1.0 if np.isinf(d0_e) else d0_e / (d0_e + d1_ref)
            u_row = np.sum(W_all * u_mat, axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                df_prior_vec = np.where(
                    u_row >= 1.0 - 1e-15,
                    np.inf,
                    d1_ref * u_row / np.maximum(1.0 - u_row, 1e-300),
                )
            df_total = np.minimum(df_prior_vec + df_resid, cap_df_tot)

            # Exact posterior mean precision inverse: 1 / E[sigma^{-2} | s2]
            with np.errstate(divide='ignore', invalid='ignore'):
                prec_post = np.sum(W_all / np.maximum(s2_post_mats, 1e-300), axis=1)
                s2_post = np.where(prec_post > 0.0, 1.0 / prec_post, s2_prior)

            below_comp = (s2_post_mats * min_fac[:, None]) < 1.0
            below_pois = np.any(below_comp, axis=1)
            log_p_pois = _ensure_pois_logp(below_pois) if (poisson_bound and np.any(below_pois)) else None

            log_terms = np.empty((G, M_comp), dtype=np.float64)
            for m_i in range(M_comp):
                with np.errstate(divide='ignore', invalid='ignore'):
                    Fm = np.where(dev_diff == 0.0, 0.0, (dev_diff / float(q)) / s2_post_mats[:, m_i])
                lpm = np.where(dev_diff == 0.0, 0.0, f_dist.logsf(Fm, float(q), df_tot_mats[:, m_i]))
                if log_p_pois is not None:
                    bm = below_comp[:, m_i]
                    if np.any(bm):
                        lpm[bm] = np.maximum(lpm[bm], log_p_pois[bm])
                log_terms[:, m_i] = logW[:, m_i] + lpm

            log_p = special.logsumexp(log_terms, axis=1)
            log_p = np.where(dev_diff == 0.0, 0.0, np.minimum(log_p, 0.0))
            log_p = np.where(np.isfinite(df_resid) & (df_resid >= 0.0), log_p, np.nan)
            p_val = np.where(
                np.isfinite(log_p),
                np.clip(np.exp(log_p), 0.0, 1.0),
                np.where(np.isneginf(log_p), 0.0, np.nan),
            )
            F_stat = _invert_f_logsf(log_p, float(q), df_total)
            F_stat = np.where(np.isfinite(p_val), F_stat, np.nan)

        if is_vec:
            signed_z = _signed_normal_z(log_p, log2fc_shrunk)
        else:
            signed_z = np.full(G, np.nan, dtype=np.float64)

        return dict(
            alpha=alpha, n_disp_rows=n_disp_rows,
            variance_prior=vp_mode,
            g_eff=g_eff_used, g_eff_graph=g_eff_graph, g_eff_resid=g_eff_resid,
            mixture_weights=mix_weights, mixture_df_grid=mix_grid,
            log2fc=raw_lfc, log2fc_shrunk=log2fc_shrunk,
            ql_s2=s2, ql_prior=s2_prior, ql_post=s2_post,
            df_resid=df_resid, df_prior=df_prior_vec,
            df_prior_base=float(df_prior_base),
            n_robust_outliers=n_robust_outliers, df_total=df_total,
            deviance_diff=dev_diff, F_stat=F_stat, signed_z=signed_z,
            below_poisson_bound=below_pois, separated=separated,
            pvalue=p_val, pvalue_unmoderated=p_unmod,
        )

    is_robust_mode = vp_mode == 'limma_robust'
    if is_robust_mode:
        df_prior_base, df_prior_vec, s2_prior = _fit_fdist_robustly(
            s2, df_for_prior, covariate=cov, winsor_tail_p=winsor_tail_p
        )
    else:
        df_prior_base, s2_prior, _ = _fit_fdist(s2, df_for_prior, covariate=cov)
        df_prior_base = float(df_prior_base)
        df_prior_vec = np.full(G, df_prior_base, dtype=np.float64)

    if np.isnan(df_prior_base) or np.all(np.isnan(df_prior_vec)):
        warnings.warn(
            "compareLARISCounts: no rows with positive residual degrees of "
            "freedom were available to fit the QL variance prior; returning NaN p-values.",
            UserWarning,
            stacklevel=3,
        )
        nan_f = np.full(G, np.nan, dtype=np.float64)
        return dict(
            alpha=alpha, n_disp_rows=n_disp_rows,
            variance_prior=vp_mode,
            g_eff=np.nan, g_eff_graph=np.nan, g_eff_resid=np.nan,
            mixture_weights=None, mixture_df_grid=None,
            log2fc=raw_lfc, log2fc_shrunk=log2fc_shrunk,
            ql_s2=s2, ql_prior=s2_prior, ql_post=nan_f,
            df_resid=df_resid, df_prior=nan_f, df_prior_base=np.nan,
            n_robust_outliers=0, df_total=nan_f,
            deviance_diff=dev_diff,
            F_stat=nan_f, signed_z=nan_f,
            below_poisson_bound=np.zeros(G, dtype=bool),
            separated=separated, pvalue=nan_f, pvalue_unmoderated=p_unmod,
        )

    is_inf_prior = np.isinf(df_prior_vec)
    denom_df = df_prior_vec + df_for_prior
    with np.errstate(invalid='ignore', divide='ignore'):
        s2_post = np.where(
            is_inf_prior | (denom_df <= 0.0),
            s2_prior,
            (df_prior_vec * s2_prior + df_for_prior * s2) / np.maximum(denom_df, 1e-300),
        )
    if is_robust_mode:
        if np.isinf(df_prior_base):
            n_robust_outliers = int(np.sum(np.isfinite(df_prior_vec)))
        else:
            n_robust_outliers = int(np.sum(df_prior_vec < df_prior_base * (1.0 - 1e-9)))
    else:
        n_robust_outliers = 0

    # edgeR::glmQLFTest df.total cap: nrow(glmfit) * (ncol(counts) - ncol(design))
    df_total = np.minimum(df_prior_vec + df_resid, max_df_total)

    with np.errstate(divide='ignore', invalid='ignore'):
        F_stat = (dev_diff / float(q)) / s2_post
    F_stat = np.where(dev_diff == 0.0, 0.0, F_stat)
    log_p = np.where(dev_diff == 0.0, 0.0, f_dist.logsf(F_stat, float(q), df_total))

    # Exact edgeR::.isBelowPoissonBound + Poisson LRT floor
    below_pois = (s2_post * min_fac) < 1.0
    if poisson_bound and np.any(below_pois):
        lp_pois = _ensure_pois_logp(below_pois)
        log_p[below_pois] = np.maximum(log_p[below_pois], lp_pois[below_pois])
    log_p = np.where(dev_diff == 0.0, 0.0, np.minimum(log_p, 0.0))
    p_val = np.where(
        np.isfinite(log_p),
        np.clip(np.exp(log_p), 0.0, 1.0),
        np.where(np.isneginf(log_p), 0.0, np.nan),
    )

    if is_vec:
        signed_z = _signed_normal_z(log_p, log2fc_shrunk)
    else:
        signed_z = np.full(G, np.nan, dtype=np.float64)

    return dict(
        alpha=alpha, n_disp_rows=n_disp_rows,
        variance_prior=vp_mode,
        g_eff=np.nan, g_eff_graph=np.nan, g_eff_resid=np.nan,
        mixture_weights=None, mixture_df_grid=None,
        log2fc=raw_lfc, log2fc_shrunk=log2fc_shrunk,
        ql_s2=s2, ql_prior=s2_prior, ql_post=s2_post,
        df_resid=df_resid, df_prior=df_prior_vec,
        df_prior_base=float(df_prior_base),
        n_robust_outliers=n_robust_outliers, df_total=df_total,
        deviance_diff=dev_diff, F_stat=F_stat, signed_z=signed_z,
        below_poisson_bound=below_pois, separated=separated,
        pvalue=p_val, pvalue_unmoderated=p_unmod,
    )


# ---------------------------------------------------------------------------
# Unified memory-budgeted streaming geometry & exact V^2 - U accumulator (G = W^T W)
# ---------------------------------------------------------------------------

_ADAPTIVE_DIVISOR_TAU: float = 10.0


def _stream_geometry_scalars(
    W_sub: sp.spmatrix,
    lib_sizes: np.ndarray,
    type_codes: Optional[np.ndarray] = None,
    n_types: int = 1,
    memory_budget_mb: float = 256.0,
    return_total: bool = False,
    include_self_pairs: bool = False,
    var_spec: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, ...]:
    """Accumulate ``(E_raw, A_num, C_num, diag_G)`` for ``G = W_sub^T W_sub``.

    When ``include_self_pairs=False`` (default, exact Hoeffding U-statistic on
    distinct cells/spots ``i != j``), zeros ``diag(G)`` inside each row block
    before forming ``E_raw``, ``A_num`` (including the exact
    ``-2 G_{ii} s_i (G s)_i`` cross-term), and ``C_num``. Always returns
    ``diag_G[j] = sum_u W_sub[u, j]^2`` computed directly from ``W_sub`` so
    diagonal count subtraction in :func:`_accumulate_section_lr_counts` stays
    strictly consistent with any row pruning of ``W_sub``.

    When ``var_spec`` is provided (``divisorMode='adaptive'``), fuses exact
    unbiased Poisson cubic variance numerators ``(T1_lr, T2_lr, T1_tr, T2_tr)``
    into the same memory-bounded ``G_blk = W_sub^T W_sub`` streaming pass via
    exact ``V_i^2 - U_i = (sum_j G^*_{ij} C_j)^2 - sum_j (G^*_{ij})^2 C_j``
    (zero ``gbar`` approximation, strictly non-negative on integer counts, and
    exact factorial self-terms for homotypic ``L == R, A == B`` when
    ``include_self_pairs=True``), appended as the last element of the returned
    tuple.

    Single unified row-block streaming code path sized from
    ``memory_budget_mb``: when the section fits in budget, ``block_size == n``
    (one iteration, zero branching drift). Computes all ``T x T`` sender-
    receiver pairs simultaneously:

    - ``E_raw[A, B] = s_A^T G^o s_B`` (or ``s_A^T G s_B - 1{A == B} diag(G)^T s_A``)
    - ``A_num[A, B] = s_A^T (G^* s_B)^2``  (symmetric ``G^*`` => ``B_num = A_num.T``)
    - ``C_num[A, B] = s_A^T (G^* o G^*) s_B``
    - ``diag_G[j] = sum_u W_sub[u, j]^2``
    """
    if memory_budget_mb <= 0.0:
        raise ValueError(f"memoryBudgetMB must be positive, got {memory_budget_mb!r}")
    W_csr = W_sub.tocsr()
    n_reg, n_cells = W_csr.shape
    s = np.asarray(lib_sizes, dtype=np.float64).ravel()
    T = int(n_types)

    diag_G = np.asarray(W_csr.multiply(W_csr).sum(axis=0), dtype=np.float64).ravel()
    E_raw = np.zeros((T, T), dtype=np.float64)
    A_num = np.zeros((T, T), dtype=np.float64)
    C_num = np.zeros((T, T), dtype=np.float64)
    E_tot = 0.0
    A_tot = 0.0
    C_tot = 0.0

    do_var = var_spec is not None
    if do_var:
        assert var_spec is not None
        X_lr_in = var_spec['X_lr']
        lig_idx = np.asarray(var_spec['lig_idx'], dtype=np.int64)
        rec_idx = np.asarray(var_spec['rec_idx'], dtype=np.int64)
        do_lr_var = bool(var_spec['do_lr'])
        do_triple_var = bool(var_spec['do_triple'])
        n_pairs = int(lig_idx.size)
        T1_lr = np.zeros(n_pairs, dtype=np.float64) if do_lr_var else None
        T2_lr = np.zeros(n_pairs, dtype=np.float64) if do_lr_var else None
        T1_tr = np.zeros((T, T, n_pairs), dtype=np.float64) if do_triple_var else None
        T2_tr = np.zeros((T, T, n_pairs), dtype=np.float64) if do_triple_var else None
    else:
        X_lr_in = None
        lig_idx = rec_idx = np.empty(0, dtype=np.int64)
        do_lr_var = do_triple_var = False
        n_pairs = 0
        T1_lr = T2_lr = T1_tr = T2_tr = None

    def _pack_ret() -> Tuple[Any, ...]:
        parts: List[Any] = [E_raw, A_num, C_num, diag_G]
        if return_total:
            parts.append((E_tot, A_tot, C_tot))
        if do_var:
            parts.append((T1_lr, T2_lr, T1_tr, T2_tr))
        return tuple(parts)

    if n_reg == 0 or n_cells == 0 or W_csr.nnz == 0:
        return _pack_ret()

    # Restrict to active columns with >= 1 nonzero weight (exact; huge win for region slices)
    WT_csr = W_csr.T.tocsr()
    col_nnz = np.diff(WT_csr.indptr)
    active = np.flatnonzero(col_nnz > 0)
    if active.size == 0:
        return _pack_ret()

    if active.size < n_cells:
        WT_act = WT_csr[active].tocsr()
        W_act = WT_act.T.tocsr()
        s_act = s[active]
        tc_act = type_codes[active] if type_codes is not None else None
        diag_act = diag_G[active]
    else:
        WT_act = WT_csr
        W_act = W_csr
        s_act = s
        tc_act = type_codes
        diag_act = diag_G

    n_act = s_act.size
    has_untyped = tc_act is not None and bool(np.any(tc_act < 0))
    # Sparse S_mat (n_act, T): at most 1 nonzero per row (exact, tiny RAM for any T!)
    if tc_act is None:
        valid_c = np.arange(n_act, dtype=np.int64)
        S_mat = sp.csc_matrix(
            (s_act, (valid_c, np.zeros(n_act, dtype=np.int64))), shape=(n_act, 1)
        )
    else:
        valid_c = np.flatnonzero(tc_act >= 0)
        S_mat = sp.csc_matrix(
            (s_act[valid_c], (valid_c, tc_act[valid_c].astype(np.int64))),
            shape=(n_act, T),
        )
    S_csr = S_mat.tocsr()

    # Prepare fused exact V^2 - U structures once per section (single G_blk pass;
    # section LR matrices and per-block dense arrays add working RAM beyond memoryBudgetMB)
    n_genes_var = 0
    X_act_csr: Optional[sp.csr_matrix] = None
    X_act_csc: Optional[sp.csc_matrix] = None
    has_x_act: Optional[np.ndarray] = None
    homo_idx = np.empty(0, dtype=np.int64)
    g_homo = np.empty(0, dtype=np.int64)
    has_homo = False
    local_col_of_act: Optional[np.ndarray] = None
    X_b_csc: Dict[int, sp.csc_matrix] = {}
    n_b_by_type = np.zeros(T, dtype=np.int64)
    active_var = do_var and n_pairs > 0 and (do_lr_var or do_triple_var)
    if active_var:
        assert X_lr_in is not None
        X_act_csr = (X_lr_in[active, :] if active.size < n_cells else X_lr_in).tocsr()
        X_act_csc = X_act_csr.tocsc()
        n_genes_var = int(X_act_csr.shape[1])
        has_x_act = np.diff(X_act_csr.indptr) > 0
        homo_mask = lig_idx == rec_idx
        has_homo = bool(np.any(homo_mask))
        if has_homo:
            homo_idx = np.flatnonzero(homo_mask)
            g_homo = lig_idx[homo_idx]
        if do_triple_var:
            assert tc_act is not None
            local_col_of_act = np.full(n_act, -1, dtype=np.int32)
            for b in range(T):
                mb = np.flatnonzero(tc_act == b)
                n_b_by_type[b] = mb.size
                if mb.size > 0:
                    local_col_of_act[mb] = np.arange(mb.size, dtype=np.int32)
                    xb = X_act_csr[mb, :]
                    if xb.nnz > 0:
                        X_b_csc[b] = xb.tocsc()

    # Estimate bytes per row of G_blk = WT_act[i0:i1] @ W_act (plus dense (blk, T) and V2_dense)
    avg_c = max(W_act.nnz / max(n_act, 1), 1.0)
    avg_r = max(W_act.nnz / max(n_reg, 1), 1.0)
    est_deg = min(float(n_act), avg_c * avg_r)
    bytes_per_row = est_deg * 32.0 + float(T) * 32.0 + (float(n_genes_var) * 48.0 if active_var else 0.0)
    budget_bytes = float(memory_budget_mb) * 1e6
    block_size = max(1, min(n_act, int(budget_bytes // max(bytes_per_row, 1.0))))

    for i0 in range(0, n_act, block_size):
        i1 = min(i0 + block_size, n_act)
        G_blk = (WT_act[i0:i1] @ W_act).tocsr()
        if not include_self_pairs and G_blk.nnz > 0:
            row_ids = np.repeat(
                np.arange(i0, i1, dtype=G_blk.indices.dtype),
                np.diff(G_blk.indptr),
            )
            G_blk.data[G_blk.indices == row_ids] = 0.0
            G_blk.eliminate_zeros()
        S_blk_T = S_csr[i0:i1].T  # (T, blk) sparse

        GS_blk = G_blk @ S_mat
        if sp.issparse(GS_blk):
            GS_blk = GS_blk.toarray()
        E_blk = S_blk_T @ GS_blk
        A_blk = S_blk_T @ (GS_blk * GS_blk)
        E_raw += E_blk.toarray() if sp.issparse(E_blk) else E_blk
        A_num += A_blk.toarray() if sp.issparse(A_blk) else A_blk

        if return_total:
            s_blk = s_act[i0:i1]
            gs_all = (G_blk @ s_act) if has_untyped else GS_blk.sum(axis=1)
            E_tot += float(s_blk @ gs_all)
            A_tot += float(s_blk @ (gs_all * gs_all))

        # Fused exact V^2 - U variance numerators on rows expressing >= 1 LR gene
        nz_loc = np.empty(0, dtype=np.int64)
        V_lr_blk: Optional[sp.spmatrix] = None
        X_nz_csc: Optional[sp.csc_matrix] = None
        r_L_all = c_L_all = g_R_all = np.empty(0, dtype=np.int64)
        d_L_all = np.empty(0, dtype=np.float64)
        r_R_all = c_R_all = g_L_all = np.empty(0, dtype=np.int64)
        d_R_all = np.empty(0, dtype=np.float64)
        if active_var:
            assert has_x_act is not None and X_act_csr is not None and X_act_csc is not None
            nz_loc = np.flatnonzero(has_x_act[i0:i1])
            if nz_loc.size > 0:
                nz_rows = i0 + nz_loc
                n_nz = int(nz_loc.size)
                G_nz = G_blk[nz_loc]
                X_nz_csc = X_act_csr[nz_rows, :].tocsc()

                coo_L = X_nz_csc[:, lig_idx].tocoo()
                r_L_all = coo_L.row
                c_L_all = coo_L.col
                g_R_all = rec_idx[c_L_all]
                d_L_all = coo_L.data
                coo_R = X_nz_csc[:, rec_idx].tocoo()
                r_R_all = coo_R.row
                c_R_all = coo_R.col
                g_L_all = lig_idx[c_R_all]
                d_R_all = coo_R.data

                if do_lr_var:
                    V_lr_blk = G_nz @ X_act_csc

                if do_triple_var and T1_tr is not None and T2_tr is not None and X_b_csc:
                    assert tc_act is not None and local_col_of_act is not None
                    tc_nz = tc_act[nz_rows]
                    # Bucket sender nonzeros by cell type a once per block
                    a_L = tc_nz[r_L_all]
                    ok_aL = a_L >= 0
                    if np.any(ok_aL):
                        a_L_v = a_L[ok_aL]
                        ord_L = np.argsort(a_L_v, kind='mergesort')
                        r_L_t = r_L_all[ok_aL][ord_L]
                        c_L_t = c_L_all[ok_aL][ord_L]
                        g_R_t = g_R_all[ok_aL][ord_L]
                        d_L_t = d_L_all[ok_aL][ord_L]
                        off_L = np.zeros(T + 1, dtype=np.int64)
                        np.cumsum(np.bincount(a_L_v, minlength=T), out=off_L[1:])
                    else:
                        r_L_t = c_L_t = g_R_t = np.empty(0, dtype=np.int64)
                        d_L_t = np.empty(0, dtype=np.float64)
                        off_L = np.zeros(T + 1, dtype=np.int64)

                    a_R = tc_nz[r_R_all]
                    ok_aR = a_R >= 0
                    if np.any(ok_aR):
                        a_R_v = a_R[ok_aR]
                        ord_R = np.argsort(a_R_v, kind='mergesort')
                        r_R_t = r_R_all[ok_aR][ord_R]
                        c_R_t = c_R_all[ok_aR][ord_R]
                        g_L_t = g_L_all[ok_aR][ord_R]
                        d_R_t = d_R_all[ok_aR][ord_R]
                        off_R = np.zeros(T + 1, dtype=np.int64)
                        np.cumsum(np.bincount(a_R_v, minlength=T), out=off_R[1:])
                    else:
                        r_R_t = c_R_t = g_L_t = np.empty(0, dtype=np.int64)
                        d_R_t = np.empty(0, dtype=np.float64)
                        off_R = np.zeros(T + 1, dtype=np.int64)

                    present_a = [a for a in range(T) if (off_L[a + 1] > off_L[a]) or (off_R[a + 1] > off_R[a])]
                    # Bucket edges of G_nz by receiver cell type b in one O(nnz) stable pass
                    if G_nz.nnz > 0 and present_a:
                        col_t = tc_act[G_nz.indices]
                        valid_e = col_t >= 0
                        if np.any(valid_e):
                            rows_e = np.repeat(
                                np.arange(n_nz, dtype=np.int32),
                                np.diff(G_nz.indptr),
                            )[valid_e]
                            ct_e = col_t[valid_e]
                            lcol_e = local_col_of_act[G_nz.indices[valid_e]]
                            dat_e = G_nz.data[valid_e]
                            ord_e = np.argsort(ct_e, kind='mergesort')
                            rows_e = rows_e[ord_e]
                            lcol_e = lcol_e[ord_e]
                            dat_e = dat_e[ord_e]
                            off_e = np.zeros(T + 1, dtype=np.int64)
                            np.cumsum(np.bincount(ct_e, minlength=T), out=off_e[1:])

                            for b, Xb_csc in X_b_csc.items():
                                e0, e1 = int(off_e[b]), int(off_e[b + 1])
                                if e0 == e1:
                                    continue
                                rb = rows_e[e0:e1]
                                indptr_b = np.zeros(n_nz + 1, dtype=np.int64)
                                np.cumsum(np.bincount(rb, minlength=n_nz), out=indptr_b[1:])
                                db = dat_e[e0:e1].copy()
                                G_b = sp.csr_matrix(
                                    (db, lcol_e[e0:e1], indptr_b),
                                    shape=(n_nz, int(n_b_by_type[b])),
                                )
                                V_b = G_b @ Xb_csc
                                G_b.data *= G_b.data
                                U_b = G_b @ Xb_csc
                                V2_b_dense = np.maximum(
                                    (V_b.multiply(V_b) - U_b).toarray(), 0.0
                                )
                                for a in present_a:
                                    s0, s1 = int(off_L[a]), int(off_L[a + 1])
                                    if s1 > s0:
                                        T1_tr[a, b] += np.bincount(
                                            c_L_t[s0:s1],
                                            weights=d_L_t[s0:s1] * V2_b_dense[r_L_t[s0:s1], g_R_t[s0:s1]],
                                            minlength=n_pairs,
                                        )
                                    s0, s1 = int(off_R[a]), int(off_R[a + 1])
                                    if s1 > s0:
                                        T2_tr[b, a] += np.bincount(
                                            c_R_t[s0:s1],
                                            weights=d_R_t[s0:s1] * V2_b_dense[r_R_t[s0:s1], g_L_t[s0:s1]],
                                            minlength=n_pairs,
                                        )
                                if include_self_pairs and has_homo:
                                    loc_b = np.flatnonzero(tc_nz == b)
                                    if loc_b.size > 0:
                                        dg_b = diag_act[nz_rows[loc_b]][:, None]
                                        Xh = X_nz_csc[:, g_homo].toarray()[loc_b]
                                        Vh = V_b.tocsc()[:, g_homo].toarray()[loc_b]
                                        Uh = U_b.tocsc()[:, g_homo].toarray()[loc_b]
                                        V_off = Vh - dg_b * Xh
                                        U_off = Uh - (dg_b * dg_b) * Xh
                                        V2_off = np.maximum(V_off * V_off - U_off, 0.0)
                                        new_h = np.sum(
                                            Xh * V2_off
                                            + 2.0 * dg_b * Xh * (Xh - 1.0) * V_off
                                            + (dg_b * dg_b) * Xh * (Xh - 1.0) * (Xh - 2.0),
                                            axis=0,
                                        )
                                        old_h = np.sum(
                                            Xh * V2_b_dense[np.ix_(loc_b, g_homo)], axis=0
                                        )
                                        T1_tr[b, b, homo_idx] += new_h - old_h
                                        T2_tr[b, b, homo_idx] += new_h - old_h

        # Square edge weights in place on G_blk (no extra sparse copy)
        G_blk.data *= G_blk.data
        G2S_blk = G_blk @ S_mat
        if sp.issparse(G2S_blk):
            G2S_blk = G2S_blk.toarray()
        C_blk = S_blk_T @ G2S_blk
        C_num += C_blk.toarray() if sp.issparse(C_blk) else C_blk

        if return_total:
            g2s_all = (G_blk @ s_act) if has_untyped else G2S_blk.sum(axis=1)
            C_tot += float(s_act[i0:i1] @ g2s_all)

        # Complete exact LR-level V^2 - U using already-squared G_blk[nz_loc]
        if active_var and do_lr_var and V_lr_blk is not None and T1_lr is not None and T2_lr is not None:
            assert X_act_csc is not None and X_nz_csc is not None
            U_lr_blk = G_blk[nz_loc] @ X_act_csc
            V2_lr_dense = np.maximum(
                (V_lr_blk.multiply(V_lr_blk) - U_lr_blk).toarray(), 0.0
            )
            if r_L_all.size > 0:
                T1_lr += np.bincount(
                    c_L_all,
                    weights=d_L_all * V2_lr_dense[r_L_all, g_R_all],
                    minlength=n_pairs,
                )
            if r_R_all.size > 0:
                T2_lr += np.bincount(
                    c_R_all,
                    weights=d_R_all * V2_lr_dense[r_R_all, g_L_all],
                    minlength=n_pairs,
                )
            if include_self_pairs and has_homo:
                dg_nz = diag_act[i0 + nz_loc][:, None]
                Xh = X_nz_csc[:, g_homo].toarray()
                Vh = V_lr_blk.tocsc()[:, g_homo].toarray()
                Uh = U_lr_blk.tocsc()[:, g_homo].toarray()
                V_off = Vh - dg_nz * Xh
                U_off = Uh - (dg_nz * dg_nz) * Xh
                V2_off = np.maximum(V_off * V_off - U_off, 0.0)
                new_h = np.sum(
                    Xh * V2_off
                    + 2.0 * dg_nz * Xh * (Xh - 1.0) * V_off
                    + (dg_nz * dg_nz) * Xh * (Xh - 1.0) * (Xh - 2.0),
                    axis=0,
                )
                old_h = np.sum(Xh * V2_lr_dense[:, g_homo], axis=0)
                T1_lr[homo_idx] += new_h - old_h
                T2_lr[homo_idx] += new_h - old_h

    # Exact multinomial diagonal exposure subtraction s_i(s_i - 1) only when i == j kept
    if include_self_pairs:
        if tc_act is None:
            E_raw[0, 0] -= float(diag_act @ s_act)
        else:
            diag_s = np.bincount(
                tc_act[valid_c], weights=diag_act[valid_c] * s_act[valid_c], minlength=T
            )
            E_raw[np.arange(T), np.arange(T)] -= diag_s

    E_raw = np.maximum(E_raw, 0.0)
    if return_total:
        if include_self_pairs:
            E_tot = max(E_tot - float(diag_act @ s_act), 0.0)
        else:
            E_tot = max(E_tot, 0.0)
    return _pack_ret()


def _accumulate_section_lr_var_terms(
    W_sub: sp.spmatrix,
    X_lr: sp.csc_matrix,
    lig_idx: np.ndarray,
    rec_idx: np.ndarray,
    type_codes: Optional[np.ndarray],
    n_types: int,
    do_lr: bool,
    do_triple: bool,
    memory_budget_mb: float = 256.0,
    include_self_pairs: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute exact unbiased Poisson cubic variance numerators ``(T1, T2)`` via fused ``V^2 - U``."""
    n_cells = W_sub.shape[1]
    res = _stream_geometry_scalars(
        W_sub,
        np.ones(n_cells, dtype=np.float64),
        type_codes=type_codes if do_triple else None,
        n_types=n_types if do_triple else 1,
        memory_budget_mb=memory_budget_mb,
        return_total=False,
        include_self_pairs=include_self_pairs,
        var_spec={
            'X_lr': X_lr,
            'lig_idx': lig_idx,
            'rec_idx': rec_idx,
            'do_lr': do_lr,
            'do_triple': do_triple,
        },
    )
    return res[-1]


def _apply_adaptive_divisor(
    N_raw: np.ndarray,
    term_R: np.ndarray,
    term_L: np.ndarray,
    c_term: np.ndarray,
    homotypic: np.ndarray,
    T1: Optional[np.ndarray],
    T2: Optional[np.ndarray],
    sum_CL: Optional[np.ndarray] = None,
    sum_CR: Optional[np.ndarray] = None,
    sum_sA: Optional[np.ndarray] = None,
    sum_sB: Optional[np.ndarray] = None,
    a_raw: Optional[np.ndarray] = None,
    b_raw: Optional[np.ndarray] = None,
    axis_s: int = 1,
    tau: float = _ADAPTIVE_DIVISOR_TAU,
) -> np.ndarray:
    """Compute effective-count divisor ``d`` (uniform when ``T1/T2`` are None, else adaptive).

    When ``T1/T2`` and per-subject totals ``(sum_CL, sum_CR, sum_sA, sum_sB,
    a_raw, b_raw)`` are supplied, normalises ``sum_s T_{1,s}`` against the exact
    per-subject Poisson factorial baseline

        U_{1,s} = max(S_{R,s} - m_sub, 0) / sum_sB_s * a_raw_s * N_s

    (with ``m_sub = 2`` when ``L == R`` and ``A == B``, else ``1``). Because
    ``E[(S_{R,s} - m_sub) N_s | lambda_s] = Lambda_{R,s} E[N_s | lambda_s]``
    identically on integer Poisson counts, per-subject biological multipliers
    (true DE, complete KO, or large ``sigma_b``), sequencing-depth ratios, and
    TMM factors cancel identically in ``kappa_1 = sum_s T1_s / sum_s U1_s``.
    """
    d_base = term_R + term_L + c_term
    if T1 is None or T2 is None:
        if np.any(homotypic):
            d_out = d_base.copy()
            d_out[homotypic] *= 2.0
            return d_out
        return d_base

    with np.errstate(divide='ignore', invalid='ignore'):
        neff_s = np.where(d_base > 0.0, N_raw / np.maximum(d_base, 1e-300), 0.0)
        neff_tot = np.sum(neff_s, axis=axis_s, keepdims=True)
        w = neff_tot / (neff_tot + float(tau))
        if (
            sum_CL is not None
            and sum_CR is not None
            and sum_sA is not None
            and sum_sB is not None
            and a_raw is not None
            and b_raw is not None
        ):
            m_sub = np.where(homotypic, 2.0, 1.0)
            m_sub_bc = m_sub.reshape((m_sub.shape[0],) + (1,) * (N_raw.ndim - 1))
            r_R_fact = np.where(
                sum_sB > 0.0,
                np.maximum(sum_CR - m_sub_bc, 0.0) / np.maximum(sum_sB, 1e-300),
                0.0,
            )
            r_L_fact = np.where(
                sum_sA > 0.0,
                np.maximum(sum_CL - m_sub_bc, 0.0) / np.maximum(sum_sA, 1e-300),
                0.0,
            )
            U1 = np.sum(r_R_fact * a_raw * N_raw, axis=axis_s, keepdims=True)
            U2 = np.sum(r_L_fact * b_raw * N_raw, axis=axis_s, keepdims=True)
        else:
            U1 = np.sum(term_R * N_raw, axis=axis_s, keepdims=True)
            U2 = np.sum(term_L * N_raw, axis=axis_s, keepdims=True)
        T1_sum = np.maximum(np.sum(T1, axis=axis_s, keepdims=True), 0.0)
        T2_sum = np.maximum(np.sum(T2, axis=axis_s, keepdims=True), 0.0)
        k1_raw = np.where(U1 > 0.0, T1_sum / np.maximum(U1, 1e-300), 1.0)
        k2_raw = np.where(U2 > 0.0, T2_sum / np.maximum(U2, 1e-300), 1.0)
        k1 = np.maximum(1.0 + w * (k1_raw - 1.0), 0.25)
        k2 = np.maximum(1.0 + w * (k2_raw - 1.0), 0.25)
    d = k1 * term_R + k2 * term_L + c_term
    if np.any(homotypic):
        d[homotypic] *= 2.0
    return d


def _accumulate_section_lr_counts(
    W_sub: sp.spmatrix,
    X_lr: sp.csc_matrix,
    lig_idx: np.ndarray,
    rec_idx: np.ndarray,
    diag_G: np.ndarray,
    type_codes: Optional[np.ndarray],
    n_types: int,
    do_lr: bool,
    do_triple: bool,
    memory_budget_mb: float = 256.0,
    include_self_pairs: bool = False,
    E_raw_lr: Optional[float] = None,
    E_raw_tr: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute exact bilinear counts ``N`` for LR level (P,) and/or triple level (T, T, P).

    When ``include_self_pairs=False`` (default), drops the entire same-cell/spot
    diagonal ``-diag(G)^T (c_L * c_R)`` for *all* pairs (both ``L != R`` and
    ``L == R``, i.e. ``c_L^2``) whenever ``A == B`` (and zeros ``N`` where the
    corresponding off-diagonal exposure is zero to eliminate float64 roundoff).
    When ``include_self_pairs=True``, applies factorial molecule subtraction
    ``-diag(G)^T c_L`` when ``L == R`` and ``A == B``.
    """
    n_pairs = lig_idx.size
    homo = lig_idx == rec_idx
    W_csr = W_sub.tocsr()
    n_reg, n_cells = W_csr.shape

    N_lr = np.zeros(n_pairs, dtype=np.float64) if do_lr else None
    N_tr = np.zeros((n_types, n_types, n_pairs), dtype=np.float64) if do_triple else None
    if n_reg == 0 or n_cells == 0 or W_csr.nnz == 0 or n_pairs == 0:
        return N_lr, N_tr

    # Chunk rows of W_sub to keep diffused blocks bounded in RAM
    n_genes = X_lr.shape[1]
    budget_bytes = max(float(memory_budget_mb) * 1e6, 1e6)
    pair_chunk = max(64, min(n_pairs, 2048))

    if do_lr:
        if (not include_self_pairs) and (E_raw_lr is not None) and (E_raw_lr <= 0.0):
            N_lr[:] = 0.0
        else:
            WX = (W_csr @ X_lr).tocsc()
            for p0 in range(0, n_pairs, pair_chunk):
                p1 = min(p0 + pair_chunk, n_pairs)
                li, ri = lig_idx[p0:p1], rec_idx[p0:p1]
                prod = WX[:, li].multiply(WX[:, ri])
                val = np.asarray(prod.sum(axis=0), dtype=np.float64).ravel()
                if not include_self_pairs:
                    self_p = X_lr[:, li].multiply(X_lr[:, ri])
                    sub_s = np.asarray(diag_G @ self_p, dtype=np.float64).ravel()
                    diff_s = val - sub_s
                    val = np.where((sub_s > 0.0) & (diff_s <= 1e-12 * sub_s), 0.0, diff_s)
                N_lr[p0:p1] = val
            if include_self_pairs and np.any(homo):
                diag_c = np.asarray(diag_G @ X_lr, dtype=np.float64).ravel()
                sub_h = diag_c[lig_idx[homo]]
                diff_h = N_lr[homo] - sub_h
                N_lr[homo] = np.where((sub_h > 0.0) & (diff_h <= 1e-12 * sub_h), 0.0, diff_h)
            N_lr = np.maximum(N_lr, 0.0)

    if do_triple:
        assert type_codes is not None
        W_csc = W_csr.tocsc()
        X_csr = X_lr.tocsr()
        WX_by_type: List[Optional[sp.csc_matrix]] = [None] * n_types
        diag_c_by_type: List[Optional[np.ndarray]] = [None] * n_types
        present_types: List[int] = []
        type_idx = [np.flatnonzero(type_codes == t) for t in range(n_types)]

        # Stream over row chunks of W if total sparse nnz would exceed budget
        est_row_bytes = max(n_genes * 8, 1)
        row_step = n_reg if (n_reg * est_row_bytes <= budget_bytes) else max(1, int(budget_bytes // est_row_bytes))
        if row_step >= n_reg:
            for t in range(n_types):
                mt = type_idx[t]
                if mt.size == 0:
                    continue
                Wt = W_csc[:, mt]
                if Wt.nnz == 0:
                    continue
                Xt = X_csr[mt, :]
                if Xt.nnz == 0:
                    continue
                WX_by_type[t] = (Wt @ Xt).tocsc()
                if include_self_pairs and np.any(homo):
                    diag_c_by_type[t] = np.asarray(diag_G[mt] @ Xt, dtype=np.float64).ravel()
                present_types.append(t)

            for a in present_types:
                WXa = WX_by_type[a]
                assert WXa is not None
                for b in present_types:
                    if (
                        (not include_self_pairs)
                        and (a == b)
                        and (E_raw_tr is not None)
                        and (E_raw_tr[a, a] <= 0.0)
                    ):
                        continue
                    WXb = WX_by_type[b]
                    assert WXb is not None
                    for p0 in range(0, n_pairs, pair_chunk):
                        p1 = min(p0 + pair_chunk, n_pairs)
                        prod = WXa[:, lig_idx[p0:p1]].multiply(WXb[:, rec_idx[p0:p1]])
                        N_tr[a, b, p0:p1] += np.asarray(prod.sum(axis=0), dtype=np.float64).ravel()
                if include_self_pairs:
                    if np.any(homo) and diag_c_by_type[a] is not None:
                        sub_h = diag_c_by_type[a][lig_idx[homo]]
                        diff_h = N_tr[a, a, homo] - sub_h
                        N_tr[a, a, homo] = np.where(
                            (sub_h > 0.0) & (diff_h <= 1e-12 * sub_h), 0.0, diff_h
                        )
                elif E_raw_tr is None or E_raw_tr[a, a] > 0.0:
                    mt = type_idx[a]
                    Xt_csc = X_csr[mt, :].tocsc()
                    dg_a = diag_G[mt]
                    for p0 in range(0, n_pairs, pair_chunk):
                        p1 = min(p0 + pair_chunk, n_pairs)
                        self_p = Xt_csc[:, lig_idx[p0:p1]].multiply(Xt_csc[:, rec_idx[p0:p1]])
                        sub_s = np.asarray(dg_a @ self_p, dtype=np.float64).ravel()
                        diff_s = N_tr[a, a, p0:p1] - sub_s
                        N_tr[a, a, p0:p1] = np.where(
                            (sub_s > 0.0) & (diff_s <= 1e-12 * sub_s), 0.0, diff_s
                        )
        else:
            for u0 in range(0, n_reg, row_step):
                u1 = min(u0 + row_step, n_reg)
                Wu_csc = W_csr[u0:u1].tocsc()
                WXt: Dict[int, sp.csc_matrix] = {}
                for t in range(n_types):
                    mt = type_idx[t]
                    if mt.size == 0:
                        continue
                    Wt = Wu_csc[:, mt]
                    if Wt.nnz == 0:
                        continue
                    Xt = X_csr[mt, :]
                    if Xt.nnz == 0:
                        continue
                    WXt[t] = (Wt @ Xt).tocsc()
                keys = list(WXt.keys())
                for a in keys:
                    WXa = WXt[a]
                    for b in keys:
                        if (
                            (not include_self_pairs)
                            and (a == b)
                            and (E_raw_tr is not None)
                            and (E_raw_tr[a, a] <= 0.0)
                        ):
                            continue
                        WXb = WXt[b]
                        for p0 in range(0, n_pairs, pair_chunk):
                            p1 = min(p0 + pair_chunk, n_pairs)
                            prod = WXa[:, lig_idx[p0:p1]].multiply(WXb[:, rec_idx[p0:p1]])
                            N_tr[a, b, p0:p1] += np.asarray(prod.sum(axis=0), dtype=np.float64).ravel()
            if include_self_pairs:
                if np.any(homo):
                    for t in range(n_types):
                        mt = type_idx[t]
                        if mt.size > 0:
                            dc = np.asarray(diag_G[mt] @ X_csr[mt, :], dtype=np.float64).ravel()
                            sub_h = dc[lig_idx[homo]]
                            diff_h = N_tr[t, t, homo] - sub_h
                            N_tr[t, t, homo] = np.where(
                                (sub_h > 0.0) & (diff_h <= 1e-12 * sub_h), 0.0, diff_h
                            )
            else:
                for t in range(n_types):
                    if E_raw_tr is not None and E_raw_tr[t, t] <= 0.0:
                        N_tr[t, t, :] = 0.0
                        continue
                    mt = type_idx[t]
                    if mt.size == 0:
                        continue
                    Xt_csc = X_csr[mt, :].tocsc()
                    if Xt_csc.nnz == 0:
                        continue
                    dg_t = diag_G[mt]
                    for p0 in range(0, n_pairs, pair_chunk):
                        p1 = min(p0 + pair_chunk, n_pairs)
                        self_p = Xt_csc[:, lig_idx[p0:p1]].multiply(Xt_csc[:, rec_idx[p0:p1]])
                        sub_s = np.asarray(dg_t @ self_p, dtype=np.float64).ravel()
                        diff_s = N_tr[t, t, p0:p1] - sub_s
                        N_tr[t, t, p0:p1] = np.where(
                            (sub_s > 0.0) & (diff_s <= 1e-12 * sub_s), 0.0, diff_s
                        )
        if (not include_self_pairs) and (E_raw_tr is not None):
            zero_diag = np.flatnonzero(np.diag(E_raw_tr) <= 0.0)
            if zero_diag.size > 0:
                N_tr[zero_diag, zero_diag, :] = 0.0
        N_tr = np.maximum(N_tr, 0.0)

    return N_lr, N_tr


# ---------------------------------------------------------------------------
# Input validation & expression extraction helpers
# ---------------------------------------------------------------------------

def _extract_count_matrix(
    adata: ad.AnnData, layer: Optional[str], use_raw: bool
) -> Tuple[Any, np.ndarray]:
    """Return ``(X, var_names)`` from ``adata.layers[layer]``, ``adata.raw``, or ``adata.X``."""
    if layer is not None and use_raw:
        raise ValueError("Specify at most one of layer= and use_raw=True.")
    if use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True was requested, but adata.raw is None.")
        return adata.raw.X, np.asarray(adata.raw.var_names, dtype=str)
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(
                f"layer={layer!r} not found in adata.layers "
                f"(available: {list(adata.layers.keys())})."
            )
        return adata.layers[layer], np.asarray(adata.var_names, dtype=str)
    return adata.X, np.asarray(adata.var_names, dtype=str)


def _validate_integer_counts(X: Any, check_integers: bool = True, label: str = '') -> None:
    """Validate non-negative finite (and optionally integer) counts without densifying sparse X."""
    prefix = f"compareLARISCounts ({label}): " if label else "compareLARISCounts: "
    if sp.issparse(X):
        arr = X.data
    else:
        arr = np.asarray(X)
    if arr.size == 0:
        return
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{prefix}count matrix must be numeric, got dtype {arr.dtype}.")
    if np.issubdtype(arr.dtype, np.integer):
        if int(arr.min()) < 0:
            raise ValueError(f"{prefix}negative counts found (min={arr.min()}).")
        return
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{prefix}count matrix contains NaN or Inf values.")
    if float(arr.min()) < 0.0:
        raise ValueError(
            f"{prefix}negative values found (min={float(arr.min()):.4g}). "
            f"Pass raw integer counts via layer='counts' or use_raw=True."
        )
    if check_integers:
        max_frac = float(np.max(np.abs(arr - np.rint(arr))))
        if max_frac > 1e-6:
            raise ValueError(
                f"{prefix}non-integer values detected (max |X - round(X)| = {max_frac:.4g}). "
                f"compareLARISCounts requires raw non-negative integer counts "
                f"(pass layer='counts' or use_raw=True; for normalised LARIS scores "
                f"use la.tl.compareLARIS). Set checkIntegers=False only if supplying "
                f"exact non-negative count estimates intentionally."
            )


def _row_sums_1d(X: Any) -> np.ndarray:
    """1D float64 row sums of sparse or dense matrix."""
    if sp.issparse(X):
        return np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
    return np.sum(np.asarray(X, dtype=np.float64), axis=1)


def _build_section_kernel(
    coords: np.ndarray,
    n_neighbors: int = 20,
    sigma: Union[float, str] = 'adaptive',
    section_label: str = '',
    quiet_small: bool = False,
    return_tied_count: bool = False,
) -> Union[sp.csr_matrix, Tuple[sp.csr_matrix, int]]:
    """Build per-section adaptive exponential spatial k-NN diffusion matrix ``W_k``."""
    coords = np.asarray(coords, dtype=np.float64)
    n_obs = coords.shape[0]
    if n_obs < 1:
        raise ValueError(f"Section {section_label!r} is empty (0 cells).")
    if n_obs == 1:
        if not quiet_small and int(n_neighbors) > 1:
            warnings.warn(
                f"Section {section_label!r} has 1 cell (< n_neighbors={n_neighbors}); "
                f"using self-only kernel [[1.0]].",
                UserWarning,
                stacklevel=3,
            )
        w1 = sp.csr_matrix(np.array([[1.0]], dtype=np.float64))
        return (w1, 0) if return_tied_count else w1
    k = min(int(n_neighbors), n_obs)
    if k < int(n_neighbors) and not quiet_small:
        warnings.warn(
            f"Section {section_label!r} has {n_obs} cell(s) (< n_neighbors={n_neighbors}); "
            f"using reduced k={k}.",
            UserWarning,
            stacklevel=3,
        )
    # Distance-pure whole-shell k-NN (strictly E(d)-invariant on square/hex lattices)
    knn_out = _utils._sectioned_kneighbors_graph(
        coords, n_neighbors=k, sections=None, mode='distance', include_self=True,
        return_tied_count=return_tied_count,
    )
    if return_tied_count:
        W_dist, n_tied = knn_out
    else:
        W_dist, n_tied = knn_out, 0
    if quiet_small:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            W = _utils._apply_knn_kernel(W_dist.tocsr(), sigma=sigma)
    else:
        W = _utils._apply_knn_kernel(W_dist.tocsr(), sigma=sigma)
    W_csr = W.tocsr()
    return (W_csr, int(n_tied)) if return_tied_count else W_csr


def _build_design_matrix(
    subj_meta: pd.DataFrame,
    reference_condition: str,
    covariates: Optional[Sequence[str]] = None,
    factor_covariates: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Build full-rank treatment-coded design matrix ``~ 1 + condition [+ covariates]``.

    Returns ``(X, col_names, alt_conditions)``.
    """
    conds = subj_meta['condition'].astype(str).to_numpy()
    uniq_conds = sorted(pd.unique(conds))
    if reference_condition not in uniq_conds:
        raise ValueError(
            f"referenceCondition={reference_condition!r} not found in cohort "
            f"conditions {uniq_conds}."
        )
    alt_conds = [c for c in uniq_conds if c != reference_condition]
    if not alt_conds:
        raise ValueError(
            f"Need at least 2 conditions for comparison; only {uniq_conds!r} found."
        )

    S = len(subj_meta)
    cols = [np.ones(S, dtype=np.float64)]
    names = ['intercept']
    for ac in alt_conds:
        cols.append((conds == ac).astype(np.float64))
        names.append(f'condition[{ac}]')

    if covariates:
        factor_set = set(factor_covariates) if factor_covariates else set()
        for cov in covariates:
            if cov not in subj_meta.columns:
                raise KeyError(f"Covariate {cov!r} missing from subject metadata.")
            series = subj_meta[cov]
            if series.isna().any():
                raise ValueError(f"Covariate {cov!r} contains NA values.")
            is_fac = (
                cov in factor_set
                or isinstance(series.dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(series)
                or not pd.api.types.is_numeric_dtype(series)
            )
            if not is_fac:
                cols.append(series.to_numpy(dtype=np.float64))
                names.append(str(cov))
            else:
                vals = series.astype(str).to_numpy()
                levels = sorted(pd.unique(vals))
                for lv in levels[1:]:
                    cols.append((vals == lv).astype(np.float64))
                    names.append(f'{cov}[{lv}]')

    X = np.column_stack(cols)
    if S <= X.shape[1]:
        raise ValueError(
            f"Insufficient subjects ({S}) for design with {X.shape[1]} parameters "
            f"({names}). Need S > p."
        )
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(
            f"Design matrix is rank-deficient (rank {np.linalg.matrix_rank(X)} < "
            f"{X.shape[1]} columns: {names}). Check whether a covariate is "
            f"collinear with condition."
        )
    return X, names, alt_conds


class _EffectiveCounts(dict):
    """Dict subclass for ``df.attrs['effective_counts']`` safe under pandas merge.

    Pandas compares ``left.attrs == right.attrs`` inside ``DataFrame.merge``;
    plain dicts holding NumPy arrays raise ``ValueError`` (ambiguous truth value).
    Identity comparison keeps ``merge()``, ``combineComparisons()``, and
    ``concat()`` working while preserving full ``dict`` access semantics.
    """

    def __eq__(self, other: object) -> bool:
        return self is other

    def __ne__(self, other: object) -> bool:
        return self is not other


def _is_missing_label(val: Any) -> bool:
    if val is None or pd.isna(val):
        return True
    if isinstance(val, str) and val == '':
        return True
    return False


def _is_bool_like_series(ser: pd.Series) -> bool:
    """Return True for bool, nullable boolean, or object True/False/NaN series."""
    if pd.api.types.is_bool_dtype(ser):
        return True
    if isinstance(ser.dtype, pd.CategoricalDtype):
        cats = [v for v in ser.cat.categories if not _is_missing_label(v)]
        return len(cats) > 0 and all(isinstance(v, (bool, np.bool_)) for v in cats)
    vals = [v for v in ser.to_numpy() if not _is_missing_label(v)]
    return len(vals) > 0 and all(isinstance(v, (bool, np.bool_)) for v in vals)


def _bool_mask_from_series(ser: pd.Series) -> np.ndarray:
    """Convert bool / nullable boolean / object True-False-NaN series to bool mask."""
    if pd.api.types.is_bool_dtype(ser):
        return ser.fillna(False).to_numpy(dtype=bool)
    arr = ser.to_numpy()
    return np.array(
        [False if _is_missing_label(v) else bool(v) for v in arr],
        dtype=bool,
    )


def _check_str_label_collisions(
    vals: Any,
    key_name: str,
    origin_map: Optional[Dict[str, Tuple[type, Any]]] = None,
) -> Dict[str, Tuple[type, Any]]:
    """Reject distinct non-missing labels (e.g. ``1`` vs ``'1'``) that collide under ``str()``."""
    str_origin = origin_map if origin_map is not None else {}
    for v in pd.unique(vals):
        if _is_missing_label(v):
            continue
        sv = str(v)
        is_str_v = isinstance(v, (str, bytes))
        prev = str_origin.get(sv)
        if prev is None:
            str_origin[sv] = (str if is_str_v else type(v), v)
        elif (prev[0] is str) != is_str_v:
            raise ValueError(
                f"{key_name} contains distinct labels {prev[1]!r} and {v!r} "
                f"that collide as {sv!r}. Convert the column to a single string/categorical dtype."
            )
    return str_origin


def _extract_sample_ids_strict(obs: pd.DataFrame, sampleKey: str, label: str) -> np.ndarray:
    """Read ``obs[sampleKey]`` as string array, rejecting missing/NaN values and str() collisions."""
    if sampleKey not in obs.columns:
        raise KeyError(
            f"sampleKey={sampleKey!r} not found in {label}.obs "
            f"(available: {list(obs.columns)})."
        )
    raw = obs[sampleKey].to_numpy()
    miss = np.array([_is_missing_label(v) for v in raw], dtype=bool)
    if np.any(miss):
        raise ValueError(
            f"sampleKey={sampleKey!r} in {label} contains {int(miss.sum())} "
            f"missing/NaN value(s); drop or assign those cells before testing."
        )
    _check_str_label_collisions(raw, f"sampleKey={sampleKey!r} ({label})")
    return obs[sampleKey].astype(str).to_numpy()


# ---------------------------------------------------------------------------
# Normalising input sections & running U
# ---------------------------------------------------------------------------

def _normalise_sections(
    data: Union[ad.AnnData, Mapping[str, ad.AnnData], Sequence[ad.AnnData]],
    sampleKey: Optional[str],
    conditionKey: Optional[str],
    subjectKey: Optional[str],
    conditionMap: Optional[Mapping[str, str]],
    sampleToSubject: Optional[Mapping[str, str]],
) -> Tuple[List[Tuple[str, ad.AnnData]], Dict[str, str]]:
    """Return ``(sections, parent_key_map)`` split strictly by physical section."""
    parent_map: Dict[str, str] = {}
    if isinstance(data, ad.AnnData):
        if sampleKey is None:
            raise ValueError(
                "Single AnnData input requires sampleKey= naming the .obs column "
                "that identifies physical tissue sections/capture areas."
            )
        sec_vals = _extract_sample_ids_strict(data.obs, sampleKey, 'adata')
        sec_ids = list(dict.fromkeys(sec_vals))
        sections = [(sid, data[np.flatnonzero(sec_vals == sid)]) for sid in sec_ids]
        return sections, parent_map

    if isinstance(data, Mapping):
        if len(data) == 0:
            raise ValueError("data dict is empty.")
        raw_parts: List[Tuple[str, Optional[str], ad.AnnData]] = []
        sub_id_counts: Dict[str, int] = {}
        for k, v in data.items():
            ks = str(k)
            if not isinstance(v, ad.AnnData):
                raise TypeError(
                    f"Dict entry {ks!r} is {type(v).__name__}, expected AnnData."
                )
            if sampleKey is not None:
                sv = _extract_sample_ids_strict(v.obs, sampleKey, f"dict[{ks!r}]")
                uniq_sv = list(dict.fromkeys(sv))
                if len(uniq_sv) == 1:
                    raw_parts.append((ks, None, v))
                    sub_id_counts[ks] = sub_id_counts.get(ks, 0) + 1
                else:
                    for sub_s in uniq_sv:
                        raw_parts.append((ks, sub_s, v[np.flatnonzero(sv == sub_s)]))
                        sub_id_counts[sub_s] = sub_id_counts.get(sub_s, 0) + 1
            else:
                raw_parts.append((ks, None, v))
                sub_id_counts[ks] = sub_id_counts.get(ks, 0) + 1

        sections = []
        for ks, sub_s, view in raw_parts:
            if sub_s is None:
                sid = ks
            elif sub_id_counts.get(sub_s, 0) == 1:
                sid = sub_s
                parent_map[sid] = ks
            else:
                sid = f'{ks}:{sub_s}'
                parent_map[sid] = ks
            sections.append((sid, view))
        return sections, parent_map

    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        if len(data) == 0:
            raise ValueError("data sequence is empty.")
        sections = []
        for i, item in enumerate(data):
            if not isinstance(item, ad.AnnData):
                raise TypeError(
                    f"Element {i} of data sequence is {type(item).__name__}, expected AnnData."
                )
            if sampleKey is not None:
                sv = _extract_sample_ids_strict(item.obs, sampleKey, f"data[{i}]")
                u = list(dict.fromkeys(sv))
                if len(u) == 1:
                    sections.append((u[0], item))
                else:
                    for sid in u:
                        sections.append((sid, item[np.flatnonzero(sv == sid)]))
            else:
                sections.append((f'sample_{i}', item))
        return sections, parent_map

    raise TypeError(
        "data must be an AnnData, dict[sample_id -> AnnData], or sequence of AnnData; "
        f"got {type(data).__name__}."
    )


def _format_empty_table(triple: bool, matched: bool = False) -> pd.DataFrame:
    cols = list(_TRIPLE_COLUMNS if triple else _LR_COLUMNS)
    if matched:
        cols.append('n_strata')
    return pd.DataFrame(columns=cols)


def _run_ql_contrasts_and_fdr(
    N_eff: np.ndarray,
    E_eff: np.ndarray,
    ave_eff_count: np.ndarray,
    trend_cov: np.ndarray,
    min_E_eff: np.ndarray,
    mean_d: np.ndarray,
    passed: np.ndarray,
    row_keys: pd.DataFrame,
    design: np.ndarray,
    col_names: List[str],
    alt_conditions: List[str],
    reference_condition: str,
    contrast: Optional[Union[str, np.ndarray]],
    estimand_label: str,
    abundance_trend: bool,
    poisson_bound: bool,
    disp_interval: Tuple[float, float],
    disp_tol: float,
    min_row_sum: float,
    prior_count: float,
    fdr_scope: str,
    fdr_level: float,
    fdr_method: str,
    screen: str,
    lr_table: Optional[pd.DataFrame],
    is_triple: bool,
    extra_row_cols: Optional[Dict[str, np.ndarray]] = None,
    robust: bool = False,
    winsor_tail_p: Tuple[float, float] = (0.05, 0.10),
    variance_prior: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[float], int]:
    """Shared Cox-Reid dispersion + QL-NB contrast + FDR table builder for U and M."""
    vp_mode = _resolve_variance_prior(variance_prior, robust, default_mode='limma')
    S = N_eff.shape[1]
    contrast_specs: List[Tuple[str, np.ndarray]] = []
    if contrast is None:
        for ac in alt_conditions:
            c_vec = np.zeros(design.shape[1], dtype=np.float64)
            c_vec[col_names.index(f'condition[{ac}]')] = 1.0
            contrast_specs.append((f'{ac}_vs_{reference_condition}', c_vec))
    elif isinstance(contrast, str):
        if contrast in col_names:
            c_vec = np.zeros(design.shape[1], dtype=np.float64)
            c_vec[col_names.index(contrast)] = 1.0
            contrast_specs.append((contrast, c_vec))
        elif f'condition[{contrast}]' in col_names:
            c_vec = np.zeros(design.shape[1], dtype=np.float64)
            c_vec[col_names.index(f'condition[{contrast}]')] = 1.0
            contrast_specs.append((f'{contrast}_vs_{reference_condition}', c_vec))
        else:
            raise ValueError(
                f"contrast={contrast!r} not found in design columns {col_names}."
            )
    else:
        contrast_specs.append(('custom_contrast', np.asarray(contrast, dtype=np.float64)))

    pass_idx = np.flatnonzero(passed)
    alpha_shared: Optional[float] = None
    n_disp_rows = 0
    if pass_idx.size > 0:
        Y_pass = N_eff[pass_idx]
        off_pass = np.log(E_eff[pass_idx])
        alpha_shared, n_disp_rows = _disp_cox_reid(
            Y_pass, off_pass, design,
            interval=disp_interval, tol=disp_tol, min_row_sum=min_row_sum,
        )
    else:
        Y_pass = np.empty((0, S), dtype=np.float64)
        off_pass = np.empty((0, S), dtype=np.float64)

    frames: List[pd.DataFrame] = []
    last_df_prior_base: float = np.nan
    last_df_prior_median: float = np.nan
    last_df_prior_min: float = np.nan
    last_n_outliers: int = 0
    last_g_eff: float = np.nan
    last_g_eff_graph: float = np.nan
    last_g_eff_resid: float = np.nan
    last_mix_weights: Optional[Tuple[float, ...]] = None
    last_mix_grid: Optional[Tuple[float, ...]] = None
    lig_pass = (
        row_keys['ligand'].to_numpy(dtype=str)[pass_idx]
        if (pass_idx.size > 0 and 'ligand' in row_keys.columns)
        else None
    )
    rec_pass = (
        row_keys['receptor'].to_numpy(dtype=str)[pass_idx]
        if (pass_idx.size > 0 and 'receptor' in row_keys.columns)
        else None
    )
    for comp_name, c_arr in contrast_specs:
        df = row_keys.copy().reset_index(drop=True)
        df['comparison'] = comp_name
        df['estimand'] = estimand_label
        df['log2fc'] = np.nan
        df['log2fc_shrunk'] = np.nan
        df['log_diff'] = np.nan
        df['ave_eff_count'] = ave_eff_count
        df['trend_covariate'] = trend_cov
        df['min_eff_exposure'] = min_E_eff
        df['mean_d'] = mean_d
        df['nb_dispersion'] = np.nan if alpha_shared is None else float(alpha_shared)
        df['ql_s2'] = np.nan
        df['ql_prior'] = np.nan
        df['ql_post'] = np.nan
        df['df_resid'] = np.nan
        df['df_prior'] = np.nan
        df['df_total'] = np.nan
        df['deviance_diff'] = np.nan
        df['F_stat'] = np.nan
        df['signed_z'] = np.nan
        df['below_poisson_bound'] = False
        df['separated'] = False
        df['passed_filter'] = passed
        df['norm_fallback'] = False
        df['pvalue'] = np.nan
        df['pvalue_unmoderated'] = np.nan
        df['pvalue_fdr'] = np.nan
        df['fdr_scope'] = fdr_scope if is_triple else 'global'
        if extra_row_cols:
            for k_col, arr_col in extra_row_cols.items():
                df[k_col] = arr_col

        if pass_idx.size > 0:
            res = _glm_ql_fit_test(
                Y_pass, off_pass, design, c_arr,
                covariate_trend=trend_cov[pass_idx],
                abundance_trend=abundance_trend,
                poisson_bound=poisson_bound,
                robust=bool(vp_mode == 'limma_robust'),
                winsor_tail_p=winsor_tail_p,
                dispersion=alpha_shared,
                prior_count=prior_count,
                variance_prior=vp_mode,
                ligand_ids=lig_pass,
                receptor_ids=rec_pass,
            )
            df.loc[pass_idx, 'log2fc'] = res['log2fc']
            df.loc[pass_idx, 'log2fc_shrunk'] = res['log2fc_shrunk']
            df.loc[pass_idx, 'log_diff'] = res['log2fc_shrunk'] * np.log(2.0)
            df.loc[pass_idx, 'ql_s2'] = res['ql_s2']
            df.loc[pass_idx, 'ql_prior'] = res['ql_prior']
            df.loc[pass_idx, 'ql_post'] = res['ql_post']
            df.loc[pass_idx, 'df_resid'] = res['df_resid']
            df.loc[pass_idx, 'df_prior'] = res['df_prior']
            df.loc[pass_idx, 'df_total'] = res['df_total']
            df.loc[pass_idx, 'deviance_diff'] = res['deviance_diff']
            df.loc[pass_idx, 'F_stat'] = res['F_stat']
            df.loc[pass_idx, 'signed_z'] = res['signed_z']
            df.loc[pass_idx, 'below_poisson_bound'] = res['below_poisson_bound']
            df.loc[pass_idx, 'separated'] = res['separated']
            df.loc[pass_idx, 'pvalue'] = res['pvalue']
            df.loc[pass_idx, 'pvalue_unmoderated'] = res['pvalue_unmoderated']
            dp_arr = np.asarray(res['df_prior'], dtype=np.float64)
            dp_valid = dp_arr[~np.isnan(dp_arr)]
            last_df_prior_base = float(res['df_prior_base'])
            last_n_outliers = int(res['n_robust_outliers'])
            last_g_eff = float(res['g_eff'])
            last_g_eff_graph = float(res['g_eff_graph'])
            last_g_eff_resid = float(res['g_eff_resid'])
            last_mix_weights = res['mixture_weights']
            last_mix_grid = res['mixture_df_grid']
            if dp_valid.size > 0:
                last_df_prior_median = float(np.median(dp_valid))
                last_df_prior_min = float(np.min(dp_valid))

        frames.append(df)

    out = pd.concat(frames, ignore_index=True)

    # Apply multiplicity correction pooled across all comparisons (matching compareLARIS)
    if is_triple and fdr_scope == 'stagewise':
        out = _apply_stagewise(
            out, fdrLevel=fdr_level, fdrMethod=fdr_method,
            screen=screen, lr_table=lr_table, discrete_filter='none',
        )
    else:
        out = _apply_fdr(
            out, group_col=None, fdrMethod=fdr_method,
            discrete_filter='none', alpha=fdr_level,
        )

    base_cols = _TRIPLE_COLUMNS if is_triple else _LR_COLUMNS
    extra_cols = [c for c in out.columns if c not in base_cols]
    out = out[base_cols + extra_cols]
    # Stable deterministic tie-breaking on key columns for bitwise reproducibility
    tie_cols = ['comparison'] + (['sender', 'receiver'] if is_triple else []) + ['interaction_name']
    out.sort_values(['pvalue'] + tie_cols, ascending=True, na_position='last', kind='mergesort', inplace=True)
    out.reset_index(drop=True, inplace=True)
    out.attrs['n_passed_filter'] = int(pass_idx.size)
    out.attrs['n_disp_rows'] = int(n_disp_rows)
    out.attrs['nb_dispersion'] = np.nan if alpha_shared is None else float(alpha_shared)
    out.attrs['variance_prior'] = vp_mode
    out.attrs['robust'] = bool(vp_mode == 'limma_robust')
    out.attrs['winsor_tail_p'] = tuple(float(v) for v in winsor_tail_p)
    out.attrs['df_prior_base'] = last_df_prior_base
    out.attrs['df_prior_median'] = last_df_prior_median
    out.attrs['df_prior_min'] = last_df_prior_min
    out.attrs['n_robust_outliers'] = int(last_n_outliers)
    out.attrs['g_eff'] = last_g_eff
    out.attrs['g_eff_graph'] = last_g_eff_graph
    out.attrs['g_eff_resid'] = last_g_eff_resid
    out.attrs['mixture_weights'] = last_mix_weights
    out.attrs['mixture_df_grid'] = last_mix_grid
    return out, alpha_shared, n_disp_rows


def _evaluate_level_ql(
    N_raw: np.ndarray,
    E_raw: np.ndarray,
    f_A: np.ndarray,
    f_B: np.ndarray,
    sum_CL: np.ndarray,
    sum_CR: np.ndarray,
    sum_sA: np.ndarray,
    sum_sB: np.ndarray,
    a_raw: np.ndarray,
    b_raw: np.ndarray,
    c_raw: np.ndarray,
    homotypic: np.ndarray,
    row_keys: pd.DataFrame,
    design: np.ndarray,
    col_names: List[str],
    alt_conditions: List[str],
    reference_condition: str,
    contrast: Optional[Union[str, np.ndarray]],
    estimand_label: str,
    min_expected_eff: float,
    abundance_trend: bool,
    poisson_bound: bool,
    disp_interval: Tuple[float, float],
    disp_tol: float,
    min_row_sum: float,
    prior_count: float,
    fdr_scope: str,
    fdr_level: float,
    fdr_method: str,
    screen: str,
    lr_table: Optional[pd.DataFrame],
    is_triple: bool,
    subjects: List[str],
    return_effective_counts: bool,
    robust: bool = False,
    winsor_tail_p: Tuple[float, float] = (0.05, 0.10),
    variance_prior: Optional[str] = None,
    norm_fallback_mask: Optional[np.ndarray] = None,
    T1_raw: Optional[np.ndarray] = None,
    T2_raw: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Compute exact divided effective counts ``(N_tilde, E_tilde)``, filter, and run QL-NB (U)."""
    n_rows, S = N_raw.shape
    if n_rows == 0:
        return _format_empty_table(is_triple)

    E_adj = f_A * f_B * E_raw

    denom_A = np.sum(f_A * sum_sA, axis=1)
    denom_B = np.sum(f_B * sum_sB, axis=1)
    r_L = np.where(denom_A > 0.0, np.sum(sum_CL, axis=1) / np.maximum(denom_A, 1e-300), 0.0)
    r_R = np.where(denom_B > 0.0, np.sum(sum_CR, axis=1) / np.maximum(denom_B, 1e-300), 0.0)

    d = _apply_adaptive_divisor(
        N_raw=N_raw,
        term_R=r_R[:, None] * (f_B * a_raw),
        term_L=r_L[:, None] * (f_A * b_raw),
        c_term=c_raw,
        homotypic=homotypic,
        T1=T1_raw,
        T2=T2_raw,
        sum_CL=sum_CL,
        sum_CR=sum_CR,
        sum_sA=sum_sA,
        sum_sB=sum_sB,
        a_raw=a_raw,
        b_raw=b_raw,
        axis_s=1,
    )

    all_pos_E = np.all((E_raw > 0.0) & (d > 0.0), axis=1)
    d_safe = np.where(d > 0.0, d, np.nan)
    N_tilde = np.where(all_pos_E[:, None], N_raw / d_safe, np.nan)
    E_tilde = np.where(all_pos_E[:, None], E_adj / d_safe, np.nan)

    sum_N = np.sum(N_raw, axis=1)
    sum_E = np.sum(E_adj, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        mu_hat = np.where(all_pos_E & (sum_E > 0.0), sum_N / sum_E, 0.0)
        min_E_tilde = np.where(all_pos_E, np.min(np.where(all_pos_E[:, None], E_tilde, np.inf), axis=1), 0.0)
        mean_E_tilde = np.where(all_pos_E, np.mean(np.where(all_pos_E[:, None], E_tilde, 0.0), axis=1), 0.0)
        mean_d = np.where(all_pos_E, np.mean(np.where(all_pos_E[:, None], d, 0.0), axis=1), np.nan)

    ave_eff_count = mu_hat * mean_E_tilde
    passed = all_pos_E & (sum_N > 0.0) & (mu_hat * min_E_tilde >= float(min_expected_eff))
    with np.errstate(divide='ignore', invalid='ignore'):
        trend_cov = np.where(ave_eff_count > 0.0, np.log2(ave_eff_count), np.nan)

    extra_u = {'norm_fallback': np.asarray(norm_fallback_mask, dtype=bool)} if norm_fallback_mask is not None else None
    out, _, _ = _run_ql_contrasts_and_fdr(
        N_eff=N_tilde, E_eff=E_tilde,
        ave_eff_count=ave_eff_count, trend_cov=trend_cov,
        min_E_eff=min_E_tilde, mean_d=mean_d, passed=passed,
        row_keys=row_keys, design=design, col_names=col_names,
        alt_conditions=alt_conditions, reference_condition=reference_condition,
        contrast=contrast, estimand_label=estimand_label,
        abundance_trend=abundance_trend, poisson_bound=poisson_bound,
        disp_interval=disp_interval, disp_tol=disp_tol,
        min_row_sum=min_row_sum, prior_count=prior_count,
        fdr_scope=fdr_scope, fdr_level=fdr_level, fdr_method=fdr_method,
        screen=screen, lr_table=lr_table, is_triple=is_triple,
        extra_row_cols=extra_u,
        robust=robust, winsor_tail_p=winsor_tail_p,
        variance_prior=variance_prior,
    )
    if return_effective_counts:
        out.attrs['effective_counts'] = _EffectiveCounts(
            subjects=list(subjects),
            row_keys={
                col: row_keys[col].astype(str).tolist()
                for col in row_keys.columns
            },
            N_raw=N_raw,
            E_raw=E_raw,
            E_adj=E_adj,
            d=d,
            N_eff=N_tilde,
            E_eff=E_tilde,
            passed_filter=passed,
        )
    return out


# ---------------------------------------------------------------------------
# Stage 2 (M): order-invariant strata & moment-matched harmonic E_eff
# ---------------------------------------------------------------------------

class _InvKey:
    """Inverted comparison wrapper so ``heapq`` retains the ``m`` smallest keys."""

    __slots__ = ('k',)

    def __init__(self, k: Tuple[bytes, bytes, int]) -> None:
        self.k = k

    def __lt__(self, other: '_InvKey') -> bool:
        return self.k > other.k


def _build_uniform_noself_raw_counts(
    coords: np.ndarray,
    n_neighbors: int,
    tc: np.ndarray,
    n_t_all: int,
    idx_tasks: List[np.ndarray],
) -> List[Union[np.ndarray, sp.csr_matrix]]:
    """Build exact integer leave-one-out k-NN type-count matrices per task.

    When a cell has zero typed non-self neighbours (isolated cell, ``n_obs <= 1``,
    ``n_neighbors <= 1``, or surrounded solely by untyped ``NaN`` cells), falls
    back to its own one-hot row (all-zero only if the cell itself is untyped).
    Returns dense ``int32`` arrays when ``n_t_all <= 16``, or compact ``int32``
    CSR matrices when ``n_t_all > 16``.
    """
    n_sec = coords.shape[0]
    use_dense = n_t_all <= 16
    if n_t_all == 0:
        return [np.empty((idx.size, 0), dtype=np.int32) for idx in idx_tasks]
    ok = np.flatnonzero(tc >= 0)
    feat_src = sp.csr_matrix(
        (np.ones(ok.size, dtype=np.int32), (ok, tc[ok])),
        shape=(n_sec, n_t_all),
        dtype=np.int32,
    )
    if n_sec <= 1 or int(n_neighbors) <= 1:
        out_trivial: List[Union[np.ndarray, sp.csr_matrix]] = []
        for idx in idx_tasks:
            sub = feat_src[idx]
            out_trivial.append(sub.toarray().astype(np.int32, copy=False) if use_dense else sub.tocsr())
        return out_trivial

    k_n = min(int(n_neighbors), n_sec)
    A_full = _utils._sectioned_kneighbors_graph(
        coords, n_neighbors=k_n, sections=None, mode='connectivity', include_self=True,
    ).tocsr()
    A_full.data = np.ones(A_full.nnz, dtype=np.int32)
    if A_full.nnz > 0:
        rids = np.repeat(np.arange(n_sec, dtype=A_full.indices.dtype), np.diff(A_full.indptr))
        A_full.data[A_full.indices == rids] = 0
        A_full.eliminate_zeros()

    out_list: List[Union[np.ndarray, sp.csr_matrix]] = []
    for idx in idx_tasks:
        raw_sp = (A_full[idx] @ feat_src).tocsr()
        rs = np.asarray(raw_sp.sum(axis=1), dtype=np.int64).ravel()
        if use_dense:
            raw_d = raw_sp.toarray().astype(np.int32, copy=False)
            if np.any(rs == 0):
                zr = np.flatnonzero(rs == 0)
                raw_d[zr] = feat_src[idx[zr]].toarray().astype(np.int32, copy=False)
            out_list.append(raw_d)
        else:
            if np.any(rs == 0):
                fb_mask = sp.diags((rs == 0).astype(np.int32), format='csr')
                raw_sp = (raw_sp + fb_mask @ feat_src[idx]).tocsr()
                raw_sp.eliminate_zeros()
            raw_sp.sort_indices()
            out_list.append(raw_sp)
    return out_list


def _reorder_raw_cols(
    raw_u: Union[np.ndarray, sp.csr_matrix],
    col_order: List[int],
    inv_col: np.ndarray,
) -> Union[np.ndarray, sp.csr_matrix]:
    """Reorder columns of a dense or CSR integer niche-count matrix canonically."""
    if sp.issparse(raw_u):
        new_ind = inv_col[raw_u.indices]
        out = sp.csr_matrix(
            (raw_u.data.copy(), new_ind, raw_u.indptr.copy()),
            shape=raw_u.shape,
            dtype=raw_u.dtype,
        )
        out.sort_indices()
        return out
    return np.ascontiguousarray(raw_u[:, col_order])


def _sparse_reduced_row_keys(r_ord: sp.csr_matrix) -> List[bytes]:
    """Encode each CSR integer row as its exact gcd-reduced canonical bytes."""
    r_ord.eliminate_zeros()
    r_ord.sort_indices()
    indptr = r_ord.indptr
    indices = r_ord.indices
    data = r_ord.data
    n = r_ord.shape[0]
    keys: List[bytes] = []
    for i in range(n):
        p0 = int(indptr[i])
        p1 = int(indptr[i + 1])
        if p0 == p1:
            keys.append(b'')
            continue
        cols_i = indices[p0:p1].astype('<u4', copy=False)
        vals_i = data[p0:p1]
        if vals_i.size == 1:
            v_red = np.ones(1, dtype='<u4')
        else:
            g = math.gcd(*vals_i.tolist())
            v_red = (vals_i // g if g > 1 else vals_i).astype('<u4', copy=False)
        keys.append(cols_i.tobytes() + b'|' + v_red.tobytes())
    return keys


def _decode_sparse_reduced_row(key: bytes, n_cols: int) -> np.ndarray:
    """Decode a compact ``_sparse_reduced_row_keys`` entry to a float64 simplex row."""
    row = np.zeros(n_cols, dtype=np.float64)
    if not key:
        return row
    half = (len(key) - 1) // 2
    cols = np.frombuffer(key, dtype='<u4', count=half // 4, offset=0)
    vals = np.frombuffer(key, dtype='<u4', count=half // 4, offset=half + 1).astype(np.float64)
    s = float(vals.sum())
    if s > 0.0:
        row[cols] = vals / s
    return row


def _assign_raw_niche_centroids(
    r_ord: Union[np.ndarray, sp.csr_matrix],
    centroids: np.ndarray,
    chunk_size: int = 50_000,
) -> np.ndarray:
    """Chunked nearest-centroid assignment directly from integer count matrix."""
    n = r_ord.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    out = np.empty(n, dtype=np.int64)
    is_sp = sp.issparse(r_ord)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        blk = (
            r_ord[start:stop].toarray().astype(np.float64, copy=False)
            if is_sp
            else r_ord[start:stop].astype(np.float64, copy=True)
        )
        rs = blk.sum(axis=1)
        pos = rs > 0.0
        if np.any(pos):
            blk[pos] /= rs[pos, None]
        out[start:stop] = _assign_nearest_centroids(blk, centroids, chunk_size=chunk_size)
    return out


def _heap_push_key(
    heap: List[Tuple[_InvKey, bytes]],
    m_keep: int,
    prefix: bytes,
    feat_bytes: bytes,
    occ: int,
) -> None:
    """Maintain a bounded max-heap of the ``m_keep`` smallest blake2b feature keys."""
    digest = hashlib.blake2b(
        prefix + feat_bytes + occ.to_bytes(8, 'little'),
        digest_size=16,
    ).digest()
    full_key = (digest, feat_bytes, occ)
    if len(heap) < m_keep:
        heapq.heappush(heap, (_InvKey(full_key), feat_bytes))
    elif full_key < heap[0][0].k:
        heapq.heapreplace(heap, (_InvKey(full_key), feat_bytes))


def _build_uniform_noself_niche(
    coords: np.ndarray,
    n_neighbors: int,
    feat_src: Any,
    is_onehot: bool,
    idx_subset: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Leave-one-out uniform k-NN niche composition (``unif_noself``, ``1/(k-1)``).

    When ``is_onehot=True`` (``groupby`` categorical one-hot with all-zero rows
    for untyped ``NaN`` cells), normalises strictly over *typed* non-self
    neighbours so cells adjacent to untyped regions remain on the probability
    simplex; falls back to the cell's own one-hot row only if no typed non-self
    neighbour exists (including ``n_obs == 1``). When ``is_onehot=False``
    (continuous ``use_rep`` embedding), averages all ``k - 1`` non-self
    neighbours with equal weight ``1/(k - 1)`` (falling back to self if
    ``n_obs == 1``).
    """
    n_obs = coords.shape[0]
    if n_obs == 0:
        d_out = feat_src.shape[1]
        return np.empty((0, d_out), dtype=np.float64)
    if n_obs == 1 or int(n_neighbors) <= 1:
        sub = feat_src if idx_subset is None else feat_src[idx_subset]
        return sub.toarray().astype(np.float64, copy=False) if sp.issparse(sub) else np.asarray(sub, dtype=np.float64)

    k = min(int(n_neighbors), n_obs)
    A = _utils._sectioned_kneighbors_graph(
        coords, n_neighbors=k, sections=None, mode='connectivity', include_self=True,
    ).tocsr().astype(np.float64)
    # Remove self-edge (row == col)
    if A.nnz > 0:
        row_ids = np.repeat(np.arange(n_obs, dtype=A.indices.dtype), np.diff(A.indptr))
        A.data[A.indices == row_ids] = 0.0
        A.eliminate_zeros()

    A_q = A if idx_subset is None else A[idx_subset]
    if is_onehot:
        raw = A_q @ feat_src
        F = raw.toarray().astype(np.float64, copy=False) if sp.issparse(raw) else np.asarray(raw, dtype=np.float64)
        rs = F.sum(axis=1)
        pos = rs > 0.0
        if np.any(pos):
            F[pos] /= rs[pos, None]
        if np.any(~pos):
            zero_rows = np.flatnonzero(~pos)
            src_rows = zero_rows if idx_subset is None else idx_subset[zero_rows]
            fb = feat_src[src_rows]
            F[zero_rows] = fb.toarray() if sp.issparse(fb) else np.asarray(fb, dtype=np.float64)
        return F

    return _uniform_noself_continuous_mean(A_q, feat_src, idx_subset)


def _uniform_noself_continuous_mean(
    A_q: sp.csr_matrix,
    feat_src: Any,
    src_idx: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute order-free uniform mean of continuous neighbour embeddings.

    Sorts each cell's neighbour values ascending per embedding dimension before
    summing and dividing by neighbour count (normalising ``-0.0 -> +0.0``
    in-place per block via IEEE 754 ``+= 0.0`` rather than copying the full
    input/output arrays), guaranteeing bitwise (0-ULP) invariance to arbitrary
    spatial reflections, rotations, and row permutations whenever k-NN neighbour
    sets are unchanged. Sort scratch buffer is bounded to ~16 MB regardless of
    embedding width ``d`` (on top of the output ``(n_q, d)`` array and any
    sparse-to-dense conversion of ``feat_src``).
    """
    n_q = A_q.shape[0]
    d = feat_src.shape[1]
    if n_q == 0 or d == 0:
        return np.empty((n_q, d), dtype=np.float64)
    emb = (
        feat_src.toarray().astype(np.float64, copy=False)
        if sp.issparse(feat_src)
        else np.asarray(feat_src, dtype=np.float64)
    )
    indptr = A_q.indptr
    indices = A_q.indices
    degs = np.diff(indptr)
    out = np.empty((n_q, d), dtype=np.float64)
    deg0 = int(degs[0])
    if deg0 > 0 and bool(np.all(degs == deg0)):
        cs = max(1, min(n_q, 2_000_000 // max(deg0 * d, 1)))
        inv_deg = float(deg0)
        for s in range(0, n_q, cs):
            e = min(s + cs, n_q)
            blk = emb[indices[s * deg0:e * deg0]].reshape(e - s, deg0, d)
            blk += 0.0
            blk.sort(axis=1)
            out[s:e] = blk.sum(axis=1) / inv_deg
    else:
        pos_mask = degs > 0
        if np.any(pos_mask):
            u_degs, u_cnts = np.unique(degs[pos_mask], return_counts=True)
            mode_deg = int(u_degs[int(np.argmax(u_cnts))])
            mode_rows = np.flatnonzero(degs == mode_deg)
            if mode_rows.size >= 4:
                cs = max(1, min(mode_rows.size, 2_000_000 // max(mode_deg * d, 1)))
                inv_m = float(mode_deg)
                offs = np.arange(mode_deg, dtype=indptr.dtype)[None, :]
                for s in range(0, mode_rows.size, cs):
                    mr = mode_rows[s:min(s + cs, mode_rows.size)]
                    flat_pos = (indptr[mr, None] + offs).ravel()
                    blk = emb[indices[flat_pos]].reshape(mr.size, mode_deg, d)
                    blk += 0.0
                    blk.sort(axis=1)
                    out[mr] = blk.sum(axis=1) / inv_m
                other_rows = np.flatnonzero(pos_mask & (degs != mode_deg))
            else:
                other_rows = np.flatnonzero(pos_mask)
            for r in other_rows.tolist():
                cols = indices[indptr[r]:indptr[r + 1]]
                blk_r = emb[cols].copy()
                blk_r += 0.0
                blk_r.sort(axis=0)
                out[r] = blk_r.sum(axis=0) / float(cols.size)
        if not bool(np.all(pos_mask)):
            zero_rows = np.flatnonzero(~pos_mask)
            fb_rows = zero_rows if src_idx is None else src_idx[zero_rows]
            out[zero_rows] = emb[fb_rows]
    out += 0.0
    return out


def _row_normalise_sparse(W: sp.csr_matrix) -> sp.csr_matrix:
    """Return row-stochastic copy of non-negative CSR matrix ``W``."""
    rs = np.asarray(W.sum(axis=1), dtype=np.float64).ravel()
    inv = np.where(rs > 1e-12, 1.0 / np.maximum(rs, 1e-12), 0.0)
    return sp.diags(inv, format='csr') @ W


def _assign_nearest_centroids(
    F: np.ndarray, centroids: np.ndarray, chunk_size: int = 50_000
) -> np.ndarray:
    """Chunked exact nearest-centroid assignment (tie-break: lowest canonical ID)."""
    n = F.shape[0]
    labels = np.empty(n, dtype=np.int64)
    c_norm2 = np.sum(centroids * centroids, axis=1)[None, :]  # (1, K)
    c_T = centroids.T
    for i0 in range(0, n, chunk_size):
        i1 = min(i0 + chunk_size, n)
        blk = np.asarray(F[i0:i1], dtype=np.float64)
        # argmin_k (||x||^2 + ||c_k||^2 - 2 x.c_k) == argmin_k (||c_k||^2 - 2 x.c_k)
        # Compute full non-negative squared diff for stability on tiny ties
        x_norm2 = np.sum(blk * blk, axis=1, keepdims=True)
        d2 = np.maximum(x_norm2 + c_norm2 - 2.0 * (blk @ c_T), 0.0)
        labels[i0:i1] = np.argmin(d2, axis=1)
    return labels


def _compute_stratum_weights(E_sm: np.ndarray, mode: str) -> np.ndarray:
    """Label-blind reference stratum weights summing to 1.0 across columns ``M``."""
    M = E_sm.shape[1]
    if M == 0:
        return np.empty(0, dtype=np.float64)
    if mode == 'equal':
        return np.full(M, 1.0 / float(M), dtype=np.float64)
    if mode == 'pooled_exposure':
        w = np.sum(E_sm, axis=0)
    elif mode == 'geometric':
        w = np.exp(np.mean(np.log(np.maximum(E_sm, 1e-300)), axis=0))
    else:
        raise ValueError(
            f"strataWeights must be 'pooled_exposure', 'equal', or 'geometric'; got {mode!r}."
        )
    tot = float(np.sum(w))
    return (w / tot) if tot > 0.0 else np.full(M, 1.0 / float(M), dtype=np.float64)


_RATE_ACCOUNTING_KEYS = ('U', 'U_restricted', 'M', 'support', 'weights',
                         'normalisation', 'retained_exposure')


def _rate_accounting(N_c, E_c, E_adj_c, valid_m, w_tilde, total_factor,
                     total_N, total_E_raw) -> Dict[str, np.ndarray]:
    """Why the total rate U and the matched rate M of a row differ, per subject.

    ``N_c``, ``E_c``, ``E_adj_c``: ``(rows, S, M)`` numerators, raw exposures
    and matched-factor exposures of the strata. ``valid_m``, ``w_tilde``:
    ``(rows, M)`` strata kept for the row and their common weights.
    ``total_factor``, ``total_N``, ``total_E_raw``: ``(rows, S)`` product of
    the total analysis' two factors, its numerator and its raw exposure.

    With ``a_m = N_m / E_m^U`` (the kept strata at the total analysis'
    factors), ``b_m = N_m / E_m^M``, ``v_m = E_m^U / sum E_m^U`` and the
    common weights ``w_m``::

        U - M = (U - U*)                         pairs the matching drops
              + sum (v_m - w_m)(a_m + b_m) / 2   change of weights
              + sum (v_m + w_m)(a_m - b_m) / 2   change of normalisation

    where ``U* = sum N_m / sum E_m^U`` (the symmetric decomposition of a
    difference of two weighted means; Kitagawa 1955). Descriptive accounting
    on the rate scale; NaN where a row has no kept stratum or no exposure.
    """
    val = valid_m[:, None, :]
    E_u = np.where(val, total_factor[:, :, None] * E_c, 0.0)
    N_k = np.where(val, N_c, 0.0)
    sum_Eu = E_u.sum(axis=2)
    ok = ((valid_m.sum(axis=1) > 0)[:, None] & (sum_Eu > 0.0)
          & (total_E_raw > 0.0) & (total_factor > 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        U = np.where(ok, total_N / (total_factor * total_E_raw), np.nan)
        U_restricted = np.where(ok, N_k.sum(axis=2) / sum_Eu, np.nan)
        v = np.where(val & (sum_Eu[:, :, None] > 0.0), E_u / sum_Eu[:, :, None], 0.0)
        a = np.where(val & (E_u > 0.0), N_k / np.where(E_u > 0.0, E_u, 1.0), 0.0)
        b = np.where(val & (E_adj_c > 0.0), N_k / np.where(E_adj_c > 0.0, E_adj_c, 1.0), 0.0)
        w = np.broadcast_to(w_tilde[:, None, :], v.shape)
        M = np.where(ok, (w * b).sum(axis=2), np.nan)
        weights = np.where(ok, ((v - w) * (a + b) / 2.0).sum(axis=2), np.nan)
        rates = np.where(ok, ((v + w) * (a - b) / 2.0).sum(axis=2), np.nan)
        retained = np.where(ok, np.where(val, E_c, 0.0).sum(axis=2) / total_E_raw, np.nan)
    return {'U': U, 'U_restricted': U_restricted, 'M': M,
            'support': U - U_restricted, 'weights': weights,
            'normalisation': rates, 'retained_exposure': retained}


def rateAccounting(matched_table: pd.DataFrame) -> pd.DataFrame:
    """
    Tabulate why the total and the matched rate of each row differ, subject by subject.

    ``compareLARISCounts`` estimates a total rate ``U`` (all neighbouring
    cell pairs) and a matched rate ``M`` (pairs within shared neighbourhood
    strata, at common weights). The two can differ for three reasons, and a
    change of significance between them cannot tell which one mattered. This
    function returns the exact accounting of the difference for every row and
    subject. It is descriptive, on the rate scale: it does not decompose a
    fitted log fold change, a dispersion or a P value.

    Parameters
    ----------
    matched_table : pandas.DataFrame
        A matched table (LR level or triple level) of
        ``compareLARISCounts(..., estimand='both',
        returnEffectiveCounts=True)``.

    Returns
    -------
    pandas.DataFrame
        One line per row of the table and subject, with the row's key
        columns, 'subject' and:

        - 'total_rate': ``U``, the subject's total rate.
        - 'restricted_rate': ``U*``, the rate over the cell pairs the
          matched analysis keeps, with the total analysis' normalisation.
        - 'matched_rate': ``M``.
        - 'support_term': ``U - U*``, the part due to the pairs that the
          matching drops (other strata, pairs across strata).
        - 'weights_term': the part due to replacing the subject's own
          exposure shares by the common weights.
        - 'normalisation_term': the part due to the matched analysis'
          normalisation factors.
        - 'retained_exposure': the share of the row's raw exposure in this
          subject that the kept strata hold.

        ``total_rate - matched_rate`` equals the sum of the three terms.
        Values are empty where the row has no kept stratum in the matched
        analysis or no exposure in the subject.

    Raises
    ------
    ValueError
        If the table carries no accounting (it needs ``estimand='both'``
        and ``returnEffectiveCounts=True``).

    See Also
    --------
    compareLARISCounts : the comparison whose two estimates are accounted for.

    Examples
    --------
    >>> import laris as la
    >>> res = la.tl.compareLARISCounts(
    ...     adata, lr_df, conditionKey='condition', referenceCondition='ctrl',
    ...     sampleKey='sample', subjectKey='subject', groupby='cell_type',
    ...     estimand='both', returnEffectiveCounts=True)
    >>> acct = la.tl.rateAccounting(res.matched[0])
    >>> acct.groupby('interaction_name')[['support_term', 'weights_term',
    ...                                   'normalisation_term']].mean().head()
    """
    ec = matched_table.attrs.get('effective_counts')
    if ec is None or 'rate_accounting' not in ec:
        raise ValueError(
            "This table carries no rate accounting. Run compareLARISCounts "
            "with estimand='both' and returnEffectiveCounts=True and pass "
            "one of its matched tables.")
    acct = ec['rate_accounting']
    subjects = list(ec['subjects'])
    n_rows, S = acct['U'].shape
    frame = {col: np.repeat(np.asarray(vals, dtype=object), S)
             for col, vals in ec['row_keys'].items()}
    frame['subject'] = np.tile(np.asarray(subjects, dtype=object), n_rows)
    for key, name in (('U', 'total_rate'), ('U_restricted', 'restricted_rate'),
                      ('M', 'matched_rate'), ('support', 'support_term'),
                      ('weights', 'weights_term'),
                      ('normalisation', 'normalisation_term'),
                      ('retained_exposure', 'retained_exposure')):
        frame[name] = np.asarray(acct[key], dtype=np.float64).ravel()
    return pd.DataFrame(frame)


def _evaluate_matched_ql(
    N_raw_sm: np.ndarray,
    E_raw_sm: np.ndarray,
    f_A: np.ndarray,
    f_B: np.ndarray,
    sum_CL_sm: np.ndarray,
    sum_CR_sm: np.ndarray,
    sum_sA_sm: np.ndarray,
    sum_sB_sm: np.ndarray,
    a_raw_sm: np.ndarray,
    b_raw_sm: np.ndarray,
    c_raw_sm: np.ndarray,
    homotypic: np.ndarray,
    row_keys: pd.DataFrame,
    strata_weights_mode: str,
    design: np.ndarray,
    col_names: List[str],
    alt_conditions: List[str],
    reference_condition: str,
    contrast: Optional[Union[str, np.ndarray]],
    min_expected_eff: float,
    abundance_trend: bool,
    poisson_bound: bool,
    disp_interval: Tuple[float, float],
    disp_tol: float,
    min_row_sum: float,
    prior_count: float,
    fdr_scope: str,
    fdr_level: float,
    fdr_method: str,
    screen: str,
    lr_table: Optional[pd.DataFrame],
    is_triple: bool,
    subjects: List[str],
    stratum_names: List[str],
    return_effective_counts: bool,
    compact_triple: Optional[Dict[str, np.ndarray]] = None,
    chunk_rows: int = 4096,
    robust: bool = False,
    winsor_tail_p: Tuple[float, float] = (0.05, 0.10),
    variance_prior: Optional[str] = None,
    strat_fallback_mask: Optional[np.ndarray] = None,
    cohort_fallback: bool = False,
    T1_raw_sm: Optional[np.ndarray] = None,
    T2_raw_sm: Optional[np.ndarray] = None,
    total_factor: Optional[np.ndarray] = None,
    total_N: Optional[np.ndarray] = None,
    total_E_raw: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Post-stratified count-based state-matched estimator M with moment-matched E_eff.

    ``total_factor``, ``total_N`` and ``total_E_raw`` (each ``(n_rows, S)``:
    the product of the total analysis' two normalisation factors, its
    numerator and its raw exposure) are optional. When all three are given
    and ``return_effective_counts`` is set, the accounting of ``U - M`` is
    stored under ``effective_counts['rate_accounting']`` (see
    :func:`_rate_accounting`); no estimate depends on them.

    Input arrays have shape ``(n_rows, S, M)`` (``f_A, f_B`` may be ``(n_rows, S)``
    or ``(n_rows, S, M)``). Processes rows in bounded chunks of ``chunk_rows``
    (optionally indexing compact ``(T, T, S, M)`` / ``(U_lr, T, S, M)`` /
    ``(T, S, M)`` triple tables via ``compact_triple``) to avoid allocating
    multiple dense ``(n_rows, S, M)`` working buffers on large panels while
    staying bitwise identical to single-block evaluation.
    """
    n_rows, S, M = N_raw_sm.shape
    if n_rows == 0 or M == 0:
        return _format_empty_table(is_triple, matched=True)
    if strata_weights_mode not in ('equal', 'pooled_exposure', 'geometric'):
        raise ValueError(
            f"strataWeights must be 'pooled_exposure', 'equal', or 'geometric'; "
            f"got {strata_weights_mode!r}."
        )

    cstep = max(1, int(chunk_rows))
    E_eff = np.full((n_rows, S), np.nan, dtype=np.float64)
    N_eff = np.full((n_rows, S), np.nan, dtype=np.float64)
    M_hat = np.zeros((n_rows, S), dtype=np.float64)
    mu_bar = np.zeros(n_rows, dtype=np.float64)
    min_E_eff = np.zeros(n_rows, dtype=np.float64)
    mean_E_eff = np.zeros(n_rows, dtype=np.float64)
    mean_d = np.full(n_rows, np.nan, dtype=np.float64)
    n_strata_used = np.zeros(n_rows, dtype=np.int64)
    has_support = np.zeros(n_rows, dtype=bool)
    row_norm_fallback = np.full(n_rows, bool(cohort_fallback), dtype=bool)
    w_tilde_all = np.zeros((n_rows, M), dtype=np.float64) if return_effective_counts else None
    d_weighted_all = np.zeros((n_rows, S), dtype=np.float64) if return_effective_counts else None
    acct = None
    if (return_effective_counts and total_factor is not None
            and total_N is not None and total_E_raw is not None):
        acct = {key_: np.full((n_rows, S), np.nan, dtype=np.float64)
                for key_ in _RATE_ACCOUNTING_KEYS}

    for r0 in range(0, n_rows, cstep):
        r1 = min(r0 + cstep, n_rows)
        N_c = N_raw_sm[r0:r1]
        if compact_triple is not None:
            ag = compact_triple['a_grid'][r0:r1]
            bg = compact_triple['b_grid'][r0:r1]
            lg = compact_triple['lig_p'][r0:r1]
            rg = compact_triple['rec_p'][r0:r1]
            E_c = compact_triple['E_tr_m'][ag, bg]
            pos_ec = E_c > 0.0
            E_pos_safe = np.maximum(E_c, 1e-300)
            a_c = np.where(pos_ec, compact_triple['A_tr_m'][ag, bg] / E_pos_safe, 0.0)
            b_c = np.where(pos_ec, compact_triple['B_tr_m'][ag, bg] / E_pos_safe, 0.0)
            c_c = np.where(pos_ec, compact_triple['C_tr_m'][ag, bg] / E_pos_safe, 0.0)
            fA3 = compact_triple['f_tsm'][ag]
            fB3 = compact_triple['f_tsm'][bg]
            sCL_c = compact_triple['sum_gene_t_m'][lg, ag]
            sCR_c = compact_triple['sum_gene_t_m'][rg, bg]
            ssA_c = compact_triple['sum_s_t_m'][ag]
            ssB_c = compact_triple['sum_s_t_m'][bg]
        else:
            E_c = E_raw_sm[r0:r1]
            a_c = a_raw_sm[r0:r1]
            b_c = b_raw_sm[r0:r1]
            c_c = c_raw_sm[r0:r1]
            fA_s = f_A[r0:r1]
            fB_s = f_B[r0:r1]
            fA3 = fA_s[:, :, None] if fA_s.ndim == 2 else fA_s
            fB3 = fB_s[:, :, None] if fB_s.ndim == 2 else fB_s
            sCL_c = sum_CL_sm[r0:r1]
            sCR_c = sum_CR_sm[r0:r1]
            ssA_c = sum_sA_sm[r0:r1]
            ssB_c = sum_sB_sm[r0:r1]

        E_adj = fA3 * fB3 * E_c  # (rc, S, M)
        denom_A = np.sum(fA3 * ssA_c, axis=1)  # (rc, M)
        denom_B = np.sum(fB3 * ssB_c, axis=1)  # (rc, M)
        r_L = np.where(denom_A > 0.0, np.sum(sCL_c, axis=1) / np.maximum(denom_A, 1e-300), 0.0)
        r_R = np.where(denom_B > 0.0, np.sum(sCR_c, axis=1) / np.maximum(denom_B, 1e-300), 0.0)

        d_sm = _apply_adaptive_divisor(
            N_raw=N_c,
            term_R=r_R[:, None, :] * (fB3 * a_c),
            term_L=r_L[:, None, :] * (fA3 * b_c),
            c_term=c_c,
            homotypic=homotypic[r0:r1],
            T1=None if T1_raw_sm is None else T1_raw_sm[r0:r1],
            T2=None if T2_raw_sm is None else T2_raw_sm[r0:r1],
            sum_CL=sCL_c,
            sum_CR=sCR_c,
            sum_sA=ssA_c,
            sum_sB=ssB_c,
            a_raw=a_c,
            b_raw=b_c,
            axis_s=1,
        )

        valid_m = np.all((E_c > 0.0) & (d_sm > 0.0), axis=1)  # (rc, M)
        ns_c = valid_m.sum(axis=1).astype(np.int64)
        n_strata_used[r0:r1] = ns_c
        if not cohort_fallback:
            if compact_triple is not None and 'ts_borrowed' in compact_triple:
                ts_b = compact_triple['ts_borrowed']  # (T, M)
                fb_c = ts_b[ag] | ts_b[bg]  # (rc, M)
                row_norm_fallback[r0:r1] = np.any(valid_m & fb_c, axis=1)
            elif strat_fallback_mask is not None:
                fb_m = np.asarray(strat_fallback_mask, dtype=bool)[None, :]  # (1, M)
                row_norm_fallback[r0:r1] = np.any(valid_m & fb_m, axis=1)

        if strata_weights_mode == 'equal':
            w_raw = valid_m.astype(np.float64)
        elif strata_weights_mode == 'pooled_exposure':
            w_raw = np.where(valid_m, np.sum(E_adj, axis=1), 0.0)
        else:
            with np.errstate(divide='ignore', invalid='ignore'):
                gm_e = np.exp(np.mean(np.log(np.where(valid_m[:, None, :], E_adj, 1.0)), axis=1))
            w_raw = np.where(valid_m, gm_e, 0.0)
        w_sum = np.sum(w_raw, axis=1, keepdims=True)
        w_tilde = np.where(w_sum > 0.0, w_raw / np.maximum(w_sum, 1e-300), 0.0)

        E_safe = np.where(valid_m[:, None, :], E_adj, 1.0)
        rate_sm = np.where(valid_m[:, None, :], N_c / E_safe, 0.0)
        M_hat_c = np.sum(w_tilde[:, None, :] * rate_sm, axis=2)
        M_hat[r0:r1] = M_hat_c
        if acct is not None:
            # descriptive only: no estimate below reads it
            part = _rate_accounting(
                N_c, E_c, E_adj, valid_m, w_tilde,
                np.asarray(total_factor[r0:r1], dtype=np.float64),
                np.asarray(total_N[r0:r1], dtype=np.float64),
                np.asarray(total_E_raw[r0:r1], dtype=np.float64))
            for key_, arr_ in part.items():
                acct[key_][r0:r1] = arr_

        sum_E_m = np.sum(E_adj, axis=1)
        sum_N_m = np.sum(N_c, axis=1)
        mu_gm = np.where(valid_m & (sum_E_m > 0.0), sum_N_m / np.maximum(sum_E_m, 1e-300), 0.0)
        mu_bar_c = np.sum(w_tilde * mu_gm, axis=1)
        mu_bar[r0:r1] = mu_bar_c

        v_terms = np.where(
            valid_m[:, None, :],
            (w_tilde[:, None, :] ** 2) * d_sm * mu_gm[:, None, :] / E_safe,
            0.0,
        )
        v_tech = np.sum(v_terms, axis=2)

        hs_c = (ns_c > 0) & (mu_bar_c > 0.0) & np.all(v_tech > 0.0, axis=1)
        has_support[r0:r1] = hs_c
        v_safe = np.where(hs_c[:, None], v_tech, np.nan)
        Ee_c = np.where(hs_c[:, None], mu_bar_c[:, None] / v_safe, np.nan)
        Ne_c = np.where(hs_c[:, None], M_hat_c * Ee_c, np.nan)

        single_rows = np.flatnonzero(hs_c & (ns_c == 1))
        if single_rows.size > 0:
            m0 = np.argmax(valid_m[single_rows], axis=1)
            Ee_c[single_rows, :] = E_adj[single_rows, :, m0] / d_sm[single_rows, :, m0]
            Ne_c[single_rows, :] = N_c[single_rows, :, m0] / d_sm[single_rows, :, m0]

        E_eff[r0:r1] = Ee_c
        N_eff[r0:r1] = Ne_c
        with np.errstate(divide='ignore', invalid='ignore'):
            min_E_eff[r0:r1] = np.where(hs_c, np.min(np.where(hs_c[:, None], Ee_c, np.inf), axis=1), 0.0)
            mean_E_eff[r0:r1] = np.where(hs_c, np.mean(np.where(hs_c[:, None], Ee_c, 0.0), axis=1), 0.0)
            dw_c = np.sum(w_tilde[:, None, :] * np.where(valid_m[:, None, :], d_sm, 0.0), axis=2)
            mean_d[r0:r1] = np.where(ns_c > 0, np.mean(dw_c, axis=1), np.nan)
        if w_tilde_all is not None and d_weighted_all is not None:
            w_tilde_all[r0:r1] = w_tilde
            d_weighted_all[r0:r1] = dw_c

    ave_eff_count = mu_bar * mean_E_eff
    passed = (
        has_support
        & (np.nansum(np.where(has_support[:, None], N_eff, 0.0), axis=1) > 0.0)
        & (mu_bar * min_E_eff >= float(min_expected_eff))
    )
    with np.errstate(divide='ignore', invalid='ignore'):
        trend_cov = np.where(ave_eff_count > 0.0, np.log2(ave_eff_count), np.nan)

    out, _, _ = _run_ql_contrasts_and_fdr(
        N_eff=N_eff, E_eff=E_eff,
        ave_eff_count=ave_eff_count, trend_cov=trend_cov,
        min_E_eff=min_E_eff, mean_d=mean_d, passed=passed,
        row_keys=row_keys, design=design, col_names=col_names,
        alt_conditions=alt_conditions, reference_condition=reference_condition,
        contrast=contrast, estimand_label='matched',
        abundance_trend=abundance_trend, poisson_bound=poisson_bound,
        disp_interval=disp_interval, disp_tol=disp_tol,
        min_row_sum=min_row_sum, prior_count=prior_count,
        fdr_scope=fdr_scope, fdr_level=fdr_level, fdr_method=fdr_method,
        screen=screen, lr_table=lr_table, is_triple=is_triple,
        extra_row_cols={'n_strata': n_strata_used, 'norm_fallback': row_norm_fallback},
        robust=robust, winsor_tail_p=winsor_tail_p,
        variance_prior=variance_prior,
    )
    if return_effective_counts:
        assert w_tilde_all is not None and d_weighted_all is not None
        out.attrs['effective_counts'] = _EffectiveCounts(
            subjects=list(subjects),
            strata=list(stratum_names),
            row_keys={
                col: row_keys[col].astype(str).tolist()
                for col in row_keys.columns
            },
            N_eff=N_eff,
            E_eff=E_eff,
            M_hat=M_hat,
            mu_bar=mu_bar,
            w_tilde=w_tilde_all,
            d_weighted=d_weighted_all,
            n_strata=n_strata_used,
            passed_filter=passed,
            **({'rate_accounting': acct} if acct is not None else {}),
        )
    return out


def _canonical_section_order(
    sec: ad.AnnData,
    sid: str,
    require_unique: bool,
    spatial_key: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Return deterministic ``(x, y[, z], obs_names)`` sort order ``(order, sorted_names)``.

    Orders rows primarily by spatial coordinates (normalising ``-0.0 -> +0.0``
    via :func:`laris.tl._utils._canonical_coord_order`) with ``obs_names`` used
    strictly to break bitwise-identical duplicate coordinates. On sections with
    distinct coordinates, this makes ``W_k``, niche features, strata assignments,
    and Lloyd k-means input order **0-ULP bitwise invariant** to both arbitrary
    cell row permutations and cell renaming (downstream ``P`` values stay within
    ``~1e-7`` under transformation/reordering due to floating-point accumulation
    and Brent dispersion tolerances).
    """
    names = np.asarray(sec.obs_names, dtype=str)
    has_dup_names = bool(pd.Index(names).has_duplicates)
    if spatial_key is not None and spatial_key in sec.obsm:
        coords = np.asarray(sec.obsm[spatial_key], dtype=np.float64)
        coords_clean = np.where(coords == 0.0, 0.0, coords)
        if require_unique and has_dup_names:
            # Check if duplicate names also collide with duplicate coordinates
            if np.unique(coords_clean, axis=0).shape[0] < coords_clean.shape[0]:
                raise ValueError(
                    f"Section {sid!r} contains duplicate spatial coordinates alongside "
                    f"duplicate obs_names, preventing order-invariant strata subsampling. "
                    f"Call adata.obs_names_make_unique() or supply strataKey=."
                )
        order = _utils._canonical_coord_order(coords_clean, tie_breaker=names)
        if names.size <= 1 or bool(np.array_equal(order, np.arange(names.size, dtype=np.int64))):
            return None, names
        return order, names[order]

    if has_dup_names:
        if require_unique:
            raise ValueError(
                f"Section {sid!r} contains duplicate obs_names, which prevents "
                f"order-invariant hash-based strata subsampling. Call "
                f"adata.obs_names_make_unique() or supply strataKey=."
            )
        return None, names
    # Already sorted fast path
    if names.size <= 1 or bool(np.all(names[:-1] <= names[1:])):
        return None, names
    order = np.argsort(names, kind='mergesort')
    return order, names[order]


def _resolve_strata_for_cohort(
    sections: List[Tuple[str, ad.AnnData]],
    tasks_by_sec_sorted: List[Tuple[int, List[Tuple[str, np.ndarray, str]]]],
    sec_orders: Dict[int, Optional[np.ndarray]],
    sec_names_sorted: Dict[int, np.ndarray],
    subjects: List[str],
    subj_to_idx: Dict[str, int],
    subj_cond: Dict[str, str],
    all_types: Optional[List[str]],
    all_type_to_idx: Dict[str, int],
    groupby: Optional[str],
    use_rep_spatial: str,
    number_nearest_neighbors: int,
    sigma: Union[float, str],
    regionKey: Optional[str],
    regionWeights: str,
    strataKey: Optional[str],
    strataMode: str,
    use_rep: Optional[str],
    nStrata: int,
    strataBalance: str,
    strataGraph: str,
    minCellsPerStratum: int,
    random_seed: int,
    max_per_subject: int = _MAX_STRATA_SUBSAMPLE_PER_SUBJ,
) -> Tuple[Dict[Tuple[int, int], np.ndarray], List[str], Dict[str, Any]]:
    """Assign deterministic, row-order- & condition-name-invariant strata to every unit.

    Returns
    -------
    unit_strata : dict[(sec_i, task_pos) -> int64 array of length len(idx_arr)]
        Retained stratum code in ``0 .. M_keep - 1``, or ``-1`` if missing / pruned.
    retained_names : list[str]
        Canonical names of retained common-support strata.
    support_summary : dict
        Full provenance (mode, purity, retained/dropped strata, per-subject cell counts).
    """
    S = len(subjects)
    unit_raw_codes: Dict[Tuple[int, int], np.ndarray] = {}
    all_stratum_names: List[str] = []
    use_full_slide_W = (regionKey is None) or (regionWeights == 'full_slide')
    n_t_all = len(all_types) if all_types is not None else 0

    def _get_type_codes_sec(sec: ad.AnnData, order: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if groupby is None or all_types is None:
            return None
        gser = sec.obs[groupby]
        if order is not None:
            gser = gser.iloc[order]
        tc = np.full(len(gser), -1, dtype=np.int64)
        notna = gser.notna().to_numpy()
        if np.any(notna):
            g_str = gser.iloc[np.flatnonzero(notna)].astype(str).to_numpy()
            tc[notna] = np.fromiter(
                (all_type_to_idx[v] for v in g_str), dtype=np.int64, count=g_str.size
            )
        return tc

    def _compute_unit_features(
        sec: ad.AnnData,
        sid: str,
        order: Optional[np.ndarray],
        sec_tasks: List[Tuple[str, np.ndarray, str]],
    ) -> List[np.ndarray]:
        coords = np.asarray(sec.obsm[use_rep_spatial], dtype=np.float64)
        if order is not None:
            coords = coords[order]
        if strataMode == 'transcriptomic':
            assert use_rep is not None
            emb = np.asarray(sec.obsm[use_rep], dtype=np.float64)
            if order is not None:
                emb = emb[order]
            if not np.all(np.isfinite(emb)):
                raise ValueError(f"Section {sid!r} obsm[{use_rep!r}] contains NaN or Inf.")
            return [emb[idx_arr] for _, idx_arr, _ in sec_tasks]

        # strataMode == 'niche': leave-one-out uniform k-NN (unif_noself, 1/(k-1))
        is_onehot = groupby is not None
        if is_onehot:
            tc = _get_type_codes_sec(sec, order)
            assert tc is not None
            ok = np.flatnonzero(tc >= 0)
            feat_src: Any = sp.csr_matrix(
                (np.ones(ok.size, dtype=np.float64), (ok, tc[ok])),
                shape=(sec.n_obs, n_t_all),
            )
        else:
            assert use_rep is not None
            emb = np.asarray(sec.obsm[use_rep], dtype=np.float64)
            if order is not None:
                emb = emb[order]
            if not np.all(np.isfinite(emb)):
                raise ValueError(f"Section {sid!r} obsm[{use_rep!r}] contains NaN or Inf.")
            feat_src = emb

        if use_full_slide_W:
            # Build uniform non-self graph once for the full physical section
            n_sec = coords.shape[0]
            if n_sec <= 1 or int(number_nearest_neighbors) <= 1:
                return [
                    (feat_src[idx_arr].toarray() if sp.issparse(feat_src) else np.asarray(feat_src[idx_arr], dtype=np.float64))
                    for _, idx_arr, _ in sec_tasks
                ]
            k_n = min(int(number_nearest_neighbors), n_sec)
            A_full = _utils._sectioned_kneighbors_graph(
                coords, n_neighbors=k_n, sections=None, mode='connectivity', include_self=True,
            ).tocsr().astype(np.float64)
            if A_full.nnz > 0:
                rids = np.repeat(np.arange(n_sec, dtype=A_full.indices.dtype), np.diff(A_full.indptr))
                A_full.data[A_full.indices == rids] = 0.0
                A_full.eliminate_zeros()
            out_f: List[np.ndarray] = []
            for _, idx_arr, _ in sec_tasks:
                Aq = A_full[idx_arr]
                if is_onehot:
                    raw = Aq @ feat_src
                    Fu = raw.toarray().astype(np.float64, copy=False) if sp.issparse(raw) else np.asarray(raw, dtype=np.float64)
                    rs = Fu.sum(axis=1)
                    pos = rs > 0.0
                    if np.any(pos):
                        Fu[pos] /= rs[pos, None]
                    if np.any(~pos):
                        zr = np.flatnonzero(~pos)
                        fb = feat_src[idx_arr[zr]]
                        Fu[zr] = fb.toarray() if sp.issparse(fb) else np.asarray(fb, dtype=np.float64)
                else:
                    Fu = _uniform_noself_continuous_mean(Aq, feat_src, idx_arr)
                out_f.append(Fu)
            return out_f

        out_f = []
        for _, idx_arr, _ in sec_tasks:
            out_f.append(
                _build_uniform_noself_niche(
                    coords[idx_arr],
                    n_neighbors=int(number_nearest_neighbors),
                    feat_src=feat_src[idx_arr],
                    is_onehot=is_onehot,
                )
            )
        return out_f

    # --- Assign pre-pruning strata codes ---
    source_desc: str
    centroids_out: Optional[np.ndarray] = None
    subsample_size = 0
    n_unique_features: Optional[int] = None
    clustering_mode: Optional[str] = None
    if strataKey is not None:
        source_desc = f'obs[{strataKey!r}]'
        label_set: set = set()
        str_origin: Dict[str, Tuple[type, Any]] = {}
        raw_strs: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        n_missing_strata = 0
        for sec_i, sec_tasks in tasks_by_sec_sorted:
            sid, sec = sections[sec_i]
            if strataKey not in sec.obs.columns:
                raise KeyError(f"Section {sid!r} missing strataKey={strataKey!r} in .obs.")
            order = sec_orders[sec_i]
            col = sec.obs[strataKey].iloc[order] if order is not None else sec.obs[strataKey]
            vals = col.to_numpy()
            for tpos, (_, idx_arr, _) in enumerate(sec_tasks):
                uv = vals[idx_arr]
                ok = np.array([not _is_missing_label(v) for v in uv], dtype=bool)
                n_missing_strata += int((~ok).sum())
                uv_ok = uv[ok]
                _check_str_label_collisions(uv_ok, f"strataKey={strataKey!r}", str_origin)
                s_ok = np.array([str(v) for v in uv_ok], dtype=object)
                label_set.update(s_ok.tolist())
                raw_strs[(sec_i, tpos)] = (ok, s_ok)
        if n_missing_strata > 0:
            warnings.warn(
                f"compareLARISCounts: dropped {n_missing_strata} active-unit cell(s) with "
                f"missing/NaN strataKey={strataKey!r} from state-matched M.",
                UserWarning,
                stacklevel=3,
            )
        all_stratum_names = sorted(label_set)
        name_to_code = {nm: i for i, nm in enumerate(all_stratum_names)}
        for key, (ok, s_ok) in raw_strs.items():
            codes = np.full(ok.size, -1, dtype=np.int64)
            if np.any(ok):
                codes[ok] = np.fromiter(
                    (name_to_code[v] for v in s_ok), dtype=np.int64, count=s_ok.size
                )
            unit_raw_codes[key] = codes
    elif int(nStrata) == 1:
        source_desc = f'{strataMode}:single_stratum'
        all_stratum_names = ['0']
        for sec_i, sec_tasks in tasks_by_sec_sorted:
            for tpos, (_, idx_arr, _) in enumerate(sec_tasks):
                unit_raw_codes[(sec_i, tpos)] = np.zeros(idx_arr.size, dtype=np.int64)
    else:
        source_desc = (
            f"niche:{'groupby' if groupby is not None else use_rep}"
            if strataMode == 'niche' else f"transcriptomic:{use_rep}"
        )
        if strataBalance not in ('subject', 'condition', 'pooled'):
            raise ValueError(
                f"strataBalance must be 'subject', 'condition', or 'pooled'; got {strataBalance!r}."
            )

        # Subject/condition/pooled cell counts & balance-bucket mapping (zero
        # section names or raw coordinate bytes enter k-means input or weights).
        n_subj_arr = np.zeros(S, dtype=np.int64)
        sec_sizes_by_subj: List[List[int]] = [[] for _ in range(S)]
        for _, sec_tasks in tasks_by_sec_sorted:
            for _, idx_arr, subj_id in sec_tasks:
                si = subj_to_idx[subj_id]
                sz = int(idx_arr.size)
                n_subj_arr[si] += sz
                sec_sizes_by_subj[si].append(sz)
        total_cells_all = int(n_subj_arr.sum())
        cap_total = int(max_per_subject) * max(S, 1)

        if strataBalance == 'subject':
            n_buckets = S
            bucket_of_subj = list(range(S))
            denom_b = [float(n_subj_arr[si]) for si in range(S)]
            cap_b = [int(max_per_subject)] * S
            n_bucket_arr = n_subj_arr.copy()
        elif strataBalance == 'condition':
            cond_names = sorted({subj_cond[sname] for sname in subjects})
            c_to_b = {c: bi for bi, c in enumerate(cond_names)}
            n_buckets = len(cond_names)
            bucket_of_subj = [c_to_b[subj_cond[sname]] for sname in subjects]
            n_bucket_arr = np.zeros(n_buckets, dtype=np.int64)
            subj_per_cond = np.zeros(n_buckets, dtype=np.int64)
            for si in range(S):
                bi = bucket_of_subj[si]
                n_bucket_arr[bi] += n_subj_arr[si]
                subj_per_cond[bi] += 1
            max_sc = int(subj_per_cond.max()) if n_buckets > 0 else 1
            denom_b = [float(n_bucket_arr[bi]) for bi in range(n_buckets)]
            cap_b = [int(max_per_subject) * max_sc] * n_buckets
        else:  # 'pooled'
            n_buckets = 1
            bucket_of_subj = [0] * S
            n_bucket_arr = np.array([total_cells_all], dtype=np.int64)
            denom_b = [1.0]
            cap_b = [cap_total]

        is_onehot_niche = (strataMode == 'niche') and (groupby is not None)
        k_max = max(int(number_nearest_neighbors), 1)
        k_hist = k_max + 1

        if total_cells_all == 0 or (is_onehot_niche and n_t_all == 0):
            all_stratum_names = ['0']
            clustering_mode = 'exact_weighted'
            n_unique_features = 0 if total_cells_all == 0 else 1
            subsample_size = total_cells_all
            for sec_i, sec_tasks in tasks_by_sec_sorted:
                for tpos, (_, idx_arr, _) in enumerate(sec_tasks):
                    unit_raw_codes[(sec_i, tpos)] = np.zeros(idx_arr.size, dtype=np.int64)
        elif is_onehot_niche:
            assert all_types is not None

            def _compute_sec_raw_niche(
                sec: ad.AnnData,
                order: Optional[np.ndarray],
                sec_tasks: List[Tuple[str, np.ndarray, str]],
            ) -> Tuple[np.ndarray, List[Union[np.ndarray, sp.csr_matrix]]]:
                coords = np.asarray(sec.obsm[use_rep_spatial], dtype=np.float64)
                if order is not None:
                    coords = coords[order]
                tc = _get_type_codes_sec(sec, order)
                assert tc is not None
                if use_full_slide_W:
                    raws = _build_uniform_noself_raw_counts(
                        coords, int(number_nearest_neighbors), tc, n_t_all,
                        [idx_arr for _, idx_arr, _ in sec_tasks],
                    )
                else:
                    raws = [
                        _build_uniform_noself_raw_counts(
                            coords[idx_arr], int(number_nearest_neighbors),
                            tc[idx_arr], n_t_all,
                            [np.arange(idx_arr.size, dtype=np.int64)],
                        )[0]
                        for _, idx_arr, _ in sec_tasks
                    ]
                return tc, raws

            # Pass 1: exact-integer canonical cell-type column signature (breaks
            # abundance ties without relying on type label strings unless two
            # types tie on all six integer statistics). Compact uint8 cache holds
            # e.g. 900k x 8 in 7.2 MB so k-NN graphs are built once on typical cohorts.
            tot_cnt = np.zeros(n_t_all, dtype=np.int64)
            subj_cnt = np.zeros((S, n_t_all), dtype=np.int64)
            homo_cnt = np.zeros(n_t_all, dtype=np.int64)
            subj_homo = np.zeros((S, n_t_all), dtype=np.int64)
            occ_cnt = np.zeros(n_t_all, dtype=np.int64)
            hist_cnt = np.zeros((n_t_all, k_hist), dtype=np.int64)

            cache_as_u8 = (n_t_all <= 16) and (k_max <= 255) and (total_cells_all * n_t_all <= 10_000_000)
            cache_raw_ok = cache_as_u8 or (total_cells_all <= 150_000)
            cached_raw: Optional[Dict[Tuple[int, int], Union[np.ndarray, sp.csr_matrix]]] = {} if cache_raw_ok else None

            for sec_i, sec_tasks in tasks_by_sec_sorted:
                _, sec = sections[sec_i]
                order = sec_orders[sec_i]
                tc, raws = _compute_sec_raw_niche(sec, order, sec_tasks)
                for tpos, ((_, idx_arr, subj_id), raw_u) in enumerate(zip(sec_tasks, raws)):
                    # Whole-shell k-NN can yield degree > k_max (e.g. 21 on square/mirror
                    # shells or stacked coordinates); expand hist_cnt dynamically and guard uint8.
                    if sp.issparse(raw_u):
                        max_val_u = int(raw_u.data.max()) if raw_u.nnz > 0 else 0
                    else:
                        max_val_u = int(raw_u.max()) if raw_u.size > 0 else 0
                    if max_val_u >= k_hist:
                        new_k_hist = max_val_u + 1
                        pad = np.zeros((n_t_all, new_k_hist - k_hist), dtype=np.int64)
                        hist_cnt = np.hstack([hist_cnt, pad])
                        k_hist = new_k_hist
                    if cached_raw is not None:
                        cached_raw[(sec_i, tpos)] = (
                            raw_u.astype(np.uint8, copy=False)
                            if (cache_as_u8 and not sp.issparse(raw_u) and max_val_u <= 255)
                            else raw_u
                        )
                    si = subj_to_idx[subj_id]
                    tc_u = tc[idx_arr]
                    ok_u = tc_u >= 0
                    if np.any(ok_u):
                        bc = np.bincount(tc_u[ok_u], minlength=n_t_all)
                        tot_cnt += bc
                        subj_cnt[si] += bc
                    if sp.issparse(raw_u):
                        occ_cnt += np.asarray(raw_u.sum(axis=0), dtype=np.int64).ravel()
                        if raw_u.nnz > 0:
                            rids = np.repeat(
                                np.arange(raw_u.shape[0], dtype=np.int64),
                                np.diff(raw_u.indptr),
                            )
                            same_t = tc_u[rids] == raw_u.indices
                            if np.any(same_t):
                                st_c = raw_u.indices[same_t]
                                st_v = raw_u.data[same_t].astype(np.int64, copy=False)
                                np.add.at(homo_cnt, st_c, st_v)
                                np.add.at(subj_homo[si], st_c, st_v)
                        rcsc = raw_u.tocsc()
                        n_ru = raw_u.shape[0]
                        for t in range(n_t_all):
                            cv = rcsc.data[rcsc.indptr[t]:rcsc.indptr[t + 1]]
                            hist_cnt[t, 0] += n_ru - cv.size
                            if cv.size > 0:
                                hist_cnt[t] += np.bincount(cv, minlength=k_hist)
                    else:
                        occ_cnt += raw_u.sum(axis=0, dtype=np.int64)
                        if np.any(ok_u):
                            ok_idx = np.flatnonzero(ok_u)
                            t_ok = tc_u[ok_idx]
                            dv = raw_u[ok_idx, t_ok].astype(np.int64, copy=False)
                            np.add.at(homo_cnt, t_ok, dv)
                            np.add.at(subj_homo[si], t_ok, dv)
                        for t in range(n_t_all):
                            hist_cnt[t] += np.bincount(raw_u[:, t], minlength=k_hist)

            col_order = sorted(
                range(n_t_all),
                key=lambda t: (
                    -int(tot_cnt[t]),
                    tuple(-int(v) for v in sorted(subj_cnt[:, t].tolist(), reverse=True)),
                    -int(homo_cnt[t]),
                    -int(occ_cnt[t]),
                    tuple(-int(v) for v in sorted(subj_homo[:, t].tolist(), reverse=True)),
                    tuple(-int(v) for v in hist_cnt[t, ::-1].tolist()),
                    all_types[t],
                ),
            )
            inv_col = np.empty(n_t_all, dtype=np.int32)
            inv_col[col_order] = np.arange(n_t_all, dtype=np.int32)

            def _iter_sec_raw():
                for sec_i, sec_tasks in tasks_by_sec_sorted:
                    if cached_raw is not None:
                        yield sec_i, sec_tasks, [cached_raw[(sec_i, tpos)] for tpos in range(len(sec_tasks))]
                    else:
                        _, sec = sections[sec_i]
                        _, raws = _compute_sec_raw_niche(sec, sec_orders[sec_i], sec_tasks)
                        yield sec_i, sec_tasks, raws

            # Pass 2: lossless exact gcd-reduced deduplication with Shewchuk math.fsum weights
            use_u64 = (n_t_all <= 8) and (k_max <= 255)
            use_dense_bytes = (not use_u64) and (n_t_all <= 16)
            overflow = False
            umap: Dict[Any, Any] = {}
            is_pooled = (strataBalance == 'pooled')

            for _, sec_tasks, raws in _iter_sec_raw():
                for (_, _, subj_id), raw_u in zip(sec_tasks, raws):
                    if raw_u.shape[0] == 0:
                        continue
                    bi = bucket_of_subj[subj_to_idx[subj_id]]
                    r_ord = _reorder_raw_cols(raw_u, col_order, inv_col)
                    if use_u64:
                        r_i32 = r_ord.astype(np.int32, copy=False)
                        g = np.maximum(np.gcd.reduce(r_i32, axis=1), 1)
                        r_red = (r_i32 // g[:, None]).astype(np.uint8, copy=False)
                        buf = np.zeros((r_red.shape[0], 8), dtype=np.uint8)
                        buf[:, :n_t_all] = r_red
                        packed = np.ascontiguousarray(buf).view('<u8').ravel()
                        u_loc, cnts = np.unique(packed, return_counts=True)
                        if is_pooled:
                            for uk, c in zip(u_loc.tolist(), cnts.tolist()):
                                umap[uk] = umap.get(uk, 0) + c
                        else:
                            for uk, c in zip(u_loc.tolist(), cnts.tolist()):
                                d = umap.get(uk)
                                if d is None:
                                    umap[uk] = {bi: c}
                                else:
                                    d[bi] = d.get(bi, 0) + c
                    elif use_dense_bytes:
                        r_i32 = r_ord.astype(np.int32, copy=False)
                        g = np.maximum(np.gcd.reduce(r_i32, axis=1), 1)
                        r_red = np.ascontiguousarray((r_i32 // g[:, None]), dtype='<i4')
                        u_loc, cnts = np.unique(r_red, axis=0, return_counts=True)
                        if is_pooled:
                            for row, c in zip(u_loc, cnts.tolist()):
                                kb = row.tobytes()
                                umap[kb] = umap.get(kb, 0) + c
                        else:
                            for row, c in zip(u_loc, cnts.tolist()):
                                kb = row.tobytes()
                                d = umap.get(kb)
                                if d is None:
                                    umap[kb] = {bi: c}
                                else:
                                    d[bi] = d.get(bi, 0) + c
                    else:
                        row_keys = _sparse_reduced_row_keys(r_ord)
                        if is_pooled:
                            for kb in row_keys:
                                umap[kb] = umap.get(kb, 0) + 1
                        else:
                            for kb in row_keys:
                                d = umap.get(kb)
                                if d is None:
                                    umap[kb] = {bi: 1}
                                else:
                                    d[bi] = d.get(bi, 0) + 1
                    if len(umap) > cap_total:
                        overflow = True
                        break
                if overflow:
                    break

            if not overflow:
                n_u = len(umap)
                keys_list = list(umap.keys())
                if use_u64:
                    u_arr = np.fromiter(keys_list, dtype='<u8', count=n_u)
                    U_int = u_arr.view(np.uint8).reshape(n_u, 8)[:, :n_t_all].astype(np.float64)
                    rs = U_int.sum(axis=1)
                    U_feat = np.zeros_like(U_int)
                    pos = rs > 0.0
                    if np.any(pos):
                        U_feat[pos] = U_int[pos] / rs[pos, None]
                elif use_dense_bytes:
                    U_int = np.frombuffer(b''.join(keys_list), dtype='<i4').reshape(n_u, n_t_all).astype(np.float64)
                    rs = U_int.sum(axis=1)
                    U_feat = np.zeros_like(U_int)
                    pos = rs > 0.0
                    if np.any(pos):
                        U_feat[pos] = U_int[pos] / rs[pos, None]
                else:
                    U_feat = np.vstack([_decode_sparse_reduced_row(kb, n_t_all) for kb in keys_list])
                if is_pooled:
                    W_feat = np.fromiter((float(umap[k]) for k in keys_list), dtype=np.float64, count=n_u)
                else:
                    W_feat = np.fromiter(
                        (math.fsum(cnt / denom_b[bi] for bi, cnt in umap[k].items()) for k in keys_list),
                        dtype=np.float64,
                        count=n_u,
                    )
                umap.clear()
                lex = np.lexsort(U_feat[:, ::-1].T)
                U_feat = np.ascontiguousarray(U_feat[lex])
                W_feat = np.ascontiguousarray(W_feat[lex])
                clustering_mode = 'exact_weighted'
                subsample_size = total_cells_all
                n_unique_features = int(U_feat.shape[0])
            else:
                # Bounded-memory streaming feature-hash max-heap fallback (e.g.
                # ultra-fine groupby K >= 30 on 900k cells): still preserves exact
                # strataBalance via sample_weight = 1 / m_b without downsampling
                # large subjects to min(n_s) or hashing coordinates/section names.
                umap.clear()
                subj_sigs = [
                    repr((
                        int(n_subj_arr[si]),
                        tuple(sorted(sec_sizes_by_subj[si])),
                        tuple(int(subj_cnt[si, t]) for t in col_order),
                        tuple(int(subj_homo[si, t]) for t in col_order),
                    )).encode('utf-8')
                    for si in range(S)
                ]
                if strataBalance == 'subject':
                    b_sigs = [hashlib.blake2b(s, digest_size=16).digest() for s in subj_sigs]
                elif strataBalance == 'condition':
                    b_members: List[List[bytes]] = [[] for _ in range(n_buckets)]
                    for si in range(S):
                        b_members[bucket_of_subj[si]].append(subj_sigs[si])
                    b_sigs = [
                        hashlib.blake2b(b'|'.join(sorted(ms)), digest_size=16).digest()
                        for ms in b_members
                    ]
                else:
                    b_sigs = [hashlib.blake2b(b'pooled', digest_size=16).digest()]
                prefixes = [f'{int(random_seed)}:'.encode('utf-8') + bs + b':' for bs in b_sigs]
                m_target = [min(int(n_bucket_arr[bi]), cap_b[bi]) for bi in range(n_buckets)]
                keep_all_b = [int(n_bucket_arr[bi]) <= cap_b[bi] for bi in range(n_buckets)]
                heaps: List[List[Tuple[_InvKey, bytes]]] = [[] for _ in range(n_buckets)]
                kept_direct: List[Dict[bytes, int]] = [{} for _ in range(n_buckets)]
                occ_cnts: List[Dict[bytes, int]] = [{} for _ in range(n_buckets)]

                for _, sec_tasks, raws in _iter_sec_raw():
                    for (_, _, subj_id), raw_u in zip(sec_tasks, raws):
                        if raw_u.shape[0] == 0:
                            continue
                        bi = bucket_of_subj[subj_to_idx[subj_id]]
                        mb = m_target[bi]
                        if mb <= 0:
                            continue
                        r_ord = _reorder_raw_cols(raw_u, col_order, inv_col)
                        if sp.issparse(r_ord):
                            rkeys = _sparse_reduced_row_keys(r_ord)
                        else:
                            r_i32 = r_ord.astype(np.int32, copy=False)
                            g = np.maximum(np.gcd.reduce(r_i32, axis=1), 1)
                            r_red = np.ascontiguousarray((r_i32 // g[:, None]), dtype='<i4')
                            rkeys = [r_red[i].tobytes() for i in range(r_red.shape[0])]
                        if keep_all_b[bi]:
                            kd = kept_direct[bi]
                            for kb in rkeys:
                                kd[kb] = kd.get(kb, 0) + 1
                        else:
                            hp = heaps[bi]
                            oc = occ_cnts[bi]
                            pf = prefixes[bi]
                            for kb in rkeys:
                                o_val = oc.get(kb, 0)
                                oc[kb] = o_val + 1
                                _heap_push_key(hp, mb, pf, kb, o_val)

                merged_w: Dict[bytes, List[float]] = {}
                total_kept = 0
                for bi in range(n_buckets):
                    mb = m_target[bi]
                    if mb <= 0:
                        continue
                    w_unit = 1.0 if is_pooled else (1.0 / float(mb))
                    if keep_all_b[bi]:
                        for kb, cnt in kept_direct[bi].items():
                            merged_w.setdefault(kb, []).append(cnt * w_unit)
                            total_kept += cnt
                    else:
                        local_c: Dict[bytes, int] = {}
                        for _, kb in heaps[bi]:
                            local_c[kb] = local_c.get(kb, 0) + 1
                        for kb, cnt in local_c.items():
                            merged_w.setdefault(kb, []).append(cnt * w_unit)
                            total_kept += cnt
                heaps.clear()
                kept_direct.clear()
                occ_cnts.clear()
                keys_list = list(merged_w.keys())
                if n_t_all <= 16:
                    U_int = np.frombuffer(b''.join(keys_list), dtype='<i4').reshape(len(keys_list), n_t_all).astype(np.float64)
                    rs = U_int.sum(axis=1)
                    U_feat = np.zeros_like(U_int)
                    pos = rs > 0.0
                    if np.any(pos):
                        U_feat[pos] = U_int[pos] / rs[pos, None]
                else:
                    U_feat = np.vstack([_decode_sparse_reduced_row(kb, n_t_all) for kb in keys_list])
                W_feat = np.fromiter(
                    (math.fsum(merged_w[k]) for k in keys_list),
                    dtype=np.float64,
                    count=len(keys_list),
                )
                lex = np.lexsort(U_feat[:, ::-1].T)
                U_feat = np.ascontiguousarray(U_feat[lex])
                W_feat = np.ascontiguousarray(W_feat[lex])
                clustering_mode = 'subsampled_weighted'
                subsample_size = int(total_kept)
                n_unique_features = int(U_feat.shape[0])

            n_distinct = int(np.unique(np.round(U_feat, 12), axis=0).shape[0])
            k_fit = min(int(nStrata), n_distinct)
            if k_fit < int(nStrata):
                warnings.warn(
                    f"compareLARISCounts: requested nStrata={nStrata}, but the clustering "
                    f"input has only {n_distinct} distinct feature vector(s); fitting "
                    f"k={k_fit} strata instead.",
                    UserWarning,
                    stacklevel=3,
                )
            if k_fit <= 1:
                all_stratum_names = ['0']
                for sec_i, sec_tasks in tasks_by_sec_sorted:
                    for tpos, (_, idx_arr, _) in enumerate(sec_tasks):
                        unit_raw_codes[(sec_i, tpos)] = np.zeros(idx_arr.size, dtype=np.int64)
            else:
                km = KMeans(
                    n_clusters=k_fit,
                    algorithm='lloyd',
                    n_init=100,
                    random_state=int(random_seed),
                )
                km.fit(U_feat, sample_weight=W_feat)
                raw_c = np.asarray(km.cluster_centers_, dtype=np.float64)
                c_order = sorted(
                    range(k_fit),
                    key=lambda r: tuple(np.round(raw_c[r], 12).tolist()),
                )
                centroids_out = raw_c[c_order]
                all_stratum_names = [str(i) for i in range(k_fit)]
                for sec_i, sec_tasks, raws in _iter_sec_raw():
                    for tpos, raw_u in enumerate(raws):
                        r_ord = _reorder_raw_cols(raw_u, col_order, inv_col)
                        unit_raw_codes[(sec_i, tpos)] = _assign_raw_niche_centroids(r_ord, centroids_out)
                if cached_raw is not None:
                    cached_raw.clear()
        else:
            # Continuous use_rep features (strataMode='transcriptomic' or
            # strataMode='niche' with groupby=None): NEVER permute embedding columns.
            keep_feat_cache = (total_cells_all <= 150_000) and (total_cells_all <= cap_total)
            cached_feats: Optional[Dict[Tuple[int, int], np.ndarray]] = {} if keep_feat_cache else None
            is_pooled = (strataBalance == 'pooled')

            if total_cells_all <= cap_total:
                feat_blocks: List[np.ndarray] = []
                b_blocks: List[np.ndarray] = []
                for sec_i, sec_tasks in tasks_by_sec_sorted:
                    sid, sec = sections[sec_i]
                    u_feats = _compute_unit_features(sec, sid, sec_orders[sec_i], sec_tasks)
                    for tpos, ((_, _, subj_id), F_u) in enumerate(zip(sec_tasks, u_feats)):
                        F_c = np.ascontiguousarray(np.where(F_u == 0.0, 0.0, F_u), dtype=np.float64)
                        if cached_feats is not None:
                            cached_feats[(sec_i, tpos)] = F_c
                        if F_c.shape[0] > 0:
                            feat_blocks.append(F_c)
                            b_blocks.append(
                                np.full(F_c.shape[0], bucket_of_subj[subj_to_idx[subj_id]], dtype=np.int64)
                            )
                F_all = np.vstack(feat_blocks)
                B_all = np.concatenate(b_blocks)
                d_emb = F_all.shape[1]
                if d_emb == 0:
                    U_feat = np.empty((1, 0), dtype=np.float64)
                    W_feat = np.array([float(F_all.shape[0])], dtype=np.float64)
                else:
                    U_feat, inv = np.unique(F_all, axis=0, return_inverse=True)
                    inv = np.asarray(inv, dtype=np.int64).ravel()
                    n_u = U_feat.shape[0]
                    if is_pooled:
                        W_feat = np.bincount(inv, minlength=n_u).astype(np.float64)
                    else:
                        cnt_bm = np.zeros((n_buckets, n_u), dtype=np.int64)
                        for bi in range(n_buckets):
                            bm = B_all == bi
                            if np.any(bm):
                                cnt_bm[bi] = np.bincount(inv[bm], minlength=n_u)
                        W_feat = np.fromiter(
                            (
                                math.fsum(
                                    cnt_bm[bi, ui] / denom_b[bi]
                                    for bi in range(n_buckets)
                                    if cnt_bm[bi, ui] > 0
                                )
                                for ui in range(n_u)
                            ),
                            dtype=np.float64,
                            count=n_u,
                        )
                del F_all, B_all
                clustering_mode = 'exact_weighted'
                subsample_size = total_cells_all
                n_unique_features = int(U_feat.shape[0])
            else:
                # Bounded-memory streaming feature-hash max-heap fallback for > cap_total cells.
                # Shared seed prefix avoids an extra full-cohort k-NN build pass, keeps float
                # column sums out of the hash prefix (strictly 0-ULP frame-invariant together
                # with _uniform_noself_continuous_mean), and preserves consistent-hashing drop-1
                # stability in transcriptomic mode (when a non-sampled cell is dropped its own
                # removal does not redraw the bucket; in niche mode adjacent cells' neighbour
                # sets shift). Duplicated subjects produce identical keys across buckets
                # without bias; per-bucket occurrence counters keep exact within-bucket
                # duplicates order-free.
                prefix = f'{int(random_seed)}:'.encode('utf-8')
                m_target = [min(int(n_bucket_arr[bi]), cap_b[bi]) for bi in range(n_buckets)]
                keep_all_b = [int(n_bucket_arr[bi]) <= cap_b[bi] for bi in range(n_buckets)]
                heaps_c: List[List[Tuple[_InvKey, bytes]]] = [[] for _ in range(n_buckets)]
                kept_direct_c: List[Dict[bytes, int]] = [{} for _ in range(n_buckets)]
                occ_cnts_c: List[Dict[bytes, int]] = [{} for _ in range(n_buckets)]
                d_emb = 0
                saw_d = False

                for sec_i, sec_tasks in tasks_by_sec_sorted:
                    sid, sec = sections[sec_i]
                    u_feats = _compute_unit_features(sec, sid, sec_orders[sec_i], sec_tasks)
                    for (_, _, subj_id), F_u in zip(sec_tasks, u_feats):
                        if not saw_d:
                            d_emb = int(F_u.shape[1])
                            saw_d = True
                        if d_emb == 0 or F_u.shape[0] == 0:
                            continue
                        bi = bucket_of_subj[subj_to_idx[subj_id]]
                        mb = m_target[bi]
                        if mb <= 0:
                            continue
                        F_le = np.ascontiguousarray(np.where(F_u == 0.0, 0.0, F_u), dtype='<f8')
                        if keep_all_b[bi]:
                            kd = kept_direct_c[bi]
                            for i in range(F_le.shape[0]):
                                kb = F_le[i].tobytes()
                                kd[kb] = kd.get(kb, 0) + 1
                        else:
                            hp = heaps_c[bi]
                            oc = occ_cnts_c[bi]
                            for i in range(F_le.shape[0]):
                                kb = F_le[i].tobytes()
                                o_val = oc.get(kb, 0)
                                oc[kb] = o_val + 1
                                _heap_push_key(hp, mb, prefix, kb, o_val)

                if d_emb == 0:
                    U_feat = np.empty((1, 0), dtype=np.float64)
                    W_feat = np.array([float(total_cells_all)], dtype=np.float64)
                    clustering_mode = 'exact_weighted'
                    subsample_size = total_cells_all
                    n_unique_features = 1
                else:
                    merged_wc: Dict[bytes, List[float]] = {}
                    total_kept = 0
                    for bi in range(n_buckets):
                        mb = m_target[bi]
                        if mb <= 0:
                            continue
                        w_unit = 1.0 if is_pooled else (1.0 / float(mb))
                        if keep_all_b[bi]:
                            for kb, cnt in kept_direct_c[bi].items():
                                merged_wc.setdefault(kb, []).append(cnt * w_unit)
                                total_kept += cnt
                        else:
                            local_c = {}
                            for _, kb in heaps_c[bi]:
                                local_c[kb] = local_c.get(kb, 0) + 1
                            for kb, cnt in local_c.items():
                                merged_wc.setdefault(kb, []).append(cnt * w_unit)
                                total_kept += cnt
                    heaps_c.clear()
                    kept_direct_c.clear()
                    occ_cnts_c.clear()
                    keys_list = list(merged_wc.keys())
                    U_feat = np.frombuffer(b''.join(keys_list), dtype='<f8').reshape(len(keys_list), d_emb).astype(np.float64, copy=True)
                    W_feat = np.fromiter(
                        (math.fsum(merged_wc[k]) for k in keys_list),
                        dtype=np.float64,
                        count=len(keys_list),
                    )
                    lex = np.lexsort(U_feat[:, ::-1].T)
                    U_feat = np.ascontiguousarray(U_feat[lex])
                    W_feat = np.ascontiguousarray(W_feat[lex])
                    clustering_mode = 'subsampled_weighted'
                    subsample_size = int(total_kept)
                    n_unique_features = int(U_feat.shape[0])

            n_distinct = 1 if U_feat.shape[1] == 0 else int(np.unique(np.round(U_feat, 12), axis=0).shape[0])
            k_fit = min(int(nStrata), n_distinct)
            if k_fit < int(nStrata):
                warnings.warn(
                    f"compareLARISCounts: requested nStrata={nStrata}, but the clustering "
                    f"input has only {n_distinct} distinct feature vector(s); fitting "
                    f"k={k_fit} strata instead.",
                    UserWarning,
                    stacklevel=3,
                )
            if k_fit <= 1:
                all_stratum_names = ['0']
                for sec_i, sec_tasks in tasks_by_sec_sorted:
                    for tpos, (_, idx_arr, _) in enumerate(sec_tasks):
                        unit_raw_codes[(sec_i, tpos)] = np.zeros(idx_arr.size, dtype=np.int64)
            else:
                km = KMeans(
                    n_clusters=k_fit,
                    algorithm='lloyd',
                    n_init=100,
                    random_state=int(random_seed),
                )
                km.fit(U_feat, sample_weight=W_feat)
                raw_c = np.asarray(km.cluster_centers_, dtype=np.float64)
                c_order = sorted(
                    range(k_fit),
                    key=lambda r: tuple(np.round(raw_c[r], 12).tolist()),
                )
                centroids_out = raw_c[c_order]
                all_stratum_names = [str(i) for i in range(k_fit)]
                for sec_i, sec_tasks in tasks_by_sec_sorted:
                    sid, sec = sections[sec_i]
                    if cached_feats is not None:
                        u_feats = [cached_feats.pop((sec_i, tpos)) for tpos in range(len(sec_tasks))]
                    else:
                        u_feats = _compute_unit_features(sec, sid, sec_orders[sec_i], sec_tasks)
                    for tpos, F_u in enumerate(u_feats):
                        unit_raw_codes[(sec_i, tpos)] = _assign_nearest_centroids(F_u, centroids_out)

    # --- Count per-(subject, stratum) cells & prune to common support ---
    M_all = len(all_stratum_names)
    ncells_sm = np.zeros((S, M_all), dtype=np.int64)
    total_cells_s = np.zeros(S, dtype=np.int64)
    for sec_i, sec_tasks in tasks_by_sec_sorted:
        for tpos, (_, idx_arr, subj_id) in enumerate(sec_tasks):
            si = subj_to_idx[subj_id]
            total_cells_s[si] += int(idx_arr.size)
            c = unit_raw_codes[(sec_i, tpos)]
            ok = c >= 0
            if np.any(ok):
                ncells_sm[si] += np.bincount(c[ok], minlength=M_all)

    keep_m = np.all(ncells_sm >= int(minCellsPerStratum), axis=0) if M_all > 0 else np.zeros(0, bool)
    keep_idx = np.flatnonzero(keep_m)
    drop_idx = np.flatnonzero(~keep_m)
    if keep_idx.size == 0:
        min_per_m = (
            {all_stratum_names[m]: int(ncells_sm[:, m].min()) for m in range(M_all)}
            if M_all > 0 else {}
        )
        raise ValueError(
            f"compareLARISCounts (estimand='matched'): 0 of {M_all} strata have "
            f">= {minCellsPerStratum} cells in every subject (min per stratum: "
            f"{min_per_m}). Lower minCellsPerStratum or nStrata, or supply coarser strataKey."
        )

    remap = np.full(M_all, -1, dtype=np.int64)
    remap[keep_idx] = np.arange(keep_idx.size, dtype=np.int64)
    retained_names = [all_stratum_names[m] for m in keep_idx.tolist()]
    dropped_names = [all_stratum_names[m] for m in drop_idx.tolist()]
    if drop_idx.size > 0:
        tot_assigned = int(ncells_sm.sum())
        kept_assigned = int(ncells_sm[:, keep_idx].sum())
        drop_cell_frac = (
            float(tot_assigned - kept_assigned) / float(tot_assigned)
            if tot_assigned > 0 else 0.0
        )
        drop_strat_frac = float(drop_idx.size) / float(M_all) if M_all > 0 else 0.0
        if drop_cell_frac > 0.20 or drop_strat_frac > 0.20:
            warnings.warn(
                f"compareLARISCounts (estimand='matched'): cohort-wide common-support "
                f"pruning dropped {drop_idx.size}/{M_all} strata "
                f"({100.0 * drop_cell_frac:.1f}% of assigned cells) absent or below "
                f"minCellsPerStratum={minCellsPerStratum} in at least one subject. "
                f"In multi-condition cohorts, common support is computed across ALL "
                f"subjects simultaneously; see .attrs['m_support_summary'].",
                UserWarning,
                stacklevel=3,
            )

    unit_strata: Dict[Tuple[int, int], np.ndarray] = {}
    for key, c in unit_raw_codes.items():
        out_c = np.full(c.size, -1, dtype=np.int64)
        ok = c >= 0
        if np.any(ok):
            out_c[ok] = remap[c[ok]]
        unit_strata[key] = out_c

    # --- Optional cell-type purity check (warn ONLY in opt-in transcriptomic mode!) ---
    purity_by_stratum: Optional[Dict[str, float]] = None
    median_purity: Optional[float] = None
    if groupby is not None and all_types is not None and n_t_all > 0:
        ct_counts = np.zeros((keep_idx.size, n_t_all), dtype=np.int64)
        for sec_i, sec_tasks in tasks_by_sec_sorted:
            _, sec = sections[sec_i]
            tc_sec = _get_type_codes_sec(sec, sec_orders[sec_i])
            assert tc_sec is not None
            for tpos, (_, idx_arr, _) in enumerate(sec_tasks):
                sc = unit_strata[(sec_i, tpos)]
                tc_u = tc_sec[idx_arr]
                ok = (sc >= 0) & (tc_u >= 0)
                if np.any(ok):
                    np.add.at(ct_counts, (sc[ok], tc_u[ok]), 1)
        rs_ct = ct_counts.sum(axis=1)
        purs = np.where(rs_ct > 0, ct_counts.max(axis=1) / np.maximum(rs_ct, 1), np.nan)
        purity_by_stratum = {nm: float(v) for nm, v in zip(retained_names, purs)}
        fin_p = purs[np.isfinite(purs)]
        if fin_p.size > 0:
            median_purity = float(np.median(fin_p))
            if (
                strataKey is None
                and strataGraph in ('restricted', 'rebuilt')
                and median_purity > _PURITY_WARN_THRESHOLD
            ):
                if strataMode == 'transcriptomic':
                    warnings.warn(
                        f"compareLARISCounts (strataMode='transcriptomic', "
                        f"strataGraph={strataGraph!r}): median top cell-type purity "
                        f"across retained strata is {median_purity:.2f} (> {_PURITY_WARN_THRESHOLD:.2f}). "
                        f"Single-cell transcriptomic clusters are largely monotypic, so "
                        f"within-stratum graphs exclude cross-type paracrine edges. "
                        f"Prefer default strataMode='niche' (spatial cellular neighbourhoods) "
                        f"or a spatial strataKey.",
                        UserWarning,
                        stacklevel=3,
                    )
                else:
                    warnings.warn(
                        f"compareLARISCounts (strataMode='niche', "
                        f"strataGraph={strataGraph!r}): median top cell-type purity "
                        f"across retained strata is {median_purity:.2f} (> {_PURITY_WARN_THRESHOLD:.2f}). "
                        f"Tissue niches are strongly segregated into monotypic domains, so "
                        f"within-stratum graphs focus on intra-domain edges and exclude "
                        f"cross-domain boundary pairs. Consider coarser nStrata, a spatial "
                        f"strataKey, or strataGraph='full_section' if cross-domain border "
                        f"signaling is of interest.",
                        UserWarning,
                        stacklevel=3,
                    )

    ret_counts_sm = ncells_sm[:, keep_idx]
    ret_cells_s = ret_counts_sm.sum(axis=1)
    support_summary: Dict[str, Any] = {
        'source': source_desc,
        'strata_key': strataKey,
        'strata_mode': strataMode if strataKey is None else None,
        'niche_kernel': 'uniform_no_self' if (strataKey is None and strataMode == 'niche') else None,
        'strata_balance': strataBalance if strataKey is None else None,
        'strata_graph': strataGraph,
        'strata_weights': None,  # filled by caller
        'random_seed': int(random_seed),
        'clustering_mode': clustering_mode,
        'subsample_size': subsample_size,
        'n_unique_features': n_unique_features,
        'min_cells_per_stratum': int(minCellsPerStratum),
        'n_strata_total': int(M_all),
        'n_strata_retained': int(keep_idx.size),
        'retained_strata': retained_names,
        'dropped_strata': dropped_names,
        'cells_total_by_subject': {s: int(total_cells_s[i]) for i, s in enumerate(subjects)},
        'cells_retained_by_subject': {s: int(ret_cells_s[i]) for i, s in enumerate(subjects)},
        'cell_share_retained_by_subject': {
            s: float(ret_cells_s[i] / max(total_cells_s[i], 1))
            for i, s in enumerate(subjects)
        },
        'median_stratum_purity': median_purity,
        'stratum_purity': purity_by_stratum,
    }
    return unit_strata, retained_names, support_summary


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compareLARISCounts(
    data: Union[ad.AnnData, Mapping[str, ad.AnnData], Sequence[ad.AnnData]],
    lr_df: pd.DataFrame,
    conditionKey: Optional[str] = None,
    referenceCondition: Optional[str] = None,
    sampleKey: Optional[str] = None,
    subjectKey: Optional[str] = None,
    conditionMap: Optional[Mapping[str, str]] = None,
    sampleToSubject: Optional[Mapping[str, str]] = None,
    covariates: Optional[Sequence[str]] = None,
    contrast: Optional[Union[str, np.ndarray]] = None,
    groupby: Optional[str] = None,
    level: str = 'both',
    estimand: str = 'total',
    layer: Optional[str] = None,
    use_raw: bool = False,
    librarySize: Optional[Union[str, np.ndarray]] = None,
    normFactors: Union[str, Mapping, pd.Series, pd.DataFrame, np.ndarray] = 'rTMM',
    species: Optional[str] = 'auto',
    checkIntegers: bool = True,
    use_rep_spatial: str = 'X_spatial',
    number_nearest_neighbors: int = 20,
    sigma: Union[float, str] = 'adaptive',
    regionKey: Optional[str] = None,
    regionWeights: str = 'full_slide',
    includeSelfPairs: bool = False,
    divisorMode: str = 'adaptive',
    memoryBudgetMB: float = 256.0,
    # State-matched M parameters (active when estimand in {'matched', 'both'})
    strataKey: Optional[str] = None,
    strataMode: str = 'niche',
    use_rep: Optional[str] = None,
    nStrata: int = 10,
    strataBalance: str = 'subject',
    strataGraph: str = 'restricted',
    minCellsPerStratum: int = 10,
    strataWeights: str = 'pooled_exposure',
    random_seed: int = 0,
    # Filtering, QL-NB engine & multiplicity
    minExpectedEffectiveCount: float = 1.0,
    abundanceTrend: bool = True,
    variancePrior: Optional[str] = None,
    robust: bool = False,
    winsorTailP: Tuple[float, float] = (0.05, 0.10),
    poissonBound: bool = True,
    dispInterval: Tuple[float, float] = (0.0, 4.0),
    dispTol: float = 1e-5,
    minDispRowSum: float = 5.0,
    priorCount: float = 0.125,
    fdrScope: str = 'global',
    fdrLevel: float = 0.05,
    fdrMethod: str = 'fdr_bh',
    screen: str = 'simes',
    universe: Optional[Sequence[str]] = None,
    returnEffectiveCounts: bool = False,
) -> Union[Tuple[pd.DataFrame, pd.DataFrame], BothComparisons]:
    """
    Differential ligand-receptor testing on raw spatial counts via QL-NB GLM.

    Computes exact quadratic spatial co-expression counts ``N_{g,s}`` and
    multinomial exposures ``E_{A,B,s}`` on the diffusion kernel
    ``G_s = W_s^T W_s`` (omitting ``diag(G_s)`` by default via
    ``includeSelfPairs=False`` for strictly intercellular pairs ``i != j``),
    applies non-LR TMM composition normalisation (excluding both ``lr_df`` and
    under ``species='auto'`` the matched shipped LR database), divides by the
    analytic Poisson quadratic variance-to-mean ratio ``d_{g,s}`` (doubled for
    homotypic ``L = R, A = B``), filters with the label-blind pooled Bourgon
    rule ``mu_hat_g * min_s E_tilde_{g,s} >= minExpectedEffectiveCount``, and
    tests with a quasi-likelihood negative binomial deviance F-test using a
    6-component constant-mean-precision conjugate Inverse-chi2 mixture prior by
    default (``variancePrior='mixture'``, ``d0 in {1, 3, 9, 27, 81, inf}``,
    Jeffreys ``Dirichlet(0.5)`` smoothing scaled by effective sample size
    ``G_eff = min(G_eff_graph, G_eff_resid)``, and exact log-space mixture-F
    posterior predictive P-values). Exact ``edgeR 4.0.16`` (``legacy=TRUE``)
    variance priors remain available via ``variancePrior='limma'``
    (``limma::fitFDist``) and ``variancePrior='limma_robust'`` / ``robust=True``
    (``limma 3.58.1::fitFDistRobustly`` with pure-NumPy Cleveland ``clowess``).
    All modes use an abundance trend on
    ``A_g = log2(mu_hat_g * mean_s E_tilde_{g,s})`` and ``poisson.bound=True``.
    In default ``'mixture'`` mode (LARIS's own validated test, not ``edgeR``'s
    single-prior QL F), component prior df are capped conjugately at
    ``max(G_eff - 1, 0) * (S - p)`` (``df_total <= G_eff * (S - p)``); in
    ``'limma'`` / ``'limma_robust'`` modes, ``df.total`` is capped at
    ``G_tested * (S - p)``. ``pvalue_unmoderated`` is always returned beside
    ``pvalue``, and ``signed_z`` is the common-scale signed standard normal
    score ``sign(log2fc_shrunk) * Phi^{-1}(1 - pvalue / 2)``.

    Parameters
    ----------
    data : AnnData, dict[str, AnnData], or sequence of AnnData
        Spatial transcriptomics count object(s) containing raw non-negative
        integer counts (in ``.X``, ``.layers[layer]``, or ``.raw.X``) and
        spatial coordinates in ``.obsm[use_rep_spatial]``.
    lr_df : pd.DataFrame
        Ligand-receptor database with columns ``'ligand'`` and ``'receptor'``.
        Output ``interaction_name`` is always ``'ligand::receptor'`` (matching
        :func:`prepareLRInteraction`, guaranteeing unique row keys for
        stagewise screening and :func:`combineComparisons`). If ``lr_df``
        carries an ``'interaction_name'`` column (e.g. shared CellChat complex
        names), it is preserved in ``complex_name`` when any entry differs from
        ``'ligand::receptor'``. Every gene named in ``lr_df`` (before any
        ``universe`` or pair-matching filter) is excluded from the TMM non-LR
        reference.
    conditionKey : str, optional
        Column in ``.obs`` naming experimental condition (alternative to
        ``conditionMap``).
    referenceCondition : str
        Reference (baseline) condition level.
    sampleKey : str, optional
        Column in ``.obs`` identifying physical sections / capture areas.
        Spatial graphs ``W_k`` are always constructed strictly within each
        physical section (block-diagonal across technical-replicate slices).
        Required when ``data`` is a single concatenated ``AnnData``.
    subjectKey : str, optional
        Column in ``.obs`` identifying independent biological replicates
        (or lesion/unit IDs). When omitted (and ``sampleToSubject`` is None),
        each section is treated as its own subject with a warning.
    conditionMap : dict[str, str], optional
        Mapping ``sample_id -> condition`` (or ``subject_id -> condition``).
    sampleToSubject : dict[str, str], optional
        Mapping ``sample_id -> subject_id`` for dict/sequence input.
    covariates : sequence of str, optional
        Subject-level blocking/nuisance column(s) in ``.obs`` (e.g.
        ``['slide']`` for ``~ 1 + condition + slide``). Columns with
        ``category``, ``object``, string, or ``bool`` dtype are encoded as
        categorical factors (even when category labels are integers); floating
        columns are treated as continuous; plain integer columns are treated as
        continuous with a warning (cast discrete batch codes to ``category`` or
        ``str``).
    contrast : str or np.ndarray, optional
        Specific condition name, design column name, contrast vector ``(p,)``,
        or contrast matrix ``(p, q)``. Default None tests every non-reference
        condition against ``referenceCondition``.
    groupby : str, optional
        Cell-type column in ``.obs`` for sender-receiver triple testing. When
        None, only untyped LR-level counts are tested (``level='lr'``).
    level : {'both', 'lr', 'triple'}, default='both'
        Granularity to test. Forced to ``'lr'`` when ``groupby is None``.
    estimand : {'total', 'matched', 'both'}, default='total'
        ``'total'`` tests total effective signaling rate ``U`` (includes
        micro-environment composition differences). ``'matched'`` tests the
        count-based post-stratified state-matched signaling rate ``M`` across
        common-support spatial niches/states using moment-matched harmonic
        effective exposure ``E_eff``. ``'both'`` runs both estimands in a
        single pass and returns a frozen, non-iterable :class:`BothComparisons`
        exposing ``.total`` / ``.matched`` (and backwards-compatible mapping
        lookup ``['total']`` / ``['matched']``, ``.keys()``, ``.values()``,
        ``.items()``, ``.get()``; pass ``res.total[0], res.matched[0]`` to
        :func:`combineComparisons`).
    layer : str, optional
        Layer holding raw integer counts (mutually exclusive with ``use_raw``).
    use_raw : bool, default=False
        Read raw integer counts from ``adata.raw.X``.
    librarySize : str or np.ndarray, optional
        Cell-level total counts ``s_i``. Default None sums *all* features in
        the count matrix (or the shared gene intersection, with a warning, when
        input sections have differing gene panels) before subsetting to LR
        genes. Drop blank/negative control probes beforehand if they should not
        enter ``s_i``.
    normFactors : {'rTMM', 'TMM', 'none'}, dict, pd.Series, pd.DataFrame, or np.ndarray, default='rTMM'
        Composition normalisation factors ``f_{s,t}`` (geometric mean 1.0).

        - ``'rTMM'`` (default): All-pairs robust housekeeping redescending
          M-estimator building on the all-pairs GMPR structure (Chen et al.
          2018, *PeerJ* 6:e4600: geometric mean of pairwise sample ratios,
          eliminating single-reference choice and tie dependence). Replaces the
          pairwise median with a total-variance precision-weighted Tukey
          biweight (``c_loc = 3.5``) initialised at the antisymmetric
          Half-Sample Mode with biological variance ``sig_bio^2`` added to
          multinomial Poisson variance ``v_pois = (L - x)/(L * x * ln(2)^2)``,
          plus label-blind one-sided excess-variance housekeeping weights
          (``S >= 4``, 3 IRLS passes). Uses exact all-pairs Hodge consensus for
          ``S <= 24`` and an ``O(S * G)`` scale-/order-/automorphism-invariant
          cohort median-profile M-estimator for ``S > 24``. Zero counts in
          either sample of a pair are excluded from that pairwise ratio (same
          zero handling as TMM and GMPR). Limits: unstable starting around 30%
          of reference genes shifted one way 2-fold, breaks down near 40% like
          other normalisers, slightly more biased than ``'TMM'`` in sparse
          depth-confounded pseudobulks, and 1.5-fold shifts are hardly
          corrected by any method.
        - ``'TMM'``: exact Robinson-Oshlack TMM (matching
          ``edgeR::calcNormFactors(method='TMM')``; note that symmetric 30%
          rank-trimming incurs residual bias under large one-sided non-LR
          programme shifts with biological variance, e.g. ``-0.37`` log2 at
          reference SD ``0.25`` with 20% of genes tripled).

        Applied on non-LR pseudobulk counts against total library sizes
        ``sum(s_i)`` per subject, per cell type (for ``U`` triples), per
        retained stratum (for ``M`` LR), and per ``(type, retained stratum)``
        (for ``M`` triples), using *only* cells inside retained strata for
        ``M``. If *any* subject has ``< 20`` cells, ``< 10,000`` non-LR counts,
        or ``< 30`` jointly positive non-LR genes in a group, the *entire*
        group falls back with a ``UserWarning`` and affected rows are flagged
        with ``norm_fallback=True``: ``U`` cell types take the equal-weight
        coordinate-wise median of log factors across qualifying types when
        ``>= 3`` types qualify, else ``1.0`` (never library-weighted average or
        raw all-cell ``f_subj``); ``M`` strata fall back to stratum
        post-stratified factors across retained strata (or ``1.0``); ``M``
        ``(type, stratum)`` groups pool own-type strata first
        (``type_post_stratified``), then fall back to the ``>= 3`` equal-weight
        median (or ``1.0``). If the panel has ``< 30`` non-LR genes, falls back
        to ``1.0`` with a warning (the cliff sits at 30-gene panels). When
        passed as a ``pd.Series`` or ``pd.DataFrame`` (rows = subjects,
        columns = types), entries are aligned strictly by label, never by
        position; 1D/2D ``np.ndarray`` follows lexicographic
        ``sorted(subjects)`` / ``sorted(types)``.
    species : {'auto', 'human', 'mouse'} or None, default='auto'
        Shipped LR database excluded from the non-LR reference pool in
        addition to all genes named in ``lr_df``, so pre-filtering ``lr_df`` to
        measured pairs (or testing a single pathway) never leaks unpaired LR
        database genes into composition normalisation. ``'auto'`` matches exact
        symbol casing first (requiring ``>= 3`` overlaps and ``>= 2x``
        dominance over the other species; silent with no extra exclusion on
        synthetic gene names, loud warning on mixed-species or non-standard
        casing). Argument matching is case-insensitive (e.g. ``'Auto'`` /
        ``'Mouse'``). Pass ``None`` to exclude only genes named in ``lr_df``.
        Recorded in ``.attrs``.
    checkIntegers : bool, default=True
        Require non-negative integer values (``max|X - round(X)| <= 1e-6``).
    use_rep_spatial : str, default='X_spatial'
        Key in ``.obsm`` containing 2D/3D spatial coordinates.
    number_nearest_neighbors : int, default=20
        Target number of nearest neighbours (including self) for ``W_k``.
        Equidistant distance ties at the ``k``-th place (within relative
        tolerance ``1e-7``) are kept or dropped whole as one shell so ``W_k``
        is strictly invariant under all rigid motions ``E(d)``: on exact
        hexagonal lattices ``k=20`` yields 19 neighbours with self (18 without;
        rings without self close at ``k in {6, 12, 18, 30, 36}``); on exact
        square lattices ``k=20`` yields 21 with self (20 without; rings without
        self close at ``k in {4, 8, 12, 20, 24}``). ``.attrs['n_tied_shell_spots']``
        counts spots with a tied shell in the ``U`` kernels.
    sigma : float or 'adaptive', default='adaptive'
        Exponential kernel bandwidth (``exp(-d / sigma)``); ``'adaptive'``
        uses half the mean k-NN edge distance within each physical section.
    regionKey : str, optional
        Column in ``.obs`` identifying annotated regions/lesions (or a boolean
        mask of retained core spots) embedded in larger slides. With
        ``regionWeights='full_slide'``, ``W_k`` is built on *all* cells in the
        physical section (including unannotated ``NaN``/``False`` background
        cells) before summing over region spots ``u in R``; marginal rates
        ``r_L, r_R`` then weight cells by column sums ``w_j = (W_{k,R}^T 1)_j``.
        With ``regionWeights='within_region'``, ``W_{k,R}`` is built strictly
        on the cells inside region ``R`` (zero external diffusion).
    regionWeights : {'full_slide', 'within_region'}, default='full_slide'
        How ``W`` handles boundaries when ``regionKey`` is supplied.
    includeSelfPairs : bool, default=False
        Whether to retain same-cell / same-spot diagonal pairs (``i == j``) in
        ``G = W^T W``. Defaults to ``False`` (exact Hoeffding U-statistic on
        distinct pairs ``i != j``), which measures strictly intercellular
        signaling, prevents diagonal-share (``p_diag``) Simpson's paradox on
        column-restricted strata (where narrowing/fragmenting a stratum shifts
        ``p_diag`` and creates spurious drops on mutually exclusive paracrine
        pairs), yields exact TMM invariance for ``A == B``, and leaves
        cross-type triples (``A != B``) unchanged. Set to ``True`` to include
        same-spot co-expression (e.g. coarse 55 um multi-cell Visium spots
        matching the V-statistic ``W^T W`` definition).
    divisorMode : {'adaptive', 'uniform'}, default='adaptive'
        How the Poisson variance-to-mean effective-count divisor ``d_{g,s}`` is
        computed. ``'adaptive'`` (default) scales the two linear-in-depth
        variance terms by label-blind subject-pooled exact unbiased pairwise
        spatial concentration factors ``(kappa_1, kappa_2)`` accumulated in the
        same memory-bounded ``G = W^T W`` streaming pass via exact
        ``V_i^2 - U_i = (sum_j G^*_{ij} C_j)^2 - sum_j (G^*_{ij})^2 C_j``
        (strictly non-negative on integer counts, exact factorial self-terms for
        homotypic ``L == R, A == B`` under ``includeSelfPairs=True``),
        normalised by the exact per-subject Poisson factorial baseline
        ``(S_{R,s} - m_sub) / sum_sB_s`` (so true DE, complete KO, high
        biological dispersion, sequencing-depth ratios, and normalisation
        factors cancel identically) and shrunk toward ``1.0`` with prior
        pseudo-count ``tau = 10``. Stays close to exact ``Var(N) / E[N]`` on
        confined stripes, one-confined / one-ubiquitous pairs, salt-and-pepper,
        sharp disjoint borders, and homotypic pairs while preserving exact
        per-subject depth scaling ``a_s, b_s`` and ``M(1 stratum) == U``.
        Notes: runs ``~1.0-1.2x`` uniform time on small cohorts, ``~1.2-1.9x``
        whole-run wall time on large tissues (e.g. 900k-cell colitis Fig. 5:
        312 s -> 593 s single-session; ``~2.1-2.8x`` on the
        ``_stream_geometry_scalars`` CPU pass on 100k-200k cells), with
        additional working memory beyond ``memoryBudgetMB`` for the section's LR
        count matrices and per-block dense variance arrays (e.g. ``+114 MB`` RSS
        on a 100k-cell, 4-type tissue); the third variance term ``c_s`` remains
        uniform (exact ``Var(N) / (d * E[N])`` sits in ``[0.886, 1.062]`` on
        sparse data); with ``regionKey`` + ``regionWeights='full_slide'`` the
        receptor total is column-sum weighted so the factorial identity holds
        to ``O(1 / S_R)``; and integer counts are recommended (non-integer
        inputs under ``checkIntegers=False`` can yield negative ``V^2 - U``
        entries that are clipped to zero). ``'uniform'`` uses the closed-form
        constant-rate divisor ``r_R f_B a_s + r_L f_A b_s + c_s``.
    memoryBudgetMB : float, default=256.0
        Memory budget (MB) for row-block streaming of ``G = W^T W``. One
        unified code path is always executed regardless of dataset size.
    strataKey : str, optional
        Pre-computed discrete micro-environment/state column in ``.obs``
        (e.g. ``'Leiden_neigh'``). Active when ``estimand in {'matched', 'both'}``.
    strataMode : {'niche', 'transcriptomic'}, default='niche'
        Strata construction mode when ``strataKey`` is None. Default ``'niche'``
        clusters leave-one-out uniform k-NN neighbourhood composition
        (``1/(k - 1)`` over typed non-self neighbours, UMVUE with ``n_eff = k - 1``
        and conditionally independent of a cell's own label given local niche
        composition; or ``1/(k - 1)`` mean of ``use_rep`` when ``groupby`` is
        None). ``'transcriptomic'`` clusters ``obsm[use_rep]`` directly. Under
        both modes, a warning is emitted if median top cell-type purity exceeds
        0.85 with ``strataGraph`` in ``{'restricted', 'rebuilt'}``.
    use_rep : str, optional
        Embedding key in ``.obsm`` used when ``strataMode='transcriptomic'``
        or when ``strataMode='niche'`` with ``groupby is None``.
    nStrata : int, default=10
        Number of Lloyd k-means strata (``n_init=100``) when ``strataKey`` is
        None (automatically capped at the number of distinct feature vectors in
        the clustering input). Set ``nStrata`` strictly above the number of major
        histological compartments (default ``10``) so compartment interfaces
        form their own boundary stratum rather than diluting rare interior
        compartments via Bayes base-rate shifts. ``nStrata=1`` reduces ``M``
        identically to ``U`` when each physical section constitutes a single
        unit (or under ``regionWeights='within_region'`` or
        ``strataGraph='full_section'``); with ``regionKey`` under
        ``regionWeights='full_slide'`` or multi-subject sections, ``U`` keeps
        external full-section columns whereas ``strataGraph='restricted'`` /
        ``'rebuilt'`` restrict transcripts strictly inside each unit.
    strataBalance : {'subject', 'condition', 'pooled'}, default='subject'
        Exact weighting rule for Lloyd k-means strata construction (using
        ``sample_weight`` and exact ``math.fsum`` aggregation over all cells
        whenever ``n_unique <= 10,000 * n_subjects``, so no cells are discarded
        from larger subjects; discrete ``groupby`` niches are losslessly
        deduplicated via exact integer ``gcd`` reduction with columns ordered
        by a six-level exact-integer label-free signature). When ``n_unique``
        exceeds ``10,000 * n_subjects`` for discrete ``groupby`` niches (or
        total cells exceed ``10,000 * n_subjects`` for continuous ``use_rep``),
        falls back to bounded-memory streaming feature-hash selection preserving
        exact ``1 / m_b`` bucket weights. Neither section names nor coordinate
        bytes ever enter the k-means input. Both
        ``'subject'`` and ``'pooled'`` are strictly label-blind; ``'condition'``
        weights conditions equally and is invariant to condition-name strings.
    strataGraph : {'restricted', 'rebuilt', 'full_section'}, default='restricted'
        How stratum spatial graphs are formed for ``M``. Default
        ``'restricted'`` extracts the exact diagonal block
        ``G_full[im, im]`` via column-sliced ``W_full[:, im]`` (with
        ``diag(G)`` dropped when ``includeSelfPairs=False`` and
        ``row_nnz >= 2`` row pruning): fixed physical bandwidth ``sigma``,
        zero outside-stratum transcripts read, zero phantom long-range edges,
        and no per-stratum KDTree rebuilds. ``'rebuilt'`` rebuilds a fresh
        ``k``-NN graph strictly on cells inside stratum ``m``.
        ``'full_section'`` slices focal rows ``W_full[im, :]`` retaining
        cross-border neighbour weights.
    minCellsPerStratum : int, default=10
        Minimum cells required in *every* subject to retain a stratum in the
        common support for ``M``.
    strataWeights : {'pooled_exposure', 'equal', 'geometric'}, default='pooled_exposure'
        Label-blind reference stratum weighting rule ``w_tilde_m`` (summing to
        1 over retained strata with positive exposure in every subject) for
        ``M``: ``'pooled_exposure'`` weights stratum ``m`` by
        ``sum_s E_adj_{s,m}``; ``'equal'`` assigns ``1 / M_used`` to each
        active stratum; ``'geometric'`` weights by the geometric mean
        ``(prod_s E_adj_{s,m})^(1/S)``.
    random_seed : int, default=0
        Random seed for deterministic weighted Lloyd k-means strata (and the
        streaming feature-hash fallback when ``n_unique > 10,000 * n_subjects``)
        in ``M``. Estimated strata can vary across seeds, especially in tissue
        without distinct spatial compartments; report calls that hold across
        several seeds (or supply fixed compartments via ``strataKey``).
    minExpectedEffectiveCount : float, default=1.0
        Label-blind pooled Bourgon filter threshold:
        ``mu_hat_g * min_s E_tilde_{g,s} >= minExpectedEffectiveCount``.
    abundanceTrend : bool, default=True
        Fit an empirical-Bayes variance trend on
        ``A_g = log2(mu_hat_g * mean_s E_tilde_{g,s})`` (``lowess(span=0.4)``
        when ``variancePrior='limma_robust'`` / ``robust=True``, natural cubic
        spline when ``variancePrior`` is ``'mixture'`` or ``'limma'``).
    variancePrior : {'mixture', 'limma', 'limma_robust'}, optional
        Empirical-Bayes QL dispersion prior. When ``None`` (default), selects
        ``'mixture'`` if ``robust=False`` and ``'limma_robust'`` if
        ``robust=True``.

        - ``'mixture'`` (default): LARIS's own 6-component constant-mean-precision
          conjugate Inverse-chi2 mixture (``d0 in {1, 3, 9, 27, 81, inf}``,
          ``E[1/sigma^2] = 1/s0^2`` centered at the ``fitFDist`` trend; distinct
          from ``edgeR``'s single-prior test) fitted via EM-safeguarded damped
          softmax-Newton under a composite likelihood weighted by
          ``G_eff = min(G_eff_graph, G_eff_resid)`` with symmetric Jeffreys
          ``Dirichlet(0.5)`` smoothing (warning if ``max_iter=2000`` is hit
          without convergence). Component prior df are capped conjugately at
          ``d0_eff = min(d0_m, max(G_eff - 1, 0) * (S - p))`` inside both
          ``s2_post`` and ``df_total`` so moderation vanishes cleanly to the
          exact unmoderated QL F-test as ``G_eff -> 1``. Returns exact log-space
          mixture-F posterior predictive P-values with per-component Poisson
          flooring. ``G_eff_graph`` accounts for shared ligand/receptor genes
          in ``O(G)`` time (identical rule for LR pairs and triples), while
          ``G_eff_resid`` measures effective independent rows from signed NB
          deviance residuals orthogonal to ``col(design)`` in
          ``O(G * df_resid^2)`` time (note: a low ``G_eff_resid`` reflects
          either inter-subject co-expression *or* one noisier subject inflating
          residual variance across rows simultaneously). On very small tables
          (``< 20`` rows) or tables with a discrete hypervariable minority
          (e.g. 10% of rows at 16x variance), check ``pvalue_unmoderated``
          alongside ``pvalue``. Diagnostics are stored in ``df.attrs``
          (``g_eff``, ``g_eff_graph``, ``g_eff_resid``, ``mixture_weights``,
          ``mixture_df_grid``).
        - ``'limma'``: non-robust ``limma::fitFDist`` (exact parity with
          ``edgeR 4.0.16::glmQLFit(legacy=TRUE, robust=FALSE)``).
        - ``'limma_robust'``: pure-NumPy port of ``limma
          3.58.1::fitFDistRobustly`` (Phipson et al. 2016; Cleveland ``clowess``
          trend). On tiny ``10-12`` row tables, ``df2.shrunk`` agrees with
          ``limma`` within ``~1.1%`` (``P`` within ``~3.8e-3``), matching
          ``limma``'s own ``~1.2%`` sensitivity to 1-ULP input perturbations.

        Note: ``pvalue_unmoderated`` (plus raw ``deviance_diff``, ``ql_s2``,
        and ``df_resid``) is always returned for direct unmoderated checks.
    robust : bool, default=False
        Convenience shortcut selecting ``variancePrior='limma_robust'`` when
        ``variancePrior=None``. Passing ``robust=True`` alongside an explicit
        ``variancePrior`` other than ``'limma_robust'`` raises ``ValueError``.
    winsorTailP : tuple of (float, float), default=(0.05, 0.10)
        Lower and upper tail Winsorisation probabilities passed to
        ``fitFDistRobustly`` when ``variancePrior='limma_robust'`` (or
        ``robust=True``).
    poissonBound : bool, default=True
        Enforce ``edgeR::glmQLFTest(poisson.bound=TRUE)`` floor on rows where
        ``any_s(ql_post_g * (1 + alpha * mu_{g,s}) < 1)``.
    dispInterval : tuple of (float, float), default=(0.0, 4.0)
        Search interval for common NB dispersion ``alpha`` (optimised on
        ``alpha^(1/4)`` as in ``edgeR::dispCoxReid``).
    dispTol : float, default=1e-5
        Tolerance passed to Brent optimisation of ``alpha^(1/4)``.
    minDispRowSum : float, default=5.0
        Minimum ``sum_s N_tilde_{g,s}`` for inclusion in common dispersion fit
        (mirrors ``edgeR::dispCoxReid(min.row.sum=5)``; all qualifying rows are
        kept without the 10,000-row systematic subset).
    priorCount : float, default=0.125
        Prior count added via ``edgeR::addPriorCount`` for ``log2fc_shrunk``
        (and ``signed_z`` sign). Deviance F-tests always use unshrunk MLEs.
    fdrScope : {'global', 'stagewise'}, default='global'
        Multiplicity rule. ``'global'`` pools all tested rows across all
        comparisons into a single BH family (matching :func:`compareLARIS`).
        ``'stagewise'`` screens triple families across comparisons and requires
        ``fdrMethod='fdr_bh'``.
    fdrLevel : float, default=0.05
        Target FDR level for ``fdrScope='stagewise'``.
    fdrMethod : str, default='fdr_bh'
        ``statsmodels.stats.multitest.multipletests`` correction method.
    screen : {'simes', 'lr'}, default='simes'
        Screening P-value for ``fdrScope='stagewise'``.
    universe : sequence of str, optional
        Optional subset of ``interaction_name`` strings to restrict testing to.
    returnEffectiveCounts : bool, default=False
        Attach effective-count diagnostics in ``df.attrs['effective_counts']``.
        For ``estimand='total'`` (``U``), keys are ``subjects``, ``row_keys``,
        ``N_raw``, ``E_raw``, ``E_adj``, ``d``, ``N_eff``, ``E_eff``, and
        ``passed_filter``. For ``estimand='matched'`` (``M``), keys are
        ``subjects``, ``strata``, ``row_keys``, ``N_eff``, ``E_eff``,
        ``M_hat``, ``mu_bar``, ``w_tilde``, ``d_weighted``, ``n_strata``, and
        ``passed_filter``. With ``estimand='both'`` the matched tables also
        carry ``rate_accounting``: per row and subject, the total rate, the
        rate restricted to the cell pairs the matching keeps, the matched
        rate and the three parts of their difference (pairs dropped, change
        of weights, change of normalisation); :func:`rateAccounting`
        tabulates it. Descriptive: no estimate, dispersion or P value reads
        it.

    Returns
    -------
    tuple of (pd.DataFrame, pd.DataFrame) or BothComparisons
        When ``estimand='total'`` or ``estimand='matched'``, returns
        ``(lr_results, triple_results)`` sorted by ascending ``pvalue`` (the
        skipped level is empty when ``level='lr'`` / ``groupby is None`` or
        ``level='triple'``). When ``estimand='both'``, returns a frozen,
        non-iterable :class:`BothComparisons` exposing ``.total`` / ``.matched``
        (and backwards-compatible ``['total']`` / ``['matched']`` lookup) while
        raising ``TypeError`` on accidental tuple unpacking. Key output columns
        (triples prepend ``sender``, ``receiver``; matched tables append
        ``n_strata``):

        - ``interaction_name``, ``ligand``, ``receptor``, ``comparison``,
          ``estimand``: identifiers and estimand label (``'total'`` /
          ``'matched'``).
        - ``log2fc``, ``log2fc_shrunk``, ``log_diff``: unshrunk MLE log2 fold
          change (``+-inf`` on all-zero separated arms), prior-count-shrunk
          log2 fold change, and natural-log shrunk difference.
        - ``ave_eff_count``, ``trend_covariate``, ``min_eff_exposure``,
          ``mean_d``: label-blind filtering abundance, EB trend covariate
          ``A_g``, minimum adjusted effective exposure across subjects, and
          mean quadratic variance-to-mean divisor ``d_{g,s}``.
        - ``nb_dispersion``, ``ql_s2``, ``ql_prior``, ``ql_post``: shared
          Cox-Reid NB dispersion ``alpha``, per-row raw QL dispersion, prior
          trend scale, and posterior QL dispersion (in ``'mixture'`` mode,
          posterior mean precision inverse ``1 / E[sigma^{-2} | s2]``).
        - ``df_resid``, ``df_prior``, ``df_total``: residual df (with zero-fit
          adjustment), effective prior df, and total df (row-specific under
          ``'mixture'`` and ``'limma_robust'``).
        - ``deviance_diff``, ``F_stat``, ``signed_z``: NB GLM deviance
          difference, F statistic (in ``'mixture'`` mode, equivalent F quantile
          matching ``pvalue`` on ``df_total``, not ``deviance_diff / ql_post``),
          and two-sided signed normal score
          ``sign(log2fc_shrunk) * Phi^{-1}(1 - pvalue / 2)`` (strictly monotone
          with ``pvalue`` on a common scale across all modes; ``NaN`` for
          multi-df contrasts).
        - ``below_poisson_bound``, ``separated``, ``passed_filter``,
          ``norm_fallback``: boolean diagnostic flags (``norm_fallback=True``
          marks any row whose subject/type/stratum normalisation factor was
          borrowed from a median/post-stratified fallback or set to ``1.0``).
        - ``pvalue``, ``pvalue_unmoderated``, ``pvalue_fdr``, ``fdr_scope``:
          moderated two-sided P-value, unmoderated QL F P-value (respecting
          ``poissonBound``; rows with ``ql_s2 <= 1e-9`` and positive contrast
          deviance are marked untestable ``NaN`` in ``pvalue_unmoderated``, and
          also in ``pvalue`` when ``df_prior == 0`` such as ``S - p = 1``),
          adjusted FDR, and multiplicity scope.

        Provenance (``subjects``, ``design_columns``, ``norm_factors``,
        ``divisor_mode``, ``nb_dispersion``, ``n_disp_rows``,
        ``variance_prior``, ``robust``, ``df_prior_base``,
        ``df_prior_median``, ``df_prior_min``, ``n_robust_outliers``,
        ``n_tied_shell_spots``, ``knn_tie_rule``, plus ``g_eff`` /
        ``mixture_weights`` under ``'mixture'`` and ``m_support_summary`` for
        ``M``) is stored in ``.attrs``.

    Notes
    -----
    - **State-matched ``M`` boundary & estimated-strata semantics:**
      ``strataGraph='restricted'`` (default) restricts transcripts strictly
      *inside* matched spatial niches while preserving the exact full-section
      bandwidth ``sigma`` (and omitting ``diag(G)`` under default
      ``includeSelfPairs=False`` to avoid diagonal-share Simpson's paradox on
      narrowing or fragmented domains). Cross-stratum boundary borders are
      excluded; opt-in ``strataGraph='full_section'`` retains cross-border
      weights at the cost of boundary-width sensitivity and is not strictly
      moment-matched when strata interleave (variance ratio up to ``~1.5``).
      Common-support pruning is evaluated across **all** subjects in the cohort
      simultaneously (in 3+ condition cohorts, a stratum absent in one
      condition is pruned from all pairwise contrasts; a warning is emitted if
      ``> 20%`` of strata or cells are dropped). Under compartment-proportion
      shifts with *estimated* strata, ``nStrata >= 6`` (default ``10``)
      isolates boundaries when niches differ sharply in cell-type mix (e.g.
      90/10 vs 10/90); weakly separated niches (e.g. 65/35 vs 35/65) still
      leave residual LR-level shift under estimated strata unless true niche
      labels are passed via ``strataKey``. Estimated ``M`` strata remain
      sensitive both to ``random_seed`` (``n_init=100``) and to small k-NN
      boundary perturbations (on Visium heart tissue, changing a single
      neighbour on ~0.8% of spots can move ``M`` triple ``P`` values by up to
      ``0.74``); report calls that hold across seeds or supply fixed domains in
      ``strataKey``.
    - **Spatially confined genes & adaptive divisor (``divisorMode='adaptive'``):**
      Under default ``divisorMode='adaptive'``, exact unbiased pairwise
      concentration factors ``(kappa_1, kappa_2)`` are accumulated in the same
      memory-bounded ``G = W^T W`` streaming pass via exact ``V_i^2 - U_i``
      and normalised by the exact per-subject Poisson factorial baseline,
      restoring unit variance-to-mean scaling even on confined 5-10% stripes,
      sharp boundaries, and 4x between-arm depth disparities. With opt-in
      ``divisorMode='uniform'``, genes confined to a fraction ``f`` of tissue
      carry ``1.5-10x`` larger ``Var(N) / (d * E[N])`` which can inflate null
      calls under extreme between-arm depth differences.
    - **One residual df (``S - p = 1``) & ``G_eff_resid``:**
      When ``S - p = 1`` (e.g. 2 vs 1), cross-row residual correlation cannot
      be estimated, so ``variancePrior='mixture'`` sets ``G_eff_resid = 1.0``,
      disables empirical-Bayes moderation with a warning, and marks rows with
      near-zero residual dispersion (``ql_s2 <= 1e-9``, ``deviance_diff > 1e-12``)
      as untestable ``NaN`` in both ``pvalue`` and ``pvalue_unmoderated``
      (excluded from BH). A 1-df design has almost no power and isolated calls
      there are not reliable. For ``S - p >= 2``, ``_compute_geff_resid``
      estimates cross-row residual correlation via the orthogonal Frobenius
      norm of normalised NB deviance residuals (``O(G d1^2)``): it protects
      against group-confined correlated factors, at the cost of lower power
      when a single subject is markedly noisier (which lowers ``G_eff_resid``)
      and a mild ``~7.2-7.8%`` ``P < 0.05`` tail on strongly correlated
      ``2 vs 2`` designs.
    - **Invariance & precision boundaries:** spatial graphs use the vectorised
      distance-pure whole-shell k-NN rule (``tie_rtol = 1e-7``, order-free
      midpoint centring), making neighbour sets strictly invariant under all
      rigid motions ``E(d)`` (shifts, axis swaps, reflections, arbitrary
      rotations, positive scaling, and row/name permutations) on both
      continuous tissues and exact square/hexagonal lattices (pairwise
      distances agree to ``~3e-13`` at coordinates near 3,000). ``M``'s
      weighted k-means input is constructed strictly from deduplicated feature
      vectors in canonical six-level exact-integer column order for
      ``groupby != None`` (or order-free sorted neighbour means for continuous
      ``use_rep``). Downstream ``U`` and ``M`` ``P`` values are invariant up to
      floating-point accumulation and Brent dispersion tolerances (typically
      ``<= 1e-7``; bitwise reproduction requires the same thread count).
    - **Dispersion subset departure from ``edgeR::dispCoxReid``:** all filtered
      rows with ``sum_s N_tilde_{g,s} >= minDispRowSum`` are kept (no 10,000-row
      systematic subset above 20,000 rows), so ``nb_dispersion`` is strictly
      invariant to row ordering.
    - **Bilinear composition sensitivity:** because
      ``E_{A,B,s} = f_{s,A} f_{s,B} E^{raw}``, any residual bias ``delta`` in
      ``log2(f)`` appears as ``-2 * delta`` on ``A = B`` pairs. Default
      ``normFactors='rTMM'`` removes most asymmetric composition bias from
      one-sided non-LR shifts up to ``~20%`` of reference genes shifted 2-fold
      (and 30% shifted 3-fold), whereas classic ``normFactors='TMM'`` retains
      symmetric rank-trimming bias under large asymmetric shifts. Inspect
      ``norm_fallback=True`` rows when rare cell types fail the minimum
      cell/count/gene thresholds.
    - **Homotypic pairs (``L = R``):** the ``2x`` technical Poisson variance
      factor in ``d_{g,s}`` applies to same-type ``L = R, A = B`` pairs, but
      correlated biological fluctuation of a single gene entering both sides
      (``b_L^2``) doubles the biological log-variance for *all* ``L = R`` rows
      (LR level, same-type ``A = B``, and cross-type ``A != B``). Under
      non-robust EB shrinkage toward predominantly heterotypic pairs, ``L = R``
      rows inflate to ``~11-15%`` at ``P < 0.05`` already at ``sigma_b = 0.3``
      (shipped CellChat mouse and human databases contain zero ``L = R`` rows;
      a ``UserWarning`` is emitted whenever ``lr_df`` includes ``L = R`` rows).

    Examples
    --------
    >>> import laris as la
    >>> lr_df = la.datasets.lrDatabase(species='mouse')
    >>> # Single concatenated AnnData with raw counts in .X and obsm['X_spatial']
    >>> res = la.tl.compareLARISCounts(
    ...     adata,
    ...     lr_df,
    ...     conditionKey='condition',
    ...     referenceCondition='Healthy',
    ...     sampleKey='section_id',
    ...     subjectKey='mouse_id',
    ...     groupby='cell_type',
    ...     estimand='both',
    ... )
    >>> lr_u, tr_u = res.total
    >>> lr_m, tr_m = res.matched
    >>> lr_sig = lr_u[lr_u['pvalue_fdr'] < 0.05]
    >>> # Combine U and M LR-level evidence via dependent Bonferroni
    >>> lr_comb = la.tl.combineComparisons(lr_u, lr_m)
    >>> # Untyped Visium lesions with slide blocking covariate
    >>> lr_lesion, _ = la.tl.compareLARISCounts(
    ...     slides_dict,
    ...     lr_df,
    ...     conditionKey='genotype',
    ...     referenceCondition='WT',
    ...     subjectKey='lesion_id',
    ...     regionKey='lesion_id',
    ...     covariates=['slide'],
    ...     estimand='total',
    ... )
    """
    if estimand not in ('total', 'matched', 'both'):
        raise ValueError(
            f"estimand must be 'total', 'matched', or 'both'; got {estimand!r}."
        )
    do_total = estimand in ('total', 'both')
    do_matched = estimand in ('matched', 'both')
    if do_matched:
        if strataMode not in ('niche', 'transcriptomic'):
            raise ValueError(
                f"strataMode must be 'niche' or 'transcriptomic'; got {strataMode!r}."
            )
        if strataBalance not in ('subject', 'condition', 'pooled'):
            raise ValueError(
                f"strataBalance must be 'subject', 'condition', or 'pooled'; "
                f"got {strataBalance!r}."
            )
        if strataGraph not in ('restricted', 'rebuilt', 'full_section'):
            raise ValueError(
                f"strataGraph must be 'restricted', 'rebuilt', or 'full_section'; "
                f"got {strataGraph!r}."
            )
        if strataWeights not in ('pooled_exposure', 'equal', 'geometric'):
            raise ValueError(
                f"strataWeights must be 'pooled_exposure', 'equal', or 'geometric'; "
                f"got {strataWeights!r}."
            )
        if isinstance(nStrata, bool) or not isinstance(nStrata, (int, np.integer)):
            raise TypeError(
                f"nStrata must be an integer >= 1, got {type(nStrata).__name__} ({nStrata!r})."
            )
        nStrata = int(nStrata)
        if nStrata < 1:
            raise ValueError(f"nStrata must be >= 1; got {nStrata!r}.")
        if isinstance(minCellsPerStratum, bool) or not isinstance(
            minCellsPerStratum, (int, np.integer)
        ):
            raise TypeError(
                f"minCellsPerStratum must be an integer >= 1, got "
                f"{type(minCellsPerStratum).__name__} ({minCellsPerStratum!r})."
            )
        minCellsPerStratum = int(minCellsPerStratum)
        if minCellsPerStratum < 1:
            raise ValueError(
                f"minCellsPerStratum must be >= 1; got {minCellsPerStratum!r}."
            )
        if strataKey is None:
            if strataMode == 'transcriptomic' and use_rep is None:
                raise ValueError(
                    "strataMode='transcriptomic' requires use_rep= naming an .obsm embedding."
                )
            if strataMode == 'niche' and groupby is None and use_rep is None and int(nStrata) > 1:
                raise ValueError(
                    "strataMode='niche' with groupby=None requires use_rep= (or pass strataKey=)."
                )
    if referenceCondition is None:
        raise TypeError("compareLARISCounts() requires referenceCondition=.")
    referenceCondition = str(referenceCondition)
    if level not in ('both', 'lr', 'triple'):
        raise ValueError(f"level must be 'both', 'lr', or 'triple'; got {level!r}.")
    if regionWeights not in ('full_slide', 'within_region'):
        raise ValueError(
            f"regionWeights must be 'full_slide' or 'within_region'; got {regionWeights!r}."
        )
    if fdrScope not in ('global', 'stagewise'):
        raise ValueError(f"fdrScope must be 'global' or 'stagewise'; got {fdrScope!r}.")
    if fdrScope == 'stagewise' and fdrMethod != 'fdr_bh':
        raise ValueError(
            f"fdrScope='stagewise' needs fdrMethod='fdr_bh'; got {fdrMethod!r}."
        )
    if memoryBudgetMB <= 0.0:
        raise ValueError(f"memoryBudgetMB must be positive; got {memoryBudgetMB!r}.")
    if minExpectedEffectiveCount < 0.0:
        raise ValueError(
            f"minExpectedEffectiveCount must be >= 0; got {minExpectedEffectiveCount!r}."
        )
    if divisorMode not in ('adaptive', 'uniform'):
        raise ValueError(
            f"divisorMode must be 'adaptive' or 'uniform'; got {divisorMode!r}."
        )
    use_adaptive_div = (divisorMode == 'adaptive')
    vp_resolved = _resolve_variance_prior(variancePrior, bool(robust), default_mode='mixture')
    robust_resolved = vp_resolved == 'limma_robust'

    if groupby is None:
        if level == 'triple':
            raise ValueError("level='triple' requires groupby=.")
        do_lr, do_triple = True, False
    else:
        do_lr = level in ('both', 'lr')
        do_triple = level in ('both', 'triple')
        if fdrScope == 'stagewise' and screen == 'lr' and not do_lr:
            raise ValueError("screen='lr' with fdrScope='stagewise' requires level='both'.")

    # Validate lr_df; capture ALL genes named in lr_df BEFORE universe/panel filtering
    # so excluded or half-present LR genes never leak into the TMM non-LR reference.
    if not isinstance(lr_df, pd.DataFrame) or not {'ligand', 'receptor'}.issubset(lr_df.columns):
        raise ValueError("lr_df must be a DataFrame with 'ligand' and 'receptor' columns.")
    lr = lr_df.copy()
    lr['ligand'] = lr['ligand'].astype(str)
    lr['receptor'] = lr['receptor'].astype(str)
    all_lr_db_genes = set(lr['ligand'].to_numpy()) | set(lr['receptor'].to_numpy())
    canon_name = lr['ligand'] + '::' + lr['receptor']
    has_complex_name = False
    if 'interaction_name' in lr.columns:
        orig_name = lr['interaction_name'].astype(str)
        if not bool((orig_name == canon_name).all()):
            lr['complex_name'] = orig_name
            has_complex_name = True
    lr['interaction_name'] = canon_name
    n_before = len(lr)
    lr = lr.drop_duplicates(subset=['ligand', 'receptor']).reset_index(drop=True)
    if len(lr) < n_before:
        warnings.warn(
            f"compareLARISCounts: dropped {n_before - len(lr)} duplicate LR pair(s).",
            UserWarning,
            stacklevel=2,
        )
    if universe is not None:
        uni_set = {str(x) for x in universe}
        lr = lr.loc[lr['interaction_name'].isin(uni_set)].reset_index(drop=True)
    if len(lr) == 0:
        raise ValueError("lr_df contains no LR pairs (after applying universe filter).")

    # Split input into per-physical-section (sid, adata_sec) views in canonical sid order
    sections, sec_parent_map = _normalise_sections(
        data, sampleKey=sampleKey, conditionKey=conditionKey,
        subjectKey=subjectKey, conditionMap=conditionMap,
        sampleToSubject=sampleToSubject,
    )
    sections = sorted(sections, key=lambda kv: kv[0])

    # Validate explicit 1D librarySize array if supplied on single AnnData
    lib_slices: Optional[Dict[str, np.ndarray]] = None
    if librarySize is not None and not isinstance(librarySize, str):
        if not isinstance(data, ad.AnnData):
            raise ValueError(
                "Array librarySize= is only supported for single AnnData input; "
                "pass an .obs column name for dict/sequence input."
            )
        lib_arr = np.asarray(librarySize, dtype=np.float64).ravel()
        if lib_arr.size != data.n_obs:
            raise ValueError(
                f"librarySize length ({lib_arr.size}) != adata.n_obs ({data.n_obs})."
            )
        if not np.all(np.isfinite(lib_arr)) or np.any(lib_arr < 0.0):
            raise ValueError("librarySize must be finite and non-negative.")
        if checkIntegers and float(np.max(np.abs(lib_arr - np.rint(lib_arr)))) > 1e-6:
            raise ValueError("librarySize contains non-integer values.")
        sv = data.obs[sampleKey].astype(str).to_numpy()
        lib_slices = {sid: lib_arr[np.flatnonzero(sv == sid)] for sid, _ in sections}

    # Inspect shared var_names across sections
    need_use_rep_obsm = (
        do_matched
        and strataKey is None
        and (
            strataMode == 'transcriptomic'
            or (strataMode == 'niche' and groupby is None and int(nStrata) > 1)
        )
    )
    sec_var_list: List[np.ndarray] = []
    for sid, sec in sections:
        if use_rep_spatial not in sec.obsm:
            raise KeyError(
                f"Section {sid!r} missing spatial coordinates obsm[{use_rep_spatial!r}]."
            )
        if need_use_rep_obsm and use_rep not in sec.obsm:
            raise KeyError(
                f"Section {sid!r} missing embedding obsm[{use_rep!r}] required for "
                f"strataMode={strataMode!r}."
            )
        if groupby is not None and groupby not in sec.obs.columns:
            raise KeyError(f"Section {sid!r} missing groupby={groupby!r} in .obs.")
        _, vnames = _extract_count_matrix(sec, layer=layer, use_raw=use_raw)
        if pd.Index(vnames).has_duplicates:
            raise ValueError(f"Section {sid!r} has duplicate var_names.")
        sec_var_list.append(vnames)

    common_genes = pd.Index(sec_var_list[0])
    panels_differ = False
    for vn in sec_var_list[1:]:
        if len(vn) != len(common_genes) or not np.array_equal(vn, common_genes.to_numpy()):
            if set(vn) != set(common_genes):
                panels_differ = True
            common_genes = common_genes.intersection(pd.Index(vn), sort=False)
    common_set = set(common_genes)
    if panels_differ:
        dropped_per_sec = [
            f"{sid}: -{len(vn) - len(common_genes)}"
            for (sid, _), vn in zip(sections, sec_var_list)
            if len(vn) > len(common_genes)
        ]
        lib_note = (
            "Auto-computed library sizes s_i are summed over the shared gene "
            "intersection for comparability across sections."
            if librarySize is None
            else f"Explicit librarySize={librarySize!r} is kept untouched."
        )
        warnings.warn(
            f"compareLARISCounts: sections have differing gene panels; intersected to "
            f"{len(common_genes)} shared gene(s) ({', '.join(dropped_per_sec[:6])}"
            f"{'...' if len(dropped_per_sec) > 6 else ''}). {lib_note}",
            UserWarning,
            stacklevel=2,
        )

    # Match LR pairs against shared genes
    matched = lr['ligand'].isin(common_set) & lr['receptor'].isin(common_set)
    if not matched.all():
        n_drop = int((~matched).sum())
        warnings.warn(
            f"compareLARISCounts: dropped {n_drop} LR pair(s) with gene(s) absent "
            f"from shared var_names across sections.",
            UserWarning,
            stacklevel=2,
        )
        lr = lr.loc[matched].reset_index(drop=True)
    if len(lr) == 0:
        raise ValueError("No LR pairs remain after matching against shared var_names.")
    # Sort matched LR rows canonically so dispCoxReid & spline sums are 0-ULP
    # invariant to input lr_df row permutation.
    lr = lr.sort_values('interaction_name', kind='mergesort').reset_index(drop=True)

    uniq_lr_genes = list(dict.fromkeys(
        list(lr['ligand'].to_numpy()) + list(lr['receptor'].to_numpy())
    ))
    lr_pos_map = {g: i for i, g in enumerate(uniq_lr_genes)}
    lig_idx = np.array([lr_pos_map[g] for g in lr['ligand']], dtype=np.int64)
    rec_idx = np.array([lr_pos_map[g] for g in lr['receptor']], dtype=np.int64)
    n_pairs = len(lr)
    n_homo_pairs = int(np.sum(lig_idx == rec_idx))
    if n_homo_pairs > 0:
        warnings.warn(
            f"compareLARISCounts: lr_df contains {n_homo_pairs} homotypic (ligand == receptor) "
            f"pair(s). Correlated single-gene biological variance inflates L = R nominal "
            f"P < 0.05 to ~11-15% at sigma_b = 0.3 for both same-type and cross-type pairs "
            f"under non-robust EB (see Notes).",
            UserWarning,
            stacklevel=2,
        )
    # Exclude ALL genes named in input lr_df AND (under species='auto'/'human'/'mouse')
    # the matched shipped LR database so pre-filtered and full lr_df inputs always
    # share the exact same TMM non-LR reference pool (sorted for column-order invariance).
    species_excluded, sp_lr_genes, _ = _utils._resolve_species_lr_genes(
        species=species,
        var_names=common_genes.tolist(),
        extra_genes=all_lr_db_genes,
        caller='compareLARISCounts',
        stacklevel=3,
    )
    tmm_excluded_genes = all_lr_db_genes | sp_lr_genes
    n_species_excluded = int(len(common_set & sp_lr_genes)) if sp_lr_genes else 0
    n_species_extra = int(len((common_set & sp_lr_genes) - all_lr_db_genes)) if sp_lr_genes else 0
    nonlr_genes = sorted(g for g in common_genes if g not in tmm_excluded_genes)
    n_nonlr = len(nonlr_genes)

    # Determine once whether regionKey is boolean-like (incl. object True/False/NaN)
    region_is_bool = False
    if regionKey is not None:
        bool_flags = []
        for sid, sec in sections:
            if regionKey not in sec.obs.columns:
                raise KeyError(f"Section {sid!r} missing regionKey={regionKey!r} in .obs.")
            r_col = sec.obs[regionKey]
            non_miss = [v for v in r_col.to_numpy() if not _is_missing_label(v)]
            if pd.api.types.is_bool_dtype(r_col) or len(non_miss) > 0:
                bool_flags.append(_is_bool_like_series(r_col))
        if bool_flags and all(bool_flags):
            region_is_bool = True
        elif any(bool_flags) and not all(bool_flags):
            raise ValueError(
                f"regionKey={regionKey!r} mixes boolean and non-boolean values across sections."
            )
        if not region_is_bool:
            # Warn when an integer 0/1 mask is supplied (treated as categorical labels, not bool)
            is_int01 = True
            seen_vals: set = set()
            for _, sec in sections:
                r_col = sec.obs[regionKey]
                if not pd.api.types.is_integer_dtype(r_col.dtype):
                    is_int01 = False
                    break
                vals_u = [v for v in pd.unique(r_col.dropna())]
                seen_vals.update(int(v) for v in vals_u)
                if not seen_vals.issubset({0, 1}):
                    is_int01 = False
                    break
            if is_int01 and seen_vals:
                warnings.warn(
                    f"compareLARISCounts: regionKey={regionKey!r} has integer 0/1 values "
                    f"({sorted(seen_vals)}) and is being treated as categorical region labels "
                    f"(if subjectKey= is also supplied, both '0' and '1' units are summed into "
                    f"that subject). Cast the column to bool if 0 denotes background to exclude.",
                    UserWarning,
                    stacklevel=2,
                )

    if subjectKey is None and sampleToSubject is None:
        if regionKey is not None and not region_is_bool:
            warnings.warn(
                f"compareLARISCounts: subjectKey not specified; using "
                f"regionKey={regionKey!r} as subject (replicate) identifier.",
                UserWarning,
                stacklevel=2,
            )
            subjectKey = regionKey
        elif sec_parent_map:
            warnings.warn(
                "compareLARISCounts: subjectKey/sampleToSubject not specified; "
                "using dict keys as subject (replicate) identifiers for multi-section "
                "dict entries (and each section otherwise).",
                UserWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                "compareLARISCounts: subjectKey/sampleToSubject not specified; "
                "treating each section as an independent subject. Pass subjectKey= "
                "if multiple sections belong to the same biological replicate.",
                UserWarning,
                stacklevel=2,
            )

    # First lightweight metadata pass: resolve (section, region_idx, subject, condition, covariates)
    # and global cell-type list (sorted deterministically)
    unit_tasks: List[Tuple[int, str, np.ndarray, str]] = []  # (sec_i, region_label, row_idx, subj_id)
    subj_cond: Dict[str, str] = {}
    subj_covs: Dict[str, Dict[str, Any]] = {}
    cov_list = list(covariates) if covariates else []
    cov_is_factor: Dict[str, bool] = {cv: False for cv in cov_list}
    cov_is_plain_int: Dict[str, bool] = {cv: False for cv in cov_list}
    for sid, sec in sections:
        for cv in cov_list:
            if cv not in sec.obs.columns:
                raise KeyError(f"Section {sid!r} missing covariate {cv!r} in .obs.")
            dt = sec.obs[cv].dtype
            if (
                isinstance(dt, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(dt)
                or not pd.api.types.is_numeric_dtype(dt)
            ):
                cov_is_factor[cv] = True
            elif pd.api.types.is_integer_dtype(dt):
                cov_is_plain_int[cv] = True
    type_set: set = set()
    all_seen_subjects: set = set()
    origin_groupby: Dict[str, Tuple[type, Any]] = {}
    origin_subject: Dict[str, Tuple[type, Any]] = {}
    origin_condition: Dict[str, Tuple[type, Any]] = {}
    origin_region: Dict[str, Tuple[type, Any]] = {}
    n_missing_subject_cells = 0

    for sec_i, (sid, sec) in enumerate(sections):
        obs = sec.obs
        n_sec = sec.n_obs
        parent_sid = sec_parent_map.get(sid)
        if subjectKey is not None and subjectKey in obs.columns:
            _check_str_label_collisions(obs[subjectKey].to_numpy(), f"subjectKey={subjectKey!r}", origin_subject)
            all_seen_subjects.update(
                str(v) for v in pd.unique(obs[subjectKey]) if not _is_missing_label(v)
            )
        elif sampleToSubject is not None:
            if sid in sampleToSubject:
                all_seen_subjects.add(str(sampleToSubject[sid]))
            elif parent_sid is not None and parent_sid in sampleToSubject:
                all_seen_subjects.add(str(sampleToSubject[parent_sid]))
        else:
            all_seen_subjects.add(parent_sid if parent_sid is not None else sid)
        if conditionKey is not None and conditionKey in obs.columns:
            _check_str_label_collisions(obs[conditionKey].to_numpy(), f"conditionKey={conditionKey!r}", origin_condition)
        if groupby is not None:
            gvals = obs[groupby]
            _check_str_label_collisions(gvals.to_numpy(), f"groupby={groupby!r}", origin_groupby)
            type_set.update(str(v) for v in pd.unique(gvals.dropna()))

        def _resolve_cells_subject(idx_arr: np.ndarray, fallback_subj: str) -> str:
            if subjectKey is not None:
                if subjectKey not in obs.columns:
                    raise KeyError(f"Section {sid!r} missing subjectKey={subjectKey!r}.")
                vals = [v for v in pd.unique(obs[subjectKey].iloc[idx_arr]) if not _is_missing_label(v)]
                if len(vals) != 1:
                    raise ValueError(
                        f"Region in section {sid!r} maps to {len(vals)} subject(s) "
                        f"({vals}); each region must belong to exactly one subject."
                    )
                return str(vals[0])
            if sampleToSubject is not None:
                if sid in sampleToSubject:
                    return str(sampleToSubject[sid])
                if parent_sid is not None and parent_sid in sampleToSubject:
                    return str(sampleToSubject[parent_sid])
                raise KeyError(f"sampleToSubject missing section {sid!r}.")
            return fallback_subj

        def _resolve_cells_cond(idx_arr: np.ndarray, subj_id: str) -> str:
            cond_key_val: Optional[str] = None
            cond_map_val: Optional[str] = None
            if conditionKey is not None:
                if conditionKey not in obs.columns:
                    raise KeyError(f"Section {sid!r} missing conditionKey={conditionKey!r}.")
                vals = [v for v in pd.unique(obs[conditionKey].iloc[idx_arr]) if not _is_missing_label(v)]
                if len(vals) != 1:
                    raise ValueError(
                        f"Subject {subj_id!r} in section {sid!r} has {len(vals)} condition(s) "
                        f"({vals}); expected exactly one."
                    )
                cond_key_val = str(vals[0])
            if conditionMap is not None:
                if sid in conditionMap:
                    cond_map_val = str(conditionMap[sid])
                elif parent_sid is not None and parent_sid in conditionMap:
                    cond_map_val = str(conditionMap[parent_sid])
                elif subj_id in conditionMap:
                    cond_map_val = str(conditionMap[subj_id])
                elif cond_key_val is None:
                    raise KeyError(
                        f"conditionMap missing both section {sid!r} and subject {subj_id!r}."
                    )
            if cond_key_val is not None and cond_map_val is not None and cond_key_val != cond_map_val:
                raise ValueError(
                    f"Subject {subj_id!r} (section {sid!r}) has conflicting condition labels "
                    f"between conditionKey={conditionKey!r} ({cond_key_val!r}) and "
                    f"conditionMap ({cond_map_val!r}). Pass only one or make them consistent."
                )
            if cond_key_val is not None:
                return cond_key_val
            if cond_map_val is not None:
                return cond_map_val
            raise ValueError("Must supply either conditionKey= or conditionMap=.")

        def _register_unit(r_label: str, idx_arr: np.ndarray, fallback_subj: str) -> None:
            if idx_arr.size == 0:
                return
            subj_id = _resolve_cells_subject(idx_arr, fallback_subj)
            cond_val = _resolve_cells_cond(idx_arr, subj_id)
            if subj_id in subj_cond and subj_cond[subj_id] != cond_val:
                raise ValueError(
                    f"Subject {subj_id!r} assigned conflicting conditions "
                    f"{subj_cond[subj_id]!r} and {cond_val!r}."
                )
            subj_cond[subj_id] = cond_val
            if cov_list:
                rec = subj_covs.setdefault(subj_id, {})
                for cv in cov_list:
                    cvals = pd.unique(obs[cv].iloc[idx_arr].dropna())
                    if len(cvals) != 1:
                        raise ValueError(
                            f"Covariate {cv!r} is not constant within subject "
                            f"{subj_id!r} (section {sid!r}): got {list(cvals)[:5]}."
                        )
                    cv_val = str(cvals[0]) if cov_is_factor[cv] else cvals[0]
                    if cv in rec and str(rec[cv]) != str(cv_val) and (
                        cov_is_factor[cv] or rec[cv] != cv_val
                    ):
                        raise ValueError(
                            f"Covariate {cv!r} conflicts across sections of subject "
                            f"{subj_id!r}: {rec[cv]!r} vs {cv_val!r}."
                        )
                    rec[cv] = cv_val
            unit_tasks.append((sec_i, r_label, idx_arr, subj_id))

        default_subj = parent_sid if parent_sid is not None else sid
        if regionKey is None:
            # Split by subject inside section if a single section hosts multiple subjects
            if subjectKey is not None and subjectKey in obs.columns:
                s_col = obs[subjectKey].to_numpy()
                keep_m = np.array([not _is_missing_label(v) for v in s_col], dtype=bool)
                n_missing_subject_cells += int((~keep_m).sum())
                uniq_s = list(dict.fromkeys(str(v) for v in s_col[keep_m]))
                if len(uniq_s) > 1:
                    s_str = np.where(keep_m, obs[subjectKey].astype(str).to_numpy(), '')
                    for us in uniq_s:
                        _register_unit(us, np.flatnonzero(s_str == us), us)
                else:
                    _register_unit(sid, np.flatnonzero(keep_m), default_subj)
            else:
                _register_unit(sid, np.arange(n_sec, dtype=np.int64), default_subj)
        else:
            r_ser = obs[regionKey]
            if region_is_bool:
                mask = _bool_mask_from_series(r_ser)
                idx_true = np.flatnonzero(mask)
                if idx_true.size > 0:
                    if subjectKey is not None and subjectKey in obs.columns:
                        s_sub = obs[subjectKey].iloc[idx_true].to_numpy()
                        ok_s = np.array([not _is_missing_label(v) for v in s_sub], dtype=bool)
                        n_missing_subject_cells += int((~ok_s).sum())
                        idx_true = idx_true[ok_s]
                        s_str = obs[subjectKey].iloc[idx_true].astype(str).to_numpy()
                        for us in dict.fromkeys(s_str):
                            _register_unit(f'{sid}:{us}', idx_true[s_str == us], us)
                    else:
                        _register_unit(sid, idx_true, default_subj)
            else:
                r_arr = r_ser.to_numpy()
                _check_str_label_collisions(r_arr, f"regionKey={regionKey!r}", origin_region)
                ok_r = np.array([not _is_missing_label(v) for v in r_arr], dtype=bool)
                if not np.any(ok_r):
                    continue
                r_str = np.where(ok_r, r_ser.astype(str).to_numpy(), '')
                for rv in dict.fromkeys(r_str[ok_r]):
                    idx_r = np.flatnonzero(r_str == rv)
                    if subjectKey is not None and subjectKey != regionKey and subjectKey in obs.columns:
                        s_r = obs[subjectKey].iloc[idx_r].to_numpy()
                        ok_sr = np.array([not _is_missing_label(v) for v in s_r], dtype=bool)
                        n_missing_subject_cells += int((~ok_sr).sum())
                        idx_r = idx_r[ok_sr]
                    _register_unit(rv, idx_r, rv)

    if n_missing_subject_cells > 0:
        warnings.warn(
            f"compareLARISCounts: dropped {n_missing_subject_cells} active-region cell(s) "
            f"with missing/NaN subjectKey={subjectKey!r}.",
            UserWarning,
            stacklevel=2,
        )

    if not unit_tasks:
        raise ValueError("No non-empty subject/region units found in data.")

    dropped_subjects = sorted(all_seen_subjects - set(subj_cond.keys()))
    if dropped_subjects:
        warnings.warn(
            f"compareLARISCounts: dropped {len(dropped_subjects)} subject(s) with zero "
            f"focal cells after region/unit filtering: {dropped_subjects[:8]}"
            f"{'...' if len(dropped_subjects) > 8 else ''}.",
            UserWarning,
            stacklevel=2,
        )

    for cv in cov_list:
        if cov_is_plain_int[cv] and not cov_is_factor[cv]:
            warnings.warn(
                f"compareLARISCounts: covariate {cv!r} has plain integer dtype and is "
                f"being modelled as continuous. Convert discrete batch/slide codes to "
                f"'category' or 'str' to fit factor dummy columns.",
                UserWarning,
                stacklevel=2,
            )

    subjects = sorted(subj_cond.keys())
    subj_to_idx = {s: i for i, s in enumerate(subjects)}
    S = len(subjects)

    subj_meta_rows = []
    for s in subjects:
        row_d: Dict[str, Any] = {'subject': s, 'condition': subj_cond[s]}
        if cov_list:
            row_d.update({
                cv: (str(subj_covs[s][cv]) if cov_is_factor[cv] else subj_covs[s][cv])
                for cv in cov_list
            })
        subj_meta_rows.append(row_d)
    subj_meta = pd.DataFrame(subj_meta_rows)

    factor_covs = {cv for cv, is_f in cov_is_factor.items() if is_f}
    design, col_names, alt_conds = _build_design_matrix(
        subj_meta, referenceCondition, covariates=cov_list,
        factor_covariates=factor_covs,
    )

    all_types = sorted(type_set) if groupby is not None else None
    all_type_to_idx = {t: i for i, t in enumerate(all_types)} if all_types is not None else {}
    types = all_types if do_triple else None
    T = len(types) if types is not None else 0
    type_to_idx = all_type_to_idx if do_triple else {}
    if do_triple and T == 0:
        raise ValueError(f"groupby={groupby!r} contains no non-null cell-type labels.")
    if (
        do_matched
        and strataKey is None
        and strataMode == 'niche'
        and groupby is not None
        and int(nStrata) > 1
        and (all_types is None or len(all_types) == 0)
    ):
        raise ValueError(
            f"groupby={groupby!r} contains no non-null cell-type labels for strataMode='niche'."
        )

    # Canonicalize each physical section's cell order by unique obs_names for
    # bitwise invariance to arbitrary cell row permutations and condition renaming.
    tasks_by_sec_raw: Dict[int, List[Tuple[str, np.ndarray, str]]] = {}
    for sec_i, r_label, idx_arr, subj_id in unit_tasks:
        tasks_by_sec_raw.setdefault(sec_i, []).append((r_label, idx_arr, subj_id))

    require_unique_obs = bool(do_matched and strataKey is None)
    sec_orders: Dict[int, Optional[np.ndarray]] = {}
    sec_names_sorted: Dict[int, np.ndarray] = {}
    tasks_by_sec_sorted: List[Tuple[int, List[Tuple[str, np.ndarray, str]]]] = []
    for sec_i in sorted(tasks_by_sec_raw.keys(), key=lambda i: (sections[i][0], i)):
        sid, sec = sections[sec_i]
        order, snames = _canonical_section_order(
            sec, sid, require_unique=require_unique_obs, spatial_key=use_rep_spatial
        )
        sec_orders[sec_i] = order
        sec_names_sorted[sec_i] = snames
        if order is not None:
            inv_order = np.empty(sec.n_obs, dtype=np.int64)
            inv_order[order] = np.arange(sec.n_obs, dtype=np.int64)
            remapped = [
                (r_label, np.sort(inv_order[idx_arr]), subj_id)
                for r_label, idx_arr, subj_id in tasks_by_sec_raw[sec_i]
            ]
        else:
            remapped = list(tasks_by_sec_raw[sec_i])
        remapped.sort(key=lambda item: (item[2], item[0]))
        tasks_by_sec_sorted.append((sec_i, remapped))

    # Resolve state-matched common-support strata (deterministic, order- & label-invariant)
    unit_strata: Optional[Dict[Tuple[int, int], np.ndarray]] = None
    retained_strata_names: List[str] = []
    support_summary: Optional[Dict[str, Any]] = None
    M_keep = 0
    if do_matched:
        unit_strata, retained_strata_names, support_summary = _resolve_strata_for_cohort(
            sections=sections,
            tasks_by_sec_sorted=tasks_by_sec_sorted,
            sec_orders=sec_orders,
            sec_names_sorted=sec_names_sorted,
            subjects=subjects,
            subj_to_idx=subj_to_idx,
            subj_cond=subj_cond,
            all_types=all_types,
            all_type_to_idx=all_type_to_idx,
            groupby=groupby,
            use_rep_spatial=use_rep_spatial,
            number_nearest_neighbors=number_nearest_neighbors,
            sigma=sigma,
            regionKey=regionKey,
            regionWeights=regionWeights,
            strataKey=strataKey,
            strataMode=strataMode,
            use_rep=use_rep,
            nStrata=nStrata,
            strataBalance=strataBalance,
            strataGraph=strataGraph,
            minCellsPerStratum=minCellsPerStratum,
            random_seed=random_seed,
        )
        support_summary['strata_weights'] = strataWeights
        M_keep = len(retained_strata_names)

    # Allocate subject-level accumulators (exact block-diagonal additivity across sections!)
    tmm_method = normFactors if (isinstance(normFactors, str) and normFactors in ('rTMM', 'TMM')) else 'rTMM'
    need_tmm = isinstance(normFactors, str) and normFactors in ('rTMM', 'TMM') and n_nonlr >= _MIN_PANEL_NONLR_GENES
    nonlr_subj = np.zeros((n_nonlr, S), dtype=np.float64) if need_tmm else np.zeros((0, S), dtype=np.float64)
    lib_subj_tmm = np.zeros(S, dtype=np.float64)
    nonlr_type = (
        np.zeros((n_nonlr, S, T), dtype=np.float64)
        if (need_tmm and do_triple) else None
    )
    lib_type_tmm = np.zeros((S, T), dtype=np.float64) if do_triple else None
    ncells_type = np.zeros((S, T), dtype=np.int64) if do_triple else None

    if do_total and do_lr:
        N_lr_all = np.zeros((n_pairs, S), dtype=np.float64)
        T1_lr_all = np.zeros((n_pairs, S), dtype=np.float64) if use_adaptive_div else None
        T2_lr_all = np.zeros((n_pairs, S), dtype=np.float64) if use_adaptive_div else None
        E_lr_raw = np.zeros(S, dtype=np.float64)
        A_lr_num = np.zeros(S, dtype=np.float64)
        C_lr_num = np.zeros(S, dtype=np.float64)
        sum_CL_lr = np.zeros((n_pairs, S), dtype=np.float64)
        sum_CR_lr = np.zeros((n_pairs, S), dtype=np.float64)
        sum_s_lr = np.zeros(S, dtype=np.float64)
    if do_total and do_triple:
        N_tr_all = np.zeros((T, T, n_pairs, S), dtype=np.float64)
        T1_tr_all = np.zeros((T, T, n_pairs, S), dtype=np.float64) if use_adaptive_div else None
        T2_tr_all = np.zeros((T, T, n_pairs, S), dtype=np.float64) if use_adaptive_div else None
        E_tr_raw = np.zeros((T, T, S), dtype=np.float64)
        A_tr_num = np.zeros((T, T, S), dtype=np.float64)
        C_tr_num = np.zeros((T, T, S), dtype=np.float64)
        sum_gene_t = np.zeros((len(uniq_lr_genes), T, S), dtype=np.float64)
        sum_s_t = np.zeros((T, S), dtype=np.float64)

    if do_matched and do_lr:
        N_lr_m = np.zeros((n_pairs, S, M_keep), dtype=np.float64)
        T1_lr_m = np.zeros((n_pairs, S, M_keep), dtype=np.float64) if use_adaptive_div else None
        T2_lr_m = np.zeros((n_pairs, S, M_keep), dtype=np.float64) if use_adaptive_div else None
        E_lr_m = np.zeros((S, M_keep), dtype=np.float64)
        A_lr_m = np.zeros((S, M_keep), dtype=np.float64)
        C_lr_m = np.zeros((S, M_keep), dtype=np.float64)
        sum_CL_lr_m = np.zeros((n_pairs, S, M_keep), dtype=np.float64)
        sum_CR_lr_m = np.zeros((n_pairs, S, M_keep), dtype=np.float64)
        sum_s_lr_m = np.zeros((S, M_keep), dtype=np.float64)
    # Always accumulate retained-stratum TMM pseudobulks for M (even when M_keep == 1
    # or level == 'triple') so pruned strata NEVER leak into M normalisation factors.
    if do_matched and need_tmm:
        nonlr_strat: Optional[np.ndarray] = np.zeros((n_nonlr, S, M_keep), dtype=np.float64)
        lib_strat_tmm: Optional[np.ndarray] = np.zeros((S, M_keep), dtype=np.float64)
        ncells_strat: Optional[np.ndarray] = np.zeros((S, M_keep), dtype=np.int64)
    else:
        nonlr_strat = None
        lib_strat_tmm = None
        ncells_strat = None
    if do_matched and do_triple:
        N_tr_m = np.zeros((T, T, n_pairs, S, M_keep), dtype=np.float64)
        T1_tr_m = np.zeros((T, T, n_pairs, S, M_keep), dtype=np.float64) if use_adaptive_div else None
        T2_tr_m = np.zeros((T, T, n_pairs, S, M_keep), dtype=np.float64) if use_adaptive_div else None
        E_tr_m = np.zeros((T, T, S, M_keep), dtype=np.float64)
        A_tr_m = np.zeros((T, T, S, M_keep), dtype=np.float64)
        C_tr_m = np.zeros((T, T, S, M_keep), dtype=np.float64)
        sum_gene_t_m = np.zeros((len(uniq_lr_genes), T, S, M_keep), dtype=np.float64)
        sum_s_t_m = np.zeros((T, S, M_keep), dtype=np.float64)
        ncells_type_strat: Optional[np.ndarray] = np.zeros((S, T, M_keep), dtype=np.int64)
        lib_type_strat: Optional[np.ndarray] = (
            np.zeros((S, T, M_keep), dtype=np.float64) if need_tmm else None
        )
        nonlr_type_strat: Optional[Dict[Tuple[int, int], np.ndarray]] = {} if need_tmm else None
    else:
        ncells_type_strat = None
        lib_type_strat = None
        nonlr_type_strat = None

    n_reduced_k_graphs = 0
    n_tied_shell_spots = 0
    use_full_slide_W = (regionKey is None) or (regionWeights == 'full_slide')
    need_unit_W = do_total or (do_matched and strataGraph in ('restricted', 'full_section'))

    for sec_i, sec_tasks in tasks_by_sec_sorted:
        sid, sec = sections[sec_i]
        order = sec_orders[sec_i]
        X_sec, vnames = _extract_count_matrix(sec, layer=layer, use_raw=use_raw)
        _validate_integer_counts(X_sec, check_integers=checkIntegers, label=f"section '{sid}'")

        # Library size s_i across ALL features (or shared gene intersection when
        # sections have differing gene panels) before subsetting to LR genes.
        v_map = {g: i for i, g in enumerate(vnames)}
        if librarySize is None:
            if panels_differ:
                shared_col_pos = np.array([v_map[g] for g in common_genes], dtype=np.int64)
                s_sec = _row_sums_1d(X_sec[:, shared_col_pos])
            else:
                s_sec = _row_sums_1d(X_sec)
        elif isinstance(librarySize, str):
            if librarySize not in sec.obs.columns:
                raise KeyError(f"Section {sid!r} missing librarySize={librarySize!r} in .obs.")
            s_sec = sec.obs[librarySize].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(s_sec)) or np.any(s_sec < 0.0):
                raise ValueError(f"Section {sid!r} librarySize has invalid/negative values.")
            if checkIntegers and float(np.max(np.abs(s_sec - np.rint(s_sec)))) > 1e-6:
                raise ValueError(f"Section {sid!r} librarySize has non-integer values.")
        else:
            assert lib_slices is not None
            s_sec = lib_slices[sid]
        if order is not None:
            s_sec = s_sec[order]

        # Extract unique LR gene columns as CSC float64 in canonical obs_names order
        lr_col_pos = np.array([v_map[g] for g in uniq_lr_genes], dtype=np.int64)
        X_lr_raw = X_sec[:, lr_col_pos]
        if order is not None:
            X_lr_raw = X_lr_raw[order]
        X_lr = (
            X_lr_raw.tocsc().astype(np.float64, copy=False)
            if sp.issparse(X_lr_raw)
            else sp.csc_matrix(np.asarray(X_lr_raw, dtype=np.float64))
        )
        # Validate explicit librarySize >= max(C_L, C_R)
        if librarySize is not None and X_lr.nnz > 0:
            row_max = np.asarray(X_lr.max(axis=1).toarray(), dtype=np.float64).ravel()
            if np.any(s_sec + 1e-9 < row_max):
                raise ValueError(
                    f"Section {sid!r}: librarySize < max LR gene count on "
                    f"{int(np.sum(s_sec + 1e-9 < row_max))} cell(s)."
                )

        # Optional cell-type integer codes (-1 for missing) in canonical obs_names order
        if do_triple:
            assert types is not None
            gser = sec.obs[groupby]
            if order is not None:
                gser = gser.iloc[order]
            tc_sec = np.full(sec.n_obs, -1, dtype=np.int64)
            notna = gser.notna().to_numpy()
            if np.any(notna):
                g_str = gser.iloc[np.flatnonzero(notna)].astype(str).to_numpy()
                tc_sec[notna] = np.fromiter(
                    (type_to_idx[v] for v in g_str), dtype=np.int64, count=g_str.size
                )
        else:
            tc_sec = None

        # Non-LR pseudobulk counts for TMM (accumulated unconditionally so U and M
        # always share identical f_subj and f_type; indexed via order[idx_arr] so
        # sums execute in canonical obs_names order without copying full X_sec).
        nonlr_col_pos = (
            np.array([v_map[g] for g in nonlr_genes], dtype=np.int64)
            if need_tmm else None
        )
        X_nonlr_sec = X_sec[:, nonlr_col_pos] if (need_tmm and nonlr_col_pos is not None) else None

        # Build full-section W_k once if needed by U or full_section M
        coords_sec = np.asarray(sec.obsm[use_rep_spatial], dtype=np.float64)
        if order is not None:
            coords_sec = coords_sec[order]
        if use_full_slide_W and need_unit_W:
            W_full, nt_sec = _build_section_kernel(
                coords_sec, n_neighbors=number_nearest_neighbors,
                sigma=sigma, section_label=sid, return_tied_count=True,
            )
            n_tied_shell_spots += int(nt_sec)
        else:
            W_full = None

        for tpos, (r_label, idx_arr, subj_id) in enumerate(sec_tasks):
            si = subj_to_idx[subj_id]
            orig_idx_arr = order[idx_arr] if order is not None else idx_arr
            lib_subj_tmm[si] += float(np.sum(s_sec[idx_arr]))
            if need_tmm and X_nonlr_sec is not None:
                sub_nlr = X_nonlr_sec[orig_idx_arr]
                col_s = (
                    np.asarray(sub_nlr.sum(axis=0), dtype=np.float64).ravel()
                    if sp.issparse(sub_nlr)
                    else np.sum(np.asarray(sub_nlr, dtype=np.float64), axis=0)
                )
                nonlr_subj[:, si] += col_s
            if do_triple and tc_sec is not None:
                assert lib_type_tmm is not None and ncells_type is not None
                tc_u = tc_sec[idx_arr]
                ok_u = tc_u >= 0
                if np.any(ok_u):
                    idx_ok = idx_arr[ok_u]
                    orig_ok = orig_idx_arr[ok_u]
                    t_ok = tc_u[ok_u]
                    ncells_type[si] += np.bincount(t_ok, minlength=T)
                    lib_type_tmm[si] += np.bincount(t_ok, weights=s_sec[idx_ok], minlength=T)
                    if need_tmm and nonlr_type is not None and X_nonlr_sec is not None:
                        for t in np.unique(t_ok):
                            mt = orig_ok[t_ok == t]
                            sub_t = X_nonlr_sec[mt]
                            cs_t = (
                                np.asarray(sub_t.sum(axis=0), dtype=np.float64).ravel()
                                if sp.issparse(sub_t)
                                else np.sum(np.asarray(sub_t, dtype=np.float64), axis=0)
                            )
                            nonlr_type[:, si, t] += cs_t

            # Build / select unit-level spatial kernel if needed by U or full_section M
            is_full_sec_unit = (idx_arr.size == sec.n_obs)
            W_sub = None
            s_u = s_sec
            X_lr_u = X_lr
            tc_u_full = tc_sec
            if need_unit_W:
                if use_full_slide_W:
                    assert W_full is not None
                    W_sub = W_full if is_full_sec_unit else W_full[idx_arr, :]
                    s_u = s_sec
                    X_lr_u = X_lr
                    tc_u_full = tc_sec
                else:
                    W_sub, nt_sub = _build_section_kernel(
                        coords_sec[idx_arr],
                        n_neighbors=number_nearest_neighbors,
                        sigma=sigma,
                        section_label=f'{sid}:{r_label}',
                        return_tied_count=True,
                    )
                    n_tied_shell_spots += int(nt_sub)
                    s_u = s_sec[idx_arr]
                    X_lr_u = X_lr[idx_arr, :].tocsc()
                    tc_u_full = tc_sec[idx_arr] if tc_sec is not None else None

            # --- Accumulate total estimand U ---
            if do_total:
                assert W_sub is not None
                if use_full_slide_W and not is_full_sec_unit:
                    rate_w = np.asarray(W_sub.sum(axis=0), dtype=np.float64).ravel()
                else:
                    rate_w = np.ones(s_u.size, dtype=np.float64)

                vspec_u = (
                    {
                        'X_lr': X_lr_u, 'lig_idx': lig_idx, 'rec_idx': rec_idx,
                        'do_lr': do_lr, 'do_triple': do_triple,
                    }
                    if use_adaptive_div else None
                )
                if do_triple:
                    geom_out = _stream_geometry_scalars(
                        W_sub, s_u, type_codes=tc_u_full, n_types=T,
                        memory_budget_mb=memoryBudgetMB,
                        return_total=do_lr,
                        include_self_pairs=bool(includeSelfPairs),
                        var_spec=vspec_u,
                    )
                    if do_lr and use_adaptive_div:
                        Er_t, An_t, Cn_t, diag_G, (et, at, ct), var_u = geom_out
                    elif do_lr:
                        Er_t, An_t, Cn_t, diag_G, (et, at, ct) = geom_out
                        var_u = None
                    elif use_adaptive_div:
                        Er_t, An_t, Cn_t, diag_G, var_u = geom_out
                    else:
                        Er_t, An_t, Cn_t, diag_G = geom_out
                        var_u = None
                    if do_lr:
                        E_lr_raw[si] += et
                        A_lr_num[si] += at
                        C_lr_num[si] += ct
                        e_lr_unit: Optional[float] = et
                    else:
                        e_lr_unit = None
                    E_tr_raw[:, :, si] += Er_t
                    A_tr_num[:, :, si] += An_t
                    C_tr_num[:, :, si] += Cn_t
                    e_tr_unit: Optional[np.ndarray] = Er_t
                    assert tc_u_full is not None
                    for t in range(T):
                        mt = np.flatnonzero(tc_u_full == t)
                        if mt.size == 0:
                            continue
                        wt = rate_w[mt]
                        if not np.any(wt > 0.0):
                            continue
                        sum_s_t[t, si] += float(wt @ s_u[mt])
                        sum_gene_t[:, t, si] += np.asarray(wt @ X_lr_u[mt, :], dtype=np.float64).ravel()
                else:
                    geom_u1 = _stream_geometry_scalars(
                        W_sub, s_u, type_codes=None, n_types=1,
                        memory_budget_mb=memoryBudgetMB,
                        include_self_pairs=bool(includeSelfPairs),
                        var_spec=vspec_u,
                    )
                    if use_adaptive_div:
                        Er_1, An_1, Cn_1, diag_G, var_u = geom_u1
                    else:
                        Er_1, An_1, Cn_1, diag_G = geom_u1
                        var_u = None
                    E_lr_raw[si] += Er_1[0, 0]
                    A_lr_num[si] += An_1[0, 0]
                    C_lr_num[si] += Cn_1[0, 0]
                    e_lr_unit = float(Er_1[0, 0])
                    e_tr_unit = None
                if var_u is not None:
                    t1_lu, t2_lu, t1_tu, t2_tu = var_u
                    if do_lr and t1_lu is not None and t2_lu is not None and T1_lr_all is not None and T2_lr_all is not None:
                        T1_lr_all[:, si] += t1_lu
                        T2_lr_all[:, si] += t2_lu
                    if do_triple and t1_tu is not None and t2_tu is not None and T1_tr_all is not None and T2_tr_all is not None:
                        T1_tr_all[:, :, :, si] += t1_tu
                        T2_tr_all[:, :, :, si] += t2_tu

                if do_lr:
                    wg = np.asarray(rate_w @ X_lr_u, dtype=np.float64).ravel()
                    sum_CL_lr[:, si] += wg[lig_idx]
                    sum_CR_lr[:, si] += wg[rec_idx]
                    sum_s_lr[si] += float(rate_w @ s_u)

                assert diag_G is not None
                n_lr_u, n_tr_u = _accumulate_section_lr_counts(
                    W_sub, X_lr_u, lig_idx, rec_idx, diag_G,
                    type_codes=tc_u_full, n_types=T,
                    do_lr=do_lr, do_triple=do_triple,
                    memory_budget_mb=memoryBudgetMB,
                    include_self_pairs=bool(includeSelfPairs),
                    E_raw_lr=e_lr_unit,
                    E_raw_tr=e_tr_unit,
                )
                if do_lr and n_lr_u is not None:
                    N_lr_all[:, si] += n_lr_u
                if do_triple and n_tr_u is not None:
                    N_tr_all[:, :, :, si] += n_tr_u

            # --- Accumulate state-matched estimand M (per retained stratum m) ---
            if do_matched:
                assert unit_strata is not None
                sc_u = unit_strata[(sec_i, tpos)]
                if (
                    nonlr_strat is not None
                    and lib_strat_tmm is not None
                    and ncells_strat is not None
                    and X_nonlr_sec is not None
                ):
                    ok_sm = sc_u >= 0
                    if np.any(ok_sm):
                        idx_sm = idx_arr[ok_sm]
                        orig_sm = orig_idx_arr[ok_sm]
                        m_ok = sc_u[ok_sm]
                        ncells_strat[si] += np.bincount(m_ok, minlength=M_keep)
                        lib_strat_tmm[si] += np.bincount(m_ok, weights=s_sec[idx_sm], minlength=M_keep)
                        for mv in np.unique(m_ok):
                            mm_rows = orig_sm[m_ok == mv]
                            sub_ms = X_nonlr_sec[mm_rows]
                            cs_ms = (
                                np.asarray(sub_ms.sum(axis=0), dtype=np.float64).ravel()
                                if sp.issparse(sub_ms)
                                else np.sum(np.asarray(sub_ms, dtype=np.float64), axis=0)
                            )
                            nonlr_strat[:, si, mv] += cs_ms
                if do_triple and tc_sec is not None and ncells_type_strat is not None:
                    tc_u_m = tc_sec[idx_arr]
                    ok_tm = (sc_u >= 0) & (tc_u_m >= 0)
                    if np.any(ok_tm):
                        idx_tm = idx_arr[ok_tm]
                        orig_tm = orig_idx_arr[ok_tm]
                        t_ok_m = tc_u_m[ok_tm]
                        m_ok_m = sc_u[ok_tm]
                        flat_tm = t_ok_m * M_keep + m_ok_m
                        ncells_type_strat[si] += np.bincount(
                            flat_tm, minlength=T * M_keep
                        ).reshape(T, M_keep)
                        if lib_type_strat is not None and nonlr_type_strat is not None and X_nonlr_sec is not None:
                            lib_type_strat[si] += np.bincount(
                                flat_tm, weights=s_sec[idx_tm], minlength=T * M_keep
                            ).reshape(T, M_keep)
                            for code_tm in np.unique(flat_tm).tolist():
                                ti_v, mi_v = divmod(int(code_tm), M_keep)
                                tm_rows = orig_tm[flat_tm == code_tm]
                                sub_tm = X_nonlr_sec[tm_rows]
                                cs_tm = (
                                    np.asarray(sub_tm.sum(axis=0), dtype=np.float64).ravel()
                                    if sp.issparse(sub_tm)
                                    else np.sum(np.asarray(sub_tm, dtype=np.float64), axis=0)
                                )
                                buf = nonlr_type_strat.get((ti_v, mi_v))
                                if buf is None:
                                    buf = np.zeros((n_nonlr, S), dtype=np.float64)
                                    nonlr_type_strat[(ti_v, mi_v)] = buf
                                buf[:, si] += cs_tm
                for m in range(M_keep):
                    m_mask = sc_u == m
                    if not np.any(m_mask):
                        continue
                    m_local = np.flatnonzero(m_mask)
                    m_idx = idx_arr[m_local]
                    is_all_unit = (m_local.size == idx_arr.size)

                    if strataGraph == 'restricted':
                        # 3b / 3b_off: exact diagonal block G_full[im, im] via W[:, im].
                        # Prune rows with < 2 active cells (when includeSelfPairs=False)
                        # or < 1 (when True); _stream_geometry_scalars recomputes diag_G
                        # strictly on the pruned W_m so subtraction stays exact.
                        if W_sub is not None and is_all_unit and (not use_full_slide_W or is_full_sec_unit):
                            W_m = W_sub
                            s_m = s_u
                            X_lr_m = X_lr_u
                            tc_m = tc_u_full
                            rate_w_m = np.ones(s_m.size, dtype=np.float64)
                        else:
                            if use_full_slide_W:
                                assert W_full is not None
                                W_m_raw = W_full[:, m_idx]
                            else:
                                assert W_sub is not None
                                W_m_raw = W_sub[:, m_local]
                            W_m_csr = W_m_raw.tocsr()
                            min_rnnz = 1 if includeSelfPairs else 2
                            rnnz = np.diff(W_m_csr.indptr)
                            keep_r = np.flatnonzero(rnnz >= min_rnnz)
                            W_m = W_m_csr[keep_r]
                            s_m = s_sec[m_idx]
                            X_lr_m = X_lr[m_idx, :].tocsc()
                            tc_m = tc_sec[m_idx] if tc_sec is not None else None
                            # Exclude isolated singletons (0 qualifying edges) from r_L, r_R
                            rate_w_m = (W_m.getnnz(axis=0) > 0).astype(np.float64)
                    elif strataGraph == 'rebuilt':
                        if m_idx.size < number_nearest_neighbors:
                            n_reduced_k_graphs += 1
                        if W_sub is not None and is_all_unit and (not use_full_slide_W or is_full_sec_unit):
                            W_m = W_sub
                            s_m = s_u
                            X_lr_m = X_lr_u
                            tc_m = tc_u_full
                        else:
                            W_m = _build_section_kernel(
                                coords_sec[m_idx],
                                n_neighbors=number_nearest_neighbors,
                                sigma=sigma,
                                section_label=f'{sid}:{r_label}:m{m}',
                                quiet_small=True,
                            )
                            s_m = s_sec[m_idx]
                            X_lr_m = X_lr[m_idx, :].tocsc()
                            tc_m = tc_sec[m_idx] if tc_sec is not None else None
                        rate_w_m = np.ones(m_idx.size, dtype=np.float64)
                    else:
                        # strataGraph == 'full_section': slice focal rows from W_sub
                        assert W_sub is not None
                        W_m = W_sub if is_all_unit else W_sub[m_local, :]
                        s_m = s_u
                        X_lr_m = X_lr_u
                        tc_m = tc_u_full
                        if is_all_unit and (not use_full_slide_W or is_full_sec_unit):
                            rate_w_m = np.ones(s_m.size, dtype=np.float64)
                        else:
                            rate_w_m = np.asarray(W_m.sum(axis=0), dtype=np.float64).ravel()

                    vspec_m = (
                        {
                            'X_lr': X_lr_m, 'lig_idx': lig_idx, 'rec_idx': rec_idx,
                            'do_lr': do_lr, 'do_triple': do_triple,
                        }
                        if use_adaptive_div else None
                    )
                    if do_triple:
                        geom_m = _stream_geometry_scalars(
                            W_m, s_m, type_codes=tc_m, n_types=T,
                            memory_budget_mb=memoryBudgetMB,
                            return_total=do_lr,
                            include_self_pairs=bool(includeSelfPairs),
                            var_spec=vspec_m,
                        )
                        if do_lr and use_adaptive_div:
                            Er_mt, An_mt, Cn_mt, diag_Gm, (et_m, at_m, ct_m), var_m = geom_m
                        elif do_lr:
                            Er_mt, An_mt, Cn_mt, diag_Gm, (et_m, at_m, ct_m) = geom_m
                            var_m = None
                        elif use_adaptive_div:
                            Er_mt, An_mt, Cn_mt, diag_Gm, var_m = geom_m
                        else:
                            Er_mt, An_mt, Cn_mt, diag_Gm = geom_m
                            var_m = None
                        if do_lr:
                            E_lr_m[si, m] += et_m
                            A_lr_m[si, m] += at_m
                            C_lr_m[si, m] += ct_m
                            e_lr_mu: Optional[float] = et_m
                        else:
                            e_lr_mu = None
                        E_tr_m[:, :, si, m] += Er_mt
                        A_tr_m[:, :, si, m] += An_mt
                        C_tr_m[:, :, si, m] += Cn_mt
                        e_tr_mu: Optional[np.ndarray] = Er_mt
                        assert tc_m is not None
                        for t in range(T):
                            mt = np.flatnonzero(tc_m == t)
                            if mt.size == 0:
                                continue
                            wt = rate_w_m[mt]
                            if not np.any(wt > 0.0):
                                continue
                            sum_s_t_m[t, si, m] += float(wt @ s_m[mt])
                            sum_gene_t_m[:, t, si, m] += np.asarray(
                                wt @ X_lr_m[mt, :], dtype=np.float64
                            ).ravel()
                    else:
                        geom_m1 = _stream_geometry_scalars(
                            W_m, s_m, type_codes=None, n_types=1,
                            memory_budget_mb=memoryBudgetMB,
                            include_self_pairs=bool(includeSelfPairs),
                            var_spec=vspec_m,
                        )
                        if use_adaptive_div:
                            Er_m1, An_m1, Cn_m1, diag_Gm, var_m = geom_m1
                        else:
                            Er_m1, An_m1, Cn_m1, diag_Gm = geom_m1
                            var_m = None
                        E_lr_m[si, m] += Er_m1[0, 0]
                        A_lr_m[si, m] += An_m1[0, 0]
                        C_lr_m[si, m] += Cn_m1[0, 0]
                        e_lr_mu = float(Er_m1[0, 0])
                        e_tr_mu = None
                    if var_m is not None:
                        t1_lm, t2_lm, t1_tm, t2_tm = var_m
                        if do_lr and t1_lm is not None and t2_lm is not None and T1_lr_m is not None and T2_lr_m is not None:
                            T1_lr_m[:, si, m] += t1_lm
                            T2_lr_m[:, si, m] += t2_lm
                        if do_triple and t1_tm is not None and t2_tm is not None and T1_tr_m is not None and T2_tr_m is not None:
                            T1_tr_m[:, :, :, si, m] += t1_tm
                            T2_tr_m[:, :, :, si, m] += t2_tm

                    if do_lr:
                        wg_m = np.asarray(rate_w_m @ X_lr_m, dtype=np.float64).ravel()
                        sum_CL_lr_m[:, si, m] += wg_m[lig_idx]
                        sum_CR_lr_m[:, si, m] += wg_m[rec_idx]
                        sum_s_lr_m[si, m] += float(rate_w_m @ s_m)

                    assert diag_Gm is not None
                    n_lr_um, n_tr_um = _accumulate_section_lr_counts(
                        W_m, X_lr_m, lig_idx, rec_idx, diag_Gm,
                        type_codes=tc_m, n_types=T,
                        do_lr=do_lr, do_triple=do_triple,
                        memory_budget_mb=memoryBudgetMB,
                        include_self_pairs=bool(includeSelfPairs),
                        E_raw_lr=e_lr_mu,
                        E_raw_tr=e_tr_mu,
                    )
                    if do_lr and n_lr_um is not None:
                        N_lr_m[:, si, m] += n_lr_um
                    if do_triple and n_tr_um is not None:
                        N_tr_m[:, :, :, si, m] += n_tr_um

    # Compute exact non-LR TMM (or none/custom) normalisation factors (shared by U & M)
    f_subj, f_type, norm_info = _compute_cohort_norm_factors(
        norm_factors=normFactors,
        subjects=subjects,
        types=types,
        nonlr_subj=nonlr_subj,
        lib_subj=lib_subj_tmm,
        nonlr_type=nonlr_type,
        lib_type=lib_type_tmm,
        ncells_type=ncells_type,
        n_panel_nonlr=n_nonlr,
        n_species_extra=n_species_extra,
    )

    shared_attrs_base = {
        'subjects': subjects,
        'conditions': {s: subj_cond[s] for s in subjects},
        'reference_condition': referenceCondition,
        'design_columns': col_names,
        'norm_factors': norm_info,
        'species_arg': species,
        'species_excluded': species_excluded,
        'n_species_excluded': n_species_excluded,
        'variance_prior': vp_resolved,
        'n_panel_nonlr': n_nonlr,
        'disp_interval': tuple(float(x) for x in dispInterval),
        'disp_tol': float(dispTol),
        'min_disp_row_sum': float(minDispRowSum),
        'min_expected_effective_count': float(minExpectedEffectiveCount),
        'abundance_trend': bool(abundanceTrend),
        'robust': bool(robust),
        'winsor_tail_p': tuple(float(v) for v in winsorTailP),
        'include_self_pairs': bool(includeSelfPairs),
        'divisor_mode': divisorMode,
        'poisson_bound': bool(poissonBound),
        'prior_count': float(priorCount),
        'region_key': regionKey,
        'region_weights': regionWeights if regionKey is not None else None,
        'n_tied_shell_spots': int(n_tied_shell_spots),
        'knn_tie_rule': 'whole_shell_distance_rtol_1e-7',
        'disp_subset_departure': 'all qualifying rows retained (no 10,000-row edgeR subset)',
    }

    if do_triple and types is not None and ncells_type is not None:
        absent_types = [types[t] for t in range(T) if np.any(ncells_type[:, t] == 0)]
        if absent_types:
            warnings.warn(
                f"compareLARISCounts: cell type(s) {absent_types} have 0 cells in at least "
                f"one subject; all triples involving them have zero exposure in that subject "
                f"and are excluded from testing (passed_filter=False, pvalue=NaN).",
                UserWarning,
                stacklevel=2,
            )

    homo_lr = lig_idx == rec_idx
    lr_key_cols = ['interaction_name', 'ligand', 'receptor'] + (
        ['complex_name'] if has_complex_name else []
    )
    lr_keys = lr[lr_key_cols].copy() if do_lr else None
    if do_triple:
        assert types is not None
        n_tr = T * T * n_pairs
        a_grid = np.repeat(np.arange(T), T * n_pairs)
        b_grid = np.tile(np.repeat(np.arange(T), n_pairs), T)
        p_grid = np.tile(np.arange(n_pairs), T * T)
        types_arr = np.asarray(types, dtype=object)
        tr_key_dict: Dict[str, Any] = {
            'sender': types_arr[a_grid],
            'receiver': types_arr[b_grid],
            'interaction_name': lr['interaction_name'].to_numpy(dtype=object)[p_grid],
            'ligand': lr['ligand'].to_numpy(dtype=object)[p_grid],
            'receptor': lr['receptor'].to_numpy(dtype=object)[p_grid],
        }
        if has_complex_name:
            tr_key_dict['complex_name'] = lr['complex_name'].to_numpy(dtype=object)[p_grid]
        tr_keys = pd.DataFrame(tr_key_dict)
        homo_tr = (a_grid == b_grid) & homo_lr[p_grid]

    # --- Evaluate total estimand U ---
    lr_u: Optional[pd.DataFrame] = None
    tr_u: Optional[pd.DataFrame] = None
    if do_total:
        attrs_u = dict(shared_attrs_base, estimand='total')
        if do_lr:
            assert lr_keys is not None
            pos_s = E_lr_raw > 0.0
            a_lr = np.where(pos_s, A_lr_num / np.maximum(E_lr_raw, 1e-300), 0.0)
            c_lr = np.where(pos_s, C_lr_num / np.maximum(E_lr_raw, 1e-300), 0.0)
            cohort_fb_u = bool(norm_info.get('cohort_fallback', False))
            lr_u = _evaluate_level_ql(
                N_raw=N_lr_all,
                E_raw=np.broadcast_to(E_lr_raw[None, :], (n_pairs, S)).copy(),
                f_A=np.broadcast_to(f_subj[None, :], (n_pairs, S)),
                f_B=np.broadcast_to(f_subj[None, :], (n_pairs, S)),
                sum_CL=sum_CL_lr,
                sum_CR=sum_CR_lr,
                sum_sA=np.broadcast_to(sum_s_lr[None, :], (n_pairs, S)),
                sum_sB=np.broadcast_to(sum_s_lr[None, :], (n_pairs, S)),
                a_raw=np.broadcast_to(a_lr[None, :], (n_pairs, S)),
                b_raw=np.broadcast_to(a_lr[None, :], (n_pairs, S)),
                c_raw=np.broadcast_to(c_lr[None, :], (n_pairs, S)),
                homotypic=homo_lr,
                row_keys=lr_keys,
                design=design,
                col_names=col_names,
                alt_conditions=alt_conds,
                reference_condition=referenceCondition,
                contrast=contrast,
                estimand_label='total',
                min_expected_eff=minExpectedEffectiveCount,
                abundance_trend=abundanceTrend,
                poisson_bound=poissonBound,
                disp_interval=dispInterval,
                disp_tol=dispTol,
                min_row_sum=minDispRowSum,
                prior_count=priorCount,
                fdr_scope='global',
                fdr_level=fdrLevel,
                fdr_method=fdrMethod,
                screen=screen,
                lr_table=None,
                is_triple=False,
                subjects=subjects,
                return_effective_counts=returnEffectiveCounts,
                robust=robust_resolved,
                winsor_tail_p=winsorTailP,
                variance_prior=vp_resolved,
                norm_fallback_mask=np.full(n_pairs, cohort_fb_u, dtype=bool),
                T1_raw=T1_lr_all,
                T2_raw=T2_lr_all,
            )
            lr_u.attrs.update(attrs_u)
        else:
            lr_u = _format_empty_table(triple=False)
            lr_u.attrs.update(attrs_u)

        if do_triple:
            assert f_type is not None
            B_tr_num = np.transpose(A_tr_num, (1, 0, 2))
            E_flat = E_tr_raw[a_grid, b_grid, :]
            pos_e = E_flat > 0.0
            a_flat = np.where(pos_e, A_tr_num[a_grid, b_grid, :] / np.maximum(E_flat, 1e-300), 0.0)
            b_flat = np.where(pos_e, B_tr_num[a_grid, b_grid, :] / np.maximum(E_flat, 1e-300), 0.0)
            c_flat = np.where(pos_e, C_tr_num[a_grid, b_grid, :] / np.maximum(E_flat, 1e-300), 0.0)
            f_ts = f_type.T
            cohort_fb_u = bool(norm_info.get('cohort_fallback', False))
            tf_mask = np.asarray(norm_info.get('type_fallback_mask', [False] * T), dtype=bool)
            tr_fb_u = cohort_fb_u | tf_mask[a_grid] | tf_mask[b_grid]
            tr_u = _evaluate_level_ql(
                N_raw=N_tr_all.reshape(n_tr, S),
                E_raw=E_flat,
                f_A=f_ts[a_grid, :],
                f_B=f_ts[b_grid, :],
                sum_CL=sum_gene_t[lig_idx[p_grid], a_grid, :],
                sum_CR=sum_gene_t[rec_idx[p_grid], b_grid, :],
                sum_sA=sum_s_t[a_grid, :],
                sum_sB=sum_s_t[b_grid, :],
                a_raw=a_flat,
                b_raw=b_flat,
                c_raw=c_flat,
                homotypic=homo_tr,
                row_keys=tr_keys,
                design=design,
                col_names=col_names,
                alt_conditions=alt_conds,
                reference_condition=referenceCondition,
                contrast=contrast,
                estimand_label='total',
                min_expected_eff=minExpectedEffectiveCount,
                abundance_trend=abundanceTrend,
                poisson_bound=poissonBound,
                disp_interval=dispInterval,
                disp_tol=dispTol,
                min_row_sum=minDispRowSum,
                prior_count=priorCount,
                fdr_scope=fdrScope,
                fdr_level=fdrLevel,
                fdr_method=fdrMethod,
                screen=screen,
                lr_table=lr_u if do_lr else None,
                is_triple=True,
                subjects=subjects,
                return_effective_counts=returnEffectiveCounts,
                robust=robust_resolved,
                winsor_tail_p=winsorTailP,
                variance_prior=vp_resolved,
                norm_fallback_mask=tr_fb_u,
                T1_raw=None if T1_tr_all is None else T1_tr_all.reshape(n_tr, S),
                T2_raw=None if T2_tr_all is None else T2_tr_all.reshape(n_tr, S),
            )
            tr_u.attrs.update(attrs_u)
        else:
            tr_u = _format_empty_table(triple=True)
            tr_u.attrs.update(attrs_u)

    # --- Evaluate state-matched estimand M ---
    lr_m: Optional[pd.DataFrame] = None
    tr_m: Optional[pd.DataFrame] = None
    if do_matched:
        assert support_summary is not None
        support_summary['n_reduced_k_graphs'] = int(n_reduced_k_graphs)
        if do_lr:
            e_m_sum = np.sum(E_lr_m, axis=1)
            support_summary['lr_raw_exposure_sum_by_subject'] = {
                s: float(e_m_sum[i]) for i, s in enumerate(subjects)
            }
            if do_total:
                support_summary['lr_exposure_share_vs_total_by_subject'] = {
                    s: float(e_m_sum[i] / E_lr_raw[i]) if E_lr_raw[i] > 0.0 else np.nan
                    for i, s in enumerate(subjects)
                }
        # Retained-stratum normalisation factors for M (both LR and triple levels, for ALL M_keep >= 1)
        # so neither pure stratum-proportion shifts nor pruned strata leak into M normalisation.
        norm_info_m = dict(norm_info)
        f_type_strat: Optional[np.ndarray] = None
        cohort_fb_m = bool(norm_info.get('cohort_fallback', False))
        strat_fb_mask = np.full(M_keep, cohort_fb_m, dtype=bool)
        ts_borrowed_mask: Optional[np.ndarray] = (
            np.full((T, M_keep), cohort_fb_m, dtype=bool) if do_triple else None
        )
        if (
            need_tmm
            and norm_info.get('fallback_reason') is None
            and M_keep >= 1
            and nonlr_strat is not None
            and lib_strat_tmm is not None
            and ncells_strat is not None
        ):
            ones_m = np.ones(S, dtype=np.float64)
            f_ps_fallback, ok_ps_m = _compute_post_stratified_tmm(
                nonlr_strat, lib_strat_tmm, ones_m,
                min_shared_genes=_MIN_TMM_SHARED_GENES,
                method=tmm_method,
            )
            f_strat, strat_fb, strat_fb_mask, strat_fb_mode, strat_fb_vec = _compute_grouped_tmm(
                nonlr_grp=nonlr_strat,
                lib_grp=lib_strat_tmm,
                ncells_grp=ncells_strat,
                group_names=retained_strata_names,
                f_fallback=f_ps_fallback if ok_ps_m else None,
                method=tmm_method,
                use_median_fallback=False,
            )
            norm_info_m['stratum_fallback_mode'] = strat_fb_mode
            norm_info_m['stratum_fallback_factors'] = {
                s: float(v) for s, v in zip(subjects, strat_fb_vec)
            }
            norm_info_m['stratum_fallbacks'] = strat_fb
            norm_info_m['by_stratum'] = {
                nm: {s: float(f_strat[si, mi]) for si, s in enumerate(subjects)}
                for mi, nm in enumerate(retained_strata_names)
            }
            if strat_fb:
                shown_s = list(strat_fb.items())[:6]
                det_s = ', '.join(f'{k} ({v})' for k, v in shown_s)
                if len(strat_fb) > 6:
                    det_s += f', ... (+{len(strat_fb) - 6} more)'
                warnings.warn(
                    f"compareLARISCounts (estimand='matched'): per-stratum {tmm_method} "
                    f"fell back to {strat_fb_mode} for {len(strat_fb)}/{M_keep} retained "
                    f"stratum(a): {det_s}. Affected rows are flagged with norm_fallback=True; "
                    f"see .attrs['norm_factors']['stratum_fallbacks'].",
                    UserWarning,
                    stacklevel=2,
                )
            if (
                do_triple
                and types is not None
                and nonlr_type_strat is not None
                and lib_type_strat is not None
                and ncells_type_strat is not None
            ):
                f_type_strat, ts_fb, ts_borrowed_mask = _compute_matched_type_stratum_tmm(
                    nonlr_type_strat=nonlr_type_strat,
                    lib_type_strat=lib_type_strat,
                    ncells_type_strat=ncells_type_strat,
                    types=types,
                    stratum_names=retained_strata_names,
                    f_strat_all=f_strat,
                    method=tmm_method,
                )
                norm_info_m['type_stratum_fallbacks'] = ts_fb
                norm_info_m['by_type_stratum'] = {
                    tname: {
                        sname: {s: float(f_type_strat[si, ti, mi]) for si, s in enumerate(subjects)}
                        for mi, sname in enumerate(retained_strata_names)
                    }
                    for ti, tname in enumerate(types)
                }
                cross_type_fb = sorted(
                    tn for tn, d_m in ts_fb.items()
                    if any(not r.startswith('type_post_stratified:') for r in d_m.values())
                )
                own_type_ps_fb = sorted(
                    tn for tn, d_m in ts_fb.items()
                    if tn not in cross_type_fb and any(r.startswith('type_post_stratified:') for r in d_m.values())
                )
                if cross_type_fb:
                    warnings.warn(
                        f"compareLARISCounts (estimand='matched'): per-(type, stratum) {tmm_method} "
                        f"used borrowed median (or unit 1.0) fallback for "
                        f"{len(cross_type_fb)}/{len(types)} cell type(s): "
                        f"{cross_type_fb[:6]}"
                        f"{'...' if len(cross_type_fb) > 6 else ''}. "
                        f"Affected rows are flagged with norm_fallback=True; "
                        f"see .attrs['norm_factors']['type_stratum_fallbacks'].",
                        UserWarning,
                        stacklevel=2,
                    )
                if own_type_ps_fb:
                    warnings.warn(
                        f"compareLARISCounts (estimand='matched'): per-(type, stratum) {tmm_method} "
                        f"pooled across retained strata within each type (type_post_stratified, "
                        f"own-type counts only) for {len(own_type_ps_fb)}/{len(types)} cell type(s): "
                        f"{own_type_ps_fb[:6]}"
                        f"{'...' if len(own_type_ps_fb) > 6 else ''}. "
                        f"See .attrs['norm_factors']['type_stratum_fallbacks'].",
                        UserWarning,
                        stacklevel=2,
                    )
        else:
            f_strat = np.repeat(f_subj[:, None], M_keep, axis=1)
            if do_triple:
                assert f_type is not None
                f_type_strat = np.repeat(f_type[:, :, None], M_keep, axis=2)
                tf_m = np.asarray(norm_info.get('type_fallback_mask', [False] * T), dtype=bool)
                ts_borrowed_mask = np.repeat((cohort_fb_m | tf_m)[:, None], M_keep, axis=1)

        attrs_m = dict(
            shared_attrs_base,
            norm_factors=norm_info_m,
            estimand='matched',
            m_support_summary=support_summary,
        )

        if do_lr:
            assert lr_keys is not None
            pos_sm = E_lr_m > 0.0
            a_lr_m = np.where(pos_sm, A_lr_m / np.maximum(E_lr_m, 1e-300), 0.0)
            c_lr_m = np.where(pos_sm, C_lr_m / np.maximum(E_lr_m, 1e-300), 0.0)
            f_strat_3 = np.broadcast_to(f_strat[None, :, :], (n_pairs, S, M_keep))
            lr_m = _evaluate_matched_ql(
                N_raw_sm=N_lr_m,
                E_raw_sm=np.broadcast_to(E_lr_m[None, :, :], (n_pairs, S, M_keep)).copy(),
                f_A=f_strat_3,
                f_B=f_strat_3,
                sum_CL_sm=sum_CL_lr_m,
                sum_CR_sm=sum_CR_lr_m,
                sum_sA_sm=np.broadcast_to(sum_s_lr_m[None, :, :], (n_pairs, S, M_keep)),
                sum_sB_sm=np.broadcast_to(sum_s_lr_m[None, :, :], (n_pairs, S, M_keep)),
                a_raw_sm=np.broadcast_to(a_lr_m[None, :, :], (n_pairs, S, M_keep)),
                b_raw_sm=np.broadcast_to(a_lr_m[None, :, :], (n_pairs, S, M_keep)),
                c_raw_sm=np.broadcast_to(c_lr_m[None, :, :], (n_pairs, S, M_keep)),
                homotypic=homo_lr,
                row_keys=lr_keys,
                strata_weights_mode=strataWeights,
                design=design,
                col_names=col_names,
                alt_conditions=alt_conds,
                reference_condition=referenceCondition,
                contrast=contrast,
                min_expected_eff=minExpectedEffectiveCount,
                abundance_trend=abundanceTrend,
                poisson_bound=poissonBound,
                disp_interval=dispInterval,
                disp_tol=dispTol,
                min_row_sum=minDispRowSum,
                prior_count=priorCount,
                fdr_scope='global',
                fdr_level=fdrLevel,
                fdr_method=fdrMethod,
                screen=screen,
                lr_table=None,
                is_triple=False,
                subjects=subjects,
                stratum_names=retained_strata_names,
                return_effective_counts=returnEffectiveCounts,
                robust=robust_resolved,
                winsor_tail_p=winsorTailP,
                variance_prior=vp_resolved,
                strat_fallback_mask=strat_fb_mask,
                cohort_fallback=cohort_fb_m,
                T1_raw_sm=T1_lr_m,
                T2_raw_sm=T2_lr_m,
                # the accounting of U - M needs the total analysis' inputs
                total_factor=(np.broadcast_to((f_subj * f_subj)[None, :], (n_pairs, S))
                              if do_total and returnEffectiveCounts else None),
                total_N=N_lr_all if do_total and returnEffectiveCounts else None,
                total_E_raw=(np.broadcast_to(E_lr_raw[None, :], (n_pairs, S))
                             if do_total and returnEffectiveCounts else None),
            )
            lr_m.attrs.update(attrs_m)
        else:
            lr_m = _format_empty_table(triple=False, matched=True)
            lr_m.attrs.update(attrs_m)

        if do_triple:
            assert f_type_strat is not None and types is not None
            # Warn when stratum pruning eliminates ALL cells of a present cell type in any subject
            if ncells_type is not None and ncells_type_strat is not None:
                ret_by_type = ncells_type_strat.sum(axis=2)  # (S, T)
                pruned_out = (ncells_type > 0) & (ret_by_type == 0)
                if np.any(pruned_out):
                    pruned_types = [
                        types[ti] for ti in range(T) if bool(np.any(pruned_out[:, ti]))
                    ]
                    n_affected = int(
                        np.sum(np.isin(a_grid, np.flatnonzero(pruned_out.any(axis=0)))
                               | np.isin(b_grid, np.flatnonzero(pruned_out.any(axis=0))))
                    )
                    warnings.warn(
                        f"compareLARISCounts (estimand='matched'): common-support stratum "
                        f"pruning left 0 retained cells in >= 1 subject for cell type(s) "
                        f"{pruned_types[:10]}{'...' if len(pruned_types) > 10 else ''}, "
                        f"dropping {n_affected} triple row(s) with n_strata=0.",
                        UserWarning,
                        stacklevel=2,
                    )
            B_tr_m = np.transpose(A_tr_m, (1, 0, 2, 3))
            f_tsm_t = np.transpose(f_type_strat, (1, 0, 2))  # (T, S, M_keep)
            empty_3d = np.empty((0, S, M_keep), dtype=np.float64)
            tr_m = _evaluate_matched_ql(
                N_raw_sm=N_tr_m.reshape(n_tr, S, M_keep),
                E_raw_sm=empty_3d,
                f_A=empty_3d,
                f_B=empty_3d,
                sum_CL_sm=empty_3d,
                sum_CR_sm=empty_3d,
                sum_sA_sm=empty_3d,
                sum_sB_sm=empty_3d,
                a_raw_sm=empty_3d,
                b_raw_sm=empty_3d,
                c_raw_sm=empty_3d,
                homotypic=homo_tr,
                row_keys=tr_keys,
                strata_weights_mode=strataWeights,
                design=design,
                col_names=col_names,
                alt_conditions=alt_conds,
                reference_condition=referenceCondition,
                contrast=contrast,
                min_expected_eff=minExpectedEffectiveCount,
                abundance_trend=abundanceTrend,
                poisson_bound=poissonBound,
                disp_interval=dispInterval,
                disp_tol=dispTol,
                min_row_sum=minDispRowSum,
                prior_count=priorCount,
                fdr_scope=fdrScope,
                fdr_level=fdrLevel,
                fdr_method=fdrMethod,
                screen=screen,
                lr_table=lr_m if do_lr else None,
                is_triple=True,
                subjects=subjects,
                stratum_names=retained_strata_names,
                return_effective_counts=returnEffectiveCounts,
                compact_triple={
                    'a_grid': a_grid,
                    'b_grid': b_grid,
                    'lig_p': lig_idx[p_grid],
                    'rec_p': rec_idx[p_grid],
                    'E_tr_m': E_tr_m,
                    'A_tr_m': A_tr_m,
                    'B_tr_m': B_tr_m,
                    'C_tr_m': C_tr_m,
                    'f_tsm': f_tsm_t,
                    'sum_gene_t_m': sum_gene_t_m,
                    'sum_s_t_m': sum_s_t_m,
                    'ts_borrowed': ts_borrowed_mask if ts_borrowed_mask is not None else np.zeros((T, M_keep), dtype=bool),
                },
                robust=robust_resolved,
                winsor_tail_p=winsorTailP,
                variance_prior=vp_resolved,
                cohort_fallback=cohort_fb_m,
                T1_raw_sm=None if T1_tr_m is None else T1_tr_m.reshape(n_tr, S, M_keep),
                T2_raw_sm=None if T2_tr_m is None else T2_tr_m.reshape(n_tr, S, M_keep),
                total_factor=(f_type.T[a_grid, :] * f_type.T[b_grid, :]
                              if do_total and returnEffectiveCounts else None),
                total_N=(N_tr_all.reshape(n_tr, S)
                         if do_total and returnEffectiveCounts else None),
                total_E_raw=(E_tr_raw[a_grid, b_grid, :]
                             if do_total and returnEffectiveCounts else None),
            )
            tr_m.attrs.update(attrs_m)
        else:
            tr_m = _format_empty_table(triple=True, matched=True)
            tr_m.attrs.update(attrs_m)

    if estimand == 'total':
        assert lr_u is not None and tr_u is not None
        return lr_u, tr_u
    if estimand == 'matched':
        assert lr_m is not None and tr_m is not None
        return lr_m, tr_m
    assert lr_u is not None and tr_u is not None and lr_m is not None and tr_m is not None
    return BothComparisons(total=(lr_u, tr_u), matched=(lr_m, tr_m))
