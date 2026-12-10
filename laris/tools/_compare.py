"""
Internal implementation for compareLARIS().

Multi-condition comparison of per-sample LARIS results via per-sample
median-centred log scores, subject-level aggregation, and an
empirical-Bayes moderated t-test (limma-style).

Why this design (validated in analysis/comparelaris_calibration.py and on
the Kuppe MI and Satb2 Slide-seqV2 datasets):

1. **Within-sample normalisation.** Since S1a each sample is divided by
   a median-of-ratios size factor over the rows non-zero in every sample,
   then one shared floor is added before the log (``'sizefactor'``); in
   0.15.0, ``log(score + eps)`` minus the sample's median log-score
   (``'auto'``). Both remove any per-sample multiplicative factor exactly
   (step-3.5 rescaling, depth, batch); the size factor also keeps its
   scale when depth empties a sample's low tail, which moved the 'auto'
   floor. Ranking scores across samples, by contrast, is shifted
   coherently by per-sample scale and confounds condition with
   processing batch.
2. **Subject-level aggregation (the pseudobulk principle).** All rows of
   a subject - cell-type pairs and technical-replicate slices alike - are
   averaged to one value per (subject, LR pair) before testing, so the
   subject is the unit of inference and pseudoreplication is impossible.
   Feeding pairs x samples rows into one regression instead inflates the
   false-positive rate to ~34% in simulation and called 64% of all LR
   pairs "significant" on a real 5v5 knockout design.
3. **Moderated t.** Per-LR variances are shrunk toward a prior fitted
   across the LR pairs that keep the moderated t (Smyth 2004 moments
   estimator; since S1a the detection-routed rows are left out of the
   fit, whose floor jumps had moved the prior; since S1a the prior
   variance follows a trend in the row's mean centred value, as limma's
   eBayes(trend=TRUE)), recovering power
   at the 3-5 subjects per condition typical of spatial cohorts while
   keeping calibration (verified: 3-6% false-positive rate at nominal 5%
   in every simulated null, including condition-confounded rescale
   drift).
"""

import functools
import math
import warnings

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special
from scipy.optimize import brentq
from scipy.stats import chi2, f as f_dist, fisher_exact, rankdata, t as t_dist, trim_mean
from statsmodels.stats.multitest import multipletests

#: Added to scores before the log transform. Scores are non-negative;
#: zeros (absent / prefiltered interactions) map to the floor log(eps).
_LOG_EPS = 1e-8

#: Minimum number of rows non-zero in every sample for median-of-ratios
#: size factors; below it logPseudocount='sizefactor' falls back to 'auto'.
_SF_MIN_ROWS = 50


def _equivariant_centred(values, log_pseudocount='auto'):
    """Centred log transform of one sample's scores; returns (centred, eps).

    The shared core of compareLARIS and compareLARISMatched: with
    ``log_pseudocount='auto'`` the floor is half the 5th percentile of the
    sample's non-zero values, which is scale-equivariant, so the centring
    cancels any per-sample multiplicative factor exactly at any sparsity.
    """
    values = np.asarray(values, dtype=float)
    non_zero = values[values > 0]
    if log_pseudocount == 'auto':
        eps = 0.5 * np.quantile(non_zero, 0.05) if non_zero.size else _LOG_EPS
    else:
        eps = float(log_pseudocount)
    logs = np.log(values + eps)
    return logs - np.median(logs), eps


def _size_factor_centred(results, scoreCol):
    """Median-of-ratios normalisation shared by all samples.

    Returns ``({sample: centred_values}, info)`` or ``(None, info)`` when
    fewer than ``_SF_MIN_ROWS`` rows are non-zero in every sample.

    sf_s is the median, over the rows non-zero in every sample, of the
    sample's score divided by the row's geometric mean across samples
    (Anders & Huber 2010). The centred value is log(score / sf_s + c),
    with c half the 5th percentile of the non-zero normalised scores pooled
    over all samples - one shared, label-blind floor. Multiplying one
    sample by k multiplies every normalised score (and c) by k^(1/S), a
    shift shared by all samples, so effects and tests are exactly
    unchanged at any sparsity. Unlike the per-sample 'auto' floor, depth
    that empties the low tail of one sample does not move its scale.
    """
    keys = ['sender', 'receiver', 'interaction_name']
    per_sample = {}
    joint = None
    for name, df in results.items():
        s = df[keys + [scoreCol]].copy()
        s[scoreCol] = s[scoreCol].astype(float)
        idx = pd.MultiIndex.from_frame(s[keys].astype(str))
        vals = pd.Series(s[scoreCol].to_numpy(), index=idx)
        vals = vals.groupby(level=[0, 1, 2]).mean()
        per_sample[name] = vals
        pos = set(vals.index[vals.to_numpy() > 0])
        joint = pos if joint is None else (joint & pos)
    n_joint = len(joint) if joint is not None else 0
    info = {'n_joint_rows': n_joint}
    if n_joint < _SF_MIN_ROWS:
        return None, info
    joint_idx = pd.MultiIndex.from_tuples(sorted(joint))
    logs = pd.DataFrame({name: np.log(v.reindex(joint_idx).to_numpy(float))
                         for name, v in per_sample.items()}, index=joint_idx)
    log_ratio = logs.sub(logs.mean(axis=1), axis=0)
    sf = np.exp(log_ratio.median(axis=0))
    info['size_factors'] = sf.to_dict()
    normalised = {name: df[scoreCol].to_numpy(dtype=float) / sf[name]
                  for name, df in results.items()}
    pooled = np.concatenate([v[v > 0] for v in normalised.values()])
    c = 0.5 * np.quantile(pooled, 0.05)
    info['floor'] = float(c)
    return {name: np.log(v + c) for name, v in normalised.items()}, info


def _assemble_comparison_data(results, conditionMap, sampleToSubject, scoreCol,
                              log_pseudocount='sizefactor'):
    """
    Concat per-sample LARIS celltype results into a single long-format
    DataFrame with per-sample median-centred log scores. Keeps slice-level
    rows (aggregation to subjects happens at test time).

    ``log_pseudocount='sizefactor'`` (default since S1a) normalises every
    sample by a median-of-ratios size factor and adds one shared floor
    (:func:`_size_factor_centred`); with fewer than ``_SF_MIN_ROWS`` rows
    non-zero in every sample it falls back to 'auto' with a warning.

    ``log_pseudocount='auto'`` uses a per-sample, scale-EQUIVARIANT floor:
    half the 5th percentile of the sample's non-zero scores. Because the
    floor multiplies by c whenever the scores do,
    ``log(c*score + c*eps) = log(c) + log(score + eps)`` - an additive
    shift on every entry, zeros included, which the median then removes.
    That makes the centring cancel a per-sample scale factor exactly at
    ANY sparsity, where a fixed floor only cancels it while the median
    sits on a real score (measured on a 90%-zero Slide-seqV2 design: a 3x
    condition-confounded factor moved effects by up to 1.05 under the
    fixed floor and by 3.6e-15 under the equivariant one). The 5th
    percentile, not the minimum: the minimum hangs on a single entry
    (sd of log-eps 0.70 under 80% subsampling, against 0.11-0.56 for low
    quantiles). Pass a float for the old fixed-floor behaviour.
    """
    for sample_name in results:
        if sample_name not in conditionMap:
            raise ValueError(
                f"Sample '{sample_name}' not found in conditionMap. "
                f"All samples in results must have a condition mapping."
            )

    sf_centred = None
    if log_pseudocount == 'sizefactor':
        sf_centred, sf_info = _size_factor_centred(results, scoreCol)
        if sf_centred is None:
            warnings.warn(
                f"logPseudocount='sizefactor' needs at least {_SF_MIN_ROWS} "
                f"rows non-zero in every sample for median-of-ratios size "
                f"factors; found {sf_info['n_joint_rows']}. Falling back to "
                f"logPseudocount='auto' (per-sample floor). The comparison is "
                f"then NOT protected against depth differences between the "
                f"groups: shallower samples lose their low scores and their "
                f"floor moves, so effects can follow depth. Compare depth "
                f"between the groups (counts or genes per cell, within cell "
                f"types) before reading changes that go in its direction.",
                UserWarning,
            )
            log_pseudocount = 'auto'

    frames = []
    at_floor = []
    for sample_name, df in results.items():
        sub = df[['sender', 'receiver', 'ligand', 'receptor',
                   'interaction_name', scoreCol]].copy()
        sub = sub.rename(columns={scoreCol: 'score'})
        values = sub['score'].to_numpy(dtype=float)
        if sf_centred is not None:
            centred_vals = sf_centred[sample_name]
        else:
            centred_vals, eps = _equivariant_centred(values, log_pseudocount)
            if log_pseudocount == 'auto' and not (values > 0).any():
                at_floor.append(sample_name)
            logs = np.log(values + eps)
            centre = np.median(logs)
            # With a FIXED floor the centring only cancels a per-sample
            # scale factor while the median sits on a real score; once the
            # median is the floor itself, the subtraction is a shared
            # constant and cancels nothing. The equivariant 'auto' floor
            # has no such regime (the floor scales with the sample), so the
            # warning only applies to fixed floors.
            if log_pseudocount != 'auto' and np.isclose(centre, np.log(eps)):
                at_floor.append(sample_name)
        sub['centred'] = centred_vals
        sub['detected'] = values > 0
        sub['sample'] = sample_name
        sub['condition'] = conditionMap[sample_name]
        frames.append(sub)

    if at_floor:
        if log_pseudocount == 'auto':
            warnings.warn(
                f"{len(at_floor)} sample(s) have no non-zero interaction "
                f"scores at all (e.g. {', '.join(map(str, at_floor[:3]))}"
                f"{', ...' if len(at_floor) > 3 else ''}); a fixed floor of "
                f"{_LOG_EPS} was used for them.",
                UserWarning,
            )
        else:
            warnings.warn(
                f"{len(at_floor)} of {len(results)} sample(s) have more than "
                f"half their interaction scores at exactly zero, so the "
                f"per-sample median used for centring is the fixed "
                f"pseudocount rather than a real score (e.g. "
                f"{', '.join(map(str, at_floor[:3]))}"
                f"{', ...' if len(at_floor) > 3 else ''}). With a fixed "
                f"floor the centring then cancels no per-sample scale "
                f"factor. Use logPseudocount='auto' for a scale-equivariant "
                f"floor that cancels it exactly at any sparsity.",
                UserWarning,
            )

    long_df = pd.concat(frames, ignore_index=True)
    # the normalisation actually used ('sizefactor', or 'auto' / a float
    # after the fallback), read by compare_laris_internal for variancePrior
    long_df.attrs['normalisation'] = ('sizefactor' if sf_centred is not None
                                      else log_pseudocount)

    if sampleToSubject is not None:
        missing = set(long_df['sample'].unique()) - set(sampleToSubject.keys())
        if missing:
            raise ValueError(
                f"Samples {missing} not found in sampleToSubject. "
                f"All samples must have a subject mapping."
            )
        long_df['subject'] = long_df['sample'].map(sampleToSubject)
    else:
        warnings.warn(
            "sampleToSubject not provided — each sample is treated as an independent "
            "biological replicate. If your samples include technical replicates "
            "(e.g., multiple slices from the same subject), provide sampleToSubject "
            "to avoid pseudoreplication.",
            UserWarning,
        )
        long_df['subject'] = long_df['sample']

    return long_df


def _fit_variance_prior(s2, df):
    """Smyth (2004) moments estimator for the scaled-inverse-chi2 variance
    prior. Returns (d0, s2_0); d0 = inf means no shrinkage (degenerate fit).

    ``df`` may be a scalar or an array aligned with ``s2`` (subjects per
    test can differ when some subjects lack an LR pair entirely).
    """
    s2 = np.asarray(s2, dtype=float)
    df = np.broadcast_to(np.asarray(df, dtype=float), s2.shape)
    ok = np.isfinite(s2) & (s2 > 0) & (df > 0)
    if ok.sum() < 3:
        med = float(np.median(s2[ok])) if ok.any() else 1.0
        return np.inf, med
    s2, df = s2[ok], df[ok]
    z = np.log(s2)
    e = z - special.digamma(df / 2) + np.log(df / 2)
    emean = e.mean()
    evar = e.var(ddof=1) - special.polygamma(1, df / 2).mean()
    if evar <= 0:
        return np.inf, float(np.exp(emean))
    x = 2.0 / evar
    for _ in range(50):
        tri = special.polygamma(1, x / 2)
        step = tri * (1 - tri / evar) / special.polygamma(2, x / 2) * 2
        x = max(x + step, 0.05)
    d0 = float(x)
    s2_0 = float(np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2)))
    return d0, s2_0


def _trigamma_inverse(x):
    """limma::trigammaInverse (limma 3.58.1) for one positive number."""
    x = float(x)
    if x > 1e7:
        return 1.0 / np.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(51):
        tri = special.polygamma(1, y)
        dif = tri * (1.0 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if -dif / y < 1e-8:
            break
    return float(y)


class _KnotsAtBoundary(ValueError):
    """Every interior knot ties with one boundary knot (R's ns() stops)."""


def _ns_knots(x, df):
    """Knots of R's ``splines::ns(x, df=df, intercept=TRUE)``: the range
    of x as boundary knots and ``df - 2`` interior knots at equally spaced
    quantiles (R's type-7 quantile, numpy's default).

    Ties are handled as in R 4.3 ``ns()``: an interior knot equal to a
    boundary knot (many tied covariate values at the minimum or maximum)
    is moved inside by 1/8 of the gap to the nearest other interior knot,
    left boundary first. If every interior knot equals that boundary knot,
    R stops ("all interior knots match left/right boundary knot");
    here :class:`_KnotsAtBoundary` is raised for the caller to handle.
    """
    n_interior = df - 2
    lo, hi = float(np.min(x)), float(np.max(x))
    inner = (np.quantile(x, np.linspace(0.0, 1.0, n_interior + 2)[1:-1])
             if n_interior > 0 else np.empty(0))
    if inner.size and (inner.min() == lo or inner.max() == hi):
        if inner.min() == lo:
            i = inner == lo
            if i.all():
                raise _KnotsAtBoundary("all interior knots match left "
                                       "boundary knot")
            inner[i] = inner[i] + (inner[inner > lo].min() - lo) / 8
        if inner.max() == hi:
            i = inner == hi
            if i.all():
                raise _KnotsAtBoundary("all interior knots match right "
                                       "boundary knot")
            inner[i] = inner[i] - (hi - inner[inner < hi].max()) / 8
    return np.concatenate([[lo], inner, [hi]])


def _ns_basis(x, knots):
    """A basis of the natural cubic splines with these knots (ESL
    eq. 5.4-5.5): the same function space as R's ``ns(intercept=TRUE)``
    with the same knots, so least-squares fits and predictions agree.
    Linear beyond the boundary knots, as R's predict.ns. x and the knots
    are rescaled to [0, 1] first for conditioning (the space is invariant
    to an affine change of x)."""
    lo, hi = knots[0], knots[-1]
    span = (hi - lo) if hi > lo else 1.0
    u = (np.asarray(x, dtype=float) - lo) / span
    k = (np.asarray(knots, dtype=float) - lo) / span
    cols = [np.ones_like(u), u]
    if k.size > 2:
        def d(j):
            return ((np.maximum(u - k[j], 0.0) ** 3
                     - np.maximum(u - k[-1], 0.0) ** 3) / (k[-1] - k[j]))
        last = d(k.size - 2)
        for j in range(k.size - 2):
            if k[j] < k[-1]:
                cols.append(d(j) - last)
    return np.column_stack(cols)


def _fit_fdist(x, df1, covariate=None):
    """limma 3.58.1 ``fitFDist`` (non-robust), with an optional covariate.

    Returns ``(df2, scale, predict)``: the prior degrees of freedom, the
    prior variance for every input row (a trend when a covariate is
    given), and a function giving the prior variance at new covariate
    values (constant without a covariate). Mirrors limma line by line:
    rows with a finite, non-negative variance and df > 0 are fitted;
    variances are floored at 1e-5 x their median; the trend is a natural
    cubic spline in the covariate with ``1 + (n>=3) + (n>=6) + (n>=30)``
    degrees of freedom (capped at the number of distinct covariate
    values); the excess variance of the log-variances gives df2, and
    df2 = inf (no evidence of variance differences beyond chi-square
    noise) gives a prior equal to the trend itself (limma: ``exp(emean)``,
    or the mean variance without a covariate).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    df1 = np.broadcast_to(np.asarray(df1, dtype=float), x.shape).copy()
    if n == 0:
        return np.nan, np.full(0, np.nan), lambda c: np.full(np.size(c), np.nan)
    if n == 1:
        return 0.0, x.copy(), lambda c: np.full(np.size(c), x[0])
    cov = None if covariate is None else np.asarray(covariate, dtype=float)
    if cov is not None:
        if np.isnan(cov).any():
            raise ValueError("NA covariate values not allowed")
        fin = np.isfinite(cov)
        if not fin.all():
            cov = cov.copy()
            if fin.any():
                r0, r1 = cov[fin].min(), cov[fin].max()
                cov[cov == -np.inf] = r0 - 1
                cov[cov == np.inf] = r1 + 1
            else:
                cov = np.sign(cov)
    ok = np.isfinite(df1) & (df1 > 1e-15) & np.isfinite(x) & (x > -1e-15)
    nok = int(ok.sum())
    if nok == 1:
        val = x[ok][0]
        return 0.0, np.full(n, val), lambda c: np.full(np.size(c), val)
    if nok == 0:
        return np.nan, np.full(n, np.nan), lambda c: np.full(np.size(c), np.nan)
    xo, d = x[ok], df1[ok]
    splinedf = 1
    if cov is not None:
        co = cov[ok]
        splinedf = 1 + (nok >= 3) + (nok >= 6) + (nok >= 30)
        splinedf = min(splinedf, np.unique(co).size)
        if splinedf < 2:
            df2, scale, _ = _fit_fdist(x, df1, None)
            return df2, scale, lambda c: np.full(np.size(c), scale[0])
    xo = np.maximum(xo, 0.0)
    m = float(np.median(xo))
    if m == 0:
        warnings.warn("More than half of residual variances are exactly "
                      "zero: the variance prior is unreliable.", UserWarning)
        m = 1.0
    xo = np.maximum(xo, 1e-5 * m)
    e = np.log(xo) - special.digamma(d / 2) + np.log(d / 2)
    if splinedf == 1:
        emean_ok = np.full(nok, e.mean())
        evar = float(np.sum((e - e.mean()) ** 2) / (nok - 1))
        knots, coef = None, None
    else:
        try:
            knots = _ns_knots(co, splinedf)
        except _KnotsAtBoundary as err:
            # R's ns() stops here and limma's fitFDist reports "Problem
            # with covariate"; fall back to the constant prior instead.
            warnings.warn(f"The abundance covariate is too concentrated "
                          f"for a spline trend ({err}); using a constant "
                          f"variance prior.", UserWarning)
            return _fit_fdist(x, df1, None)
        X = _ns_basis(co, knots)
        coef, _, rank, _ = np.linalg.lstsq(X, e, rcond=None)
        emean_ok = X @ coef
        evar = float(np.sum((e - emean_ok) ** 2) / (nok - rank))
    evar -= float(np.mean(special.polygamma(1, d / 2)))

    def emean_at(c):
        if knots is None:
            return np.full(np.size(c), emean_ok[0])
        return _ns_basis(np.asarray(c, dtype=float), knots) @ coef

    emean = np.empty(n)
    emean[ok] = emean_ok
    if nok < n:
        emean[~ok] = (emean_at(cov[~ok]) if knots is not None
                      else emean_ok[0])
    if evar > 0:
        df2 = 2.0 * _trigamma_inverse(evar)
        adj = special.digamma(df2 / 2) - np.log(df2 / 2)
        scale = np.exp(emean + adj)
        return df2, scale, lambda c: np.exp(emean_at(c) + adj)
    if knots is None:
        s20 = float(np.mean(xo))
        return np.inf, np.full(n, s20), lambda c: np.full(np.size(c), s20)
    return np.inf, np.exp(emean), lambda c: np.exp(emean_at(c))


@functools.lru_cache(maxsize=1)
def _gl128_unit() -> Tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(128)
    return 0.5 * (x + 1.0), 0.5 * w


def _winsorized_logf_moments(
    df1: float,
    df2: float,
    wtp: Tuple[float, float],
) -> Tuple[float, float]:
    """Exact Winsorised mean and variance of ``log F(df1, df2)`` via 128-pt GL."""
    gl_nodes, gl_weights = _gl128_unit()
    p_lo, p_hi = float(wtp[0]), 1.0 - float(wtp[1])
    if np.isinf(df2):
        fq = chi2.ppf(np.array([p_lo, p_hi]), df1) / df1
    else:
        fq = f_dist.ppf(np.array([p_lo, p_hi]), df1, df2)
    zq = np.log(fq)
    q = fq / (1.0 + fq)
    q21 = float(q[1] - q[0])
    nodes = q[0] + q21 * gl_nodes
    one_minus = 1.0 - nodes
    fnodes = nodes / one_minus
    znodes = np.log(fnodes)
    if np.isinf(df2):
        pdf = df1 * chi2.pdf(fnodes * df1, df1) / (one_minus * one_minus)
    else:
        pdf = f_dist.pdf(fnodes, df1, df2) / (one_minus * one_minus)
    wts = np.array([float(wtp[0]), float(wtp[1])], dtype=np.float64)
    mean = q21 * float(np.sum(gl_weights * pdf * znodes)) + float(np.sum(zq * wts))
    var = q21 * float(np.sum(gl_weights * pdf * ((znodes - mean) ** 2))) + float(
        np.sum(((zq - mean) ** 2) * wts)
    )
    return mean, var


def _clowess_lowest(
    x: np.ndarray,
    y: np.ndarray,
    xs: float,
    nleft: int,
    nright: int,
    rw: np.ndarray,
    userw: bool,
) -> Tuple[float, bool]:
    """Vectorised pure-NumPy port of Cleveland's ``lowest`` (R ``stats/src/lowess.c``)."""
    n = x.size
    rng = float(x[n - 1] - x[0])
    h = max(xs - float(x[nleft]), float(x[nright]) - xs)
    if h <= 0.0:
        hi = int(np.searchsorted(x, xs, side='right'))
        yw = y[nleft:hi]
        if yw.size == 0:
            return 0.0, False
        if userw:
            w = rw[nleft:hi]
            a = float(w.sum())
            return (float(np.dot(w, yw) / a), True) if a > 0.0 else (0.0, False)
        return float(yw.sum() / yw.size), True

    h9 = 0.999 * h
    h1 = 0.001 * h
    hi = int(np.searchsorted(x, xs + h9, side='right'))
    xw = x[nleft:hi]
    yw = y[nleft:hi]
    r = np.abs(xw - xs)
    keep = r <= h9
    if not np.all(keep):
        xw = xw[keep]
        yw = yw[keep]
        r = r[keep]
        rww = rw[nleft:hi][keep] if userw else None
    else:
        rww = rw[nleft:hi] if userw else None
    if xw.size == 0:
        return 0.0, False
    t = r / h
    w = np.where(r <= h1, 1.0, (1.0 - t * t * t) ** 3)
    if rww is not None:
        w = w * rww
    a = float(w.sum())
    if a <= 0.0:
        return 0.0, False
    w /= a
    ax = float(np.dot(w, xw))
    b = xs - ax
    dx = xw - ax
    c = float(np.dot(w, dx * dx))
    if math.sqrt(c) > 0.001 * rng:
        b /= c
        w = w * (b * dx + 1.0)
    return float(np.dot(w, yw)), True


def _clowess_sorted(
    x: np.ndarray,
    y: np.ndarray,
    f: float = 0.4,
    nsteps: int = 3,
    delta: float = None,
) -> np.ndarray:
    """Pure-NumPy port of R ``stats::lowess`` (``clowess``) on sorted ``x``.

    Shifts ``x`` by ``x[0]`` internally to prevent floating-point cancellation
    on large-offset covariates while remaining mathematically shift-invariant
    (more accurate than R's unshifted ``lowess.c`` at large offsets). Constant
    ``x`` runs the full bisquare robustness loop just as in R. Matches R
    ``stats::lowess`` to ``~1e-13`` on well-conditioned inputs (``n >= 10``)
    and heavy tie blocks; note that ``ns == 3`` (e.g. ``n in {8, 9}`` at
    ``f = 0.4`` under custom ``winsorTailP >= 1/n``) yields degenerate 2-point
    local interpolation with ``O(eps_mach)`` residuals, and on ``10-12`` row
    robust EB tables R ``limma`` itself moves up to ``~1.2%`` in ``df2.shrunk``
    under 1-ULP input perturbations.
    """
    x_raw = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = x_raw.size
    if n < 2:
        return y_arr.copy()
    x_arr = x_raw - x_raw[0]
    rng = float(x_arr[n - 1])
    if delta is None:
        delta = 0.01 * rng
    ns = max(2, min(n, int(f * n + 1e-7)))
    ys = np.empty(n, dtype=np.float64)
    rw = np.ones(n, dtype=np.float64)
    for it in range(1, int(nsteps) + 2):
        nleft = 0
        nright = ns - 1
        last = -1
        i = 0
        while True:
            while nright < n - 1 and (x_arr[i] - x_arr[nleft]) > (x_arr[nright + 1] - x_arr[i]):
                nleft += 1
                nright += 1
            val, ok = _clowess_lowest(x_arr, y_arr, float(x_arr[i]), nleft, nright, rw, it > 1)
            ys[i] = val if ok else y_arr[i]
            if last < i - 1:
                denom = x_arr[i] - x_arr[last]
                alpha = (x_arr[last + 1:i] - x_arr[last]) / denom
                ys[last + 1:i] = alpha * ys[i] + (1.0 - alpha) * ys[last]
            last = i
            cut = x_arr[last] + delta
            eq_end = int(np.searchsorted(x_arr, x_arr[last], side='right'))
            if eq_end > last + 1:
                ys[last + 1:eq_end] = ys[last]
                last = eq_end - 1
            nxt = int(np.searchsorted(x_arr, cut, side='right'))
            i = max(last + 1, nxt - 1)
            if last >= n - 1:
                break
        if it > nsteps:
            break
        res = np.abs(y_arr - ys)
        res_s = np.sort(res)
        m1 = n // 2
        cmad = 3.0 * (res_s[m1] + res_s[m1 - 1]) if (n % 2 == 0) else 6.0 * res_s[m1]
        if cmad <= 1e-7 * float(res.mean()):
            break
        c9 = 0.999 * cmad
        c1 = 0.001 * cmad
        rw = np.where(res <= c1, 1.0, np.where(res > c9, 0.0, (1.0 - (res / cmad) ** 2) ** 2))
    return ys


def _approx_rule2_ties_mean(
    x: np.ndarray, y: np.ndarray, xout: np.ndarray
) -> np.ndarray:
    """Mirror R ``approx(x, y, xout=xout, rule=2, ties=mean)$y``."""
    ux, inv = np.unique(x, return_inverse=True)
    if ux.size == x.size:
        order = np.argsort(x, kind='mergesort')
        return np.interp(xout, x[order], y[order])
    ysum = np.bincount(inv, weights=y, minlength=ux.size)
    ycnt = np.bincount(inv, minlength=ux.size)
    return np.interp(xout, ux, ysum / ycnt)


def _fit_fdist_robustly(
    x,
    df1,
    covariate=None,
    winsor_tail_p: Tuple[float, float] = (0.05, 0.10),
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Mirror ``limma 3.58.1::fitFDistRobustly`` (Phipson et al. 2016).

    Returns ``(df2_base, df2_shrunk, scale)`` where ``df2_base`` is the scalar
    robust prior degrees of freedom, ``df2_shrunk`` is the per-row array of
    outlier-downweighted prior degrees of freedom (``df2.shrunk`` in limma),
    and ``scale`` is the per-row prior variance trend (``scale`` in limma).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    n = x_arr.size
    if isinstance(winsor_tail_p, (int, float)):
        wtp = (float(winsor_tail_p), float(winsor_tail_p))
    else:
        wtp_seq = tuple(float(v) for v in winsor_tail_p)
        if len(wtp_seq) == 1:
            wtp = (wtp_seq[0], wtp_seq[0])
        elif len(wtp_seq) == 2:
            wtp = (wtp_seq[0], wtp_seq[1])
        else:
            raise ValueError(
                f"winsor_tail_p must have length 1 or 2; got {winsor_tail_p!r}."
            )
    if not (0.0 <= wtp[0] < 0.5 and 0.0 <= wtp[1] < 0.5 and (wtp[0] + wtp[1]) < 1.0):
        raise ValueError(
            f"winsor_tail_p entries must lie in [0, 0.5) with sum < 1; got {wtp!r}."
        )

    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return np.nan, empty, empty.copy()
    df1_arr = np.broadcast_to(np.asarray(df1, dtype=np.float64), (n,)).copy()
    cov_arr = None if covariate is None else np.asarray(covariate, dtype=np.float64)
    if cov_arr is not None:
        if cov_arr.shape != (n,):
            raise ValueError("x and covariate are different lengths.")
        if not np.all(np.isfinite(cov_arr)):
            raise ValueError("covariate contains NA or infinite values.")

    ok = np.isfinite(x_arr) & (x_arr >= 0.0) & np.isfinite(df1_arr) & (df1_arr > 1e-6)
    nok = int(np.sum(ok))
    if nok == 0:
        return np.nan, np.full(n, np.nan), np.full(n, np.nan)
    # Winsorisation cannot trim tails with <= 2 usable rows (since winsor_tail_p < 0.5).
    # Delegating directly to _fit_fdist mirrors limma::squeezeVar for n == 1 (df.prior=0)
    # and avoids edgeR 4.0.16 / limma 3.58.1 crashes on n == 2 and nok <= 2.
    if n <= 2 or nok <= 2:
        df2_nr, scale_nr, _ = _fit_fdist(x_arr, df1_arr, covariate=cov_arr)
        return float(df2_nr), np.full(n, float(df2_nr), dtype=np.float64), scale_nr

    if nok < n:
        df2_b, df2_ok, sc_ok = _fit_fdist_robustly(
            x_arr[ok],
            df1_arr[ok],
            covariate=None if cov_arr is None else cov_arr[ok],
            winsor_tail_p=wtp,
        )
        df2_shrunk = np.empty(n, dtype=np.float64)
        df2_shrunk[ok] = df2_ok
        df2_shrunk[~ok] = df2_b
        scale = np.empty(n, dtype=np.float64)
        scale[ok] = sc_ok
        if cov_arr is None:
            scale[~ok] = sc_ok[0]
        else:
            scale[~ok] = np.exp(
                _approx_rule2_ties_mean(
                    cov_arr[ok], np.log(np.maximum(sc_ok, 1e-300)), cov_arr[~ok]
                )
            )
        return float(df2_b), df2_shrunk, scale

    xw = x_arr.copy()
    med = float(np.median(xw))
    if med <= 0.0:
        warnings.warn(
            "More than half of residual variances are <= 0; falling back to "
            "non-robust fitFDist variance prior.",
            UserWarning,
            stacklevel=3,
        )
        df2_nr, scale_nr, _ = _fit_fdist(xw, df1_arr, covariate=cov_arr)
        return float(df2_nr), np.full(n, float(df2_nr), dtype=np.float64), scale_nr
    floor = med * 1e-12
    tiny = xw < floor
    if np.any(tiny):
        xw[tiny] = floor

    df2_nr, scale_nr, _ = _fit_fdist(xw, df1_arr, covariate=cov_arr)
    df2_nr = float(df2_nr)
    # Exact limma guard (for default (0.05, 0.10), activates whenever n < 10)
    if wtp[0] < 1.0 / n and wtp[1] < 1.0 / n:
        return df2_nr, np.full(n, df2_nr, dtype=np.float64), scale_nr

    # Equalise unequal df1 via exact F-distribution quantile transform
    df1max = float(np.max(df1_arr))
    unequal = df1_arr < (df1max - 1e-14)
    if np.any(unequal):
        d_sub = df1_arr[unequal]
        s_sub = scale_nr[unequal]
        f_val = xw[unequal] / np.maximum(s_sub, 1e-300)
        if np.isinf(df2_nr):
            pupper = chi2.logsf(f_val * d_sub, d_sub)
            plower = chi2.logcdf(f_val * d_sub, d_sub)
            up = pupper < plower
            f_new = np.empty_like(f_val)
            if np.any(up):
                f_new[up] = chi2.isf(np.exp(np.maximum(pupper[up], -740.0)), df1max) / df1max
            if np.any(~up):
                f_new[~up] = chi2.ppf(np.exp(np.maximum(plower[~up], -740.0)), df1max) / df1max
        else:
            pupper = f_dist.logsf(f_val, d_sub, df2_nr)
            plower = f_dist.logcdf(f_val, d_sub, df2_nr)
            up = pupper < plower
            f_new = np.empty_like(f_val)
            if np.any(up):
                f_new[up] = f_dist.isf(np.exp(np.maximum(pupper[up], -740.0)), df1max, df2_nr)
            if np.any(~up):
                f_new[~up] = f_dist.ppf(np.exp(np.maximum(plower[~up], -740.0)), df1max, df2_nr)
        xw[unequal] = np.maximum(f_new * s_sub, floor)
    d1 = df1max

    z = np.log(xw)
    if cov_arr is None or float(np.ptp(cov_arr)) == 0.0:
        ztrend = np.full(n, float(trim_mean(z, wtp[1])), dtype=np.float64)
    else:
        ord_c = np.argsort(cov_arr, kind='mergesort')
        cs = cov_arr[ord_c]
        zs = z[ord_c]
        fit_s = _clowess_sorted(cs, zs, f=0.4, nsteps=3)
        ztrend = np.empty(n, dtype=np.float64)
        ztrend[ord_c] = fit_s
    zresid = z - ztrend

    zrq = np.quantile(zresid, [wtp[0], 1.0 - wtp[1]])
    zwins = np.clip(zresid, zrq[0], zrq[1])
    zwmean = float(np.mean(zwins))
    zwvar = float(np.sum((zwins - zwmean) ** 2) / (n - 1))

    mom_inf_m, mom_inf_v = _winsorized_logf_moments(d1, np.inf, wtp)
    if zwvar <= 0.0:
        funval_inf = -np.inf
    else:
        funval_inf = float(np.log(zwvar / mom_inf_v))

    if funval_inf <= 0.0:
        df2 = np.inf
        ztrend_corr = ztrend + zwmean - mom_inf_m
        s20 = np.exp(ztrend_corr)
        fstat = np.exp(z - ztrend_corr)
        tail_p = chi2.sf(fstat * d1, d1)
        r = rankdata(fstat, method='average')
        emp_tail = (n - r + 0.5) / float(n)
        prob_not = np.minimum(tail_p / emp_tail, 1.0)
        df_pooled = float(n) * d1
        df2_shrunk = np.full(n, np.inf, dtype=np.float64)
        out_m = prob_not < 1.0
        if np.any(out_m):
            df2_shrunk[out_m] = prob_not[out_m] * df_pooled
            o = np.argsort(tail_p, kind='mergesort')
            df2_shrunk[o] = np.maximum.accumulate(df2_shrunk[o])
        return df2, df2_shrunk, s20

    if np.isinf(df2_nr) or not np.isfinite(df2_nr):
        return df2_nr, np.full(n, df2_nr, dtype=np.float64), scale_nr

    def _obj(u: float) -> float:
        d2 = u / (1.0 - u)
        _, mv = _winsorized_logf_moments(d1, d2, wtp)
        return float(np.log(zwvar / mv))

    rbx = df2_nr / (1.0 + df2_nr)
    funval_low = _obj(rbx)
    if funval_low >= 0.0:
        df2 = df2_nr
    else:
        u_hi = 1.0 - 1e-12
        if _obj(u_hi) <= 0.0:
            df2 = np.inf
        else:
            u_root = float(brentq(_obj, rbx, u_hi, xtol=1e-8, maxiter=100))
            df2 = u_root / (1.0 - u_root)

    mom_m, _ = _winsorized_logf_moments(d1, df2, wtp)
    ztrend_corr = ztrend + zwmean - mom_m
    s20 = np.exp(ztrend_corr)
    fstat = np.exp(z - ztrend_corr)
    if np.isinf(df2):
        log_tail_p = chi2.logsf(fstat * d1, d1)
    else:
        log_tail_p = f_dist.logsf(fstat, d1, df2)
    r = rankdata(fstat, method='average')
    log_emp_tail = np.log(n - r + 0.5) - np.log(float(n))
    log_prob_not = np.minimum(log_tail_p - log_emp_tail, 0.0)
    prob_not = np.exp(log_prob_not)
    prob_out = -np.expm1(log_prob_not)

    if np.any(log_prob_not < 0.0):
        o = np.argsort(log_tail_p, kind='mergesort')
        min_ltp = float(np.min(log_tail_p))
        if np.isinf(df2):
            df2_shrunk = np.full(n, np.inf, dtype=np.float64)
            out_m = log_prob_not < 0.0
            df2_shrunk[out_m] = prob_not[out_m] * (float(n) * d1)
            df2_shrunk[o] = np.maximum.accumulate(df2_shrunk[o])
        else:
            if not np.isfinite(min_ltp):
                df2_shrunk = prob_not * df2
            else:
                df2_out = (np.log(0.5) / min_ltp) * df2
                new_ltp = float(f_dist.logsf(float(np.max(fstat)), d1, df2_out))
                if np.isfinite(new_ltp) and new_ltp < 0.0:
                    df2_out = (np.log(0.5) / new_ltp) * df2_out
                df2_shrunk = prob_not * df2 + prob_out * df2_out
            df2_ord = df2_shrunk[o].copy()
            cmean = np.cumsum(df2_ord) / np.arange(1, n + 1, dtype=np.float64)
            imin = int(np.argmin(cmean))
            df2_ord[: imin + 1] = cmean[imin]
            df2_shrunk[o] = np.maximum.accumulate(df2_ord)
    else:
        df2_shrunk = np.full(n, df2, dtype=np.float64)

    return float(df2), df2_shrunk, s20


# Canonical constant-mean-precision conjugate Inverse-chi2 mixture ladder
# (powers of 3; E[1/sigma^2] = 1/s0^2 shared identically across all components)
# with textbook Jeffreys Dirichlet(0.5, ..., 0.5) smoothing on composite counts.
_MIXTURE_DF_GRID: Tuple[float, ...] = (1.0, 3.0, 9.0, 27.0, 81.0, np.inf)
_MIXTURE_ALPHA_DIR: float = 0.5


def _fit_fdist_mixture(
    x,
    df1,
    covariate=None,
    g_eff: Optional[float] = None,
    d0_grid: Tuple[float, ...] = _MIXTURE_DF_GRID,
    alpha_dir: float = _MIXTURE_ALPHA_DIR,
    max_iter: int = 2000,
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Composite-likelihood conjugate Inverse-chi2 mixture empirical-Bayes prior.

    Models per-row precision via an ``M``-component constant-mean-precision
    mixture (Lu & Stephens 2016 ``vash`` style),
    ``sigma_g^{-2} ~ sum_m pi_m Gamma(d_{0,m}/2, d_{0,m} * s_{0,g}^2 / 2)``,
    centered at the exact :func:`_fit_fdist` trend ``s_{0,g}^2 = exp(emean_g)``.
    Fits mixture weights ``pi`` by deterministic canonical-sorted EM under a
    Chandler-Bate composite likelihood scaled to effective sample size
    ``g_eff`` with a symmetric Jeffreys ``Dirichlet(alpha_dir)`` prior
    (``alpha_dir = 0.5``):

        ``pi_m <- (w * sum_g w_{g,m} + alpha_dir) / (w * n_ok + M * alpha_dir)``,

    where ``w = min(g_eff, n_ok) / n_ok``. As ``g_eff -> inf``, the Dirichlet
    term vanishes as ``O(1 / g_eff)``. With ``n_ok == 1`` positive-df row,
    delegates to the unmoderated ``limma::squeezeVar`` rule (``df_prior = 0``).

    Returns a dict with ``d0_grid``, ``pi``, ``log_weights`` ``(n, M)``,
    ``s0_base`` ``(n,)``, ``df_prior_base`` (scalar effective prior df at
    median usable ``df1``), ``df_prior_eff`` ``(n,)``, ``n_ok``, and
    ``g_eff_used``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    n = x_arr.size
    grid = tuple(float(d) for d in d0_grid)
    M = len(grid)
    if M == 0:
        raise ValueError("d0_grid must contain at least one degrees-of-freedom value.")
    if any(np.isnan(d) or d <= 0.0 for d in grid):
        raise ValueError(f"d0_grid entries must be positive (or inf); got {d0_grid!r}.")
    if alpha_dir < 0.0 or not np.isfinite(alpha_dir):
        raise ValueError(f"alpha_dir must be finite and >= 0; got {alpha_dir!r}.")

    if n == 0:
        return dict(
            d0_grid=grid,
            pi=np.full(M, np.nan, dtype=np.float64),
            log_weights=np.empty((0, M), dtype=np.float64),
            s0_base=np.empty(0, dtype=np.float64),
            df_prior_base=np.nan,
            df_prior_eff=np.empty(0, dtype=np.float64),
            n_ok=0,
            g_eff_used=0.0,
            em_converged=True,
            em_iters=0,
        )

    df1_arr = np.broadcast_to(np.asarray(df1, dtype=np.float64), (n,)).copy()
    cov_arr = None if covariate is None else np.asarray(covariate, dtype=np.float64)
    if cov_arr is not None:
        if cov_arr.shape != (n,):
            raise ValueError("x and covariate are different lengths.")
        if np.isnan(cov_arr).any():
            raise ValueError("covariate contains NA values.")

    ok = np.isfinite(x_arr) & (x_arr >= 0.0) & np.isfinite(df1_arr) & (df1_arr > 1e-6)
    n_ok = int(np.sum(ok))
    if n_ok == 0:
        return dict(
            d0_grid=grid,
            pi=np.full(M, np.nan, dtype=np.float64),
            log_weights=np.full((n, M), np.nan, dtype=np.float64),
            s0_base=np.full(n, np.nan, dtype=np.float64),
            df_prior_base=np.nan,
            df_prior_eff=np.full(n, np.nan, dtype=np.float64),
            n_ok=0,
            g_eff_used=0.0,
            em_converged=True,
            em_iters=0,
        )

    d0_nr, scale_nr, _ = _fit_fdist(x_arr, df1_arr, covariate=cov_arr)
    d0_nr = float(d0_nr)
    if n_ok == 1 or np.isnan(d0_nr):
        val = np.asarray(scale_nr, dtype=np.float64)
        return dict(
            d0_grid=(0.0,),
            pi=np.array([1.0], dtype=np.float64),
            log_weights=np.zeros((n, 1), dtype=np.float64),
            s0_base=val,
            df_prior_base=0.0 if n_ok == 1 else np.nan,
            df_prior_eff=np.zeros(n, dtype=np.float64) if n_ok == 1 else np.full(n, np.nan),
            n_ok=n_ok,
            g_eff_used=float(n_ok),
            em_converged=True,
            em_iters=0,
        )

    adj_nr = (
        0.0
        if (np.isinf(d0_nr) or d0_nr <= 0.0)
        else float(special.digamma(0.5 * d0_nr) - np.log(0.5 * d0_nr))
    )
    emean = np.log(np.maximum(scale_nr, 1e-300)) - adj_nr
    s0_base = np.exp(emean)

    x_ok = np.maximum(x_arr[ok] / np.maximum(s0_base[ok], 1e-300), 1e-12)
    d1_ok = df1_arr[ok]
    # Canonical sort on (x_ok, d1_ok) guarantees bitwise row-order invariance of EM sums
    ord_can = np.lexsort((d1_ok, x_ok))
    xs = x_ok[ord_can]
    ds = d1_ok[ord_can]

    L_s = np.empty((n_ok, M), dtype=np.float64)
    for m, d0 in enumerate(grid):
        if np.isinf(d0):
            L_s[:, m] = np.log(ds) + chi2.logpdf(ds * xs, ds)
        else:
            L_s[:, m] = f_dist.logpdf(xs, ds, d0)

    g_eff_used = float(n_ok) if g_eff is None else float(np.clip(g_eff, 1.0, float(n_ok)))
    w_scale = g_eff_used / float(n_ok)
    a_val = float(alpha_dir)
    denom_pi = w_scale * float(n_ok) + a_val * float(M)

    # Shift each row of L_s by its max once so log-likelihood comparisons keep full precision.
    L_shift = L_s - np.max(L_s, axis=1, keepdims=True)

    def _eval_state(p_cur: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        lp = np.log(np.maximum(p_cur, 1e-300))
        ln = L_shift + lp[None, :]
        lse = special.logsumexp(ln, axis=1, keepdims=True)
        obj = w_scale * float(np.sum(lse))
        if a_val > 0.0:
            obj += a_val * float(np.sum(lp))
        W_loc = np.exp(ln - lse)
        wsum = np.sum(W_loc, axis=0)
        p_nxt = (w_scale * wsum + a_val) / denom_pi
        p_nxt = p_nxt / float(np.sum(p_nxt))
        return p_nxt, obj, W_loc, wsum

    def _obj_only(p_cur: np.ndarray) -> float:
        lp = np.log(np.maximum(p_cur, 1e-300))
        lse = special.logsumexp(L_shift + lp[None, :], axis=1)
        obj = w_scale * float(np.sum(lse))
        if a_val > 0.0:
            obj += a_val * float(np.sum(lp))
        return obj

    # EM-safeguarded damped softmax-Newton on the strictly concave Dir(1 + alpha_dir)
    # composite log-likelihood (M - 1 = 5 free variables; quadratic convergence even at
    # G_eff >= 10,000, with monotone EM fallback guaranteeing global ascent).
    pi = np.full(M, 1.0 / float(M), dtype=np.float64)
    converged = (M == 1)
    last_diff = 0.0 if converged else np.inf
    em_iters = 0
    for it in range(1, int(max_iter) + 1):
        if converged:
            break
        em_iters = it
        p_em, q_cur, W_loc, wsum = _eval_state(pi)
        diff_em = float(np.max(np.abs(p_em - pi)))
        last_diff = diff_em
        if diff_em < tol:
            pi = p_em
            converged = True
            break
        # Use EM for the first 3 warm-start iterations or near boundary when alpha_dir == 0
        accepted_newton = False
        if it > 3 and M > 1 and float(np.min(pi)) > 1e-12:
            grad_full = (w_scale * wsum + a_val) - denom_pi * pi
            # Exact Hessian in softmax coords theta (theta_{M-1} = 0 gauge):
            # H = w*(diag(wsum) - W^T W) - denom*(diag(pi) - pi pi^T)
            WtW = W_loc.T @ W_loc
            H_neg = (
                denom_pi * (np.diag(pi) - np.outer(pi, pi))
                - w_scale * (np.diag(wsum) - WtW)
            )
            g_sub = grad_full[:-1]
            Hn = 0.5 * (H_neg[:-1, :-1] + H_neg[:-1, :-1].T)
            eig_min = float(np.min(np.linalg.eigvalsh(Hn)))
            if eig_min <= 1e-12:
                Hn = Hn + (abs(eig_min) + 1e-6 * max(float(np.max(np.diag(Hn))), 1.0)) * np.eye(M - 1)
            try:
                step_t = np.linalg.solve(Hn, g_sub)
            except np.linalg.LinAlgError:
                step_t = None
            if step_t is not None and np.all(np.isfinite(step_t)):
                max_s = float(np.max(np.abs(step_t)))
                if max_s > 8.0:
                    step_t = step_t * (8.0 / max_s)
                theta_cur = np.log(pi) - np.log(pi[-1])
                q_em = _obj_only(p_em)
                alpha_ls = 1.0
                for _ls in range(8):
                    th_new = theta_cur.copy()
                    th_new[:-1] += alpha_ls * step_t
                    th_new -= float(np.max(th_new))
                    p_try = np.exp(th_new)
                    p_try = p_try / float(np.sum(p_try))
                    q_try = _obj_only(p_try)
                    if q_try >= q_em - 1e-12 * max(abs(q_em), 1.0):
                        pi = p_try
                        accepted_newton = True
                        break
                    alpha_ls *= 0.5
        if not accepted_newton:
            pi = p_em
    if not converged:
        warnings.warn(
            f"compareLARISCounts: mixture variance-prior EM did not reach "
            f"tol={tol:.1e} within max_iter={int(max_iter)} "
            f"(final max|d_pi|={last_diff:.3e}, g_eff={g_eff_used:.2f}).",
            UserWarning,
            stacklevel=3,
        )
    # Re-normalise against floating rounding so sum(pi) == 1.0 exactly
    pi = pi / float(np.sum(pi))

    log_pi = np.log(np.maximum(pi, 1e-300))
    ln_fin = L_s + log_pi[None, :]
    logW_s = ln_fin - special.logsumexp(ln_fin, axis=1, keepdims=True)
    logW_ok = np.empty_like(logW_s)
    logW_ok[ord_can] = logW_s
    logW_all = np.broadcast_to(log_pi[None, :], (n, M)).copy()
    logW_all[ok] = logW_ok

    # Effective prior df matched via exact posterior mean shrinkage weight
    # u_g = sum_m w_{g,m} * d_{0,m} / (d_{0,m} + d_{1,g})  ->  d0_eff = d1 * u / (1 - u)
    d1_med = float(np.median(d1_ok))
    u_comp_base = np.array(
        [1.0 if np.isinf(d0) else d0 / (d0 + d1_med) for d0 in grid],
        dtype=np.float64,
    )
    u_base = float(np.sum(pi * u_comp_base))
    df_prior_base = np.inf if u_base >= 1.0 - 1e-15 else d1_med * u_base / (1.0 - u_base)

    W_all = np.exp(logW_all)
    d1_ref = np.where(df1_arr > 1e-6, df1_arr, d1_med)
    u_mat = np.empty((n, M), dtype=np.float64)
    for m, d0 in enumerate(grid):
        u_mat[:, m] = 1.0 if np.isinf(d0) else d0 / (d0 + d1_ref)
    u_row = np.sum(W_all * u_mat, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        df_prior_eff = np.where(
            u_row >= 1.0 - 1e-15,
            np.inf,
            d1_ref * u_row / np.maximum(1.0 - u_row, 1e-300),
        )

    return dict(
        d0_grid=grid,
        pi=pi,
        log_weights=logW_all,
        s0_base=s0_base,
        df_prior_base=float(df_prior_base),
        df_prior_eff=df_prior_eff,
        n_ok=n_ok,
        g_eff_used=g_eff_used,
        em_converged=converged,
        em_iters=int(em_iters),
    )


def _moderated_test_table(agg, agg_cols, referenceCondition, alt_condition,
                          min_subjects, routing='all_subjects',
                          prior_rows='moderated', variance_prior='trend',
                          prior_engine='limma'):
    """One moderated-t contrast over subject-level aggregates.

    ``agg`` has one row per (*agg_cols, subject, condition) with column
    'centred'. Returns a DataFrame with one row per agg_cols key.

    Routing (``routing='all_subjects'``, since S1a): the moderated t only
    for rows detected in every subject of the contrast; rows detected in
    some subjects go to Fisher's exact on the detection counts; rows
    detected in none are 'not_detected'. The rule does not depend on which
    subjects carry which label, so it cannot select on the effect (Bourgon
    et al. 2010). ``routing='one_sided'`` is the 0.15.0 rule (Fisher only
    when one condition detects the row in no subject).

    The variance prior is fitted on the rows that keep the moderated t
    (``prior_rows='moderated'``, since S1a); ``'testable'`` is the 0.15.0
    fit over every row with a variance, routed rows included.

    ``variance_prior='trend'`` (default since S1a): the prior variance is
    a smooth function of ``mean_centred``, the row's mean centred value
    over all subjects of the contrast (label-blind) - limma's
    ``eBayes(trend=TRUE)``, computed exactly as limma 3.58.1 ``fitFDist``
    with a covariate (:func:`_fit_fdist`). ``'constant'``: one prior
    variance (limma ``eBayes(trend=FALSE)``). Both use limma's semantics
    throughout: when the log-variances vary no more than chi-square noise
    alone (prior df = inf), every row takes the prior variance (full
    pooling), and the t degrees of freedom are capped at the pooled
    residual df. ``prior_engine='legacy'`` (private) restores the 0.15.0
    / S1a-commit fit exactly (constant prior only; no shrinkage at all
    when the prior df is inf), for reproducing earlier outputs.
    """
    if routing not in ('all_subjects', 'one_sided'):
        raise ValueError(f"routing must be 'all_subjects' or 'one_sided', "
                         f"got {routing!r}")
    if prior_rows not in ('moderated', 'testable'):
        raise ValueError(f"prior_rows must be 'moderated' or 'testable', "
                         f"got {prior_rows!r}")
    if variance_prior not in ('trend', 'constant'):
        raise ValueError(f"variancePrior must be 'trend' or 'constant', "
                         f"got {variance_prior!r}")
    if prior_engine not in ('limma', 'legacy'):
        raise ValueError(f"prior_engine must be 'limma' or 'legacy', "
                         f"got {prior_engine!r}")
    if prior_engine == 'legacy' and variance_prior != 'constant':
        raise ValueError("prior_engine='legacy' reproduces the constant "
                         "prior of 0.15.0; pass variance_prior='constant'.")
    agg = agg[agg['condition'].isin([referenceCondition, alt_condition])]
    rows = []
    for key, grp in agg.groupby(agg_cols, sort=False, observed=True):
        if not isinstance(key, tuple):
            key = (key,)
        is_ref = grp['condition'] == referenceCondition
        ref = grp.loc[is_ref, 'centred'].to_numpy()
        alt = grp.loc[~is_ref, 'centred'].to_numpy()
        det_ref = int(grp.loc[is_ref, 'detected'].sum())
        det_alt = int(grp.loc[~is_ref, 'detected'].sum())
        n1, n2 = len(alt), len(ref)
        if n1 >= 2 and n2 >= 2:
            diff = float(alt.mean() - ref.mean())
            s2 = (((n1 - 1) * alt.var(ddof=1) + (n2 - 1) * ref.var(ddof=1))
                  / (n1 + n2 - 2))
        else:
            diff, s2 = np.nan, np.nan
        amean = float(grp['centred'].mean()) if len(grp) else np.nan
        rows.append((*key, diff, s2, n1, n2, det_alt, det_ref, amean))

    out = pd.DataFrame(rows, columns=list(agg_cols) + ['log_diff', 's2',
                                                       'n_subjects_alt',
                                                       'n_subjects_ref',
                                                       'n_detected_alt',
                                                       'n_detected_ref',
                                                       'mean_centred'])
    out['comparison'] = f'{alt_condition}_vs_{referenceCondition}'
    out['estimable'] = ((out['n_subjects_ref'] >= min_subjects)
                        & (out['n_subjects_alt'] >= min_subjects))
    out['pvalue'] = np.nan
    out['test_method'] = 'moderated_t'

    # Route first, so the variance prior can be fitted on the rows that
    # actually use it (S1a fix 1).
    none_detected = (out['n_detected_alt'] == 0) & (out['n_detected_ref'] == 0)
    if routing == 'all_subjects':
        all_detected = ((out['n_detected_alt'] == out['n_subjects_alt'])
                        & (out['n_detected_ref'] == out['n_subjects_ref']))
        to_fisher = ~all_detected & ~none_detected & out['estimable']
    else:
        to_fisher = (
            (np.minimum(out['n_detected_alt'], out['n_detected_ref']) == 0)
            & ~none_detected & out['estimable']
        )

    testable = out['s2'].notna()
    if testable.any():
        df_resid = (out.loc[testable, 'n_subjects_alt']
                    + out.loc[testable, 'n_subjects_ref'] - 2).to_numpy(float)
        if prior_rows == 'moderated':
            fit_rows = (testable & out['estimable'] & ~to_fisher
                        & ~none_detected)
        else:
            fit_rows = testable
        df_fit = (out.loc[fit_rows, 'n_subjects_alt']
                  + out.loc[fit_rows, 'n_subjects_ref'] - 2).to_numpy(float)
        s2_vals = out.loc[testable, 's2'].to_numpy(float)
        if prior_engine == 'legacy':
            d0, s2_0 = _fit_variance_prior(out.loc[fit_rows, 's2'], df_fit)
            if np.isinf(d0):
                s2_post, df_total = s2_vals, df_resid
            else:
                s2_post = (d0 * s2_0 + df_resid * s2_vals) / (d0 + df_resid)
                df_total = df_resid + d0
        else:
            cov = (out.loc[fit_rows, 'mean_centred'].to_numpy(float)
                   if variance_prior == 'trend' else None)
            d0, _, prior_at = _fit_fdist(
                out.loc[fit_rows, 's2'].to_numpy(float), df_fit, cov)
            s2_0 = prior_at(out.loc[testable, 'mean_centred'].to_numpy(float))
            df_pooled = float(df_fit.sum())
            if not np.isfinite(d0) and not np.isinf(d0):
                # no row to fit a prior on: no shrinkage
                s2_post, df_total = s2_vals, df_resid
            elif np.isinf(d0):
                # limma: full pooling to the prior, df capped at the pool
                s2_post = np.asarray(s2_0, dtype=float)
                df_total = np.full_like(df_resid, df_pooled)
            else:
                s2_post = (d0 * s2_0 + df_resid * s2_vals) / (d0 + df_resid)
                df_total = np.minimum(df_resid + d0, df_pooled)
        n1 = out.loc[testable, 'n_subjects_alt'].to_numpy(float)
        n2 = out.loc[testable, 'n_subjects_ref'].to_numpy(float)
        se = np.sqrt(s2_post * (1 / n1 + 1 / n2))
        tstat = out.loc[testable, 'log_diff'].to_numpy(float) / np.maximum(se, 1e-12)
        out.loc[testable, 'pvalue'] = 2 * t_dist.sf(np.abs(tstat), df_total)
    out.loc[~testable, 'test_method'] = 'insufficient_subjects'

    # Presence/absence routing. When a subject does not detect an
    # interaction, its value is the floor, not a measured magnitude, and a
    # moderated t on such rows is set by the floor and by depth (which
    # decides what is detected). The honest test there is Fisher's exact on
    # the subject detection counts - 5/5 vs 0/5 gives p ~ 0.008, which
    # neither overstates (the floor-driven t reached 1e-112 in the old
    # estimator) nor pretends the observation is worthless. Since S1a this
    # applies to every row not detected in all subjects (0.15.0: only when
    # one condition detected it in none). Both-absent rows are marked
    # 'not_detected'. Detection columns are reported for every row either
    # way, so graded calls can be checked against how widely the
    # interaction was seen at all.
    fisher_ps = []
    for _, row in out.iterrows():
        table = [[row['n_detected_alt'],
                  row['n_subjects_alt'] - row['n_detected_alt']],
                 [row['n_detected_ref'],
                  row['n_subjects_ref'] - row['n_detected_ref']]]
        try:
            fisher_ps.append(float(fisher_exact(table)[1]))
        except ValueError:
            fisher_ps.append(np.nan)
    out['pvalue_fisher'] = fisher_ps

    out.loc[to_fisher, 'pvalue'] = out.loc[to_fisher, 'pvalue_fisher']
    out.loc[to_fisher, 'test_method'] = 'fisher_detection'
    # Not-detected-anywhere rows are untestable, not "tested and null":
    # NaN keeps them out of the BH multiplicity burden, exactly like
    # insufficient_subjects rows. Charging real tests for the existence of
    # empty rows is pure FDR loss (the filter is independent of the test
    # statistic under the null, so excluding them is valid).
    out.loc[none_detected, 'pvalue'] = np.nan
    out.loc[none_detected, 'test_method'] = 'not_detected'

    # Smallest P each row could reach given its label-blind margins: 0 for
    # the moderated t (continuous), the most extreme table's Fisher P for
    # detection rows. Used by the Tarone pre-filter before BH.
    is_f = (out['test_method'] == 'fisher_detection').to_numpy()
    pmin = np.zeros(len(out))
    if is_f.any():
        m = out.loc[is_f, ['n_subjects_alt', 'n_subjects_ref',
                           'n_detected_alt', 'n_detected_ref']].to_numpy(int)
        pmin[is_f] = [_fisher_p_min(int(a), int(b), int(c + d))
                      for a, b, c, d in m]
    out['pvalue_min'] = np.where(out['pvalue'].notna(), pmin, np.nan)

    return out.drop(columns=['s2'])


def _compute_descriptive_stats(long_df, referenceCondition, pseudocount):
    """
    Per-triple descriptive statistics on the RAW scores: mean per
    condition (slices averaged within subject first) and log2FC with
    pseudocount.
    """
    conditions = sorted(long_df['condition'].unique())
    alt_conditions = [c for c in conditions if c != referenceCondition]

    subj_avg = long_df.groupby(
        ['subject', 'condition', 'sender', 'receiver',
         'interaction_name', 'ligand', 'receptor'], observed=True
    ).agg(score=('score', 'mean')).reset_index()

    all_stats = []
    grouped = subj_avg.groupby(
        ['sender', 'receiver', 'interaction_name', 'ligand', 'receptor'],
        observed=True
    )

    for (snd, rcv, int_name, lig, rec), grp in grouped:
        ref_data = grp[grp['condition'] == referenceCondition]
        ref_mean = ref_data['score'].mean() if len(ref_data) > 0 else 0.0
        ref_n = ref_data['subject'].nunique()

        for alt_cond in alt_conditions:
            alt_data = grp[grp['condition'] == alt_cond]
            alt_mean = alt_data['score'].mean() if len(alt_data) > 0 else 0.0
            alt_n = alt_data['subject'].nunique()

            log2fc = np.log2(
                (alt_mean + pseudocount) / (ref_mean + pseudocount)
            )

            all_stats.append({
                'sender': snd,
                'receiver': rcv,
                'interaction_name': int_name,
                'ligand': lig,
                'receptor': rec,
                'comparison': f'{alt_cond}_vs_{referenceCondition}',
                'mean_score_reference': ref_mean,
                'mean_score_alternative': alt_mean,
                'log2fc': log2fc,
                'n_subjects_observed_ref': int(ref_n),
                'n_subjects_observed_alt': int(alt_n),
            })

    if not all_stats:
        return pd.DataFrame()

    return pd.DataFrame(all_stats)


@functools.lru_cache(maxsize=None)
def _fisher_p_min(n_alt, n_ref, n_detected):
    """Smallest two-sided Fisher P attainable with these margins: the
    minimum of scipy's ``fisher_exact`` P (the test the detection rows use)
    over every table with ``n_alt`` and ``n_ref`` subjects and
    ``n_detected`` detections in total. 1 when the margins leave a single
    table."""
    n = n_alt + n_ref
    if n_alt < 1 or n_ref < 1 or n_detected <= 0 or n_detected >= n:
        return 1.0
    best = 1.0
    for x in range(max(0, n_detected - n_ref), min(n_alt, n_detected) + 1):
        table = [[x, n_alt - x], [n_detected - x, n_ref - (n_detected - x)]]
        best = min(best, float(fisher_exact(table)[1]))
    return best


def _pvalue_min_of(df):
    """The rows' smallest attainable P ('pvalue_min'), computed from the
    detection margins when a table predates the column."""
    if 'pvalue_min' in df.columns:
        return df['pvalue_min'].to_numpy(float)
    pmin = np.zeros(len(df))
    if 'test_method' in df.columns:
        is_f = (df['test_method'] == 'fisher_detection').to_numpy()
        if is_f.any():
            m = df.loc[is_f, ['n_subjects_alt', 'n_subjects_ref',
                              'n_detected_alt', 'n_detected_ref']].to_numpy(int)
            pmin[is_f] = [_fisher_p_min(int(a), int(b), int(c + d))
                          for a, b, c, d in m]
    return pmin


def _tarone_keep(pmin, alpha=0.05):
    """Tarone's (1990) Bonferroni-attainability rule: the smallest K with
    #{p_min <= alpha/K} <= K; keep the rows with p_min <= alpha/K (Gilbert
    2005 then runs BH on them). Rows with a continuous test (p_min = 0) are
    always kept. Depends on the margins only, never on the P values."""
    pm = np.asarray(pmin, dtype=float)
    m = pm.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    srt = np.sort(pm)
    K = np.arange(1, m + 1)
    # A relative tolerance keeps alpha/K from losing a tie to rounding
    # (0.3 / 3 < 0.1 in binary floating point).
    tol = 1.0 + 1e-12
    counts = np.searchsorted(srt, alpha / K * tol, side='right')
    k = int(K[np.argmax(counts <= K)])
    return pm <= alpha / k * tol


def _apply_fdr(df, group_col=None, fdrMethod='fdr_bh', estimable_only=False,
               discrete_filter='none', alpha=0.05):
    """BH-correct 'pvalue' into 'pvalue_fdr' — globally, or within groups.

    ``discrete_filter='tarone'``: inside each BH family, first keep only
    the rows that pass Tarone's margin-only rule at ``alpha``
    (:func:`_tarone_keep` on 'pvalue_min'); excluded rows keep their raw
    'pvalue' and get 'pvalue_fdr' = NaN. ``'none'``: plain BH.
    """
    if discrete_filter not in ('tarone', 'none'):
        raise ValueError(f"discreteFilter must be 'tarone' or 'none', got "
                         f"{discrete_filter!r}")
    df = df.copy()
    df['pvalue_fdr'] = np.nan
    if len(df) == 0 or 'pvalue' not in df.columns:
        return df
    mask = df['pvalue'].notna()
    if estimable_only and 'estimable' in df.columns:
        mask &= df['estimable']
    pmin = (pd.Series(_pvalue_min_of(df), index=df.index)
            if discrete_filter == 'tarone' else None)

    def family(idx):
        if discrete_filter == 'tarone':
            idx = idx[_tarone_keep(pmin.loc[idx].to_numpy(), alpha)]
        if len(idx):
            df.loc[idx, 'pvalue_fdr'] = multipletests(
                df.loc[idx, 'pvalue'], method=fdrMethod)[1]

    if group_col is None:
        if mask.sum() > 0:
            family(df.index[mask.to_numpy()])
    else:
        for _, idx in df[mask].groupby(group_col, observed=True).groups.items():
            family(pd.Index(idx))
    return df


def _simes(p):
    """Simes (1986) combination: a valid P for 'all of these are null'."""
    p = np.sort(np.asarray(p, dtype=float))
    m = p.size
    return float(np.min(m * p / np.arange(1, m + 1))) if m else np.nan


def _apply_stagewise(df, fdrLevel=0.05, fdrMethod='fdr_bh', screen='simes',
                     lr_table=None, discrete_filter='none'):
    """Stage-wise FDR for triples (Heller et al. 2009; stageR, Van den
    Berge et al. 2017).

    Families are (comparison, interaction_name). Screen: the family's
    Simes P over its estimable triple P values, which tests "no triple of
    this LR pair changes" - the null the stage-wise guarantee needs - or,
    with ``screen='lr'``, the Level-1 LR test (offered for comparison; it
    tests another null, since the LR aggregate also moves with
    composition). Screens are BH-adjusted over all families; R of G pass
    at ``fdrLevel``. Inside a passing family the triple P values are
    Holm-adjusted and reported as min(1, max(Holm x G/R, screen q)), so
    ``pvalue_fdr <= fdrLevel`` is the call; rows of families that do not
    pass get 1. The adjusted values are valid only at ``fdrLevel``.

    Only ``fdrMethod='fdr_bh'`` is accepted: the Holm x G/R confirmation
    rule is the stage-wise rule for a BH screen (stageR), not for other
    screen corrections.

    ``discrete_filter='tarone'``: Tarone's rule is applied once over all
    estimable triples (as for 'global'); the kept rows alone form the
    screen families and the Holm confirmation, and excluded rows get NaN.
    """
    if fdrMethod != 'fdr_bh':
        raise ValueError(
            f"fdrScope='stagewise' needs fdrMethod='fdr_bh' (its Holm x G/R "
            f"confirmation rule assumes a BH screen); got {fdrMethod!r}. Use "
            f"fdrScope='global' with other corrections.")
    df = df.copy()
    for col in ('pvalue_screen', 'pvalue_screen_fdr', 'pvalue_fdr'):
        df[col] = np.nan
    if discrete_filter not in ('tarone', 'none'):
        raise ValueError(f"discreteFilter must be 'tarone' or 'none', got "
                         f"{discrete_filter!r}")
    mask = df['pvalue'].notna()
    if 'estimable' in df.columns:
        mask &= df['estimable'].astype(bool)
    if discrete_filter == 'tarone' and mask.any():
        pmin = _pvalue_min_of(df)
        keep = np.zeros(len(df), dtype=bool)
        keep[mask.to_numpy()] = _tarone_keep(pmin[mask.to_numpy()], fdrLevel)
        mask &= keep
    if not mask.any():
        return df
    fam_cols = ['comparison', 'interaction_name']
    groups = df[mask].groupby(fam_cols, observed=True, sort=False).groups
    fam_keys = list(groups.keys())
    if screen == 'simes':
        scr = np.array([_simes(df.loc[groups[k], 'pvalue']) for k in fam_keys])
    elif screen == 'lr':
        if lr_table is None or len(lr_table) == 0:
            raise ValueError("screen='lr' needs the Level-1 table "
                             "(level='both').")
        lr_p = lr_table.set_index(fam_cols)['pvalue']
        scr = np.array([float(lr_p.get(k, np.nan)) for k in fam_keys])
        scr = np.where(np.isfinite(scr), scr, 1.0)
    else:
        raise ValueError(f"screen must be 'simes' or 'lr', got {screen!r}")
    q = multipletests(scr, method=fdrMethod)[1]
    G = len(fam_keys)
    R = int((q <= fdrLevel).sum())
    for k, p_scr, q_scr in zip(fam_keys, scr, q):
        idx = groups[k]
        df.loc[idx, 'pvalue_screen'] = p_scr
        df.loc[idx, 'pvalue_screen_fdr'] = q_scr
        if R and q_scr <= fdrLevel:
            holm = multipletests(df.loc[idx, 'pvalue'], method='holm')[1]
            df.loc[idx, 'pvalue_fdr'] = np.minimum(
                1.0, np.maximum(holm * G / R, q_scr))
        else:
            df.loc[idx, 'pvalue_fdr'] = 1.0
    return df


def compare_laris_internal(results, conditionMap, referenceCondition,
                           sampleToSubject, scoreCol, minSubjectsObserved,
                           minCellTypePairs, pseudocount, fdrMethod,
                           level='both', logPseudocount='sizefactor',
                           universe=None, fdrScope='global',
                           fdrLevel=0.05, screen='simes',
                           variancePrior='auto', discreteFilter='tarone'):
    """
    Main orchestrator for compareLARIS.

    ``minCellTypePairs`` is retired (the aggregated design has no
    per-pair model to gate) and is accepted for signature compatibility.

    ``fdrScope`` sets the triple-level multiplicity: 'global' (default:
    BH over all estimable triples; its adjusted values are valid at any
    threshold), 'stagewise' (see :func:`_apply_stagewise`; valid only at
    ``fdrLevel``) or 'per_lr_pair' (0.15.0: BH within each
    interaction_name, which controls the FDR within each LR pair, not over
    the reported list). The LR level is always BH over all tested LR pairs.

    ``variancePrior``: 'auto' (default) uses the abundance-trended prior
    when the size-factor normalisation is in effect and the constant prior
    otherwise (the 'auto' fallback: the trend then turns depth-driven
    shifts of rows near the floor into calls); 'trend' or 'constant' force
    one. The prior used is reported in the ``variance_prior`` column.

    ``discreteFilter``: 'tarone' (default) runs every BH family on the rows
    kept by Tarone's margin-only rule at ``fdrLevel`` (see
    :func:`_apply_fdr`); 'none' is plain BH.
    """
    if level not in ('both', 'lr', 'triple'):
        raise ValueError(f"level must be 'both', 'lr' or 'triple', got {level!r}")
    if fdrScope not in ('stagewise', 'global', 'per_lr_pair'):
        raise ValueError(f"fdrScope must be 'stagewise', 'global' or "
                         f"'per_lr_pair', got {fdrScope!r}")
    if screen not in ('simes', 'lr'):
        raise ValueError(f"screen must be 'simes' or 'lr', got {screen!r}")
    if fdrScope == 'stagewise' and screen == 'lr' and level != 'both':
        raise ValueError("fdrScope='stagewise' with screen='lr' needs "
                         "level='both' (the LR test is the screen).")
    if fdrScope == 'stagewise' and fdrMethod != 'fdr_bh':
        raise ValueError(
            f"fdrScope='stagewise' needs fdrMethod='fdr_bh' (its Holm x G/R "
            f"confirmation rule assumes a BH screen); got {fdrMethod!r}.")
    if variancePrior not in ('auto', 'trend', 'constant'):
        raise ValueError(f"variancePrior must be 'auto', 'trend' or "
                         f"'constant', got {variancePrior!r}")
    if discreteFilter not in ('tarone', 'none'):
        raise ValueError(f"discreteFilter must be 'tarone' or 'none', got "
                         f"{discreteFilter!r}")
    if not (0 < fdrLevel < 1):
        raise ValueError(f"fdrLevel must be in (0, 1), got {fdrLevel!r}")

    long_df = _assemble_comparison_data(
        results, conditionMap, sampleToSubject, scoreCol,
        log_pseudocount=logPseudocount
    )
    normalisation = long_df.attrs.get('normalisation', logPseudocount)
    if variancePrior == 'auto':
        prior_used = 'trend' if normalisation == 'sizefactor' else 'constant'
    else:
        prior_used = variancePrior

    # Universe restricts testing only; the per-sample centring above ran
    # on the full tables, so effect sizes are universe-independent.
    if universe is not None:
        long_df = long_df[long_df['interaction_name'].astype(str)
                          .isin(set(map(str, universe)))]
        if long_df.empty:
            raise ValueError(
                "None of the interactions in `universe` are present in "
                "the results tables."
            )

    conditions = sorted(long_df['condition'].unique())
    if referenceCondition not in conditions:
        raise ValueError(
            f"referenceCondition '{referenceCondition}' not found in data. "
            f"Available conditions: {conditions}"
        )
    alt_conditions = [c for c in conditions if c != referenceCondition]

    n_samples = long_df['sample'].nunique()
    n_subjects = long_df['subject'].nunique()
    n_lr_pairs = long_df['interaction_name'].nunique()
    print(f"\ncompareLARIS: {n_samples} samples, {n_subjects} subjects, "
          f"{len(conditions)} conditions, {n_lr_pairs} LR pairs")
    print(f"  Reference condition: {referenceCondition}")
    print(f"  Method: per-sample centred log scores, subject aggregation, "
          f"moderated t")
    print(f"  Normalisation: {normalisation}; variance prior: {prior_used} "
          f"(variancePrior={variancePrior!r}); discreteFilter="
          f"{discreteFilter!r}")

    # --- Level 1: one value per (LR, subject) across all pairs + slices ---
    lr_comparison = pd.DataFrame()
    if level in ('both', 'lr'):
        print("  Level 1 (per LR pair)...")
        agg1 = long_df.groupby(
            ['interaction_name', 'ligand', 'receptor', 'subject', 'condition'],
            observed=True
        ).agg(centred=('centred', 'mean'),
              detected=('detected', 'any')).reset_index()
        parts = [
            _moderated_test_table(
                agg1, ['interaction_name', 'ligand', 'receptor'],
                referenceCondition, alt, minSubjectsObserved,
                variance_prior=prior_used)
            for alt in alt_conditions
        ]
        lr_comparison = pd.concat(parts, ignore_index=True)
        lr_comparison = _apply_fdr(lr_comparison, group_col=None,
                                   fdrMethod=fdrMethod,
                                   discrete_filter=discreteFilter,
                                   alpha=fdrLevel)
        lr_comparison['variance_prior'] = prior_used

    # --- Level 2: one value per (triple, subject) across slices ---
    triple_comparison = pd.DataFrame()
    if level in ('both', 'triple'):
        print("  Level 2 (per sender-receiver-LR triple)...")
        agg2 = long_df.groupby(
            ['sender', 'receiver', 'interaction_name', 'ligand', 'receptor',
             'subject', 'condition'], observed=True
        ).agg(centred=('centred', 'mean'),
              detected=('detected', 'any')).reset_index()
        parts = [
            _moderated_test_table(
                agg2, ['sender', 'receiver', 'interaction_name', 'ligand',
                       'receptor'],
                referenceCondition, alt, minSubjectsObserved,
                variance_prior=prior_used)
            for alt in alt_conditions
        ]
        triple_comparison = pd.concat(parts, ignore_index=True)
        if fdrScope == 'stagewise':
            triple_comparison = _apply_stagewise(
                triple_comparison, fdrLevel=fdrLevel, fdrMethod=fdrMethod,
                screen=screen, lr_table=lr_comparison,
                discrete_filter=discreteFilter)
        else:
            triple_comparison = _apply_fdr(
                triple_comparison,
                group_col=('interaction_name' if fdrScope == 'per_lr_pair'
                           else None),
                fdrMethod=fdrMethod, estimable_only=True,
                discrete_filter=discreteFilter, alpha=fdrLevel)
        triple_comparison['variance_prior'] = prior_used
        triple_comparison['fdr_scope'] = (
            f'stagewise_{screen}' if fdrScope == 'stagewise' else fdrScope)

        desc_stats = _compute_descriptive_stats(
            long_df, referenceCondition, pseudocount)
        if len(desc_stats) > 0:
            merge_cols = ['sender', 'receiver', 'interaction_name',
                          'ligand', 'receptor', 'comparison']
            desc_cols = ['mean_score_reference', 'mean_score_alternative',
                         'log2fc', 'n_subjects_observed_ref',
                         'n_subjects_observed_alt']
            triple_comparison = triple_comparison.merge(
                desc_stats[merge_cols + desc_cols], on=merge_cols, how='left')

            if len(lr_comparison) > 0:
                lr_desc = desc_stats.groupby(
                    ['interaction_name', 'ligand', 'receptor', 'comparison'],
                    observed=True
                ).agg(
                    mean_score_reference=('mean_score_reference', 'mean'),
                    mean_score_alternative=('mean_score_alternative', 'mean'),
                    log2fc=('log2fc', 'mean'),
                ).reset_index()
                lr_comparison = lr_comparison.merge(
                    lr_desc, on=['interaction_name', 'ligand', 'receptor',
                                 'comparison'], how='left')

    for df in (lr_comparison, triple_comparison):
        if len(df) > 0:
            df.sort_values('pvalue', ascending=True, inplace=True)
            df.reset_index(drop=True, inplace=True)

    n_sig_lr = int((lr_comparison['pvalue_fdr'] < 0.05).sum()) \
        if len(lr_comparison) else 0
    if fdrScope == 'stagewise':
        n_sig_triple = int((triple_comparison['pvalue_fdr'] <= fdrLevel).sum()) \
            if len(triple_comparison) else 0
        triple_note = f"stage-wise at {fdrLevel:g}, {screen} screen"
    else:
        n_sig_triple = int((triple_comparison['pvalue_fdr'] < 0.05).sum()) \
            if len(triple_comparison) else 0
        triple_note = f"FDR < 0.05, {fdrScope}"
    print(f"\n  Results:")
    print(f"    Level 1 (per-LR pair): {n_sig_lr} significant (FDR < 0.05)")
    print(f"    Level 2 (per-triple):  {n_sig_triple} significant ({triple_note})")

    return lr_comparison, triple_comparison
