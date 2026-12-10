"""Public API for cross-condition comparison: one entry point, two estimators."""

import warnings
from typing import Optional, Union

import anndata as ad
import numpy as np
import pandas as pd

from .._compat import _UNSET, resolve_data_arg
from ._compare import compare_laris_internal


def compareLARIS(
    data=_UNSET,
    conditionMap: Optional[dict] = None,
    referenceCondition: Optional[str] = None,
    sampleToSubject: Optional[dict] = None,
    scoreCol: str = 'interaction_score',
    minSubjectsObserved: int = 2,
    minCellTypePairs: int = 3,
    pseudocount: float = 1e-6,
    fdrMethod: str = 'fdr_bh',
    level: str = 'both',
    logPseudocount='sizefactor',
    universe=None,
    fdrScope: str = 'global',
    fdrLevel: float = 0.05,
    screen: str = 'simes',
    variancePrior: str = 'auto',
    discreteFilter: str = 'tarone',
    # ---- parameters for the matched estimator (AnnData input) ----
    conditionKey: Optional[str] = None,
    sampleKey: Optional[str] = None,
    subjectKey: Optional[str] = None,
    use_rep: str = 'X_pca',
    n_anchors: int = 100,
    k_anchor: int = 10,
    anchor_balance=True,
    random_seed: int = 0,
    results=_UNSET,
):
    """
    Compare LARIS cell-cell communication results across conditions.

    One entry point, two estimators, **selected by the input type**:

    - ``dict`` of per-sample results tables (from
      ``runLARIS(by_celltype=True)``) -> the **aggregate estimator**.
    - ``AnnData`` of cell-level LR scores (per-sample
      :func:`prepareLRInteraction` outputs concatenated, with a joint
      embedding in ``.obsm``) -> the **matched estimator**.

    **Which estimator, when.** They answer different questions and
    neither subsumes the other:

    - *Input needed*: aggregate - results tables only; matched -
      cell-level scores and a joint embedding.
    - *Estimand*: aggregate - change in the subject's interaction profile,
      composition included; matched - change in LR score at *matched cell
      states*.
    - *Resolution*: aggregate - per (sender, receiver, LR) triple, so
      directional claims; matched - per LR pair.
    - *Composition shifts*: aggregate - part of the effect; matched -
      controlled away.
    - *Typical power*: aggregate - conservative at small n; matched -
      higher (cell-level information).

    Use the **aggregate** estimator when only result tables are available
    (e.g. shared by a collaborator), when you need sender-to-receiver
    claims, or as a fast first pass. Use the **matched** estimator when
    cell-level data exists, when cell-type composition plausibly differs
    between conditions (usual in disease), or when n is small and power
    matters. Their disagreements are informative rather than
    contradictory: an aggregate hit that vanishes at matched states
    changed *compositionally*. When both inputs exist, run both and
    combine with :func:`combineComparisons` - the intersection carries
    the strongest claims.

    Note the two estimators can test different numbers of LR pairs on the
    same cohort: detection is assessed on the input each one sees (after
    cell-type aggregation and masking for the aggregate path, on the cells
    entering the profiles for the matched path), and only the tests
    actually performed enter the multiplicity correction. To fix the
    tested set explicitly, pass `universe`.

    **What the FDR covers.** LR level: BH over all tested LR pairs.
    Triple level, set by `fdrScope`: 'global' (default) is BH over all
    tested triples, and its adjusted values can be thresholded at any
    level; 'stagewise' controls the FDR over the reported LR pairs and the
    error of the triples called inside them, but its adjusted values are
    valid only at `fdrLevel`; 'per_lr_pair' (the 0.15.0 behaviour) runs BH
    separately inside each LR pair, which controls the FDR within each
    pair but not over the reported list - under no change, each pair has
    up to `fdrLevel` chance of a call, so with hundreds of pairs some call
    is likely.

    **Rows not detected in every subject** (since S1a) are tested on the
    detection counts (Fisher's exact), not on magnitudes: their values in
    the subjects that miss them are a floor, and depth decides what is
    detected. Detection calls are depth-sensitive; check the depth of the
    groups before reading them as biology.

    **Depth.** Neither estimator models sequencing or detection depth.
    The 'sizefactor' normalisation removes a per-sample scale factor, but
    depth also changes which interactions are detected and bends the
    score scale in a sample-specific way; the 'auto' fallback (sparse
    tables) and the matched estimator are not protected against it. For
    example, in a MERFISH mouse colitis cohort whose inflamed mice had
    15-39% fewer counts per cell than the healthy ones (depending on cell
    type), 3 v 3 splits of the six inflamed mice were compared with the
    counts of one group thinned by those ratios (10 splits, each group
    thinned in turn, three thinning draws). The LR-level test made FDR
    calls in 18 of the 60 comparisons and the matched estimator in 40,
    every call lower in the thinned group. These tables were too sparse
    for size factors, so the 'auto' fallback was in effect. Compare depth
    between the groups (counts or genes per cell, within cell types)
    before reading effects that go in its direction.

    Parameters
    ----------
    data : dict or AnnData
        Either ``{sample_name: celltype_results_df}`` (aggregate) or a
        concatenated cell-level LR-score AnnData (matched). The keyword
        ``results=`` remains as a deprecated alias.
    conditionMap : dict
        Aggregate input only: ``{sample_name: condition_label}``.
    referenceCondition : str
        The condition every other condition is compared against.
        Required for both estimators.
    sampleToSubject : dict, optional
        Aggregate input only: ``{sample_name: subject_id}``. Required
        when samples include technical replicates (slices of one animal);
        slices of one subject are averaged before testing. If None, each
        sample is treated as its own subject (a warning is emitted).
    scoreCol : str
        Aggregate input only: score column in the results tables.
    minSubjectsObserved : int, default=2
        Minimum subjects per condition for a testable contrast.
    minCellTypePairs : int
        Retired; accepted for backward compatibility and ignored.
    pseudocount : float
        Aggregate input only: floor for the descriptive log2FC columns.
    fdrMethod : str, default='fdr_bh'
        Multiple-testing correction, over the tests actually performed.
    level : {'both', 'lr', 'triple'}, default='both'
        Aggregate input only: which output tables to compute. 'lr' is the
        fast first pass on large cohorts.
    logPseudocount : 'sizefactor', 'auto' or float, default='sizefactor'
        Normalisation before the log used for testing. 'sizefactor'
        (aggregate input; the default since S1a) divides each sample by a
        median-of-ratios size factor over the rows non-zero in every
        sample (Anders & Huber 2010) and adds one floor shared by all
        samples (half the 5th percentile of the pooled non-zero
        normalised scores). It cancels any per-sample multiplicative
        factor exactly, and unlike 'auto' it keeps its scale when depth
        empties a sample's low tail. With fewer than 50 rows non-zero in
        every sample it falls back to 'auto' with a warning, and the
        comparison is then not protected against depth differences between
        the groups; the matched estimator treats it as 'auto'. 'auto' (the
        0.15.0 default) is a
        per-sample floor - half the 5th percentile of the sample's
        non-zero scores - with the sample's median log-score subtracted.
        A float (e.g. 1e-8) gives the fixed-floor behaviour of earlier
        versions.
    universe : sequence of str, optional
        Restrict testing (and hence the FDR burden) to these interaction
        names, for both estimators. This is the clean way to make two
        runs - or the two estimators - answer over the *same* set of
        hypotheses: pass the same universe to both. Interactions in the
        universe but absent from the data are simply not testable;
        interactions outside it are dropped before any test.
    fdrScope : {'global', 'stagewise', 'per_lr_pair'}, default='global'
        Aggregate input only: multiplicity at the triple level (see "What
        the FDR covers" above). 'global': BH over all estimable triples
        (valid at any threshold). 'stagewise' (Heller et al. 2009; stageR,
        Van den Berge et al. 2017): each LR pair is screened with the
        Simes combination of its triples' P values (a test of "no triple
        of this pair changes"), screens are BH-adjusted at `fdrLevel`, and
        inside each passing pair the triples are Holm-adjusted at the
        level the screen allows; ``pvalue_fdr <= fdrLevel`` is the call,
        rows of pairs that do not pass get 1, and the adjusted values are
        valid only at `fdrLevel`; it requires ``fdrMethod='fdr_bh'``.
        Extra stage-wise columns: ``pvalue_screen``,
        ``pvalue_screen_fdr``. Every row carries ``fdr_scope``.
    fdrLevel : float, default=0.05
        Aggregate input: the alpha of the Tarone pre-filter
        (`discreteFilter`), and for 'stagewise' the level the stage-wise
        adjustment is computed for (its ``pvalue_fdr`` values are valid
        only at this level).
    screen : {'simes', 'lr'}, default='simes'
        Aggregate input, 'stagewise' only: 'lr' screens with the Level-1
        LR test instead of Simes (needs ``level='both'``). Offered for
        comparison: the LR test also moves with composition, so it tests
        another null than the stage-wise guarantee assumes.
    variancePrior : {'auto', 'trend', 'constant'}, default='auto'
        Both estimators. Prior for the moderated t. 'trend': the prior
        variance follows a smooth trend in each row's mean centred value
        over all subjects of the contrast, exactly as limma's
        ``eBayes(trend=TRUE)`` (natural spline, limma 3.58.1 ``fitFDist``);
        without it, low-abundance rows of the aggregate tables - whose
        variance is larger - are under-shrunk and give too many small P
        values (wild-type-only knockout splits, triples: 8.6% of the lowest
        third at P < 0.05 against 1.4% of the highest; 4.9% and 3.7% with
        the trend). 'constant': one prior variance (limma
        ``eBayes(trend=FALSE)``). 'auto' (default): the trend on the
        aggregate path when the 'sizefactor' normalisation is in effect,
        the constant prior otherwise and always on the matched path -
        where the trend gives profiles near the floor a small prior
        variance and turns depth-driven shifts into calls (2 of 10
        knockout null splits). Both follow limma when the fitted prior df
        is infinite (every row takes the prior variance) and cap the t
        degrees of freedom at the pooled residual df. The prior used is
        in the ``variance_prior`` column. No prior corrects depth
        differences between the groups.
    discreteFilter : {'tarone', 'none'}, default='tarone'
        Both estimators, every BH family (Level 1, Level 2 under every
        `fdrScope` - for 'stagewise', the kept rows form both the screen
        families and the confirmation - and the matched table).
        Tarone's (1990) margin-only Bonferroni-attainability pre-filter
        (Gilbert 2005, JRSS-C 54:143). The kept set depends only on
        label-blind margins, so BH on it stays valid at any threshold. It
        removes detection-test rows that cannot be called at small sample
        sizes. Whenever a Fisher row's smallest attainable P is at most the
        threshold (e.g. 4 v 4 or 6 v 3 subjects) it can also drop rows
        that plain BH would call at a high rank; use
        discreteFilter='none' for plain BH. The threshold is `fdrLevel` (the 5% level on
        the matched path). Excluded rows keep their raw ``pvalue`` and get
        ``pvalue_fdr`` = NaN; every row carries ``pvalue_min``, its
        smallest attainable P (0 for the moderated t).
        :func:`combineComparisons` uses the raw ``pvalue``.
    conditionKey, sampleKey, subjectKey, use_rep, n_anchors, k_anchor, anchor_balance, random_seed : see compareLARISMatched
        Matched input only; see :func:`compareLARISMatched` for their
        meaning. `conditionKey` and `sampleKey` are required for AnnData
        input.
    results : deprecated
        Former name of ``data``.

    Returns
    -------
    tuple of pd.DataFrame
        Aggregate input: ``(lr_comparison, triple_comparison)``.
        Matched input: ``(comparison, per_subject_profiles)``.
        In both, the first element carries ``interaction_name``,
        ``log_diff``, ``pvalue``, ``pvalue_fdr``, subject and detection
        counts, and ``test_method``.

    Examples
    --------
    >>> # aggregate: from per-sample runLARIS results
    >>> lr_cmp, triple_cmp = la.tl.compareLARIS(
    ...     {"s1": res1, "s2": res2, ...},
    ...     conditionMap={"s1": "control", "s2": "disease", ...},
    ...     referenceCondition="control",
    ...     sampleToSubject={"s1": "mouse1", ...})
    >>>
    >>> # matched: from concatenated cell-level LR scores
    >>> cmp_, profiles = la.tl.compareLARIS(
    ...     lr_all, conditionKey="genotype", referenceCondition="WT",
    ...     sampleKey="sample", subjectKey="mouse", use_rep="X_joint")
    >>>
    >>> # both available: combine into one calibrated p-value per pair
    >>> combined = la.tl.combineComparisons(lr_cmp, cmp_)
    """
    data = resolve_data_arg(data, 'compareLARIS', canonical='data',
                            results=results)
    if referenceCondition is None:
        raise TypeError(
            "compareLARIS() missing required argument: 'referenceCondition'"
        )

    if isinstance(data, ad.AnnData):
        for name, value in (('conditionMap', conditionMap),
                            ('sampleToSubject', sampleToSubject)):
            if value is not None:
                raise TypeError(
                    f"{name}= applies to dict input (the aggregate "
                    f"estimator). For AnnData input use conditionKey= / "
                    f"subjectKey= obs column names instead."
                )
        if conditionKey is None or sampleKey is None:
            raise TypeError(
                "AnnData input (the matched estimator) requires "
                "conditionKey= and sampleKey= naming .obs columns."
            )
        from ._compareMatched import compareLARISMatched
        return compareLARISMatched(
            data, conditionKey=conditionKey,
            referenceCondition=referenceCondition, sampleKey=sampleKey,
            subjectKey=subjectKey, use_rep=use_rep, n_anchors=n_anchors,
            k_anchor=k_anchor, anchor_balance=anchor_balance,
            logPseudocount=logPseudocount,
            minSubjectsObserved=minSubjectsObserved, fdrMethod=fdrMethod,
            random_seed=random_seed, universe=universe,
            variancePrior=variancePrior, discreteFilter=discreteFilter)

    if isinstance(data, dict):
        if conditionKey is not None or sampleKey is not None:
            raise TypeError(
                "conditionKey=/sampleKey= apply to AnnData input (the "
                "matched estimator). For dict input use conditionMap= / "
                "sampleToSubject= dicts instead."
            )
        if conditionMap is None:
            raise TypeError(
                "dict input (the aggregate estimator) requires "
                "conditionMap= mapping samples to conditions."
            )
        return compare_laris_internal(
            results=data,
            conditionMap=conditionMap,
            referenceCondition=referenceCondition,
            sampleToSubject=sampleToSubject,
            scoreCol=scoreCol,
            minSubjectsObserved=minSubjectsObserved,
            minCellTypePairs=minCellTypePairs,
            pseudocount=pseudocount,
            fdrMethod=fdrMethod,
            level=level,
            logPseudocount=logPseudocount,
            universe=universe,
            fdrScope=fdrScope,
            fdrLevel=fdrLevel,
            screen=screen,
            variancePrior=variancePrior,
            discreteFilter=discreteFilter,
        )

    raise TypeError(
        f"compareLARIS() takes a dict of per-sample results tables "
        f"(aggregate estimator) or an AnnData of cell-level LR scores "
        f"(matched estimator); got {type(data).__name__}."
    )


def combineComparisons(
    comparison_a: pd.DataFrame,
    comparison_b: pd.DataFrame,
    on: str = 'interaction_name',
    method: str = 'bonferroni',
    fdrMethod: str = 'fdr_bh',
    suffixes=('_a', '_b'),
) -> pd.DataFrame:
    """
    Combine two comparison tables into one p-value per interaction.

    Intended for the two :func:`compareLARIS` estimators run on the same
    cohort. They use the same data, so their p-values are dependent, and
    the combination must stay valid under that dependence. The combined
    null is "no change under either estimand" (both nulls true); a
    rejection means the interaction changed in at least one of the two
    senses (in profile including composition, or at matched states), and
    the per-estimator columns retained in the output say which.

    Methods (``method=``):

    - ``'bonferroni'`` (default since S1a): ``min(1, 2 * min(pa, pb))``.
      Valid under any dependence between the two p-values. A p of 1 in
      one estimator costs the other a factor of 2, never more.
    - ``'simes'``: ``min(2 * min(pa, pb), max(pa, pb))``. At most the
      Bonferroni value, and smaller when both estimators agree (two
      p-values of 0.01 give 0.01). Valid when the two p-values are
      positively dependent (PRDS), which is expected for two estimators of
      related quantities on the same subjects, but not guaranteed under
      arbitrary dependence.
    - ``'cauchy'``: the Cauchy combination (ACAT; Liu & Xie 2020), the
      0.15.0 default, kept to reproduce earlier results. Each p is
      transformed to ``tan((0.5 - p) * pi)``, the transforms are averaged
      and mapped back. It is close to the smaller p when the other is
      moderate, but the transform of a p near 1 is a large negative
      number: a p of exactly 1 (clipped to 1 - 1e-15) outweighs any p above
      about 1e-15 in the other estimator, and p = 0.999 outweighs any p
      above about 0.001. Since S1a routes rows not detected in every
      subject to Fisher's exact test, whose p is often exactly 1, this
      veto removed real matched-estimator calls (7 in the colitis
      example); use it only to reproduce 0.15.0.

    Fisher's and Stouffer's methods are not offered: they assume
    independent p-values, which two estimators on the same data are not.

    The merge is an inner join, so the combined table defines a single
    shared universe and the FDR is computed over exactly that set -
    resolving the different effective multiplicities of the two
    estimators for the combined call. Rows untested in either estimator
    (NaN p) get a NaN combined p and stay out of the FDR.

    **Depth.** The combination inherits the depth sensitivity of both
    inputs: in the colitis depth test described under
    :func:`compareLARIS`, the default ``method='bonferroni'`` made FDR
    calls in 45 of the 60 comparisons, every call lower in the thinned
    group.

    Parameters
    ----------
    comparison_a, comparison_b : pd.DataFrame
        Tables with `on` and ``pvalue`` columns (any first element
        returned by :func:`compareLARIS`).
    on : str or list of str, default='interaction_name'
        Merge key(s). Use ``['interaction_name', 'comparison']`` for
        multi-condition tables.
    method : {'bonferroni', 'simes', 'cauchy'}, default='bonferroni'
        Combination rule; see above.
    fdrMethod : str, default='fdr_bh'
        Correction applied to the combined p-values.
    suffixes : tuple, default=('_a', '_b')
        Suffixes for the per-estimator columns.

    Returns
    -------
    pd.DataFrame
        One row per shared interaction: the merge keys, per-estimator
        ``pvalue``/``log_diff`` columns, ``concordant`` (same effect
        sign), ``pvalue_combined``, ``pvalue_fdr`` and ``combine_method``.
    """
    if method not in ('bonferroni', 'simes', 'cauchy'):
        raise ValueError(
            f"method must be 'bonferroni', 'simes' or 'cauchy', got "
            f"{method!r}. Fisher's or Stouffer's methods assume independent "
            f"p-values, which two estimators on the same data are not."
        )
    keys = [on] if isinstance(on, str) else list(on)
    for name, frame in (('comparison_a', comparison_a),
                        ('comparison_b', comparison_b)):
        if not isinstance(frame, pd.DataFrame):
            hint = ""
            if isinstance(frame, tuple) and len(frame) == 2 and isinstance(frame[0], pd.DataFrame):
                hint = (
                    " If combining compareLARISCounts(estimand='both') output, pass "
                    "the DataFrame elements directly, e.g. "
                    "combineComparisons(res.total[0], res.matched[0]) for LR pairs "
                    "or combineComparisons(res.total[1], res.matched[1]) for triples."
                )
            raise TypeError(
                f"{name} must be a pandas DataFrame, got {type(frame).__name__}.{hint}"
            )
        missing = [c for c in keys + ['pvalue'] if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing column(s) {missing}.")

    cols = keys + [c for c in ('pvalue', 'log_diff', 'pvalue_fdr',
                               'test_method') if c in comparison_a.columns]
    cols_b = keys + [c for c in ('pvalue', 'log_diff', 'pvalue_fdr',
                                 'test_method') if c in comparison_b.columns]
    merged = comparison_a[cols].merge(comparison_b[cols_b], on=keys,
                                      suffixes=suffixes, how='inner')
    if merged.empty:
        raise ValueError(
            f"No shared rows on {keys} between the two tables."
        )

    pa = merged[f'pvalue{suffixes[0]}'].to_numpy(float)
    pb = merged[f'pvalue{suffixes[1]}'].to_numpy(float)
    with np.errstate(invalid='ignore'):
        if method == 'cauchy':
            # A p of exactly 0 or 1 maps tan() to +/-inf; clip to the float
            # range where the transform stays finite.
            eps = 1e-15
            t = 0.5 * (np.tan((0.5 - np.clip(pa, eps, 1 - eps)) * np.pi)
                       + np.tan((0.5 - np.clip(pb, eps, 1 - eps)) * np.pi))
            combined = 0.5 - np.arctan(t) / np.pi
        else:
            lo, hi = np.fmin(pa, pb), np.fmax(pa, pb)
            combined = (np.minimum(1.0, 2.0 * lo) if method == 'bonferroni'
                        else np.minimum(2.0 * lo, hi))
    combined[np.isnan(pa) | np.isnan(pb)] = np.nan
    merged['pvalue_combined'] = combined

    la_col, lb_col = f'log_diff{suffixes[0]}', f'log_diff{suffixes[1]}'
    if la_col in merged.columns and lb_col in merged.columns:
        merged['concordant'] = np.sign(merged[la_col]) == np.sign(merged[lb_col])

    from statsmodels.stats.multitest import multipletests
    merged['pvalue_fdr'] = np.nan
    ok = merged['pvalue_combined'].notna()
    if ok.any():
        merged.loc[ok, 'pvalue_fdr'] = multipletests(
            merged.loc[ok, 'pvalue_combined'], method=fdrMethod)[1]
    merged['combine_method'] = method
    return merged
