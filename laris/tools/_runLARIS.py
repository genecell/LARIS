"""The LARIS algorithm: spatial specificity and cell-type interaction scores."""

import numbers
import warnings
from typing import Optional, Union, List, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
from scipy.sparse import csr_matrix, issparse
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import normalize

from . import _utils
from ._utils import (_check_detection_gate_args, _check_exponent,
                     _check_min_contact_cells, _check_no_duplicate_entries,
                     _rank_in_class)
from . import _background as _background
from . import _alignment
from . import _labelfree
from .._compat import _UNSET, resolve_data_arg
from ..preprocessing._io import (
    _cytome_cell_table,
    _ensure_expression_anndata,
    _ensure_lr_anndata,
    _is_cytome_source,
)


_UNMASKED_PVALUE_ERROR = (
    "These LR scores were computed with "
    "prepareLRInteraction(mask_unexpressed=False). runLARIS's P values are "
    "defined for the masked score: it is the score the default test's "
    "guard reads, and the matched-gene null is built from masked "
    "pseudo-pair profiles. Compute the scores with the default "
    "mask_unexpressed=True for runLARIS and keep the unmasked map for "
    "display, or pass calculate_pvalues=False to get scores without P "
    "values.")

_LEGACY_NULL_WARNING = (
    "runLARIS was called with background=None, so the P values below come "
    "from the legacy sampled test of v0.14 and earlier, not from the "
    "weaker-partner test that the LARIS tutorials and manuscript describe; "
    "the two can call very different interactions. For the documented "
    "test, leave background and test at their defaults:\n"
    "    la.tl.runLARIS(lr_data, data, ...)\n"
    "Pass test='legacy' (or background='legacy') to keep the legacy test "
    "and silence this warning.")

# background='auto' warns when the genes outside the LR database number
# fewer than this many times the matched genes per side (k): at 5 a matched
# set spans a fifth of all comparison genes (500 genes at k = 100)
_AUTO_BACKGROUND_MIN_GENES_PER_K = 5


def _lr_scores_unmasked(diffusion) -> bool:
    """True if the LR scores were computed with mask_unexpressed=False."""
    return bool(diffusion) and not bool(diffusion.get('mask_unexpressed', True))


def _auto_background(data, lr_adata, *, use_rep, n_nearest_neighbors, sigma,
                     use_rep_spatial, number_nearest_neighbors, section_key):
    """Build the matched-gene background inside runLARIS (background='auto').

    Equivalent to ``prepareLRBackground(data, lr_df, ...)`` with the LR pairs
    of ``lr_adata``, the diffusion graph that ``prepareLRInteraction``
    recorded on it (or runLARIS's own cell-type graph settings for LR
    objects that carry no record) and the spatial-specificity graph of this
    runLARIS call; every other argument keeps its default."""
    names = [str(n) for n in lr_adata.var_names]
    lr_df = pd.DataFrame({'ligand': [n.split('::')[0] for n in names],
                          'receptor': [n.split('::', 1)[1] for n in names]})
    rec = lr_adata.uns.get('laris_diffusion') or {}
    kwargs = dict(
        number_nearest_neighbors=int(rec.get('number_nearest_neighbors',
                                             number_nearest_neighbors)),
        use_rep_spatial=str(rec.get('use_rep_spatial', use_rep_spatial)),
        sigma=rec.get('sigma', 'adaptive'),
        section_key=rec.get('section_key', section_key),
        use_rep_gsp=use_rep,
        n_nearest_neighbors_gsp=n_nearest_neighbors,
        sigma_gsp=sigma,
    )
    print("\n--- Building the matched-gene background (background='auto') ---")
    print("  This is rebuilt on every call and usually takes far longer than")
    print("  the rest of runLARIS. To build it once and reuse it:")
    print("      bg = la.tl.prepareLRBackground(data, lr_df)")
    print("      la.tl.runLARIS(lr_data, data, ..., background=bg)")
    bg = _background.prepareLRBackground(data, lr_df, **kwargs)

    # A targeted gene panel may not hold enough comparison genes.
    k = int(bg.params.get('n_matched_genes', 0) or 0)
    lr_genes = pd.Index(lr_df['ligand']).union(pd.Index(lr_df['receptor']))
    n_other = int((~pd.Index(bg.gene_index).isin(lr_genes)).sum())
    if k and n_other < _AUTO_BACKGROUND_MIN_GENES_PER_K * k:
        n_edge = len(getattr(bg, 'edge_genes', None) or ())
        warnings.warn(
            f"background='auto': only {n_other:,} genes outside the LR "
            f"database are available as comparison genes, and every ligand "
            f"and receptor is matched to up to {k} of them. On a gene panel "
            "this small the matched genes cannot resemble each LR gene "
            f"closely ({n_edge:,} of {len(lr_genes):,} LR genes have a "
            "truncated matched set). Inspect the null_size, null_support "
            "and edge_limited columns of the results before relying on the "
            "P values.",
            UserWarning, stacklevel=3)
    return bg


def _check_background_graph(background, use_rep, n_nearest_neighbors, sigma,
                            section_key, diffusion=None) -> None:
    """The background must be built on the graphs the observed scores use,
    so the check fails here, before any work:

    * the spatial-specificity graph runLARIS builds (``use_rep``,
      ``n_nearest_neighbors``, ``sigma``, ``section_key``): the
      pseudo-pairs' spatial scores come from its Gram tables, the observed
      pairs' from runLARIS's own;
    * the diffusion graph of ``prepareLRInteraction``
      (``number_nearest_neighbors``, ``use_rep_spatial``, ``sigma``,
      ``section_key``), which LR objects record from v0.15.0
      (``diffusion``). Older LR objects carry no record; a mismatch there
      is still caught later, by scoring each observed pair through the
      background tables.

    A mismatch makes every P value compare unlike quantities."""
    if _lr_scores_unmasked(diffusion):
        raise ValueError(_UNMASKED_PVALUE_ERROR)
    p = getattr(background, 'params', None) or {}

    def same(a, b):
        if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
            return a == b
        return bool(np.isclose(float(a), float(b), rtol=1e-12, atol=0.0))

    checks = (
        ('use_rep', use_rep, 'use_rep_gsp',
         p.get('use_rep_gsp') or p.get('use_rep_spatial')),
        ('n_nearest_neighbors', n_nearest_neighbors, 'n_nearest_neighbors_gsp',
         p.get('n_nearest_neighbors_gsp')),
        ('sigma', sigma, 'sigma_gsp', p.get('sigma_gsp')),
        ('section_key', section_key, 'section_key', p.get('section_key')),
    )
    bad = [(a, v, b, bv) for a, v, b, bv in checks
           if (b in p or (b == 'use_rep_gsp' and 'use_rep_spatial' in p))
           and not same(v, bv)]
    if bad:
        raise ValueError(
            "The background was built for a different spatial-specificity "
            "graph than runLARIS uses: "
            + "; ".join(f"runLARIS({a}={v!r}) vs "
                        f"prepareLRBackground({b}={bv!r})"
                        for a, v, b, bv in bad)
            + ". Pass matching values; otherwise the null's spatial scores "
            "come from another graph and every P value is wrong.")
    if not diffusion or 'number_nearest_neighbors' not in p:
        return
    # backgrounds before v0.15.0's ``sigma`` parameter always used 'adaptive'
    dchecks = (
        ('number_nearest_neighbors', diffusion.get('number_nearest_neighbors'),
         p.get('number_nearest_neighbors')),
        ('use_rep_spatial', diffusion.get('use_rep_spatial'),
         p.get('use_rep_spatial')),
        ('sigma', diffusion.get('sigma', 'adaptive'), p.get('sigma', 'adaptive')),
        ('section_key', diffusion.get('section_key'), p.get('section_key')),
    )
    dbad = [(k, a, b) for k, a, b in dchecks if not same(a, b)]
    if dbad:
        raise ValueError(
            "The background was built for a different diffusion graph than "
            "the LR scores: "
            + "; ".join(f"prepareLRInteraction({k}={a!r}) vs "
                        f"prepareLRBackground({k}={b!r})" for k, a, b in dbad)
            + ". Pass the same values to both; otherwise the null's profiles "
            "are diffused differently from the observed scores and every P "
            "value is wrong.")

# the five values of the column ``test_status`` (weaker-partner test)
_TEST_STATUS = ('tested', 'score_zero', 'low_support', 'no_contact',
                'no_reference')


def _check_finite_expression(adata):
    """Refuse NaN and inf in the expression matrix before anything is
    computed: the weaker-partner test ranks genes by their detection, mean
    and variance, and a non-finite value would decide a gene's matches
    without an error."""
    X = adata.X
    if sp.issparse(X):
        values = X.data
    elif isinstance(X, np.ndarray):
        values = X
    else:
        return
    if not np.isfinite(values).all():
        raise ValueError(
            "The expression matrix has non-finite values (NaN or inf). The "
            "weaker-partner test ranks genes by their detection, mean and "
            "variance and needs finite, non-negative expression. Replace or "
            "remove those values, or pass calculate_pvalues=False for "
            "scores only.")


def _attach_weaker_partner_test(res, adata, laris_lr, *, groupby,
                                use_rep_spatial, section_key, sort_by,
                                score_settings=None, settings_differ=()):
    """Run the weaker-partner test and write its columns into the cell
    type-specific table.

    ``res`` is the finished score table of every LR pair (no P values);
    its scores are the test's guard: a row whose score is 0 cannot be
    called. ``laris_lr`` lists the LR pairs that were scored. The test
    itself is :func:`laris.tools._weakerpartner.weaker_partner_test`, with
    its fixed settings. ``score_settings`` (the settings the score was
    computed with) and ``settings_differ`` (those that differ from the
    test's fixed ones) are recorded in the report.

    Written: ``p_value``, ``p_value_fdr`` (Benjamini-Hochberg within each
    sender-receiver pair, over the pair's family), ``nlog10_p_value_fdr``,
    ``ligand_rank`` and ``receptor_rank`` (each gene's rank among its
    matched genes, as a share: small = more specific than its matches),
    ``support``, ``in_family`` and ``test_status``:

    ==============  =========  ==========================================
    test_status     in_family  P value, adjusted P value
    ==============  =========  ==========================================
    'tested'        True       from the ranks; adjusted
    'score_zero'    True       1 (the guard); adjusted, counts in the family
    'low_support'   False      from the ranks, shown only; NaN
    'no_contact'    False      1; NaN (cell types not in direct contact)
    'no_reference'  False      1; NaN (a gene outside the reference genes)
    ==============  =========  ==========================================
    """
    from . import _weakerpartner as _wp

    keys = ['sender', 'receiver', 'ligand', 'receptor']
    attrs = dict(res.attrs)
    db = pd.DataFrame({'ligand': np.asarray(laris_lr['ligand'], dtype=str),
                       'receptor': np.asarray(laris_lr['receptor'], dtype=str)})
    score_table = res[keys + ['interaction_score']].copy()
    for c in keys:
        score_table[c] = score_table[c].astype(str)
    print("\n--- Step 5: the weaker-partner test ---")
    rows, report = _wp.weaker_partner_test(
        adata, db, groupby=groupby, coords_key=use_rep_spatial,
        score_table=score_table, section_key=section_key)
    report = dict(report)
    add = rows[keys + ['q_L', 'q_R', 'support', 'family', 'p_value',
                       'p_value_fdr']].rename(columns={
                           'q_L': 'ligand_rank', 'q_R': 'receptor_rank',
                           'family': 'in_family'})
    for c in keys:
        add[c] = add[c].astype(str)
    add = add.set_index(keys)
    idx = pd.MultiIndex.from_arrays([score_table[c] for c in keys])
    add = add.reindex(idx)
    out = res.copy()          # the three P-value columns keep their place
    covered = add['in_family'].notna().to_numpy()
    out['p_value'] = np.where(covered, add['p_value'].to_numpy(float), 1.0)
    out['p_value_fdr'] = add['p_value_fdr'].to_numpy(float)
    # the adjusted P value is never 0 here (the smallest P value is
    # 1 / (k + 1)^2); adding 0.0 turns -0.0 into 0.0
    out['nlog10_p_value_fdr'] = -np.log10(out['p_value_fdr'].to_numpy(float)) + 0.0
    out['ligand_rank'] = add['ligand_rank'].to_numpy(float)
    out['receptor_rank'] = add['receptor_rank'].to_numpy(float)
    out['support'] = add['support'].to_numpy(float)
    in_family = np.where(covered, add['in_family'].to_numpy(),
                         False).astype(bool)
    out['in_family'] = in_family

    # Why each row has the P value it has. A row the test does not cover
    # belongs to a pair of cell types that is not in direct contact, or
    # has a gene outside the reference genes (the contact rule is looked
    # at first). The test returns every testable LR pair for every pair of
    # cell types in contact, so the pairs in contact are those it returns.
    positive = out['interaction_score'].to_numpy(float) > 0
    if len(rows):
        in_contact = pd.MultiIndex.from_arrays(
            [score_table['sender'], score_table['receiver']]).isin(
                pd.MultiIndex.from_frame(
                    rows[['sender', 'receiver']].astype(str).drop_duplicates()))
        not_covered = np.where(in_contact, 'no_reference', 'no_contact')
    else:
        # nothing was testable: no LR pair with both genes among the
        # reference genes, or no pair of cell types in contact
        not_covered = np.full(
            len(out), 'no_reference' if report.get('lr_pairs_tested', 0) == 0
            else 'no_contact')
    out['test_status'] = np.select(
        [in_family & positive, in_family, covered],
        ['tested', 'score_zero', 'low_support'],
        default=not_covered).astype(object)

    # The family behind every tested row: its size m and its number of calls
    # r. The adjustment is local to a sender-receiver pair, and a table that
    # is cut to n_top_lr or exported would otherwise lose both. Filled where
    # the adjusted P value is; computed here, on every LR pair.
    _called = out['p_value_fdr'] < 0.05
    _pair = [out['sender'], out['receiver']]
    _m = out['in_family'].groupby(_pair, observed=True).transform('sum')
    _r = _called.groupby(_pair, observed=True).transform('sum')
    out['family_size'] = np.where(in_family, _m.to_numpy(np.float64), np.nan)
    out['family_calls'] = np.where(in_family, _r.to_numpy(np.float64), np.nan)

    # Breadth: the share of the sender-receiver pairs in direct contact in
    # which this LR pair is called. The denominator counts every such pair,
    # also those in which this LR pair was not in the family.
    _n_tested_pairs = int(report.get('sender_receiver_pairs_in_contact', 0))
    out['pair_breadth'] = (
        _called.groupby(out['interaction_name']).transform('sum')
        / _n_tested_pairs) if _n_tested_pairs else 0.0

    if sort_by == 'p_value':
        # tested rows first: a row outside the family is not part of the
        # test, however small the P value it shows
        out = (out.assign(_outside=~out['in_family'])
               .sort_values(['_outside', 'p_value', 'interaction_score'],
                            ascending=[True, True, False], kind='mergesort',
                            na_position='last', ignore_index=True)
               .drop(columns='_outside'))
    else:
        out = out.sort_values('interaction_score', ascending=False,
                              kind='mergesort', ignore_index=True)
    out['rank_in_class'] = _rank_in_class(out)

    # What a single row can reach. The smallest P value is 1 / (k + 1)^2
    # (a pair of two genes, full matched sets), and a row that is called
    # alone in a family of m rows needs m * P < 0.05. In a larger family a
    # call needs several strong rows together (small gene panels).
    #
    # The decision is taken by the frozen file's own adjustment, applied to
    # a family of m rows with one row at the best rank and the others at 1,
    # so it cannot disagree with a call the test makes: at an exact boundary
    # (m = alpha (k + 1)^2) floating point lands on either side, and
    # "m / (k + 1)^2 >= alpha" or exact arithmetic would contradict the test
    # in a third of those cases (71 of 200 for k up to 2,000).
    _k = int(report.get('k', 0))
    _alpha = float(report.get('params', {}).get('alpha', 0.05))
    _best_p = (np.array([1], dtype=np.int64) / (_k + 1)) ** 2   # as the test: rank, then square
    _smallest_p = float(_best_p[0]) if _k else float('nan')
    _family_sizes = (out.loc[out['in_family']]
                     .groupby(['sender', 'receiver'], observed=True).size())
    _alone = {}

    def _one_row_alone_is_called(m):
        m = int(m)
        if m not in _alone:
            adjusted = _wp.bh_within(np.r_[_best_p, np.ones(m - 1)],
                                     np.zeros(m, dtype=np.int64))
            _alone[m] = bool(adjusted[0] < _alpha)
        return _alone[m]

    _blocked = (sum(not _one_row_alone_is_called(m) for m in _family_sizes)
                if _k else 0)
    _m_max = int(report.get('m_max', 0))
    report['single_row_floor'] = {
        'smallest_p_value': _smallest_p,
        'families': int(len(_family_sizes)),
        'families_where_one_row_alone_cannot_be_called': int(_blocked)}
    # The frozen file's own flag uses ">=" where a call needs "<" and names
    # the largest family only. Its values are kept beside the corrected ones.
    _frozen_floor = "(k + 1)^2 < m_max / alpha: no row can be called on its own"
    report['frozen_floor_check_ok'] = report.get('floor_check_ok')
    report['frozen_warnings'] = list(report.get('warnings', []))
    report['floor_check_ok'] = (bool(_one_row_alone_is_called(_m_max))
                                if (_k and _m_max) else True)
    report['warnings'] = [w for w in report['frozen_warnings']
                          if w != _frozen_floor]
    if _blocked:
        report['warnings'].append(
            f"in {_blocked:,} of {len(_family_sizes):,} tested "
            f"sender-receiver pairs one row alone cannot be called (smallest "
            f"P value {_smallest_p:.3g}, family sizes up to {_m_max:,}): a "
            f"call there needs several strong rows together")
    report['test_status_counts'] = {
        s: int((out['test_status'] == s).sum()) for s in _TEST_STATUS}
    report['score_settings'] = dict(score_settings or {})
    report['score_settings_differing_from_the_test'] = list(settings_differ)
    out.attrs.update(attrs)
    out.attrs['laris_test'] = report

    for w in report.get('warnings', []):
        warnings.warn(f"weaker-partner test: {w}", UserWarning, stacklevel=3)
    n_called = int(_called.sum())
    print(f"  - Reference genes: {report.get('n_reference_genes', 0):,}; "
          f"matched genes per gene: {report.get('k', 0):,}")
    print(f"  - Sender-receiver pairs in contact: "
          f"{report.get('sender_receiver_pairs_in_contact', 0):,}; rows in "
          f"a family: {report.get('family_rows', 0):,}")
    if _blocked:
        print(f"  - In {_blocked:,} of {len(_family_sizes):,} tested "
              f"sender-receiver pairs one row alone cannot be called "
              f"(smallest P value {_smallest_p:.2g}): a call there needs "
              f"several strong rows together")
    print(f"  - Calls (adjusted P < 0.05 within a sender-receiver pair): "
          f"{n_called:,} in {report.get('pairs_with_call', 0):,} of "
          f"{report.get('family_pairs', 0):,} tested pairs")
    return out


def _cells_expressed_cutoff(threshold, n_cells: int) -> int:
    """The first tier's cell cutoff (v0.17.0). A threshold of at least 1 is a
    number of cells. A fraction in (0, 1) gives the smallest whole number of
    cells c with c / n_cells >= threshold, compared in double precision, so
    7% of 200 cells is 14 and 1/11 of 11 cells is 1 (the ceiling of the
    product gave 15 for the first: 0.07 * 200 is 14.000000000000002). A
    lower-precision float is converted exactly: np.float32(0.07) is slightly
    above 0.07 and needs 15 of 200 cells."""
    t = float(threshold)
    if not 0.0 < t < 1.0:
        return int(threshold)
    n = int(n_cells)
    c = int(np.ceil(t * n))
    while c > 0 and (c - 1) / n >= t:
        c -= 1
    while c / n < t:
        c += 1
    return c


def _check_n_top_lr(n_top_lr) -> int:
    """n_top_lr as an int of at least 1 (v0.17.0). Up to v0.17.0's candidate,
    a negative value sliced from the end of the ranking and a fraction was
    truncated; both are now refused."""
    if isinstance(n_top_lr, (bool, np.bool_)) or not isinstance(n_top_lr, numbers.Real):
        raise ValueError(f"n_top_lr must be an integer of at least 1, got {n_top_lr!r}")
    value = float(n_top_lr)
    if not np.isfinite(value) or value != int(value) or value < 1:
        raise ValueError(f"n_top_lr must be an integer of at least 1, got {n_top_lr!r}")
    return int(value)


def runLARIS(
    lr_data=_UNSET,
    data=_UNSET,
    use_rep: str = 'X_spatial',
    n_nearest_neighbors: int = 20,
    random_seed: int = 27,
    n_repeats: Optional[int] = None,   # deprecated: delta is now analytic
    mu: float = 0.25,
    sigma: Union[float, str] = 'adaptive',
    remove_lowly_expressed=_UNSET,
    expressed_pct=_UNSET,
    n_cells_expressed_threshold: Union[int, float] = 100,
    n_top_lr: int = 4000,
    # Cell Type & Statistical Testing Parameters
    by_celltype: bool = True,
    groupby: str = 'CellTypes',
    use_rep_spatial: str = 'X_spatial',
    number_nearest_neighbors: int = 20,
    mu_celltype: float = 100,
    sigma_celltype: Union[float, str] = 'adaptive',
    expressed_pct_celltype: float = 0.1,
    remove_lowly_expressed_celltype: bool = True,
    mask_threshold=_UNSET,
    calculate_pvalues: bool = True,
    layer_celltype: Optional[str] = None,
    n_neighbors_permutation: int = 30,
    n_permutations=_UNSET,
    chunk_size: int = 50000,
    prefilter_fdr: bool = True,
    prefilter_threshold: float = 0.0,
    score_threshold: float = 1e-6,
    spatial_weight: float = 0.0,
    use_conditional_pvalue: Optional[bool] = None,
    rescale: bool = True,
    cosg_backend: str = 'auto',
    specificity_reference: str = 'lr',
    section_key: Optional[str] = None,
    background='auto',
    min_null_support: Union[int, str] = 'auto',
    sort_by: str = 'interaction_score',
    min_cells_celltype: int = 3,   # last, so no earlier positional argument moves (v0.16.2)
    abundance_weight: float = 0.0,   # v0.17.0; after every earlier argument
    min_contact_cells: int = 3,      # v0.17.0
    counts_layer: Optional[str] = None,                            # v0.17.0
    library_size: Optional[Union[str, np.ndarray]] = None,         # v0.17.0
    spatial_association: bool = False,                             # v0.17.0
    test: str = 'auto',                                            # v0.17.0
    lr_adata=_UNSET,
    adata=_UNSET
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Identify spatially-specific ligand-receptor interactions using LARIS algorithm.

    LARIS (Ligand And Receptor Interaction in Spatial transcriptomics) identifies LR pairs
    that show spatial specificity by comparing observed spatial correlation patterns
    with randomized null distributions. When `by_celltype=True`, the function also
    computes cell type-specific interaction scores with optional statistical testing.

    This is the main analytical function of the LARIS package, providing:

    1. **Label-free analysis** (no cell types): one row per LR pair,
       ranked by ``score``, the spatial specificity of the pair's map: the
       cosine between the map and its neighbourhood aggregate, minus ``mu``
       times an analytic approximation of that cosine on a shuffled graph.
       It is descriptive, not a test: it rises with the share of cells that
       carry the pair and with the smoothing that built the map, so a
       broadly expressed pair can score high. Pairs carried by at least
       ``n_cells_expressed_threshold`` cells come first. With
       ``spatial_association=True`` the table also carries the label-free
       association of :func:`spatialAssociation` (descriptive columns; they
       never rank the table).

    2. **Cell type-specific Scores**: for every LR pair and every ordered
       pair of cell types, ``interaction_score`` is the product of two terms
       (v0.17.0): how specific the ligand is to the sender and the receptor
       to the receiver (COSG), and how specifically the pair's cell-level
       map sits where the two cell types are neighbours (co-localization).
       A pair of cell types with fewer than ``min_contact_cells`` cells in
       direct contact scores 0. Up to v0.16.2 the score also multiplied by
       the cubed spatial specificity of the LR pair and by the share of each
       cell type's cells with a non-zero LR score; pass
       ``spatial_weight=3, abundance_weight=1, min_contact_cells=0`` to get
       that score back.

    3. **Statistical Testing**: P values, adjusted by Benjamini-Hochberg,
       for the cell type-specific table. The default (v0.17.0) is the
       weaker-partner test: the ligand is ranked by its specificity to the
       sender and the receptor by its specificity to the receiver, each
       among genes of the same detection, mean and variance in the same
       data, and a row is called when even its weaker partner ranks higher
       than expected for a random pair of such genes. It needs nothing
       prepared. ``test`` says what a call means and what it does not
       mean. The tests of earlier versions stay available through
       ``test``.

    Parameters
    ----------
    lr_data : AnnData, str or cytome dataset
        LR interaction scores from `prepareLRInteraction()`: an AnnData, or
        an LR-score cytome (path or open dataset).

        Required contents:
        - `.X`: Diffused LR scores (cells × LR pairs)
        - `.var_names`: LR pair names ("ligand::receptor")
        - `.obsm[use_rep]`: Spatial coordinates or other representation

    data : AnnData, str or cytome dataset, optional
        The expression data the LR scores were computed from, with spatial
        information (an AnnData, or a cytome path or open dataset).
        **Required when `by_celltype=True`**.

        Required contents (when by_celltype=True):
        - `.obs[groupby]`: Cell type annotations
        - `.obsm[use_rep_spatial]`: Spatial coordinates
        - `.X`: Gene expression (cell type specificity and its detection gate)

    use_rep : str, default='X_spatial'
        Key in `lr_adata.obsm` for coordinates to use in spatial specificity analysis.
        Typically spatial coordinates, but could be other representations.

    n_nearest_neighbors : int, default=20
        Number of spatial neighbors for building the adjacency matrix in the
        spatial specificity analysis. Larger values capture broader spatial
        patterns. Note the physical area spanned by k neighbors differs
        between platforms (a k of 20 covers a much smaller area at
        8 um Visium HD than at Stereo-seq bin50); rankings are robust across
        k = 3-50, but top-hit identity shifts at very small k.
        (Changed from 10 to 20 in v0.10.0 to match the published analyses;
        pass n_nearest_neighbors=10 to reproduce pre-0.10 results.)

    random_seed : int, default=27
        Random seed for reproducibility of permutation tests.

    n_repeats : int, default=3
        Number of random permutations to generate the null distribution for
        spatial specificity scoring. More repeats give more stable estimates.

    mu : float, default=0.25
        Strength of the null subtraction in the spatial specificity score:
        ``score = cos_observed - mu * cos_shuffled``. Larger values subtract
        the randomized-background signal more strongly and are more
        conservative; mu=1 corresponds to the plain difference
        Delta = cos_observed - cos_shuffled. The default 0.25 matches the
        value used in the LARIS manuscript analyses. Not to be confused with
        ``mu_celltype``, which is the (unrelated) COSG regularization
        parameter for cell type specificity.
        (Changed from 1 to 0.25 in v0.10.0; pass mu=1 to reproduce pre-0.10
        results.)

        With the default 0.25 only a quarter of the random-graph expectation
        is removed, so a pair keeps most of its score when the cells'
        positions carry no information (on a tonsil dataset the median score
        fell by 9% after all coordinates were permuted). The score ranks
        pairs; it is not a test of spatial structure on its own.

    sigma : float or 'adaptive', default='adaptive'
        Bandwidth of the exponential kernel converting spatial k-NN distances
        to edge weights in the spatial specificity step
        (``exp(-d / sigma)``). 'adaptive' uses half the mean k-NN edge
        distance, which makes results independent of coordinate units (chip
        pixels, image pixels, or micrometres) and platform spot spacing, and
        matches the kernel used by prepareLRInteraction and the cell-type
        co-localization step. It is one bandwidth for the whole tissue (a
        tissue-wide mean), not one per cell: where cells are packed more
        densely than average the nearest cells are weighted almost equally,
        and where they are sparser the closest ones dominate. A numeric
        value is an absolute distance in coordinate units.
        (Changed from a fixed 100 to 'adaptive' in v0.10.0; pass sigma=100 to
        reproduce pre-0.10 results, which assumed roughly-micrometre
        coordinates.)

    remove_lowly_expressed : bool, optional
        Deprecated; has no effect, and never had in any release: runLARIS
        ranks every LR pair it is given. Passing it, with any value, raises a
        FutureWarning; it will be removed in a future version. The expression
        filter that acts is the per-cell-type detection gate,
        ``remove_lowly_expressed_celltype`` / ``expressed_pct_celltype`` /
        ``min_cells_celltype``.

    expressed_pct : float, optional
        Deprecated; has no effect, see ``remove_lowly_expressed``. To change
        the per-cell-type detection threshold, use ``expressed_pct_celltype``.

    n_cells_expressed_threshold : int or float, default=100
        Minimum number of cells expressing an LR pair for it to be ranked.
        Pairs below this threshold receive a penalty in ranking.
        A value >= 1 is an absolute cell count; a float in (0, 1) is
        interpreted as a fraction of the total number of cells
        (e.g. 0.001 = 0.1% of cells), which scales better across platforms
        with very different cell/bin counts (e.g. 8 um Visium HD bins). The
        cutoff is then the smallest number of cells c with
        c / n_cells >= the fraction, compared in double precision (v0.17.0),
        and is recorded in ``.attrs['laris_label_free_order']``.
        The penalty affects the ranking only. The cell-type interaction
        score always uses the pair's actual spatial specificity (v0.15.0;
        earlier versions also fed the penalised ranking value into the
        score, which zeroed every pair below the threshold).

    n_top_lr : int, default=4000
        Number of top-ranked LR pairs of the first table to return (ranked
        by ``score``; see Returns). An integer of at least 1; other values
        raise ``ValueError`` (v0.17.0).
        With ``calculate_pvalues=True`` (the default test and
        ``test='matched-gene'``) every LR pair is
        still *tested*: the cell-type analysis and the FDR run over all
        pairs, and only the returned tables are restricted to the top
        ``n_top_lr``. Selecting pairs by their own spatial specificity
        before testing would bias the p-values (the selection would be on
        the outcome), so ``n_top_lr`` only limits what is reported.
        With ``calculate_pvalues=False`` only the returned pairs are scored
        by cell type, and the score's normalisations use those pairs (the
        score is relative to the pair set); pass an ``n_top_lr`` of at least
        the number of pairs to score them all.

    by_celltype : bool, default=True
        Whether to compute cell type-specific interaction scores. If False,
        only returns spatial specificity results (much faster). If True,
        `data` must be provided. The Other Parameters configure this
        cell-type analysis and its P values; they are used only when
        ``by_celltype=True``.

    Returns
    -------
    pd.DataFrame or Tuple[pd.DataFrame, pd.DataFrame]
        If `by_celltype=False`:
            Single DataFrame with the label-free results:

            Columns:
            - 'ligand': Ligand gene name
            - 'receptor': Receptor gene name
            - 'score': spatial specificity of the pair's map (the label-free
              score of v0.16.2 and earlier)
            - 'n_cells_expressed': cells with a non-zero LR score, the extent
              of the pair's map
            - 'spatial_association', 'spatial_association_z',
              'spatial_association_depth_adjusted', 'n_cells_ligand',
              'n_cells_receptor': only with ``spatial_association=True``.
              The label-free association of the ligand with the receptor,
              as returned by :func:`spatialAssociation` (v0.17.0). It
              detects a ligand and a receptor that share a territory; a
              pair expressed in two adjacent compartments that do not
              overlap scores low or negative, and the cell-type analysis is
              the tool for those. NaN, with a warning, when the expression
              data of all genes are not in memory here: ``data`` not given,
              a cytome file that this run does not load, or a cytome read
              for the LR genes only, even with ``library_size`` (pass the
              expression data as an AnnData with all genes). These columns
              never rank the table.
            - 'Rank': Rank (0 = first)

            Index: LR pair names ("ligand::receptor")
            Sorted stably with pairs meeting ``n_cells_expressed_threshold``
            first, then by ``score`` (descending) within each tier, breaking
            exact ties by LR pair name (ascending), as up to v0.16.2,
            whether or not the expression data are given.
            The order is deterministic for a fixed input and fixed
            floating-point arithmetic; scores that differ only in their last
            digits (float32 against float64 input, or sections given in
            another order) can swap places.
            ``.attrs['laris_label_free_order']`` records the sort key,
            ``mu`` and the cell cutoff of the first tier;
            ``.attrs['laris_spatial_association']`` records the input used
            for the association and its noise level (None when it was not
            computed).

        If `by_celltype=True`:
            Tuple of (laris_lr, celltype_results) where:

            - **laris_lr**: DataFrame as described above

            - **celltype_results**: DataFrame with cell type-specific scores:

              Columns:
              - 'sender': Cell type sending the ligand
              - 'receiver': Cell type receiving the signal
              - 'ligand': Ligand gene name
              - 'receptor': Receptor gene name
              - 'interaction_name': "ligand::receptor"
              - 'interaction_score': the LARIS score: cell type
                specificity of the ligand in the sender and of the receptor
                in the receiver, times the co-localization of the pair's
                map with the two cell types' neighbourhoods (see
                ``spatial_weight`` and ``abundance_weight`` for the two
                further terms of v0.16.2 and earlier). It is relative to
                the LR pairs of the run (see ``rescale``): compare scores
                within one run only.
              - 'n_sender_expressing', 'n_receiver_expressing': cells of
                the sender type in which the ligand is detected, and cells
                of the receiver type in which the receptor is detected.
                'sender_fraction', 'receiver_fraction': the same as shares
                of the cell type. They are what the detection gate counts,
                and they do not enter the score: sort or filter by them to
                weigh how widely a cell type expresses a gene. (v0.17.0)
              - 'n_contact_cells': cells of the two cell types in direct
                contact (see ``min_contact_cells``). (v0.17.0)
              - 'same_cell_type': True for an interaction of a cell type
                with itself. A cell type is always its own neighbour, so
                the co-localization term says less for these rows; in a
                tissue where cell types sit in their own territories they
                take a large share of the top of the table.
                'rank_in_class': the row's rank by ``interaction_score``
                among the returned rows of its own kind (between two cell
                types, or within one), 1 = highest. Use
                ``res[~res.same_cell_type]`` to list interactions between
                cell types only. (v0.17.0)
              - 'p_value': P value (if calculate_pvalues=True). With the
                default test: the square of the larger of the two
                partners' ranks (``ligand_rank``, ``receptor_rank``),
                an upper bound on the chance that two matched genes drawn
                independently both rank at least as high as the weaker
                partner (a pair of one gene with itself: see ``test``).
                It is 1 when the row's score is 0, and for a row the test
                does not cover (the two cell types are not in direct
                contact, or a gene is not among the reference genes). A
                row outside the family (``in_family`` False) is not part
                of the test, even when the P value it shows is small:
                read ``test_status``.
              - 'p_value_fdr': the P value adjusted by Benjamini-Hochberg
                within each sender-receiver pair, over the rows of the
                pair's family (``in_family``); NaN for a row outside it.
                The calls are
                ``res[res.in_family & (res.p_value_fdr < 0.05)]``. A call
                says that the pair is more specific to its two cell types
                than random pairs of expression-matched genes. It does
                not say that each partner on its own is, that the two
                proteins bind, or that the two genes lie closer in space
                than their cell types explain; and the adjustment is
                within one sender-receiver pair, not across the tissue.
                ``test`` explains each of these limits.
              - 'nlog10_p_value_fdr': -log10 of 'p_value_fdr', for
                visualization
              - 'ligand_rank', 'receptor_rank': the share of the gene's
                matched genes, itself included, that are at least as
                specific to the cell type as the gene is; small means
                more specific than its matches. The larger of the two
                belongs to the weaker partner, which decides the P value.
                (default test; v0.17.0)
              - 'support': the share of the ligand's matched genes that
                pass the detection gate in the sender, times the share of
                the receptor's matched genes that pass it in the receiver
                (for a pair of one gene with itself: the share that pass
                it in both). 'in_family': True when the row is tested,
                that is when ``support`` is at least 0.01. (default test;
                v0.17.0)
              - 'test_status': why the row has the P value it has
                (default test; v0.17.0). 'tested': in the family, score
                above 0. 'score_zero': in the family, but the score is 0,
                so the P value is 1; the row still counts in the family.
                'low_support': the cell types are in contact, but
                ``support`` is below 0.01; not tested, the P value is
                shown without an adjusted one. 'no_contact': the two cell
                types have fewer than 3 cells in direct contact; not
                tested, P value 1. 'no_reference': a gene is not among
                the reference genes (detected in fewer than 3 cells, or a
                control feature); not tested, P value 1.
              - 'family_size', 'family_calls': for a tested row, the
                number of rows in its family (the tested rows of its
                sender-receiver pair) and the number of calls among them;
                empty for a row outside the family. The adjustment is
                made within this family and nowhere else, so every count
                of calls is a count within sender-receiver pairs. Both
                are computed on all LR pairs, before the table is cut to
                ``n_top_lr``. (default test; v0.17.0)
              - 'pair_breadth' (default test): the share of the
                sender-receiver pairs in direct contact in which this LR
                pair is called. Every such pair counts in the
                denominator, also those in which this LR pair was not in
                the family.

              With ``test='matched-gene'``, ``p_value`` is the exact tail
              of the row's score among its expression-matched pseudo-pairs
              in the same sender-receiver pair, a row outside the test has
              ``p_value_fdr`` 1, and these diagnostic columns are added:

              - 'null_support': how many of the row's pseudo-pairs scored
                above zero. This is the null's *effective* resolution: a
                row backed by 100 non-zero pseudo-pairs cannot really
                resolve the 1e-4 its p-value may report. See
                ``min_null_support``.
              - 'null_size': how many pseudo-pairs the row's null has: k**2
                minus the database pairs inside it, fewer when a gene's
                matched set is truncated. The p-value floor is
                1/(null_size + 1).
              - 'edge_limited': True when the ligand or the receptor has a
                truncated matched set (one of the few most or least
                abundant genes, without k/2 peers on one side; see
                ``prepareLRBackground(matching=)``). The set still
                straddles the gene, so the row is tested as usual.
              - 'ligand_rank', 'receptor_rank': descriptive partner ranks.
                ``ligand_rank`` is the observed pair's rank among the
                ligand's matched genes, each paired with the observed
                receptor: (1 + number of those pairs scoring at least as
                high) / (1 + number of valid pairs). ``receptor_rank`` is
                the same with the receptor's matched genes and the observed
                ligand. 1/(k + 1) means the gene beats all of its peers
                given its partner; a call that leans on one partner (a
                specific ligand acting through a broadly expressed
                receptor) has a small rank on that side only. Resolution
                1/(k + 1), so not a test; 1.0 for a row whose score is 0.
              - 'null_matchability': the larger of the two genes'
                saturation values - the fraction of a gene's matched set
                whose mean lies below the gene itself. 0.5 is ideal; 1.0
                means every matched gene is weaker, so every pseudo-pair
                is weaker than the real pair and the p-value overstates.
                The pool augmentation in ``prepareLRBackground`` normally
                prevents this; values near 1 among called rows mean it was
                disabled or could not reach that gene.
              - 'pair_breadth': the fraction of the sender-receiver
                combinations of the table in which this pair is called at
                FDR < 0.05.
                Genuine cell-type-specific results are narrow (medians of
                1-2% measured across four datasets); a pair called across
                more than ~25% of the grid carries no cell-type
                information, however real its expression - typically a
                tissue-ubiquitous pair.

              Sorted by ``interaction_score`` (descending) by default; with
              ``sort_by='p_value'``, by ``p_value`` (ascending), ties by
              ``interaction_score`` (descending). With the default test
              the tested rows (``in_family``) then come first, so that a
              row outside the test never leads the table.

    Other Parameters
    ----------------
    groupby : str, default='CellTypes'
        Column in `adata.obs` defining cell type groups.
    use_rep_spatial : str, default='X_spatial'
        Key in `adata.obsm` for spatial coordinates (for cell type analysis).
    number_nearest_neighbors : int, default=20
        Number of spatial neighbors for cell type co-localization analysis.
        (Changed from 10 to 20 in v0.10.0 for consistency with
        n_nearest_neighbors; pass number_nearest_neighbors=10 to reproduce
        pre-0.10 results.)
    mu_celltype : float, default=100
        Regularization parameter for COSG cell type specificity calculation.
        Higher values more strongly penalize broadly expressed genes.
        This is COSG's lambda-style regularizer and is unrelated to ``mu``
        (the null-subtraction strength in the spatial specificity step).
    sigma_celltype : float or 'adaptive', default='adaptive'
        Kernel bandwidth for the cell-type co-localization spatial graph,
        with the same semantics as ``sigma``. 'adaptive' reproduces the
        pre-0.10 behaviour of this step.
    expressed_pct_celltype : float, default=0.1
        Detection gate of the cell type analysis: a gene's specificity in a
        cell type is set to 0 when fewer than
        ``max(ceil(expressed_pct_celltype * n), min_cells_celltype)`` of the
        type's n cells express it, so every interaction that needs it there
        scores 0. Must be in [0, 1].

        The gate is part of what LARIS calls an interaction: a cell type
        counts as a sender (receiver) of a pair only when at least this
        share of its cells carries the ligand (receptor). It is a definition,
        not a filter for noise, and results should be reported with it. The
        share of cells in which a gene is detected falls with sequencing
        depth, so the same threshold removes more interactions on shallower
        data; when datasets of different depth are compared, lower it or
        compare at matched depth. Every row reports ``sender_fraction`` and
        ``receiver_fraction``, so which interactions another threshold would
        keep can be read from one run with
        ``remove_lowly_expressed_celltype=False`` (their scores are the same
        up to the run-wide ``rescale`` factor; P values need a run of
        their own).
    remove_lowly_expressed_celltype : bool, default=True
        Whether to apply the detection gate. The gate acts after cell type
        specificity is normalised (since v0.16.2), so it only removes
        interactions: changing ``expressed_pct_celltype`` or
        ``min_cells_celltype`` never rescales an interaction that passes both
        settings (up to the run-wide ``rescale`` factor). Up to v0.16.1 the
        gate was applied inside COSG before normalisation, so the threshold
        also changed the scale of every gene that passed it. False scores
        every gene in every cell type; results are then identical to v0.16.1.
    mask_threshold : float, optional
        Deprecated; has no effect, and never had in any release. Passing it
        raises a FutureWarning; it will be removed in a future version.
    calculate_pvalues : bool, default=True
        Whether to compute P values for the cell type-specific table (see
        ``test``). Set to False for scores only, which is faster.
    layer_celltype : None, optional
        Must be None. Up to v0.16.1 a layer name was accepted but ignored:
        cell type specificity always used the expression in ``.X``. A layer
        name now raises a ValueError instead of being ignored silently; put
        the expression you want in ``.X``.
    n_neighbors_permutation : int, default=30
        Number of similar interactions to use as background controls for
        permutation testing. These are selected based on similarity of
        diffused score profiles.
    n_permutations : int, default=1000
        **Legacy path only, and ignored when ``background=`` is given.**

        Without a background, p-values come from sampling
        ``n_permutations`` draws from a resampled-pair null, and the
        floor is ``1/(n_permutations+1)``.

        With a background the null is *enumerated exactly* - every one of
        the ``n_matched_genes ** 2`` pseudo-pairs is scored and the
        p-value is the exact tail ``(exceed + 1) / (support + 1)``. There
        is no sampling, no seed and nothing for this parameter to do:
        the floor is ``1/(n_matched_genes ** 2 + 1)`` and
        ``n_matched_genes`` is the only knob that moves it. Passing this
        parameter together with ``background=`` raises a
        ``FutureWarning``.
    chunk_size : int, default=50000
        Number of interactions to process simultaneously during permutation.
        Larger values are faster but use more memory.
    prefilter_fdr : bool, default=True
        **Legacy (no-background) path only.** With ``background=`` the
        interactions that Benjamini-Hochberg covers are fixed by the null
        (see ``min_null_support``) and this parameter is ignored.

        In the legacy path, True restricts BH to rows whose score exceeds
        ``prefilter_threshold``. Restricting the tested rows by the observed
        score is only valid with a p-value that conditions on the same
        event, so the legacy path then uses the conditional p-value
        (``use_conditional_pvalue``).
    prefilter_threshold : float, default=0.0
        Minimum interaction score for FDR testing in the legacy path
        (if prefilter_fdr=True). Ignored with ``background=``.
    score_threshold : float, default=1e-6
        Scores below this are set to exactly 0.0. With ``background=`` the
        same rule is applied to every pseudo-pair, so a pseudo-pair counts
        as non-zero (``null_support``) under exactly the condition an
        observed score does.
    spatial_weight : float, default=0.0
        Exponent of the LR pair's label-free spatial specificity (``score``
        of the first table) in the cell-type interaction score:
        ``interaction_score *= max(delta, 0) ** spatial_weight``. It is a
        power, not a multiplicative weight.
        - 0 (the default since v0.17.0): the term is not part of the score.
          It has one value per LR pair, the same for every pair of cell
          types, so within a sender-receiver pair it only re-orders LR pairs
          by a property that is not about those two cell types; it is high
          for any compact group of cells whatever its size, it is non-zero
          for a pair expressed in every cell, and it changes when cells are
          added anywhere in the tissue. The co-localization term already
          measures whether the pair sits where the two cell types meet.
        - 3: the score of v0.10 to v0.16.2 (together with
          ``abundance_weight=1`` and ``min_contact_cells=0``).
        - other values: 1 is a linear influence, larger values put more
          weight on the term.
        Negative spatial specificity scores are clamped to 0 before powering
        (v0.10.0): a pair whose spatial pattern is indistinguishable from or
        weaker than the random background contributes no interaction score,
        instead of producing NaN (fractional weights) or a sign flip (even
        weights).
        (Changed from 1.0 to 3.0 in v0.10.0 and from 3.0 to 0.0 in v0.17.0;
        pass spatial_weight=1.0 to reproduce pre-0.10 results.)
    use_conditional_pvalue : bool or None, default=None
        **Legacy (no-background) path only.** When True:
        - Interactions with score=0 get p-value=1.0
        - Non-zero scores are compared only to non-zero background scores
        None (default) uses the conditional p-value exactly when
        ``prefilter_fdr=True``, which is the combination that keeps the FDR
        valid: a test restricted to non-zero scores needs a p-value that
        conditions on the score being non-zero. Passing False together with
        ``prefilter_fdr=True`` warns and uses the conditional p-value.
    rescale : bool, default=True
        Rescale the product of the ligand and receptor specificities so that
        the mean of its 100 largest values (all values when there are fewer)
        is 0.1, before the co-localization factor multiplies it; the final
        ``interaction_score`` therefore does not have a top-100 mean of 0.1
        in general (0.120 on the tonsil of the paper's Figure 3). Values
        below ``score_threshold`` are then set to 0. The applied factor is
        dataset-dependent and is recorded in
        ``lr_adata.uns['laris_scale_factor']`` and
        ``celltype_results.attrs['laris_scale_factor']`` (1.0 when
        rescale=False), so separate runs can be put back on a common scale
        by dividing scores by their respective factors. Because the factor
        varies between runs (and with subsampling), never compare or subtract
        rescaled ``interaction_score`` values across runs directly.

        More generally, ``interaction_score`` is relative to the set of LR
        pairs in a run. Three steps use that set: the co-localization
        factor of each sender-receiver pair is normalised over the run's LR
        pairs; with ``specificity_reference='lr'`` cell type specificity is
        normalised over the run's ligand and receptor genes; and the
        rescaling uses the run's top scores. Adding or removing pairs
        therefore changes the scores of the pairs that stay, whatever
        ``rescale`` and ``specificity_reference`` are set to. Compare
        scores within one run; across runs or conditions use
        :func:`compareLARIS`.
    cosg_backend : {'auto', 'memory', 'stream'}, default='auto'
        How to compute cell type specificity. 'stream' reads the expression
        in chunks from a cytome via ``cosg.run_cosg_cytome``, so no
        cells x LR-genes AnnData is built; 'memory' materialises the
        ligand/receptor gene subset. 'auto' streams for cytome sources and
        uses memory otherwise, so AnnData workflows are unaffected. The two
        agree to float32 precision.
    specificity_reference : {'lr', 'all'}, default='lr'
        Which genes set the scale when cell type specificity is normalised.
        ``cosg.iqrLogNormalize`` divides each cell type's scores by that
        cell type's ``q0.95 - q0.75`` spread over the genes it is given, so
        the reference set matters. 'lr' uses the ligand/receptor genes,
        which makes results independent of whatever *other* genes are in
        the object - subsetting to highly variable genes changes nothing.
        'all' uses every gene, which instead makes this term independent of
        which LR database you look up (the co-localization factor and the
        rescaling still depend on the pairs in the run; see ``rescale``).
        Gene rankings within a cell type are
        identical either way (the transform is monotone); what changes is
        the relative scale between cell types, and therefore the ranking of
        sender-receiver pairs. 'lr' is the default and matches the
        published results; prefer 'all' when very few database genes are
        present, as on targeted panels, where the spread over a handful of
        LR genes is unstable (a warning fires below 100).
    section_key : str, optional
        Column in ``.obs`` identifying which tissue section each cell
        belongs to. Several sections tiled into one coordinate system
        otherwise share a spatial k-NN, so cells near a tile edge acquire
        neighbours from the adjacent section. With ``section_key`` every
        neighbour graph in the pipeline - the spatial specificity step, its
        randomised background, and the cell-type co-localization step - is
        built independently within each section (GitHub issue #8). Pass the
        same column to :func:`prepareLRInteraction`.
    background : LRBackground, 'auto', 'legacy' or None, default='auto'
        The background of the matched-gene test of v0.15 and v0.16. The
        default test (see ``test``) does not use one.

        - An ``LRBackground`` from :func:`prepareLRBackground`, built on the
          same cells and graph settings: runLARIS then runs the
          matched-gene test (``test='auto'`` reads a background object as
          a request for it), so a script written for v0.15 or v0.16 keeps
          its test. Every LR pair gets an exact P value against its
          expression-matched pseudo-pairs: ``p_value``, ``p_value_fdr`` and
          the diagnostic columns described under Returns. Its diffusion
          and spatial-specificity graphs must be the ones the LR scores
          and this call use; a mismatch raises before any work.
        - ``'auto'`` (the default): nothing is built for the default test.
          With ``test='matched-gene'`` runLARIS builds the background
          itself on every call, which costs far more time and memory than
          the rest of runLARIS.
        - ``'legacy'`` or ``None``: with ``test='auto'``, the sampled test
          of v0.14 and earlier. ``None`` warns that this is not the
          documented test; ``'legacy'`` chooses it without the warning.
          (Up to v0.16.2 ``None`` was the default.)
    min_null_support : int or 'auto', default='auto'
        With ``test='matched-gene'`` only: within each sender-receiver pair,
        Benjamini-Hochberg covers every LR pair whose matched-gene null has
        at least ``max(1, min_null_support)`` non-zero pseudo-pairs
        (``null_support``). Rows below that get p-value 1.0 and are not
        tested. 'auto' (v0.15.0) is 2 x ``n_matched_genes`` of the
        background (400 at k = 200): below that, the non-zero part of the
        null can come from a single matched gene's row or column of the
        k x k cross, and a tiny score beats an otherwise all-zero null - the
        test would measure whether the pair clears the 10% detection gate,
        not its strength. Pass 0 to test every row with a non-zero null.

        The p-value is the exact tail ``(exceed + 1) / (n_valid + 1)`` over
        all valid pseudo-pairs, zeros included. That is a valid p-value
        only if the set of tested rows is not chosen by the observed score,
        so that set is defined by the null alone: a row whose null is
        identically zero cannot reach significance and is left out, every
        other row is in, whatever its own score (v0.15.0; earlier versions
        tested only the rows with a positive score, which inflated the FDR).
        ``min_null_support`` is a property of the null, fixed in advance,
        so any value keeps the FDR valid.
    sort_by : {'interaction_score', 'p_value'}, default='interaction_score'
        Order of the cell-type results. 'interaction_score' ranks by the
        score, descending, as in earlier versions. 'p_value' ranks by the
        p-value, ascending, ties by the score, so the head of the table is
        the strongest evidence; it needs ``calculate_pvalues=True``. The
        order changes no value.
    min_cells_celltype : int, default=3
        Minimum number of expressing cells of the detection gate, whatever
        ``expressed_pct_celltype`` is (COSG's
        ``expressed_min_num_cells_in_target_group``; up to v0.16.1 fixed at
        3). 0 leaves only the percentage. (Added in v0.16.2 after every
        earlier argument, so no positional argument moved.)
    abundance_weight : float, default=0.0
        Exponent of the abundance term in the cell-type interaction score:
        the share of the sender's cells with a non-zero LR score times the
        same share of the receiver's cells, to this power.
        - 0 (the default since v0.17.0): the term is not part of the score.
          The share counts a cell that carries either gene, so it is not
          specific to the sender or the receiver; it grows as the partner
          gene becomes more widespread; and how often a gene is detected
          already enters cell type specificity and the detection gate. The
          shares of expressing cells are reported instead, as
          ``sender_fraction`` and ``receiver_fraction``.
        - 1: the score of v0.16.2 and earlier (with ``spatial_weight=3``
          and ``min_contact_cells=0``).
        Must be >= 0. The matched-gene test scores its pseudo-pairs with
        the same exponents as the observed pair. (Added in v0.17.0.)
    min_contact_cells : int, default=3
        Direct-contact rule. A pair of cell types with fewer than this many
        cells in direct contact on the co-localization graph
        (``number_nearest_neighbors`` nearest cells, the cell itself left
        out) gets no co-localization field: every interaction between the
        two cell types scores 0 and, with P values, gets ``p_value`` 1. The
        count, reported as ``n_contact_cells``, is for two different cell
        types the cells of the first with a neighbour of the second plus the
        cells of the second with a neighbour of the first, and for a cell
        type with itself the cells that have a neighbour of their own type.

        Why: the co-localization field of two cell types is the product of
        their neighbourhood compositions over all cells, so cells of a third
        type lying between two cell types that never touch give that pair a
        small field of its own, which the per-pair normalisation then scales
        up. Without the rule such pairs supplied most of the highly ranked
        interactions between cell types that are not neighbours.

        A cell type whose cells are too scattered for three of them to have
        a neighbour of their own type gets no interactions with itself. The
        rule is separate from ``min_cells_celltype``: raising the expression
        minimum on shallow data does not remove pairs of cell types. 0
        switches the rule off (the behaviour up to v0.16.2). (Added in
        v0.17.0.)
    counts_layer : str, optional
        Layer of ``data`` with raw counts, for the label-free association
        columns only (``spatial_association=True``; see
        :func:`spatialAssociation`). When None the
        association is computed from ``data.X``, whose content is read from
        its values (counts, or log1p of depth-normalised counts). Needs an
        AnnData. (Added in v0.17.0.)
    library_size : str or array, optional
        Sequencing depth of each cell for the label-free association
        columns (``spatial_association=True``): a
        column of the cell metadata (for example 'total_counts') or one
        value per cell. With normalised values and no counts, the depth
        cannot be read from the data; this argument then gives the
        depth-adjusted column. (Added in v0.17.0.)
    spatial_association : bool, default=False
        Add the label-free association of :func:`spatialAssociation` to the
        first table as descriptive columns (needs the expression data as an
        AnnData; not computed with the streaming COSG backend). It never
        changes the order of the table or anything in the cell-type
        analysis. Off by default; the function itself is available as
        ``laris.tl.spatialAssociation``. (Added in v0.17.0.)
    test : {'auto', 'weaker-partner', 'matched-gene', 'legacy'}, default='auto'
        Which test the P values of the cell type-specific table come from.
        (Added in v0.17.0.)

        - ``'weaker-partner'``: for a row (ligand L from sender A,
          receptor R on receiver B), L is ranked by its specificity to A
          and R by its specificity to B, each among the genes of the same
          data that match it in detection, mean and variance (2% of the
          genes detected in at least 3 cells, at least 20). The statistic
          is the larger of the two ranks, the weaker partner's, and the P
          value is its square: an upper bound on the chance that two
          matched genes drawn independently both rank at least that high
          (the bound is not tight when ranks are tied or a matched set is
          short, which makes the test more cautious). Benjamini-Hochberg
          runs within each sender-receiver pair over the rows whose
          matched genes are detected often enough (``support`` at least
          0.01); only pairs of cell types with at least 3 cells in direct
          contact are tested; a row with score 0 gets P value 1.

          How to read a call (adjusted P value below 0.05): the pair is
          more specific to its two cell types than random pairs of
          expression-matched genes. In a called row of two different
          genes both ranks are small: with r calls among the m rows of
          the family (``family_calls`` and ``family_size``), each is
          below sqrt(0.05 r / m). A call does not say:

          * that each partner on its own is more specific than its
            matched genes. The P value is valid when neither partner is
            special. Beside a strongly specific partner, an ordinary gene
            only needs a rank below the square root of the cut-off, so it
            is called more easily. ``ligand_rank`` and ``receptor_rank``
            show the weaker partner. Keeping the rows in which both
            are below a level of your choice describes those rows; it
            is not a second test and gives no error rate;
          * that the two proteins bind: the pairing comes from the
            database;
          * that the two genes lie closer in space than their cell types
            explain. Positions enter only through the contact rule and
            through the score, which must be above 0; a signal that sits
            within one cell type is not seen;
          * anything about the tissue as a whole. The adjustment is
            within one sender-receiver pair. In data without signal a few
            percent of the tested sender-receiver pairs still hold a call
            (1.7% to 4.1% on average in the test's checks, up to 11% in
            one tissue), so a tissue with many pairs usually has some.
            One adjustment over all tested rows of a tissue is another,
            much stricter analysis: on a tonsil with 328 calls it leaves
            none, because no P value can be smaller than
            1 / (k + 1) squared.

          For a pair of one gene with itself the P value is not squared:
          within one cell type it is the gene's rank; between two cell
          types it is the share of its matched genes, itself included,
          whose weaker side ranks at least as high as the gene's own
          weaker side. Such a row can be called with two middling ranks
          when no matched gene is high in both cell types, so the
          statement about both ranks above does not apply to it.

          These settings are fixed: they are the ones the test was
          confirmed with on tissues it had not seen, and no argument of
          runLARIS changes them. When the score is computed with other
          settings (``number_nearest_neighbors``, ``sigma_celltype``,
          ``min_contact_cells``, ``mu_celltype`` or the detection gate),
          the test still uses its own and a warning says so. It reads
          the whole expression matrix: a cytome is read into memory for
          it, and ``cosg_backend='stream'`` raises an error. Non-finite
          values raise an error.
        - ``'matched-gene'``: the test of v0.15 and v0.16 (every LR pair
          against pairs of expression-matched genes scored in the same
          way). Uses ``background``.
        - ``'legacy'``: the sampled test of v0.14 and earlier. Its random
          draws are assigned to rows by their position after a sort by
          score, so its P values can change when tied rows are reordered,
          for example by another ``n_cells_expressed_threshold``. The
          other tests do not sample.
        - ``'auto'``: ``'weaker-partner'``, unless the call asks for an
          earlier test through ``background`` (an ``LRBackground`` object
          gives ``'matched-gene'``; ``'legacy'`` or ``None`` gives
          ``'legacy'``).

        The test that ran is recorded in
        ``celltype_results.attrs['laris_null']``: 'weaker-partner',
        'matched-gene', 'legacy', or 'none' when no P values were
        computed. With the default test,
        ``celltype_results.attrs['laris_test']`` holds its report (number
        of reference genes, matched genes per gene, rows in a family,
        calls, warnings, the score's settings and those that differ from
        the test's, and how many tested sender-receiver pairs are too
        large for one row to be called alone). ``attrs`` are not written
        by ``to_csv``: keep the test's name with a saved table. The
        columns ``test_status`` and ``in_family`` exist only for the
        weaker-partner test.
    lr_adata, adata : deprecated
        Former names of ``lr_data`` and ``data``.

    Raises
    ------
    ValueError
        If by_celltype=True but adata is not provided, or if required data
        is missing from adata or lr_adata. When the LR scores and the
        expression data do not describe the same cells in the same order,
        or differ in the cell type column, the coordinates or the sections
        (they are combined row by row; the message says what differs and
        how to mend it). When the LR scores were prepared with another
        ``section_key`` than the one passed here. Also when the expression matrix
        stores an entry more than once (a sparse matrix that is not in
        canonical form: detections would be counted twice; call
        ``adata.X.sum_duplicates()``), and, with the default test, when it
        has NaN or infinite values.

    ImportError
        If required helper functions are not available.

    See Also
    --------
    prepareLRInteraction : Prepare LR scores (prerequisite for this function)

    Examples
    --------
    **Example 1: Quick spatial specificity analysis (no cell types)**

    >>> import laris as la
    >>> 
    >>> # Prepare LR scores
    >>> lr_adata = la.tl.prepareLRInteraction(adata, lr_df)
    >>> 
    >>> # Identify spatially-specific LR pairs only
    >>> laris_lr = la.tl.runLARIS(
    ...     lr_adata,
    ...     by_celltype=False,
    ...     n_top_lr=1000
    ... )
    >>> 
    >>> print(laris_lr.head())

    **Example 2: Full analysis with cell type-specific scores**

    >>> # Full LARIS analysis with cell types and P values (the
    >>> # weaker-partner test; nothing has to be prepared for it).
    >>> laris_lr, celltype_results = la.tl.runLARIS(
    ...     lr_adata,
    ...     adata,
    ...     by_celltype=True,
    ...     groupby='cell_type'
    ... )
    >>> 
    >>> # The calls: tested rows with an adjusted P value below 0.05
    >>> calls = celltype_results[
    ...     celltype_results['in_family']
    ...     & (celltype_results['p_value_fdr'] < 0.05)
    ... ]
    >>> 
    >>> print(f"{len(calls)} calls")

    **Example 3: Fast exploratory analysis (no p-values)**

    >>> laris_lr, celltype_results = la.tl.runLARIS(
    ...     lr_adata,
    ...     adata,
    ...     by_celltype=True,
    ...     calculate_pvalues=False  # Much faster!
    ... )

    **Example 4: The legacy sampled test, with conservative settings**

    >>> laris_lr, celltype_results = la.tl.runLARIS(
    ...     lr_adata,
    ...     adata,
    ...     by_celltype=True,
    ...     background='legacy',          # the older test, chosen explicitly
    ...     use_conditional_pvalue=True,  # Robust for sparse data
    ...     n_permutations=5000,
    ...     prefilter_fdr=True,
    ...     prefilter_threshold=0.01  # Only test score > 0.01
    ... )

    **Example 5: The interaction score of v0.16.2 and earlier**

    >>> laris_lr, celltype_results = la.tl.runLARIS(
    ...     lr_adata,
    ...     adata,
    ...     by_celltype=True,
    ...     spatial_weight=3.0,      # cubed spatial specificity of the LR pair
    ...     abundance_weight=1.0,    # share of cells with a non-zero LR score
    ...     min_contact_cells=0      # no direct-contact rule
    ... )
    """
    # Validate inputs
    lr_data = resolve_data_arg(lr_data, 'runLARIS', canonical='lr_data',
                               lr_adata=lr_adata)
    data = resolve_data_arg(data, 'runLARIS', canonical='data',
                            required=False, adata=adata)
    _check_exponent('spatial_weight', spatial_weight)
    _check_exponent('abundance_weight', abundance_weight)
    _check_min_contact_cells(min_contact_cells)
    if specificity_reference not in ('lr', 'all'):
        raise ValueError(
            f"specificity_reference must be 'lr' or 'all', got "
            f"{specificity_reference!r}"
        )
    if cosg_backend not in ('auto', 'memory', 'stream'):
        raise ValueError(
            f"cosg_backend must be 'auto', 'memory' or 'stream', got "
            f"{cosg_backend!r}"
        )

    # remove_lowly_expressed, expressed_pct and mask_threshold are accepted
    # for backward compatibility, but nothing reads them (none ever acted in a
    # release). Say so whenever a caller passes one, whatever the value.
    if remove_lowly_expressed is not _UNSET or expressed_pct is not _UNSET:
        warnings.warn(
            "remove_lowly_expressed and expressed_pct have no effect in "
            "runLARIS and will be removed in a future version. The "
            "expression filter that acts is the per-cell-type detection "
            "gate: remove_lowly_expressed_celltype, expressed_pct_celltype "
            "and min_cells_celltype.",
            FutureWarning, stacklevel=2)
    if mask_threshold is not _UNSET:
        warnings.warn(
            "mask_threshold has no effect in runLARIS and will be removed in "
            "a future version.", FutureWarning, stacklevel=2)
    if layer_celltype is not None:
        raise ValueError(
            f"layer_celltype={layer_celltype!r} is not supported. Up to "
            f"v0.16.1 it was accepted but ignored: cell type specificity was "
            f"always computed from the expression in .X. Put the expression "
            f"you want in .X instead.")
    _check_detection_gate_args(expressed_pct_celltype, min_cells_celltype)
    n_top_lr = _check_n_top_lr(n_top_lr)

    # The LR scores may arrive as an AnnData or as an LR cytome written by
    # prepareLRInteraction(return_type='cytome').
    lr_adata = _ensure_lr_anndata(lr_data)

    # The significance tests are defined for the masked score only.
    lr_unmasked = _lr_scores_unmasked(lr_adata.uns.get('laris_diffusion'))
    if lr_unmasked and by_celltype and calculate_pvalues:
        raise ValueError(_UNMASKED_PVALUE_ERROR)
    if lr_unmasked:
        warnings.warn(
            "These LR scores were computed with mask_unexpressed=False. "
            "runLARIS's scores are defined for the masked score, so the "
            "values returned here are not the documented LARIS scores.",
            UserWarning, stacklevel=2)

    # Which test the cell-type P values come from (v0.17.0).
    #   'weaker-partner'  the default: needs nothing prepared
    #   'matched-gene'    the test of v0.15 and v0.16: background= (an
    #                     LRBackground, or 'auto' to build one here)
    #   'legacy'          the sampled test of v0.14 and earlier
    # test='auto' keeps scripts written for earlier versions on the test
    # they asked for: a background object means 'matched-gene', and
    # background='legacy' or None means 'legacy'.
    if isinstance(background, str) and background not in ('auto', 'legacy'):
        raise ValueError(
            "background must be an LRBackground from prepareLRBackground, "
            f"'auto', 'legacy' or None, got {background!r}")
    if test not in ('auto', 'weaker-partner', 'matched-gene', 'legacy'):
        raise ValueError(
            "test must be 'auto', 'weaker-partner', 'matched-gene' or "
            f"'legacy', got {test!r}")
    wants_pvalues = bool(by_celltype and calculate_pvalues)
    _background_object = (background is not None
                          and not isinstance(background, str))
    _legacy_asked = background is None or background == 'legacy'
    if test == 'auto':
        test = ('matched-gene' if _background_object
                else 'legacy' if _legacy_asked else 'weaker-partner')
    elif test == 'weaker-partner' and (_background_object
                                       or background == 'legacy'):
        raise ValueError(
            "test='weaker-partner' does not use a background. Leave "
            "background at its default, or pass test='matched-gene' (with "
            "the background) or test='legacy' to run an earlier test.")
    elif test == 'matched-gene' and _legacy_asked:
        raise ValueError(
            "test='matched-gene' needs background=: an LRBackground from "
            "prepareLRBackground, or 'auto' to build one here.")
    elif test == 'legacy' and _background_object:
        raise ValueError(
            "test='legacy' does not use a background; pass "
            "test='matched-gene' to test against it.")
    weaker_partner = wants_pvalues and test == 'weaker-partner'
    if test == 'legacy' and background is None and wants_pvalues:
        warnings.warn(_LEGACY_NULL_WARNING, UserWarning, stacklevel=2)
    auto_background = (test == 'matched-gene'
                       and isinstance(background, str)
                       and background == 'auto')
    if isinstance(background, str) or test != 'matched-gene':
        background = None      # only 'matched-gene' keeps (or builds) one
    if weaker_partner:
        # arguments that belong to the earlier tests only
        _unused = [name for name, changed in (
            ('n_permutations', n_permutations is not _UNSET),
            ('n_neighbors_permutation', n_neighbors_permutation != 30),
            ('chunk_size', chunk_size != 50000),
            ('prefilter_fdr', prefilter_fdr is not True),
            ('prefilter_threshold', prefilter_threshold != 0.0),
            ('use_conditional_pvalue', use_conditional_pvalue is not None),
            ('min_null_support', not (isinstance(min_null_support, str)
                                      and min_null_support == 'auto')),
        ) if changed]
        if _unused:
            warnings.warn(
                "The weaker-partner test does not read "
                + ", ".join(_unused) + ": these belong to the earlier "
                "tests (test='matched-gene' or test='legacy') and change "
                "nothing here.", UserWarning, stacklevel=2)
        # The test keeps its own settings whatever the score is computed
        # with. Say so when they differ: the ranks, the support and the
        # tested family then follow other settings than the score that
        # guards them.
        from ._weakerpartner import DEFAULTS as _WP_FIXED
        _score_settings = dict(
            number_nearest_neighbors=number_nearest_neighbors,
            sigma_celltype=sigma_celltype,
            min_contact_cells=min_contact_cells,
            mu_celltype=mu_celltype,
            expressed_pct_celltype=expressed_pct_celltype,
            min_cells_celltype=min_cells_celltype,
            remove_lowly_expressed_celltype=remove_lowly_expressed_celltype,
            specificity_reference=specificity_reference,
            score_threshold=score_threshold,
            spatial_weight=spatial_weight,
            abundance_weight=abundance_weight,
            rescale=rescale)
        _test_fixed = dict(
            number_nearest_neighbors=_WP_FIXED['n_neighbors_contact'],
            sigma_celltype='adaptive',     # written into the test's contact rule
            min_contact_cells=_WP_FIXED['min_contact_cells'],
            mu_celltype=_WP_FIXED['mu'],
            expressed_pct_celltype=_WP_FIXED['expressed_pct'],
            min_cells_celltype=_WP_FIXED['min_cells'],
            remove_lowly_expressed_celltype=True)   # written into the test

        def _differs(a, b):
            try:
                return float(a) != float(b)
            except (TypeError, ValueError):
                return a != b

        _settings_differ = [name for name, fixed in _test_fixed.items()
                            if _differs(_score_settings[name], fixed)]
        if _settings_differ:
            warnings.warn(
                "The score is computed with "
                + ", ".join(f"{n}={_score_settings[n]!r}"
                            for n in _settings_differ)
                + ", but the weaker-partner test keeps its fixed settings ("
                + ", ".join(f"{n}={_test_fixed[n]!r}" for n in _settings_differ)
                + "): they are the ones it was checked with. The ranks, the "
                "support and the tested family follow the fixed settings; "
                "the score only decides which tested rows get P value 1. "
                "interaction_score and n_contact_cells describe the score's "
                "settings. Both sets are recorded in "
                "celltype_results.attrs['laris_test'].",
                UserWarning, stacklevel=2)

    # Cell type specificity is the only step that touches the expression
    # object. When it is a cytome we can hand it to COSG's streaming reader
    # and never build an expression AnnData at all; 'memory' forces the old
    # behaviour of materialising the ligand/receptor gene subset.
    expression_is_cytome = data is not None and not isinstance(data, ad.AnnData) \
        and _is_cytome_source(data)
    if cosg_backend == 'stream' and not expression_is_cytome:
        raise ValueError(
            "cosg_backend='stream' requires a cytome expression source; "
            "pass data='sample.cytome' or use cosg_backend='memory'."
        )
    stream_cosg = expression_is_cytome and cosg_backend in ('auto', 'stream')

    if by_celltype and data is None:
        raise ValueError(
            "Parameter 'data' must be provided when by_celltype=True. "
            "It should contain gene expression and cell type annotations."
        )
    
    if use_rep not in lr_adata.obsm:
        raise KeyError(
            f"Representation '{use_rep}' not found in lr_adata.obsm. "
            f"Available keys: {list(lr_adata.obsm.keys())}"
        )

    # One cell identity for both inputs (v0.17.0). The LR scores and the
    # expression data are combined row by row, so they must describe the
    # same cells, in the same order, with the same labels, coordinates and
    # sections. Checked here, before anything is computed; a mismatch is an
    # error that says what differs (up to v0.16.2 it gave wrong scores).
    _label_column = groupby if by_celltype else None
    if isinstance(data, ad.AnnData):
        _alignment.check_cell_identity(
            lr_adata, data.obs_names, data.obs, data.obsm,
            groupby=_label_column, coord_keys=(use_rep, use_rep_spatial),
            section_key=section_key)
    elif expression_is_cytome:
        _cells = _cytome_cell_table(data)
        _alignment.check_cell_identity(
            lr_adata, _cells.index, _cells, None,
            groupby=_label_column, section_key=section_key)
    else:
        _alignment.check_cell_identity(lr_adata, section_key=section_key)

    print("\n" + "="*70)
    print("LARIS ANALYSIS")
    print("="*70)
    print(f"\nInput data: {lr_adata.shape[0]} cells × {lr_adata.shape[1]} LR pairs")
    print(f"Mode: {'Cell type-specific analysis' if by_celltype else 'Spatial specificity only'}")

    # With streaming COSG the expression object stays on disk. Otherwise a
    # cytome source is materialised for exactly the genes the cell-type
    # step scores: the ligands and receptors, plus - with a background -
    # the background's table genes, whose specificity the exact null needs
    # (v0.14.0 loaded the LR genes only, so every matched gene got
    # specificity 0, its pseudo-pairs scored 0 and the null was too easy:
    # 1,024 calls against 817 in memory on 10,000 Xenium cells).
    # specificity_reference='all' normalises over every gene, so it needs
    # them all.
    if auto_background and wants_pvalues:
        background = _auto_background(
            data, lr_adata, use_rep=use_rep,
            n_nearest_neighbors=n_nearest_neighbors, sigma=sigma,
            use_rep_spatial=use_rep_spatial,
            number_nearest_neighbors=number_nearest_neighbors,
            section_key=section_key)

    if weaker_partner and stream_cosg:
        # The weaker-partner test scores every gene of the data, so the
        # expression matrix has to be in memory. cosg_backend='auto' may
        # choose that; an explicit 'stream' cannot be met.
        if cosg_backend == 'stream':
            raise ValueError(
                "The weaker-partner test scores every gene of the data, so "
                "the expression matrix has to be in memory, and "
                "cosg_backend='stream' keeps it on disk. Leave cosg_backend "
                "at 'auto' (the cytome is then read into memory), pass "
                "calculate_pvalues=False for scores only, or pass "
                "test='matched-gene', which works with streaming.")
        stream_cosg = False
        print("  - The weaker-partner test scores every gene: the cytome is "
              "read into memory (calculate_pvalues=False or "
              "test='matched-gene' keep it on disk)")
    cytome_source = data if stream_cosg else None
    # The optional association columns estimate each cell's depth from the
    # expression data, so they need every gene (Codex 35.1): a cytome read for
    # the LR genes only would give totals over a subset that changes with the
    # pairs supplied.
    expression_complete = True
    if stream_cosg:
        adata = None
    elif data is not None and not isinstance(data, ad.AnnData):
        if specificity_reference == 'all' or weaker_partner:
            cell_type_genes = None
        else:
            cell_type_genes = list(pd.unique(pd.Series(
                [g for name in lr_adata.var_names for g in name.split('::')]
            )))
            if background is not None:
                cell_type_genes = list(pd.Index(cell_type_genes).union(
                    pd.Index(background.gene_index), sort=False))
        adata = _ensure_expression_anndata(data, genes=cell_type_genes)
        expression_complete = cell_type_genes is None
    else:
        adata = data
    if adata is not None:
        # entries stored twice would be counted twice by every step below
        _check_no_duplicate_entries(adata.X)
        if counts_layer is not None and counts_layer in adata.layers:
            _check_no_duplicate_entries(
                adata.layers[counts_layer], f"layers['{counts_layer}']")
        if weaker_partner:
            _check_finite_expression(adata)
    
    # Import helper functions
    try:
        from . import _utils
    except ImportError:
        raise ImportError(
            "Could not import _utils module. Please ensure all LARIS "
            "dependencies are properly installed."
        )
    
    if background is not None and calculate_pvalues:
        _alignment.check_background_cells(background, lr_adata)
        _check_background_graph(background, use_rep=use_rep,
                                n_nearest_neighbors=n_nearest_neighbors,
                                sigma=sigma, section_key=section_key,
                                diffusion=lr_adata.uns.get('laris_diffusion'))

    # =========================================================================
    # STEP 1: Calculate LARIS Spatial Specificity Scores
    # =========================================================================
    if sort_by not in ('interaction_score', 'p_value'):
        raise ValueError(
            f"sort_by must be 'interaction_score' or 'p_value', got {sort_by!r}")
    if sort_by == 'p_value' and by_celltype and not calculate_pvalues:
        raise ValueError("sort_by='p_value' needs calculate_pvalues=True")

    print("\n--- Step 1: Calculating spatial specificity scores ---")
    print(f"  - Using {n_nearest_neighbors} nearest neighbors")
    print(f"  - Regularization parameter μ = {mu}")
    print(f"  - Random repeats: {n_repeats}")
    
    # Build spatial adjacency matrix
    if n_repeats is not None:
        warnings.warn(
            "n_repeats is deprecated and ignored: the shuffled-graph "
            "baseline is now computed analytically (closed form of the "
            "random-graph expectation), so no realized random graphs are "
            "built and the spatial specificity is deterministic.",
            FutureWarning, stacklevel=2,
        )

    # n_permutations drives only the legacy resampled-pair null. With a
    # background the null is enumerated exactly (every n_matched_genes**2
    # pseudo-pair is scored), so the parameter has nothing to do and
    # silently ignoring it invites the misreading that raising it buys
    # precision - which is exactly how the sampled-null description
    # outlived the sampled null.
    if n_permutations is _UNSET:
        n_permutations = 1000
    elif background is not None:
        warnings.warn(
            "n_permutations is ignored by the matched-gene test: the "
            "factorized null is enumerated exactly, so its floor is "
            "1/(n_matched_genes**2 + 1) and only n_matched_genes moves "
            "it. Set n_matched_genes in prepareLRBackground instead; "
            "n_permutations acts only with test='legacy'.",
            FutureWarning, stacklevel=2,
        )
    sections = _utils._resolve_sections(lr_adata, section_key, lr_adata.n_obs)
    if sections is not None:
        print(f"  - Neighbour graphs built within {len(pd.unique(sections))} "
              f"section(s) from '{section_key}'")
    cellxcell = _utils._build_adjacency_matrix(
        lr_adata,
        use_rep=use_rep,
        n_nearest_neighbors=n_nearest_neighbors,
        sigma=sigma,
        sections=sections
    )
    
    # Calculate observed spatial correlation
    genexcell = lr_adata.X.T
    order1 = genexcell @ cellxcell.T
    gsp = _utils._rowwise_cosine_similarity(genexcell, order1)
    
    # Shuffled-graph baseline, analytic. The pipeline previously averaged
    # cos(v, W_rand v) over n_repeats realized random graphs; under the
    # L1-normalized random graph that mean estimates a closed-form
    # expectation in the profile's first two moments and one graph scalar
    # (docs/discussion/2026-08-25_analytic_null_proof.md). Computing the
    # expectation directly removes the Monte Carlo noise and the seed
    # dependence; on tonsil the resulting delta agrees with the realized
    # computation at Spearman 0.99995 (max abs diff 0.028).
    print("  - Computing analytic shuffled-graph baseline...")
    _X_pairs = lr_adata.X.tocsc() if sp.issparse(lr_adata.X) else np.asarray(lr_adata.X)
    if sp.issparse(_X_pairs):
        _m1 = np.asarray(_X_pairs.mean(axis=0)).ravel()
        _m2 = np.asarray(_X_pairs.power(2).mean(axis=0)).ravel()
    else:
        _m1 = _X_pairs.mean(axis=0)
        _m2 = (_X_pairs ** 2).mean(axis=0)
    _k_eff = (
        float(cellxcell.nnz) / max(float(lr_adata.n_obs), 1.0)
        if cellxcell.nnz != lr_adata.n_obs * n_nearest_neighbors
        else n_nearest_neighbors
    )
    _R = lr_adata.n_obs * _background._expected_row_sq_sum(
        cellxcell.data, _k_eff)
    random_gsp = _background._analytic_random_gsp(
        _m1, _m2, lr_adata.n_obs, _R)

    # The removed random-graph builder used to seed the global RNG as a side
    # effect, and the legacy permutation p-value sampler downstream consumes
    # the global RNG. Seed it explicitly so that path stays deterministic.
    np.random.seed(random_seed)
    
    # Calculate spatial specificity score
    gsp_score = gsp - mu * random_gsp
    gsp_score = np.array(gsp_score).ravel()
    
    # Store in lr_adata
    lr_adata.var['LRSS_Target'] = np.array(gsp).ravel()
    lr_adata.var['LRSS_Random'] = np.array(random_gsp).ravel()
    lr_adata.var['LR_SpatialSpecificity'] = gsp_score
    
    # Calculate QC metrics. percent_top values must not exceed the number of
    # features, otherwise scanpy raises IndexError (e.g. < 100 LR pairs).
    if lr_adata.shape[1] < 500:
        percent_top = [p for p in (50, 100) if p <= lr_adata.shape[1]] or None
        sc.pp.calculate_qc_metrics(lr_adata, inplace=True, percent_top=percent_top)
    else:
        sc.pp.calculate_qc_metrics(lr_adata, inplace=True)
    
    # Rank LR pairs by spatial specificity
    lr_var = lr_adata.var.sort_values(
        by='LR_SpatialSpecificity', 
        ascending=False
    ).copy()
    
    n_cells_expressed = lr_var['n_cells_by_counts'].values.copy()
    spatial_specificity = lr_var['LR_SpatialSpecificity'].values.copy()

    # Penalize LR pairs with low cell counts IN THE RANKING. A float
    # threshold in (0, 1) is interpreted as a fraction of the number of
    # cells (sklearn-style), a value >= 1 as an absolute cell count.
    cells_expressed_cutoff = _cells_expressed_cutoff(
        n_cells_expressed_threshold, lr_adata.shape[0])
    low_count_mask = n_cells_expressed < cells_expressed_cutoff
    pair_names_arr = np.asarray(lr_var.index.values, dtype=str)
    neg_score = np.where(np.isnan(spatial_specificity), np.inf, -spatial_specificity)
    # Stable two-tier ordering: pairs passing n_cells_expressed_threshold first,
    # then descending actual score, then ascending pair name for exact ties.
    full_order = np.lexsort((pair_names_arr, neg_score, low_count_mask.astype(np.int8)))

    # The table is ranked by the spatial specificity ('score') in every
    # path, as up to v0.16.2, so the order never depends on whether the
    # expression data are at hand (decided 19 December 2026). The label-free
    # association (v0.17.0) is added as descriptive columns on request only.
    association, association_note = None, None
    if not spatial_association:
        association_note = "not requested (spatial_association=False)"
        if counts_layer is not None or library_size is not None:
            warnings.warn(
                "counts_layer and library_size only affect the label-free "
                "association columns; they are ignored unless "
                "spatial_association=True", UserWarning, stacklevel=2)
    elif adata is None:
        association_note = (
            "the expression data are needed (pass data=)" if data is None
            else "not computed: the expression data are a cytome file that "
                 "this run does not load into memory; pass the expression "
                 "data as an AnnData with all genes, or use "
                 "laris.tl.spatialAssociation on one")
        warnings.warn(f"spatial_association=True: {association_note}",
                      UserWarning, stacklevel=2)
    elif not expression_complete:
        # Even with full library totals: the association also reads the
        # loaded matrix to decide whether its values are counts or log1p of
        # counts, and a few genes cannot tell (AGY 116, Codex 38.2).
        association_note = (
            "not computed: only a subset of the expression genes was loaded "
            "(a cytome read for the LR genes), and neither each cell's depth "
            "nor the transform of the values can be read from a subset, even "
            "with library_size; pass the expression data as an AnnData with "
            "all genes")
        warnings.warn(f"spatial_association=True: {association_note}",
                      UserWarning, stacklevel=2)
    else:
        association, association_note = _labelfree._for_lr_object(
            adata, lr_adata,
            number_nearest_neighbors=number_nearest_neighbors,
            use_rep_spatial=use_rep_spatial, section_key=section_key,
            counts_layer=counts_layer, library_size=library_size)
    if association is not None:
        association_attrs = dict(association.attrs)
        association = association.reindex(lr_var.index)
    else:
        association_attrs = {'laris_spatial_association': None}
    rank_order = full_order
    order_attrs = {'laris_label_free_order': {
        'statistic': 'score',
        'description': ("spatial specificity: cosine of the pair's map with "
                        "its neighbourhood aggregate minus mu times an "
                        "analytic approximation of that cosine on a "
                        "shuffled graph"),
        'mu': float(mu),
        'n_cells_expressed_cutoff': int(cells_expressed_cutoff),
        'order': ("pairs with n_cells_expressed >= cutoff first, then "
                  "decreasing score, then ascending pair name")}}

    def _lr_table(indices):
        names = lr_var.index.values[indices]
        table = pd.DataFrame({
            'ligand': [name.split('::')[0] for name in names],
            'receptor': [name.split('::')[1] for name in names],
            # the pair's actual spatial specificity. Up to v0.14.1 this held
            # the penalised ranking value, and the cell-type score used it
            # as its spatial factor: every pair below the cell-count
            # threshold scored 0 everywhere (1,325 of 1,985 pairs on the
            # tonsil) although the penalty is documented as a ranking one.
            'score': spatial_specificity[indices],
            'n_cells_expressed': n_cells_expressed[indices],
        })
        table.index = [f"{l}::{r}" for l, r in zip(table.ligand, table.receptor)]
        if spatial_association:
            for column in _labelfree.COLUMNS:
                table[column] = (association[column].iloc[indices].values
                                 if association is not None else np.nan)
        table['Rank'] = np.arange(len(table))
        return table

    # Select top N LR pairs (what is returned), in the order of this table:
    # by the spatial specificity, pairs above the cell cutoff first.
    n_keep = min(n_top_lr, len(rank_order))
    top_indices = rank_order[:n_keep]
    laris_lr = _lr_table(top_indices)
    laris_lr.attrs.update(association_attrs)
    laris_lr.attrs.update(order_attrs)
    # With p-values every pair is tested, whatever n_top_lr: choosing pairs
    # by their own spatial statistic before testing selects on the
    # outcome. n_top_lr then only restricts the returned tables.
    # The cell-type step receives its pairs in the same order (the spatial
    # specificity), and nothing in it depends on the association columns.
    if calculate_pvalues and len(top_indices) < len(full_order):
        laris_lr_tested = _lr_table(full_order)
    else:
        _kept = np.zeros(len(full_order), dtype=bool)
        _kept[top_indices] = True
        laris_lr_tested = _lr_table(full_order[_kept[full_order]])

    print(f"  ✓ Identified {len(laris_lr)} top spatially-specific LR pairs")
    print(f"  - Score range: [{laris_lr['score'].min():.4f}, "
          f"{laris_lr['score'].max():.4f}]")
    print(f"  - Ranked by the spatial specificity ('score'); pairs carried "
          f"by at least {cells_expressed_cutoff:,} cells first")
    if association is not None:
        _rec = association_attrs['laris_spatial_association']
        print("  - Label-free association columns (descriptive; they do not "
              f"rank this table): {_rec['input']}")
        print(f"  - Its noise level (spread for genes placed at random): "
              f"{_rec['noise_sd']:.4f}; "
              f"{int((laris_lr['spatial_association_z'] > 3).sum()):,} of "
              f"{len(laris_lr):,} pairs above 3 times it (unrelated real "
              "genes often are too: see spatialAssociation)")
        if not _rec['depth_known']:
            print("  - Depth of the cells not known: no depth-adjusted column "
                  "(pass counts_layer= or library_size=)")
    elif spatial_association:
        print(f"  - Label-free association: {association_note}")
    if len(laris_lr_tested) > len(laris_lr):
        print(f"  - Testing all {len(laris_lr_tested):,} pairs; results are "
              f"restricted to the top {len(laris_lr):,} afterwards")
    
    # =========================================================================
    # STEP 2: Calculate Cell Type-Specific Interactions (Optional)
    # =========================================================================
    if by_celltype:
        print("\n" + "="*70)
        print("CELL TYPE-SPECIFIC ANALYSIS")
        print("="*70)
        
        # lr_adata carries the same cells (and therefore the same obs) as
        # the expression object, and is present under every backend - with
        # streaming COSG the expression object is never opened here.
        celltype_obs = lr_adata.obs
        if groupby not in celltype_obs:
            raise ValueError(
                f"Cell type column '{groupby}' not found in the cell "
                f"metadata. Available columns: {list(celltype_obs.columns)}"
            )
        
        n_missing = celltype_obs[groupby].isna().sum()
        if n_missing:
            # Real datasets carry unannotated cells (NaN); they cannot be a
            # sender or receiver, and mixing them into the label list also
            # used to crash the summary below on str-vs-float comparison.
            raise ValueError(
                f"Cell type column '{groupby}' has {n_missing:,} missing "
                f"value(s). Drop or label those cells before running, e.g. "
                f"data = data[data.obs['{groupby}'].notna()].copy()."
            )
        n_cell_types = celltype_obs[groupby].nunique()
        labels = sorted(map(str, pd.unique(celltype_obs[groupby].dropna())))
        print(f"\nAnalyzing {n_cell_types} cell types from '{groupby}'")
        print(f"Cell types: {labels[:10]}"
              f"{'...' if n_cell_types > 10 else ''}")
        
        celltype_results = _utils._calculate_laris_score_by_celltype(
            adata=adata,
            cytome_source=cytome_source,
            specificity_reference=specificity_reference,
            section_key=section_key,
            lr_adata=lr_adata,
            laris_lr=laris_lr_tested,
            groupby=groupby,
            use_rep_spatial=use_rep_spatial,
            number_nearest_neighbors=number_nearest_neighbors,
            mu=mu_celltype,
            sigma=sigma_celltype,
            expressed_pct=expressed_pct_celltype,
            remove_lowly_expressed=remove_lowly_expressed_celltype,
            min_cells=min_cells_celltype,
            # the weaker-partner test runs below, on the finished scores
            calculate_pvalues=calculate_pvalues and not weaker_partner,
            n_nearest_neighbors=n_neighbors_permutation,
            n_permutations=n_permutations,
            chunk_size=chunk_size,
            prefilter_fdr=prefilter_fdr,
            prefilter_threshold=prefilter_threshold,
            score_threshold=score_threshold,
            spatial_weight=spatial_weight,
            use_conditional_pvalue=use_conditional_pvalue,
            rescale=rescale,
            background=background,
            mu_gsp=mu,
            min_null_support=min_null_support,
            sort_by='interaction_score' if weaker_partner else sort_by,
            abundance_weight=abundance_weight,
            min_contact_cells=min_contact_cells,
        )
        if weaker_partner:
            celltype_results = _attach_weaker_partner_test(
                celltype_results, adata, laris_lr_tested, groupby=groupby,
                use_rep_spatial=use_rep_spatial, section_key=section_key,
                sort_by=sort_by, score_settings=_score_settings,
                settings_differ=_settings_differ)
        # which test the P values come from: 'weaker-partner' (the default),
        # 'matched-gene' (background=), 'legacy' (the sampled test) or
        # 'none' (calculate_pvalues=False)
        celltype_results.attrs['laris_null'] = (
            'none' if not calculate_pvalues
            else 'weaker-partner' if weaker_partner
            else 'matched-gene' if background is not None
            else 'legacy')
        if len(laris_lr_tested) > len(laris_lr):
            # tested (and FDR-adjusted) over every pair; report the top ones
            _attrs = dict(celltype_results.attrs)
            celltype_results = celltype_results[
                celltype_results['interaction_name'].isin(laris_lr.index)
            ].reset_index(drop=True)
            # the rank within the row's class counts the rows returned
            celltype_results['rank_in_class'] = _rank_in_class(celltype_results)
            celltype_results.attrs.update(_attrs)

        print("\n" + "="*70)
        print("ANALYSIS COMPLETE")
        print("="*70)
        print(f"\nResults summary:")
        print(f"  - Spatially-specific LR pairs: {len(laris_lr)}")
        print(f"  - Cell type combinations: {len(celltype_results):,}")
        
        if calculate_pvalues:
            n_sig = (celltype_results['p_value_fdr'] < 0.05).sum()
            if weaker_partner:
                print("  - Calls (adjusted P < 0.05 within a sender-receiver "
                      f"pair): {n_sig:,}")
            else:
                print(f"  - Significant interactions (FDR < 0.05): {n_sig:,}")
            print("  - Test used for the P values: " + (
                "weaker partner (the pair against random pairs of matched "
                "genes)"
                if weaker_partner
                else "matched genes (background)" if background is not None
                else "legacy sampled test (no background)"))
        
        return laris_lr, celltype_results
    
    else:
        print("\n" + "="*70)
        print("ANALYSIS COMPLETE")
        print("="*70)
        print(f"\nReturning {len(laris_lr)} spatially-specific LR pairs")
        
        return laris_lr
