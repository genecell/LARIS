# compareLARIS tutorial: conditions from per-sample results (Visium myocardial infarction)

Comparing LARIS results across conditions with the **aggregate
estimator**: per-sample `runLARIS` tables in, statistics out (no merged
object and no raw data needed at comparison time). The example is the
public Kuppe et al. myocardial-infarction Visium cohort (human hearts;
ischemic-zone and control slides). All outputs were produced by exactly
this code with LARIS v0.16.2.

> **Note (LARIS v0.16+):** When raw integer UMI or transcript counts are
> available, prefer count-based testing via `la.tl.compareLARISCounts`
> ([tutorial 09](09_comparelaris_counts.md)) for exact sequencing-depth
> equivariance, non-LR composition normalization, covariates/paired donors,
> and unified total (`U`) vs niche-matched (`M`) inference. Use score-level
> `compareLARIS` below when only pre-computed `runLARIS` tables or
> normalized scores are available.

**Data**: Kuppe et al. 2022, *Spatial multi-omic map of human myocardial
infarction*: Visium slides available via cellxgene (collection
`8191c283`) as per-slide `.h5ad` files with spatial coordinates and cell
type annotations.

## 1. Run LARIS per slide

Each slide is one sample; run the standard pipeline per slide and keep
the cell-type results table. P values can be skipped here, because the
comparison does its own inference across subjects.

```python
import scanpy as sc
import laris as la

lr_df = la.datasets.lrDatabase(species="human")

results = {}
for slide in slides:                       # e.g. IZ_P3, control_P1, ...
    adata = sc.read_h5ad(f"data/kuppe/{slide}.h5ad")
    lr_data = la.tl.prepareLRInteraction(adata, lr_df,
                                         use_rep_spatial="X_spatial")
    _, res = la.tl.runLARIS(lr_data, adata,
                            use_rep="X_spatial",
                            use_rep_spatial="X_spatial",
                            groupby="cell_type",
                            calculate_pvalues=False)
    results[slide] = res
```

## 2. Compare ischemic zone vs control

`compareLARIS` takes the results dict plus two maps: sample to condition
and sample to subject. **The subject map matters**: several slides can
come from one patient, and slices of one subject are averaged before
testing so the patient, not the slide, is the unit of inference.
Per-sample score scales (LARIS's own rescaling, depth, batch) cancel
through median-of-ratios size-factor centring (`logPseudocount='sizefactor'`,
falling back to the scale-equivariant `'auto'` floor when too few rows
are jointly non-zero across all samples), so raw result tables can be
compared directly.

```python
lr_cmp, triple_cmp = la.tl.compareLARIS(
    results,
    conditionMap={"IZ_P3": "IZ", "control_P1": "control", ...},
    referenceCondition="control",
    sampleToSubject={"IZ_P3": "P3", "control_P1": "P1", ...})
```

```text
tested 882 LR pairs; 78 at FDR<0.05
```

```python
lr_cmp[lr_cmp.pvalue.notna()].nsmallest(6, "pvalue")[
    ["interaction_name", "log_diff", "pvalue", "pvalue_fdr",
     "n_detected_ref", "n_detected_alt"]]
```

```text
interaction_name  log_diff  pvalue  pvalue_fdr  n_detected_ref  n_detected_alt
    TGFB1::ACVR1    1.3046     0.0      0.0016               4               4
       TNC::SDC4    1.7725     0.0      0.0016               4               4
     THBS2::SDC4    1.6471     0.0      0.0016               4               4
    THBS2::ITGA3    1.4364     0.0      0.0016               4               4
      TNC::ITGA9    1.5024     0.0      0.0016               4               4
      TNC::ITGAV    2.1997     0.0      0.0019               4               4
```

The leading axes are canonical post-infarct remodeling programmes,
upregulated in the ischemic zone in every patient: `TGFB1::ACVR1`
(fibrotic remodeling) and matricellular injury signals (`TNC::SDC4`,
`THBS2::SDC4`, `THBS2::ITGA3`, `TNC::ITGA9`, `TNC::ITGAV`). Osteopontin
(`SPP1::ITGA5`, `SPP1::CD44`, macrophage-to-fibroblast activation) and
annexin A1-FPR1 (`ANXA1::FPR1`, myeloid infiltration and inflammatory
resolution) are also hits, further down the list (FDR < 0.003).

The `n_detected_*` columns report in how many subjects each interaction
was detected at all. By default (`routing='all_subjects'`), only rows
detected in every subject of the contrast enter the continuous
trend-moderated t-test (`test_method = 'moderated_t'`); rows absent in
one or more subjects are routed automatically to **Fisher's exact test
on the subject detection counts** (`test_method = 'fisher_detection'`)
with a label-blind Tarone pre-filter before Benjamini-Hochberg
correction, preventing arbitrary pseudocount floors from driving
spurious t-statistics.

## 3. Volcano

```python
la.pl.plotCompareLARIS(lr_cmp, condition_labels=("control", "ischemic"),
                       title="Ischemic zone vs control hearts")
```

![volcano](images/tut02_volcano.png)

## 4. Look at the hits on the tissue

Always inspect a differential hit spatially before believing it. With
PIASO installed, `plot_embeddings_split` draws one panel per slide from
the concatenated cell-level scores (`basis` set to the spatial
coordinates):

```python
import piaso
piaso.pp.alignSpatialCoordinates(lr_all, groupby="slide",
                                 spatial_key="spatial",
                                 key_added="spatial_aligned")
piaso.pl.plot_embeddings_split(lr_all, color="SPP1::CD44",
                               splitby="slide", basis="spatial_aligned",
                               ncol=4)
```

![spatial split](images/tut02_spatial_split.png)

`SPP1::CD44`, an osteopontin remodeling hit (`FDR = 0.0029`), is
near-absent in the control slides and forms sharp high-activity
remodeling foci in the ischemic myocardium.

`triple_cmp` holds the same statistics per (sender, receiver, LR) triple
(35,889 tested triples, 125 at FDR < 0.05) for directional cell-type
claims; `plotCompareLARIS(triple_cmp, sender=..., receiver=...)` draws
one cell-type pair of it.

## Notes

- **What this estimator measures**: change in the subject's interaction
  profile, cell-type composition *included*. If composition itself may
  differ between conditions, see the
  [matched estimator tutorial](03_comparelaris_matched_merfish_gut.md)
  (and consider running both and combining with
  `la.tl.combineComparisons`), or use
  [count-based `compareLARISCounts`](09_comparelaris_counts.md) when raw
  counts are available.
- **Effect sizes** (`log_diff`) are differences of size-factor-centred
  log scores (`logPseudocount='sizefactor'`, or the scale-equivariant
  `'auto'` floor when fewer than 20 rows are jointly non-zero across all
  samples), so they are invariant to any per-sample multiplicative
  factor, including the per-run rescaling of `interaction_score`. That
  keeps the *same* interaction comparable across samples, but does
  **not** make `log_diff` comparable *between different interactions*.
  Always read `log_diff` next to `n_detected_ref` and `n_detected_alt`,
  and rank by `pvalue_fdr` rather than by effect size alone.
- **Fixing the tested set**: `universe=[...]` restricts testing and the
  FDR burden to a named interaction list, which is useful for
  pre-registered hypotheses or for making two runs answer over identical
  hypotheses. Effect sizes are unaffected (the centring always uses the
  full data).
