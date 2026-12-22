# compareLARIS tutorial: conditions from per-sample results (Visium myocardial infarction)

Comparing LARIS results across conditions with the **aggregate
estimator**: per-sample `runLARIS` tables in, statistics out (no merged
object and no raw data needed at comparison time). The example is the
public Kuppe et al. myocardial-infarction Visium cohort (human hearts;
ischemic-zone and control slides). All outputs come from LARIS v0.17.0
runs of the steps shown.

> **Note (LARIS v0.16+):** When raw integer UMI or transcript counts are
> available, prefer count-based testing via `la.tl.compareLARISCounts`
> ([tutorial 09](09_comparelaris_counts.md)) for count-level handling of
> sequencing depth, non-LR composition normalization, covariates/paired donors,
> and unified total (`U`) vs niche-matched (`M`) inference. Use score-level
> `compareLARIS` below when only pre-computed `runLARIS` tables or
> normalized scores are available.

**Data**: Kuppe et al. 2022, *Spatial multi-omic map of human myocardial
infarction*: Visium slides available via cellxgene (collection
`8191c283`) as per-slide `.h5ad` files with spatial coordinates and cell
type annotations.

## 1. Run LARIS per slide

The comparison uses eight slides, each from a different patient: four
control hearts and the ischemic zone of four others. Save each as
`data/kuppe/<slide>.h5ad`:

| slide | condition | patient | cellxgene id |
|---|---|---|---|
| `control_P1` | control | P1 | `5262ff55-fd18-46cb-8e68-7cff5fd76c47` |
| `control_P7` | control | P7 | `661054b2-c6bd-4f4f-a6a6-681ac1a47c3d` |
| `control_P8` | control | P8 | `6f7b96ec-bf1d-4414-9625-1ecaa8797e52` |
| `control_P17` | control | P17 | `889e6502-9eb4-4f8a-9d0b-b75bb7b506e8` |
| `IZ_P3` | ischemic zone | P3 | `19484a73-b2c7-4568-8be2-a22a2309252e` |
| `IZ_P10` | ischemic zone | P10 | `39c7871c-7808-42fe-84c2-8684b295f5c8` |
| `IZ_P15` | ischemic zone | P15 | `78800106-7316-443c-be27-3f1a792320a7` |
| `IZ_P16` | ischemic zone | P16 | `a96a26c5-7fd6-4578-ba2d-23f1c46973a8` |

Each slide is one sample; run the standard pipeline per slide and keep
the cell-type results table. Three things are set per slide:

- **Counts.** The deposits keep integer counts in `.raw` and normalised
  values in `X`; LARIS runs on the counts, with gene symbols from
  `var['feature_name']`.
- **Coordinates.** `obsm['spatial']`, copied to `obsm['X_spatial']`.
- **Labels.** Each spot gets the cell type with its largest
  deconvolution proportion, from the 11 proportion columns of `obs`;
  this replaces the deposit's own `cell_type` column.

P values can be skipped here, because the comparison does its own
inference across subjects.

```python
import anndata as ad
import numpy as np
import pandas as pd
import laris as la

slides = {"control_P1": ("control", "P1"), "control_P7": ("control", "P7"),
          "control_P8": ("control", "P8"), "control_P17": ("control", "P17"),
          "IZ_P3": ("IZ", "P3"), "IZ_P10": ("IZ", "P10"),
          "IZ_P15": ("IZ", "P15"), "IZ_P16": ("IZ", "P16")}
TYPES = {"Adipocyte", "Cardiomyocyte", "Endothelial", "Fibroblast",
         "Lymphoid", "Mast", "Myeloid", "Neuronal", "Pericyte",
         "Cycling.cells", "vSMCs"}

lr_df = la.datasets.lrDatabase(species="human")
results, lr_objects = {}, {}
for slide in slides:
    a = ad.read_h5ad(f"data/kuppe/{slide}.h5ad")
    data = a.raw.to_adata() if a.raw is not None else a.copy()   # counts
    data.var_names = data.var["feature_name"].astype(str)
    data.var_names_make_unique()
    data.obsm["X_spatial"] = np.asarray(a.obsm["spatial"], dtype=float)
    cols = [c for c in a.obs.columns if c in TYPES]
    props = a.obs[cols].to_numpy(dtype=float)
    data.obs["cell_type"] = pd.Categorical(np.array(cols)[props.argmax(axis=1)])

    lr_data = la.tl.prepareLRInteraction(data, lr_df,
                                         use_rep_spatial="X_spatial")
    _, res = la.tl.runLARIS(lr_data, data,
                            use_rep="X_spatial",
                            use_rep_spatial="X_spatial",
                            groupby="cell_type",
                            calculate_pvalues=False)
    results[slide] = res
    lr_data.obsm["spatial"] = data.obsm["X_spatial"].copy()   # for section 4
    lr_data.obs["slide"] = slide
    lr_objects[slide] = lr_data
```

## 2. Compare ischemic zone vs control

`compareLARIS` takes the results dict plus two maps: sample to condition
and sample to subject. **The subject map matters**: several slides can
come from one patient, and slices of one subject are averaged before
testing so the patient, not the slide, is the unit of inference. Here
each slide comes from a different patient, so the map is one to one. A
scale factor common to all rows of a sample's table, such as LARIS's own
rescaling of `interaction_score`, cancels through median-of-ratios
size-factor centring (`logPseudocount='sizefactor'`, falling back to the
scale-equivariant `'auto'` floor when too few rows are jointly non-zero
across all samples), so the result tables can be compared directly.
Size factors do not remove differences that are not one common factor,
such as most batch effects.

```python
lr_cmp, triple_cmp = la.tl.compareLARIS(
    results,
    conditionMap={s: c for s, (c, _) in slides.items()},
    referenceCondition="control",
    sampleToSubject={s: pt for s, (_, pt) in slides.items()})

tested = lr_cmp[lr_cmp.pvalue.notna()]
print(f"{len(tested)} LR pairs with a p-value, "
      f"{tested.pvalue_fdr.notna().sum()} adjusted, "
      f"{(tested.pvalue_fdr < 0.05).sum()} at FDR < 0.05")
```

```text
896 LR pairs with a p-value, 270 adjusted, 65 at FDR < 0.05
```

```python
lr_cmp[lr_cmp.pvalue.notna()].nsmallest(6, "pvalue")[
    ["interaction_name", "log_diff", "pvalue", "pvalue_fdr",
     "n_detected_ref", "n_detected_alt"]]
```

```text
interaction_name  log_diff  pvalue  pvalue_fdr  n_detected_ref  n_detected_alt
  SEMA6B::PLXNA2    1.0962  0.0000      0.0042               4               4
       TNC::SDC4    1.5442  0.0000      0.0042               4               4
      TNC::ITGAV    1.8454  0.0001      0.0042               4               4
      TNC::ITGA9    1.3803  0.0001      0.0042               4               4
    THBS1::ITGA3    1.4990  0.0001      0.0043               4               4
      TNC::ITGB1    1.7537  0.0001      0.0043               4               4
```

All 65 calls are higher in the ischemic zone. The leading ones are
detected in every patient of both groups, and five of the six shown
pair a matricellular protein with a receptor: tenascin C (`TNC::SDC4`,
`TNC::ITGAV`, `TNC::ITGA9`, `TNC::ITGB1`) and thrombospondin 1
(`THBS1::ITGA3`), followed by thrombospondin 2 (`THBS2::SDC4` and
`THBS2::ITGA3`, FDR 0.005). Further down the list are the fibrotic
remodelling axis `TGFB1::ACVR1` (FDR 0.004), annexin A1-FPR1
(`ANXA1::FPR1`, myeloid infiltration and inflammatory resolution, FDR
0.010) and osteopontin (`SPP1::ITGA5`, `SPP1::CD44`,
macrophage-to-fibroblast activation, FDR 0.012 and 0.014).

The `n_detected_*` columns report in how many subjects each interaction
was detected at all. By default (`routing='all_subjects'`), only rows
detected in every subject of the contrast enter the continuous
trend-moderated t-test (`test_method = 'moderated_t'`); rows absent in
one or more subjects are routed automatically to **Fisher's exact test
on the subject detection counts** (`test_method = 'fisher_detection'`)
with a label-blind Tarone pre-filter before Benjamini-Hochberg
correction, preventing arbitrary pseudocount floors from driving
spurious t-statistics. Here 270 of the 896 pairs with a p-value take
the t-test and 626 the detection test. With four patients per group no
detection-test row can reach a p-value small enough for this many
tests, so the Tarone filter leaves all 626 out of the adjustment (their
`pvalue_fdr` is missing), and the 65 calls come from the 270 adjusted
rows.

## 3. Volcano

```python
la.pl.plotCompareLARIS(lr_cmp, condition_labels=("control", "ischemic"),
                       title="Ischemic zone vs control hearts")
```

![volcano](images/tut02_volcano.png)

## 4. Look at the hits on the tissue

Always inspect a differential hit spatially before believing it. With
PIASO installed, `plot_embeddings_split` draws one panel per slide from
the concatenated spot-level scores (`basis` set to the spatial
coordinates), here for two control and two ischemic slides:

```python
import piaso
show = ["control_P1", "control_P8", "IZ_P3", "IZ_P16"]
lr_all = ad.concat([lr_objects[s] for s in show], join="inner",
                   index_unique="-")
lr_all.obs["slide"] = pd.Categorical(lr_all.obs["slide"].astype(str),
                                     categories=show)
piaso.pp.alignSpatialCoordinates(lr_all, groupby="slide",
                                 spatial_key="spatial",
                                 key_added="spatial_aligned")
v = lr_all[:, "SPP1::CD44"].X.toarray().ravel()
piaso.pl.plot_embeddings_split(lr_all, color="SPP1::CD44",
                               splitby="slide", basis="spatial_aligned",
                               ncol=4, vmax=np.quantile(v[v > 0], 0.99))
```

![spatial split](images/tut02_spatial_split.png)

`SPP1::CD44`, an osteopontin remodeling hit (`FDR = 0.014`), is
near-absent in the control slides and forms sharp high-activity
remodeling foci in the ischemic myocardium.

`triple_cmp` holds the same statistics per (sender, receiver, LR) triple
(34,622 triples with a p-value, 2,524 of them adjusted, 115 at FDR <
0.05) for directional cell-type claims; `plotCompareLARIS(triple_cmp, sender=..., receiver=...)` draws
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
