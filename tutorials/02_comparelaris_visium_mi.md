# compareLARIS tutorial: conditions from per-sample results (Visium myocardial infarction)

Comparing LARIS results across conditions with the **aggregate
estimator**: per-sample `runLARIS` tables in, statistics out (no merged
object and no raw data needed at comparison time). The example is the
public Kuppe et al. myocardial-infarction Visium cohort (human hearts;
ischemic-zone and control slides). All outputs come from LARIS v0.17.0
runs of the steps shown.

> **Correction (December 2026):** earlier versions of this page kept
> every spot of the capture area. The spots outside the tissue, and
> some inside it, have no deconvolution proportions, so they were all
> labelled Adipocyte (15,024 of 39,936 spots), and LARIS ran on raw
> counts. With both corrected there are 57 calls instead of 65; 53
> are in both lists.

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
the cell-type results table. Four things are set per slide:

- **Spots.** Each deposit holds all 4,992 spots of the capture area.
  Only the spots with deconvolution proportions are kept, all of them
  in the tissue. The others lie outside the tissue, or inside it
  without proportions in the deposit, whose `cell_type` calls them
  `unknown`; all their proportions are missing, and taking the largest
  would label every one of them with the first column, Adipocyte.
- **Counts.** The deposits keep integer counts in `.raw` and normalised
  values in `X`. LARIS runs on the counts normalised here to 10,000 per
  spot and log-transformed, as in tutorials 05 and 08, with gene symbols
  from `var['feature_name']`; the counts stay in `layers['counts']`.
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
import scanpy as sc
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
    cols = [c for c in a.obs.columns if c in TYPES]
    props = a.obs[cols].to_numpy(dtype=float)
    a = a[np.isfinite(props).all(axis=1)].copy()      # spots with proportions
    data = a.raw.to_adata()                           # integer counts
    data.var_names = data.var["feature_name"].astype(str)
    data.var_names_make_unique()
    data.layers["counts"] = data.X.copy()
    sc.pp.normalize_total(data, target_sum=1e4)
    sc.pp.log1p(data)
    data.obsm["X_spatial"] = np.asarray(a.obsm["spatial"], dtype=float)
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
899 LR pairs with a p-value, 270 adjusted, 57 at FDR < 0.05
```

```python
lr_cmp[lr_cmp.pvalue.notna()].nsmallest(6, "pvalue")[
    ["interaction_name", "log_diff", "pvalue", "pvalue_fdr",
     "n_detected_ref", "n_detected_alt"]]
```

```text
interaction_name  log_diff  pvalue  pvalue_fdr  n_detected_ref  n_detected_alt
    CSPG4::ITGA3    1.8658  0.0000      0.0002               4               4
    THBS2::ITGA3    1.7450  0.0000      0.0003               4               4
    LAMA5::ITGA3    1.7087  0.0000      0.0006               4               4
    LAMB2::ITGA3    1.8874  0.0000      0.0006               4               4
    THBS1::ITGA3    1.8661  0.0000      0.0006               4               4
       TNC::SDC4    1.7598  0.0000      0.0006               4               4
```

All 57 calls are higher in the ischemic zone, and each is detected in
all four patients of both groups. One receptor gene recurs: 19 of the
57 pair `ITGA3` (integrin α3) with a ligand, mostly collagen and laminin
chains and thrombospondins, including five of the six shown; the sixth
is tenascin C with syndecan-4 (`TNC::SDC4`). Calls that share a gene are
not separate findings, because a change in that gene alone can move all
of them. Thrombospondin 2 (`THBS2`) appears in six calls, and tenascin C
(`TNC`) and `JAG2` (with `NOTCH1` to `NOTCH4`) in four each. Further
down are `TGFB1::ACVR1` and `TGFB1::TGFBR1` (FDR 0.001 and 0.004), five
semaphorin-plexin pairs, annexin A1 with its receptor (`ANXA1::FPR1`,
FDR 0.011) and `VEGFA::KDR` (FDR 0.018). Osteopontin (`SPP1`) is called
with `ITGA9` and `ITGAV` (FDR 0.018 and 0.033), but not with `CD44` or
`ITGA5` (FDR 0.056 each).

The `n_detected_*` columns report in how many subjects each interaction
was detected at all. By default (`routing='all_subjects'`), only rows
detected in every subject of the contrast enter the continuous
trend-moderated t-test (`test_method = 'moderated_t'`); rows absent in
one or more subjects are routed automatically to **Fisher's exact test
on the subject detection counts** (`test_method = 'fisher_detection'`)
with a label-blind Tarone pre-filter before Benjamini-Hochberg
correction, preventing arbitrary pseudocount floors from driving
spurious t-statistics. Here 270 of the 899 pairs with a p-value take
the t-test and 629 the detection test. With four patients per group no
detection-test row can reach a p-value small enough for this many
tests, so the Tarone filter leaves all 629 out of the adjustment (their
`pvalue_fdr` is missing), and the 57 calls come from the 270 adjusted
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
v = lr_all[:, "TNC::SDC4"].X.toarray().ravel()
piaso.pl.plot_embeddings_split(lr_all, color="TNC::SDC4",
                               splitby="slide", basis="spatial_aligned",
                               ncol=4, vmax=np.quantile(v[v > 0], 0.99))
```

![spatial split](images/tut02_spatial_split.png)

`TNC::SDC4` (tenascin C with syndecan-4, FDR 0.0006) is low or absent
in the two control slides and high across much of IZ_P3 and in patches
of IZ_P16. Over all eight slides its score is non-zero in 5 to 30% of
the spots of each control slide and in 36 to 77% of each ischemic one.
The map shows high products of the two genes' neighbourhood-smoothed
expression, in spots where at least one of them is detected locally; it
does not show that the two proteins bind. Most of the blank area in
IZ_P16 is tissue whose spots have no proportions in the deposit
([section 1](#1-run-laris-per-slide)).

`triple_cmp` holds the same statistics per (sender, receiver, LR) triple
(32,470 triples with a p-value, 2,857 of them adjusted, 468 at FDR <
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
