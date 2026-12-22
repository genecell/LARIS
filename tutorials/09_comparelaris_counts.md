# Count-based differential testing with `compareLARISCounts` (mouse DSS colitis MERFISH)

`la.tl.compareLARISCounts` tests differential ligand-receptor interactions
directly from **raw integer UMI or transcript counts** using a
quasi-likelihood negative binomial (QL-NB) generalized linear model. It
complements score-level `compareLARIS` ([tutorial 02](02_comparelaris_visium_mi.md),
[tutorial 03](03_comparelaris_matched_merfish_gut.md)) whenever raw counts
are available, solving three practical problems at once:

1. **Depth and composition.** Under binomial thinning of the counts, the
   spatial co-expression counts and their exposures scale together in
   expectation, and the robust normalization on non-LR genes
   (`normFactors="rTMM"`) is designed to absorb composition shifts in
   those genes without letting large LR shifts normalize themselves
   away.
2. **Total (`U`) vs. niche-matched (`M`) estimands on one `log2fc` scale.**
   In tissues undergoing major remodeling, the total rate (`U`) combines
   changes in cell-type abundance with changes within cell types. `M`
   standardises rates over shared spatial neighbourhood strata, adjusting
   for the composition those strata measure, and both estimands are on
   the same `log2fc_shrunk` axis.
3. **Flexible experimental designs.** Arbitrary linear model covariates
   (`covariates=["patient"]`, `covariates=["slide"]`, batch, sex), paired
   patient cohorts, sub-slide regions or lesions (`regionKey`), and
   annotation-free cohorts (`groupby=None`) all work out of the box.

All outputs and figures below come from **LARIS v0.17.0** runs of the
steps shown. Its four result tables were compared with the saved v0.16.0
tables of the manuscript's colitis figure: the same calls in all four,
and raw p-values within 2.4 × 10⁻¹¹.

**Data:** Cadinu et al. (*Cell*, 2024), *Charting the cellular biogeography
in colitis reveals fibroblast trajectories and coordinated spatial
remodeling*, MERFISH mouse colon dataset publicly hosted on Dryad,
[doi:10.5061/dryad.rjdfn2zh3](https://doi.org/10.5061/dryad.rjdfn2zh3)
(Day 0 `Healthy` vs. Day 9 peak inflammation `DSS9`: 900,427 cells x 942
non-Blank genes across 3 Healthy mice [4 slices] and 6 DSS9 mice [10
slices], with spatial coordinates and `Tier1` cell-class annotations).

> Upstream of LARIS, PIASO's
> [spatial tutorials](https://piaso.org/tutorials/spatial-xenium/) cover
> QC, clustering, annotation, and spatial visualization for cohorts like
> this. PIASO is optional: every step below runs with LARIS alone.

## 1. Load raw integer counts and inspect composition shifts

`compareLARISCounts` requires **non-negative integer counts** (verified by
default via `checkIntegers=True`). Drop control/blank probes before
testing so they do not enter total library sizes or the non-LR
normalization pool.

```python
import scanpy as sc
import laris as la

adata = sc.read_h5ad("data/colitis_merfish.h5ad")
adata = adata[adata.obs["Sample_type"].isin(["Healthy", "DSS9"])].copy()

# Use raw integer counts and drop MERFISH Blank control probes
adata = adata.raw.to_adata()
adata = adata[:, ~adata.var_names.str.startswith("Blank")].copy()

lr_df = la.datasets.lrDatabase(species="mouse")
```

```text
900,427 cells x 942 genes
mice per condition:   Healthy = 3 (4 slices), DSS9 = 6 (10 slices)
mean per-animal composition:
  Immune:      7.80% (Healthy) -> 26.46% (DSS9)
  Epithelial: 42.61% (Healthy) -> 21.25% (DSS9)
  Fibroblast: 16.53% (Healthy) -> 24.38% (DSS9)
```

The mean immune fraction rose from 7.80% to 26.46%. `estimand="both"`
reports the total-tissue rate and a rate standardised over neighbourhood
composition. Neither estimate identifies a cell-intrinsic signalling
change.

## 2. Run total (`U`) and niche-matched (`M`) differential testing

Pass `sampleKey` (each tissue slice, so spatial k-NN graphs stay strictly
within slices) and `subjectKey` (each mouse, the biological replicate unit
of inference). With `groupby="Tier1"` and `estimand="both"`, LARIS computes
both LR-level and cell-type-triple tables (`level="both"`) for `U` and `M`,
building spatial niche strata directly from cell-type neighborhood
composition (`strataMode="niche"`, default) without needing a separate
embedding. Setting `returnEffectiveCounts=True` stores per-animal effective
rates in `.attrs["effective_counts"]` for downstream inspection.

```python
res = la.tl.compareLARISCounts(
    adata,
    lr_df,
    conditionKey="Sample_type",
    referenceCondition="Healthy",
    sampleKey="sample",
    subjectKey="Mouse_ID",
    groupby="Tier1",
    use_rep_spatial="spatial",
    level="both",
    estimand="both",
    returnEffectiveCounts=True,
)

lr_u, tr_u = res.total    # Total rate (U): includes composition shifts
lr_m, tr_m = res.matched  # Niche-matched rate (M): controls spatial niche composition
```

```text
Total (U):   LR 776 tested -> 150 calls at FDR < 0.05 (68 up, 82 down)
             Triples 23,403 tested -> 3,326 calls (870 up, 2,456 down)
Matched (M): LR 776 tested -> 229 calls at FDR < 0.05 (62 up, 167 down)
             Triples 13,136 tested -> 2,168 calls (300 up, 1,868 down)
```

On this 900k-cell cohort, the full `estimand="both", level="both"` run
completed in about 5.5 minutes on 4 threads.

## 3. Volcano plots for `U` and `M`

`la.pl.plotCompareLARIS` draws side-by-side volcanoes from either table.
Pass `effect_col="log2fc_shrunk"` so the x-axis uses the empirical-Bayes
shrunk log2 fold change from `compareLARISCounts`:

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7))
la.pl.plotCompareLARIS(
    lr_u,
    effect_col="log2fc_shrunk",
    condition_labels=("Healthy", "DSS9"),
    n_labels=8,
    title="Total rate (U): DSS9 vs Healthy",
    ylim=(-0.08, 2.15),
    ax=axes[0],
)
la.pl.plotCompareLARIS(
    lr_m,
    effect_col="log2fc_shrunk",
    condition_labels=("Healthy", "DSS9"),
    n_labels=8,
    title="Niche-matched rate (M): DSS9 vs Healthy",
    ylim=(-0.08, 2.52),
    ax=axes[1],
)
```

![volcanoes U and M](images/tut09_volcano_u_m.png)

Inspect the leading LR pairs in each table alongside `pvalue_unmoderated`
(the unmoderated QL F-test on each row's own residual dispersion, reported
so you can verify that top hits do not depend solely on empirical-Bayes
shrinkage):

```python
cols = ["interaction_name", "log2fc_shrunk", "pvalue", "pvalue_unmoderated", "pvalue_fdr"]
lr_u[lr_u["pvalue_fdr"] < 0.05].nsmallest(6, "pvalue")[cols]
```

```text
interaction_name  log2fc_shrunk    pvalue  pvalue_unmoderated  pvalue_fdr
     Il1b::Il1r1         5.5867  4.72e-05            9.23e-04      0.0224
    Il1b::Il1rap         4.7649  7.20e-05            1.15e-03      0.0224
  Il12b::Il12rb1         2.2931  9.12e-05            1.27e-03      0.0224
    Cxcl5::Ackr1         3.5067  1.76e-04            2.41e-03      0.0224
    Cxcl1::Cxcr2         3.5418  2.26e-04            2.97e-03      0.0224
   Col4a6::Itga1        -2.0711  2.78e-04            1.64e-03      0.0224
```

```python
lr_m[lr_m["pvalue_fdr"] < 0.05].nsmallest(6, "pvalue")[cols]
```

```text
interaction_name  log2fc_shrunk    pvalue  pvalue_unmoderated  pvalue_fdr
    Cxcl5::Ackr1         3.6021  2.63e-05            6.38e-04      0.0113
     Il1b::Il1r1         4.2071  3.83e-05            9.05e-04      0.0113
    Cxcl2::Cxcr2         3.2300  6.05e-05            1.15e-03      0.0113
  Col4a5::Itga11        -1.7315  6.47e-05            4.58e-04      0.0113
    Cxcl1::Cxcr2         3.2495  8.70e-05            1.64e-03      0.0113
      Cd86::Cd28        -1.6547  9.51e-05            7.11e-04      0.0113
```

## 4. Comparing the total (`U`) and niche-matched (`M`) results

At adjusted P < 0.05, 125 of the 776 LR pairs crossed the threshold in
both analyses, 25 in `U` alone and 104 in `M` alone; 522 crossed it in
neither. `U` uses the tissue-wide rate; `M` standardises rates over shared
neighbourhood strata. Comparing the two estimates shows how the result
changes with this standardisation. No test of `U` minus `M` is made here,
and a difference in call status alone cannot establish a difference in
effect size or identify its cause.

- **Called in both (125 pairs, all 125 with the same sign):** among them
  inflammatory pairs higher in DSS9 (`Il1b::Il1r1`, `Cxcl1::Cxcr2`,
  `Cxcl5::Ackr1`) and epithelial and basement-membrane pairs lower
  (`Il15::Il15ra`, `Col4a6::Itga1`).
- **Called in `U` only (25 pairs; 20 higher in DSS9, 5 lower; 24 with the
  same sign in `M`):** for example `C3::Itgam` (`U = +2.82`, FDR `0.022`;
  `M = +1.30`, FDR `0.065`) and `Il2::Il2rb` (`U = +2.02`, FDR `0.022`;
  `M = +1.05`, FDR `0.099`).
- **Called in `M` only (104 pairs; 14 higher in DSS9, 90 lower; 102 with
  the same sign in `U`):** for example `Cd86::Cd28` (`U = -0.57`, FDR
  `0.527`; `M = -1.65`, FDR `0.011`), `Icosl::Cd28` (`U = -0.29`, FDR
  `0.759`; `M = -1.50`, FDR `0.016`) and `Icam1::Itgax` (`U = +0.04`, FDR
  `0.956`; `M = -1.50`, FDR `0.018`).

![U vs M scatter](images/tut09_u_vs_m_scatter.png)

Always verify key calls at the individual-animal level using the stored
`effective_counts` (`N_eff / E_eff` for `U`, `M_hat` for `M`):

```python
ec_u = lr_u.attrs["effective_counts"]   # keys: N_eff, E_eff, d, subjects, row_keys
ec_m = lr_m.attrs["effective_counts"]   # keys: M_hat, N_eff, E_eff, strata, subjects, row_keys
```

![per-mouse effective rates](images/tut09_per_mouse_rates.png)

For `Icam1::Itgax` (right panel), the 3 Healthy and 6 DSS9 animals overlap
completely in total tissue (`U`), yet all 6 DSS9 mice sit cleanly below all
3 Healthy mice once spatial niches are matched (`M`).

## 5. Cell-type-resolved triples and combined `U + M` calls

`tr_u` and `tr_m` carry the same QL-NB statistics per `(sender, receiver,
interaction_name)` triple so you can localize any LR hit to specific
sender-receiver pairs:

```python
tr_m.query("interaction_name == 'Icam1::Itgax' and pvalue_fdr < 0.05").nsmallest(5, "pvalue")[
    ["sender", "receiver", "log2fc_shrunk", "pvalue", "pvalue_fdr"]
]
```

```text
             sender             receiver  log2fc_shrunk    pvalue  pvalue_fdr
         Fibroblast               Immune        -2.6277  5.37e-04      0.0143
             Immune               Immune        -2.2225  6.11e-04      0.0147
         Fibroblast  Smooth Muscle Cells        -1.8294  1.97e-03      0.0236
             Immune           Fibroblast        -1.6811  2.27e-03      0.0252
Smooth Muscle Cells       EntericNervous         2.3459  4.22e-03      0.0340
```

When you want a single combined call list across `U` and `M`, pass both
tables to `la.tl.combineComparisons` with `method="bonferroni"` (valid
under arbitrary dependence between `U` and `M` on the same cohort):

```python
combined = la.tl.combineComparisons(
    lr_u, lr_m, method="bonferroni", suffixes=("_u", "_m")
)
sig_comb = combined[combined["pvalue_fdr"] < 0.05]
print(f"{len(sig_comb)} combined calls ({int(sig_comb['concordant'].sum())} concordant)")
```

```text
184 combined calls (182 concordant)
```

## 6. Inspecting diagnostics in `.attrs`

Every returned DataFrame carries full model diagnostics in `.attrs` so you
can audit normalization, effective independence, niche retention, and spatial
tie handling:

```python
print("Normalization:", lr_u.attrs["norm_factors"]["mode"],
      "over", lr_u.attrs["n_panel_nonlr"], "non-LR genes",
      f"(excluded {lr_u.attrs['n_species_excluded']} {lr_u.attrs['species_excluded']} LR DB genes)")
print("Effective independent rows (U / M):",
      round(lr_u.attrs["g_eff"], 2), "/", round(lr_m.attrs["g_eff"], 2),
      f"(graph-only: {lr_u.attrs['g_eff_graph']:.1f})")
print("Median prior df (U / M):",
      round(lr_u.attrs["df_prior_median"], 2), "/", round(lr_m.attrs["df_prior_median"], 2))
print("Niche strata retained in M:",
      int(lr_m.attrs["m_support_summary"]["n_strata_retained"]), "of",
      int(lr_m.attrs["m_support_summary"]["n_strata_total"]))
print("Tied distance-shell spots (whole-shell k-NN):", lr_u.attrs["n_tied_shell_spots"])
```

```text
Normalization: rTMM over 483 non-LR genes (excluded 459 mouse LR DB genes)
Effective independent rows (U / M): 10.8 / 13.89 (graph-only: 166.1)
Median prior df (U / M): 17.13 / 20.13
Niche strata retained in M: 9 of 10
Tied distance-shell spots (whole-shell k-NN): 6
```

Three diagnostics are especially worth checking on a new cohort:

- **`n_panel_nonlr`:** should be large enough for stable `rTMM` factors
  (483 non-LR genes here; `compareLARISCounts` falls back safely and warns
  if very few non-LR genes exist on a tiny targeted panel).
- **`g_eff` (`min(g_eff_graph, g_eff_resid)`):** scales the mixture
  empirical-Bayes prior down automatically when shared ligands/receptors or
  inter-subject co-expression reduce the true number of independent rows
  (here 10.8 and 13.9 effective rows out of 776 tested pairs).
- **`m_support_summary["cell_share_retained_by_subject"]`:** reports what
  fraction of each subject's cells sit in niches shared across conditions
  (here 83.8% to 100% per mouse). If conditions occupy largely disjoint
  histological states (for example, distinct tumor genotypes with minimal
  niche overlap), most strata will be dropped; in that setting `M` is not
  identifiable and `U` (`estimand="total"`) is the right estimand.

## 7. Common design patterns

### A. Paired patients (or batch/sex covariates) without cell-type annotations

When each patient contributes one sample to both conditions, set
`subjectKey="sample"` (so each `(patient, condition)` tissue section is its
own observation unit) and pass `covariates=["patient"]` to fit the paired
block effect (`~ group + patient`). Set `groupby=None` to run completely
without cell-type annotations; for `estimand="both"` without annotations,
provide a joint expression embedding via `use_rep` (such as PIASO GDR,
Harmony, or PCA):

```python
res = la.tl.compareLARISCounts(
    expr,
    lr_df,
    conditionKey="group",
    referenceCondition="control",
    sampleKey="sample",
    subjectKey="sample",          # one observation per (patient, condition)
    covariates=["patient"],       # paired blocking (~ group + patient)
    groupby=None,                 # annotation-free (LR level only)
    estimand="both",              # or "total" to skip needing use_rep
    use_rep="X_gdr",              # used to form expression strata for M
    # layer="counts",             # set if raw integer counts are in a layer
)
lr_total, _ = res.total
lr_matched, _ = res.matched
```

If any patient contributes multiple sections within the *same* condition,
create a combined `"patient_condition"` column and pass that as
`subjectKey` (keeping `covariates=["patient"]`) so replicate sections
within the same `(patient, condition)` are summed into one replicate while
patient remains the blocking factor.

### B. Sub-slide regions or lesions (`regionKey`) with slide blocking

When multiple anatomical regions or clonal lesions sit on the same tissue
slide (for example, CRISPR knockout vs. wild-type tumor lesions on shared
Visium slides, as in Perturb-map `GSE193460`), pass `regionKey` to test
regions as the replicate units and `covariates=["slide"]` to adjust for
within-slide shared effects:

```python
lr_lesion, _ = la.tl.compareLARISCounts(
    adata,
    lr_df,
    conditionKey="genotype",
    referenceCondition="WT",
    sampleKey="slide",            # spatial graph built per slide
    regionKey="lesion",           # each lesion is one replicate unit
    subjectKey="lesion",
    covariates=["slide"],         # within-slide blocking (~ genotype + slide)
    groupby=None,
    estimand="total",
)
```

## 8. When to use `compareLARISCounts` vs. score-level `compareLARIS`

| Situation | Recommended function | Why |
|---|---|---|
| Raw integer UMI / transcript counts available (`.X` or `.layers`) | `la.tl.compareLARISCounts` | Depth handled through count exposures, non-LR `rTMM`, mixture-EB QL-NB testing |
| Paired patients, slide blocking, or batch/sex covariates | `la.tl.compareLARISCounts` | Native GLM `covariates=[...]` and `contrast=...` |
| Comparing total (`U`) and niche-matched (`M`) changes on one scale | `la.tl.compareLARISCounts(..., estimand="both")` | `U` and `M` share one `log2fc_shrunk` count-rate scale |
| Sub-slide lesions or ROIs on shared slides | `la.tl.compareLARISCounts(..., regionKey=...)` | Native `regionKey` support with `regionWeights="full_slide"` or `"restricted"` |
| Only pre-computed `runLARIS` score tables or normalized matrices available | `la.tl.compareLARIS` ([tutorials 02](02_comparelaris_visium_mi.md), [03](03_comparelaris_matched_merfish_gut.md)) | Operates directly on `runLARIS` tables or cell-level LR scores without raw counts |

## Notes

- **Power with few subjects:** with about three subjects per group in
  heterogeneous tissue, power is limited. When six colitis
  animals were split into two groups of three and a two-fold change was
  planted in 20 ligands, both estimands ranked the planted pairs at the
  top, and neither reached FDR 5%. At this sample size, read an empty
  call list as inconclusive, and look at the effect sizes
  (`log2fc_shrunk`) and their ranks.
- **Large between-arm depth differences on sparse, spatially confined
  genes:** the default `divisorMode="adaptive"` tracks local quadratic
  Poisson variance closely across realistic depth ratios, while extreme
  depth imbalance (such as 4x) combined with zero-biological-dispersion
  genes confined to a small fraction of a cell type can still show mild
  inflation. When sequencing depth differs sharply between arms, inspect
  per-subject library sizes alongside `pvalue_unmoderated`.
- **Exact `edgeR` `TMM` / `limma` opt-ins:** `normFactors="TMM"` matches
  `edgeR 4.0.16::calcNormFactors` and `variancePrior="limma"` (or
  `"limma_robust"`) reproduces `limma 3.58.1::squeezeVar`, while the
  defaults (`normFactors="rTMM"`, `variancePrior="mixture"`) are
  recommended for spatial panels with heavy-tailed dispersion and
  shared-gene correlation.
- **Zero-change guarantee on single-sample `runLARIS`:** adding or using
  `compareLARISCounts` does not alter single-sample `runLARIS` workflows
  ([tutorials 01](01_laris_slidetags_tonsil.md), [07](07_significance_and_background.md)).
