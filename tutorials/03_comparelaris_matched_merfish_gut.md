# compareLARIS tutorial: conditions at matched cell states (MERFISH gut atlas)

The **matched estimator**: comparing conditions on the cell-level LR
score matrices, at *matched cell states*, so a condition that merely has
more of some cell type does not masquerade as a signalling change. The
example is the public MERFISH atlas of the murine gut (2.1M cells,
specific-pathogen-free vs germ-free mice), restricted here to the ileum.
All outputs come from LARIS v0.17.0 runs of the steps shown, with the
embedding and the matched comparison on one thread (see Notes).

> **Note (LARIS v0.16+):** When raw integer UMI or transcript counts are
> available, prefer `la.tl.compareLARISCounts`
> ([tutorial 09](09_comparelaris_counts.md)) for count-based differential
> testing with count-level depth handling, native paired/covariate designs,
> and total (`U`) vs spatial-niche matched (`M`) estimands on one `log2fc`
> scale. Use score-level `compareLARIS` below when working from normalized
> cell-level LR scores.

**Data**: An image-based transcriptomics atlas of the murine gut
(Cell Host & Microbe 2026); MERFISH measurements on Dryad,
[doi:10.5061/dryad.p5hqbzm0z](https://doi.org/10.5061/dryad.p5hqbzm0z)
(`cell_by_gene_with_metadata.h5ad`: 2,060,051 cells × 1,815 genes, with
per-cell region, microbiome status, mouse ID, slice ID and spatial
coordinates).

## 1. Per-slice LR scores, kept at cell level

As in the aggregate workflow, run `prepareLRInteraction` per slice, but
keep the returned cell-level objects and concatenate them; each slice's
`runLARIS` table is kept too, for the aggregate estimator of
[section 4](#4-run-both-estimators-and-combine). The atlas's
`X` already holds log-normalised expression (counts scaled to about
2,000 per cell, then `log1p`), which is the input the score-level
functions expect, so it is used as stored; do not pass raw counts
here. The panel is
receptor-focused (68% receptor but only 36% ligand coverage of the
database), which is exactly the targeted-panel regime for
`specificity_reference='all'` in any `runLARIS` calls.

```python
import anndata as ad
import scanpy as sc
import laris as la

try:                                   # optional: PIASO figure styling
    import piaso
    piaso.settings.set_figure_params()
except ImportError:
    pass
```

> Upstream of LARIS, PIASO's
> [spatial tutorials](https://piaso.org/tutorials/spatial-xenium/) cover QC,
> clustering, annotation, RNA regulon analysis and visualization for
> data like this.

```python
import numpy as np
import pandas as pd

atlas = sc.read_h5ad("data/cell_by_gene_with_metadata.h5ad", backed="r")
ileum = atlas[(atlas.obs["region"] == "ile").to_numpy()].to_memory()  # X: log-normalised
ileum.obs["mouse"] = "m" + ileum.obs["dataset_ID"].astype(str)
ileum.obs["cell_class"] = pd.Categorical(ileum.obs["cell_class"].astype(str))
meta = ileum.obs.groupby("slice_full_name", observed=True).agg(
    microbiome=("microbiome", "first"), mouse=("mouse", "first"))
condition = meta["microbiome"].astype(str).to_dict()     # slice -> WT or GF
subject = meta["mouse"].to_dict()                         # slice -> mouse

lr_db = la.datasets.lrDatabase(species="mouse")
panel = set(atlas.var_names)
lr_df = (lr_db[lr_db.ligand.isin(panel) & lr_db.receptor.isin(panel)]
         .drop_duplicates(subset=["ligand", "receptor"]))

parts, results_by_slice = [], {}
for s in meta.index:                                      # the ileum slices
    sub = ileum[ileum.obs["slice_full_name"].astype(str) == s].copy()
    sub.obsm["X_spatial"] = sub.obs[["x [μm]", "y [μm]"]].to_numpy(float)
    part = la.tl.prepareLRInteraction(sub, lr_df,
                                      use_rep_spatial="X_spatial")
    _, results_by_slice[s] = la.tl.runLARIS(              # for section 4
        part, sub, use_rep="X_spatial", use_rep_spatial="X_spatial",
        groupby="cell_class", calculate_pvalues=False,
        specificity_reference="all")
    part.obs = sub.obs[["slice_full_name", "microbiome", "mouse",
                        "cell_class"]].copy()
    part.obsm["X_spatial"] = sub.obsm["X_spatial"]
    parts.append(part)
lr_all = ad.concat(parts, join="inner")
```

## 2. A joint embedding across all slices

The matched estimator reads every mouse at a common set of cell-state
anchors, so it needs one embedding computed over all cells together. The
numbers on this page come from this path: the atlas's log-normalised `X`
as stored, 1,000 variable genes chosen across mice, scaling capped at
10, 30 principal components and Harmony over mice (8 iterations), on one
thread, because the embedding depends slightly on the thread count:

```python
import harmonypy
import numba
from threadpoolctl import threadpool_limits

numba.set_num_threads(1)
with threadpool_limits(1):
    sc.pp.highly_variable_genes(ileum, n_top_genes=1000, batch_key="mouse")
    expr = ileum[:, ileum.var.highly_variable].copy()
    sc.pp.scale(expr, max_value=10)
    sc.tl.pca(expr, n_comps=30, random_state=0)
    ho = harmonypy.run_harmony(expr.obsm["X_pca"], expr.obs, ["mouse"],
                               max_iter_harmony=8, random_state=0)
emb = np.asarray(ho.Z_corr)
emb = emb if emb.shape[0] == expr.n_obs else emb.T  # orientation differs by version
lr_all = lr_all[ileum.obs_names].copy()             # the embedding's cell order
lr_all.obsm["X_joint"] = emb
```

`la.tl.buildJointEmbedding` builds such an embedding in one call:
`method='harmony'` (needs `harmonypy`), `method='gdr'` (PIASO's
marker-guided reduction, needs `piaso` and a cluster column; the natural
choice inside the PIASO ecosystem, typically after `piaso.tl.infog`
normalization), or `method='pca'` (no extra dependency). It normalises
by default, so on this atlas, whose `X` is already log-normalised, pass
`normalize=False`. Its defaults differ from the path above (2,000
variable genes, for one), so its counts can differ slightly from this
page's. On our validations the three methods gave near-identical
comparison results, so this is preference, not correctness.

```python
# the one-call alternative (not used for the numbers on this page)
la.tl.buildJointEmbedding(ileum, batch_key="mouse", method="harmony",
                          normalize=False)          # -> ileum.obsm['X_joint']
# or, PIASO-style:
# la.tl.buildJointEmbedding(ileum, batch_key="mouse", method="gdr",
#                           groupby="cell_class", normalize=False)
```

## 3. Compare at matched states

Same entry point as the aggregate estimator: the AnnData input selects
the matched one. Mice are the subjects; slices of one mouse are pooled
into one profile.

```python
with threadpool_limits(1):
    cmp_, profiles = la.tl.compareLARIS(
        lr_all,
        conditionKey="microbiome", referenceCondition="WT",   # WT = SPF
        sampleKey="slice_full_name", subjectKey="mouse",
        use_rep="X_joint")

tested = cmp_[cmp_.pvalue.notna()]
called = tested[tested.pvalue_fdr < 0.05]
print(f"{len(tested)} LR pairs with a p-value, "
      f"{tested.pvalue_fdr.notna().sum()} adjusted, {len(called)} at "
      f"FDR < 0.05 ({(called.log_diff > 0).sum()} up, "
      f"{(called.log_diff < 0).sum()} down)")
```

```text
869 LR pairs with a p-value, 421 adjusted, 50 at FDR < 0.05 (44 up, 6 down)
```

A missing `pvalue_fdr` marks a row with a p-value that was not adjusted:
as in [tutorial 02](02_comparelaris_visium_mi.md), the detection-test
rows that cannot reach a small enough p-value are left out by the
Tarone filter.

```python
la.pl.plotCompareLARIS(cmp_, condition_labels=("SPF", "germ-free"),
                       title="Ileum: germ-free vs SPF at matched cell states",
                       n_labels=8)
```

![volcano](images/tut03_volcano.png)

The directions agree with what is known of germ-free mice:
adaptive-immune and microbiota-dependent axes
are **down** in germ-free (`H2-Eb1::Cd4`, `Thy1::Adgre5`, `Thy1::Itgax`,
`Thy1::Itgb2`, `Il16::Cd4`, and the bile-acid sensor axis
`Fgf15::Fgfr1`; these are all six decreases), while epithelial and
developmental signalling is **up** (`Fgf1::Fgfr3/4`,
`Tgfb2/3::Acvr1/Tgfbr2`, `Bmp8a/b::Acvr2b`, `Wnt2b/3/5a`, `Egf::Erbb2`).

`profiles` (subjects × LR pairs) is the per-mouse view behind any hit;
always look at it before trusting a call:

```python
profiles["H2-Eb1::Cd4"]        # one standardised value per mouse
```

![per-mouse](images/tut03_per_mouse.png)

And on the tissue, one slice per mouse, its largest. Sections are
placed on their chips independently, so raw coordinates put each panel
at a different offset (here the centroids span 10,360 x 4,914 um); align
them first, then split with three panels per row so SPF fills the top
row and germ-free the bottom:

```python
import piaso
size = lr_all.obs["slice_full_name"].value_counts()
picks = (meta.assign(n_cells=size).sort_values("n_cells", ascending=False)
         .drop_duplicates("mouse"))
picks = pd.concat([picks[picks.microbiome == "WT"],
                   picks[picks.microbiome == "GF"]])
label = {s: ("SPF " if c == "WT" else "GF ") + m
         for s, c, m in zip(picks.index, picks.microbiome, picks.mouse)}
gut = lr_all[lr_all.obs["slice_full_name"].isin(list(label))].copy()
gut.obs["panel"] = pd.Categorical(
    gut.obs["slice_full_name"].astype(str).map(label),
    categories=list(label.values()))
piaso.pp.alignSpatialCoordinates(gut, groupby="panel",
                                 spatial_key="X_spatial",
                                 key_added="X_spatial_aligned")
v = gut[:, "H2-Eb1::Cd4"].X.toarray().ravel()
piaso.pl.plot_embeddings_split(gut, color="H2-Eb1::Cd4",
                               splitby="panel", basis="X_spatial_aligned",
                               ncol=3, vmax=np.quantile(v, 0.995))
```

![spatial split](images/tut03_spatial_split.png)

The mucosal immune foci carrying H2-Eb1::Cd4 are dense in every SPF
mouse and collapse in every germ-free mouse.

`alignSpatialCoordinates` centres each group on its own centroid, which
only changes where panels are drawn, never within-sample geometry
(`with_std=True` additionally equalises apparent section size). Needs
piaso-tools >= 1.2.3.

## 4. Run both estimators and combine

The two estimators answer different questions (the aggregate includes
composition in the effect, while the matched controls it away), and both
can run on this cohort. `combineComparisons` merges them into one
p-value per interaction with a **Bonferroni combination**,
`min(1, 2 * min(p_agg, p_mat))`, which stays valid however the two
p-values depend on each other (they share the data). This has been the
default since v0.16.0; `method="cauchy"` reproduces v0.15.0 results:

```python
lr_cmp, _ = la.tl.compareLARIS(results_by_slice, conditionMap=condition,
                               referenceCondition="WT",
                               sampleToSubject=subject)   # aggregate
tested = lr_cmp[lr_cmp.pvalue.notna()]
print(f"{len(tested)} LR pairs with a p-value, "
      f"{tested.pvalue_fdr.notna().sum()} adjusted, "
      f"{(tested.pvalue_fdr < 0.05).sum()} at FDR < 0.05")

combined = la.tl.combineComparisons(lr_cmp, cmp_,
                                    suffixes=("_agg", "_mat"))
combined[combined.pvalue_fdr < .05].sort_values("pvalue_combined").head(10)[
    ["interaction_name", "log_diff_agg", "log_diff_mat", "pvalue_combined",
     "pvalue_fdr", "concordant"]]
```

```text
167 LR pairs with a p-value, 81 adjusted, 0 at FDR < 0.05
```

```text
interaction_name  log_diff_agg  log_diff_mat  pvalue_combined  pvalue_fdr  concordant
     Fgf1::Fgfr4        0.0098        0.1136           0.0001      0.0109        True
     H2-Eb1::Cd4       -0.2046       -0.3205           0.0001      0.0109        True
     Fgf1::Fgfr3       -0.0034        0.0752           0.0002      0.0109       False
    Tgfb2::Acvr1        0.0904        0.0566           0.0005      0.0159        True
     Thy1::Itgax        0.1006       -0.0615           0.0005      0.0159       False
   Bmp8a::Acvr2b        0.0130        0.0618           0.0006      0.0159        True
     Wnt2b::Fzd8        0.0604        0.1065           0.0007      0.0160        True
   Tgfb2::Tgfbr2        0.1328        0.2673           0.0008      0.0160        True
    Efna4::Epha1        0.0478        0.1476           0.0010      0.0188        True
    Tgfb3::Acvr1        0.7104        0.1029           0.0017      0.0279        True
```

The combination is defined for the 167 interactions that both
estimators test (all 167 of the aggregate's are among the matched
estimator's 869); 28 of them pass combined FDR < 0.05, 24 of the 28
concordant. `concordant` flags whether the two effects agree in sign.
The concordant hits (`H2-Eb1::Cd4`, lower in germ-free mice in both
estimators, the `Tgfb2`/`Tgfb3` axes, `Bmp8a::Acvr2b`, `Wnt2b::Fzd8`)
are the strongest claims. The four discordant rows (`Fgf1::Fgfr3`,
`Thy1::Itgax`, `Thy1::Adgre5`, `Thy1::Itgb2`) pass on the matched
estimator alone: their aggregate p-values are 0.088 to 1, and the
aggregate estimator calls nothing at FDR < 0.05 on this cohort, so the
sign of its effect carries little information there.

## Notes

- **Which estimator, when**: the `compareLARIS` docstring carries the
  full comparison table. Short version: aggregate when you only have
  result tables or need sender-to-receiver claims; matched when
  cell-level data exist, compositions may differ, or n is small and
  power matters.
- **Memory**: the matched estimator streams per subject, so peak memory
  follows the largest mouse, not the cohort; atlas-scale objects are
  fine.
- **Negative controls**: with >=4 subjects in a condition, re-run with a
  within-condition split (2 vs 2 mice relabelled as pseudo-conditions)
  through the same call; it should return almost nothing. This caught
  two earlier designs of this estimator; make it a habit.
- **Threads and reproducibility**: the Harmony embedding of section 2
  depends slightly on the number of threads, so the counts above can
  move by a call or two between machines. The numbers on this page come
  from the embedding and the matched comparison on one thread, as in the
  code above (`threadpool_limits(1)` and `numba.set_num_threads(1)`).
- **Input**: earlier versions of this page passed
  `layers["raw_counts"]` to `prepareLRInteraction`. The score-level
  functions expect normalised, log-transformed expression. In the same
  single-thread setup the raw-count input gave 52 matched calls, 47 of
  them among the 50 above and all 47 with the same sign.
- **Paired donors and covariates:** Score-level `compareLARIS` does not
  fit covariates and rejects a donor contributing samples to both
  conditions. If you have raw integer counts, use
  `la.tl.compareLARISCounts(..., subjectKey="sample", covariates=["patient"])`
  for native paired-donor or batch blocking (see
  [tutorial 09](09_comparelaris_counts.md)).
