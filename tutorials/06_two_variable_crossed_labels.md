# Two-variable analysis: crossed category labels (cell type x region)

A common design has two grouping variables at once, for example cell
type and tissue region, and the question is which interactions change
per condition *within* a region. Two complementary strategies:

1. **Cross the labels**: combine cell type and region into one label
   (e.g. `Immune@Mucosa`) so the sender/receiver axis carries region
   identity through the whole pipeline.
2. **Subset**: restrict to one region and run `compareLARIS` within it.

This tutorial shows strategy 1 on the MERFISH gut atlas ileum
(SPF vs germ-free, `cell_class` x `anatomical_layer`), using PIASO's
`getCrossCategories` to build the crossed labels. All outputs come from
LARIS v0.17.0 runs of the steps shown.

**Data**: the same gut atlas as
[tutorial 03](03_comparelaris_matched_merfish_gut.md)
(Dryad [10.5061/dryad.p5hqbzm0z](https://doi.org/10.5061/dryad.p5hqbzm0z));
`anatomical_layer` holds Mucosa, Submucosa, Muscularis Propria,
Myenteric Plexus and GALT.

## 1. Cross the labels, run per slice

This starts from objects of
[tutorial 03](03_comparelaris_matched_merfish_gut.md): `ileum` (the
ileum cells, log-normalised `X`), `lr_df`, the `condition` and `subject`
maps of section 1, and `picks`, the largest slice of each mouse, of
section 3. Two choices keep the crossed run small: one slice per mouse,
and in each slice only its 200 LR pairs with the highest mean score.
Scores are relative to the LR pairs of the run (the co-localization
factor and the rescaling use them), so a run on all pairs gives other
numbers, and the comparison below covers only the LR pairs among each
slice's 200.

```python
import numpy as np
import pandas as pd
import laris as la
import piaso

results = {}
for s in picks.index:                          # one slice per mouse: its largest
    sub = ileum[ileum.obs["slice_full_name"].astype(str) == s].copy()
    sub.obsm["X_spatial"] = sub.obs[["x [μm]", "y [μm]"]].to_numpy(float)
    sub.obs["class_layer"] = pd.Categorical(piaso.pp.getCrossCategories(
        sub.obs, "cell_class", "anatomical_layer").astype(str))

    lr_data = la.tl.prepareLRInteraction(sub, lr_df,
                                         use_rep_spatial="X_spatial")
    mean = pd.Series(np.asarray(lr_data.X.mean(axis=0)).ravel(),
                     index=lr_data.var_names)
    lr_top = lr_data[:, mean.nlargest(200).index].copy()
    lr_top.obs["class_layer"] = sub.obs["class_layer"].values
    _, res = la.tl.runLARIS(lr_top, data=sub,
                            use_rep="X_spatial",
                            use_rep_spatial="X_spatial",
                            groupby="class_layer",
                            calculate_pvalues=False,
                            specificity_reference="all")
    results[s] = res
    print(f"{s}: {sub.n_obs:,} cells, "
          f"{sub.obs.class_layer.nunique()} crossed groups")
```

```text
20211027_WT_ile_slice_2: 30,307 cells, 31 crossed groups
...
```

Crossing multiplies the group count (here about 30 = 7 cell classes x 5
layers, minus empty combinations), so the triple table grows
accordingly. Keep `calculate_pvalues=False`; the comparison below does
the inference.

## 2. Compare, with region-resolved triples

```python
lr_cmp, triple_cmp = la.tl.compareLARIS(
    results, conditionMap={s: condition[s] for s in results},
    referenceCondition="WT",
    sampleToSubject={s: subject[s] for s in results})

tested = triple_cmp[triple_cmp.pvalue.notna()]
print(f"{lr_cmp.pvalue.notna().sum()} LR pairs with a p-value; "
      f"{len(tested):,} triples with a p-value, "
      f"{tested.pvalue_fdr.notna().sum()} adjusted, "
      f"{(tested.pvalue_fdr < 0.05).sum()} at FDR < 0.05")
```

```text
131 LR pairs with a p-value; 5,171 triples with a p-value, 579 adjusted, 2 at FDR < 0.05
```

As in [tutorial 02](02_comparelaris_visium_mi.md), a triple with a
p-value but no `pvalue_fdr` is a detection-test row that cannot reach a
small enough p-value, left out of the adjustment by the Tarone filter.

The triple table now answers region-resolved questions directly:

```python
triple_cmp[triple_cmp.pvalue.notna()].nsmallest(8, "pvalue")[
    ["sender", "receiver", "interaction_name", "log_diff", "pvalue", "pvalue_fdr"]]
```

```text
                 sender                        receiver interaction_name  log_diff  pvalue  pvalue_fdr
          Immune@Mucosa                   Immune@Mucosa      H2-Eb1::Cd4    4.1216  0.0000      0.0022
          Immune@Mucosa                Immune@Submucosa      H2-Eb1::Cd4    5.0239  0.0001      0.0421
   Smooth Muscle@Mucosa                   Immune@Mucosa      H2-Eb1::Cd4    4.6449  0.0003      0.0518
  Endothelial@Submucosa               Fibroblast@Mucosa     Thy1::Adgre5    4.3905  0.0004      0.0518
Smooth Muscle@Submucosa Interstitial@Muscularis Propria      Wnt2b::Fzd7    3.2973  0.0005      0.0537
          Immune@Mucosa         Smooth Muscle@Submucosa    Tgfb1::Tgfbr2    3.2944  0.0008      0.0771
      Fibroblast@Mucosa                   Immune@Mucosa      H2-Eb1::Cd4    3.7938  0.0010      0.0791
 ENS@Muscularis Propria Interstitial@Muscularis Propria    Tgfb2::Tgfbr2    5.4794  0.0016      0.1151
```

With only 3 vs 3 mice (one slice per mouse), 5,171 crossed triples with
a p-value and 579 of them adjusted, two triples clear FDR < 0.05, both `H2-Eb1::Cd4`: within
mucosal immune cells (FDR 0.002) and from mucosal to submucosal immune
cells (FDR 0.042); read section 3 before interpreting their sign. Just
below the threshold come `H2-Eb1::Cd4` from mucosal smooth muscle to
mucosal immune cells and `Thy1::Adgre5` from submucosal endothelium to
mucosal fibroblasts (both FDR 0.052), `Wnt2b::Fzd7` from submucosal
smooth muscle to interstitial cells of the muscularis propria (0.054)
and `Tgfb1::Tgfbr2` from mucosal immune cells to submucosal smooth
muscle (0.077). A plain cell-class analysis reports a change somewhere;
the crossed labels show in which layer.

```python
tested = triple_cmp[triple_cmp.pvalue.notna()].copy()
tested["label"] = (tested.sender + " -> " + tested.receiver
                   + "\n" + tested.interaction_name)
la.pl.plotCompareLARIS(tested, effect_col="log_diff",
                       pvalue_col="pvalue_fdr", label_col="label",
                       n_labels=6, label_fontsize=6.5,
                       condition_labels=("SPF", "germ-free"),
                       title="Crossed cell type x layer triples, germ-free vs SPF")
```

![volcano](images/tut06_volcano.png)

Because every point is now a (cell type @ layer) pair, the volcano reads
anatomically. Aggregating the nominal `p < 0.01` triples by layer shows
where the germ-free changes concentrate; the rate is shown rather than
raw counts because layer pairs contribute very different numbers of
testable triples:

![layer heatmap](images/tut06_layer_heatmap.png)

Mucosa to Submucosa (8/446, 1.8%), Mucosa to Mucosa (6/373, 1.6%) and
Submucosa to Submucosa (6/598, 1.0%) stand out against GALT (0%). Only
two triples clear FDR < 0.05 at this 3 vs 3 crossed-label resolution, so
treat this nominal `p < 0.01` rate map (34 triples) as an exploratory
guide to where changes concentrate. Take per-LR calls on this cohort
from the matched estimator of
[tutorial 03](03_comparelaris_matched_merfish_gut.md), or from
`compareLARISCounts` when raw counts are available
([tutorial 09](09_comparelaris_counts.md) shows it on another cohort).

The labels are worth plotting on the tissue too, next to the
interaction they localize:

![layers spatial](images/tut06_layers_spatial.png)

## 3. One interaction across layers, and how to read its sign

```python
h2 = triple_cmp.query("interaction_name == 'H2-Eb1::Cd4' and pvalue <= 0.1")
h2.sort_values("pvalue", kind="stable")[["sender", "receiver", "log_diff", "pvalue"]]
```

```text
              sender         receiver  log_diff  pvalue
       Immune@Mucosa    Immune@Mucosa    4.1216  0.0000
       Immune@Mucosa Immune@Submucosa    5.0239  0.0001
Smooth Muscle@Mucosa    Immune@Mucosa    4.6449  0.0003
   Fibroblast@Mucosa    Immune@Mucosa    3.7938  0.0010
    Immune@Submucosa    Immune@Mucosa    3.3856  0.0023
    Immune@Submucosa Immune@Submucosa    2.9432  0.0080
Smooth Muscle@Mucosa Immune@Submucosa    3.4888  0.1000
   Epithelial@Mucosa    Immune@Mucosa   -9.6796  0.1000
   Epithelial@Mucosa Immune@Submucosa   -3.7712  0.1000
```

Rows with an immune, smooth muscle or fibroblast sender are positive
(higher in germ-free mice), and rows with an epithelial sender are
negative. Yet tutorial 03 finds
`H2-Eb1::Cd4` lower in germ-free mice. The expression of the six slices
shows how the two can agree:

- In SPF mice the mucosal epithelium carries most of the H2-Eb1 signal:
  67-76% of its cells express the gene (73% on average over the three
  slices), and 82-85% of all H2-Eb1 expression in a slice (the summed
  log-normalised values of `X`) is epithelial.
- In germ-free mice the epithelium loses it (3-5% of its cells, 4% on
  average), so 46-58% of what remains sits in immune cells.
- A triple's score is weighted by how specific the ligand and the
  receptor are to the sender and the receiver, and H2-Eb1 is far more
  specific to immune cells in germ-free mice. That is one explanation,
  consistent with these numbers, for the immune-sender rows rising
  while the interaction as a whole falls; the comparison does not show
  that it is the only one.

So read a triple-level `log_diff` as a change in where an interaction
is concentrated. For whether it increased or decreased overall, use the
matched estimator of tutorial 03, or a count-based test
(`compareLARISCounts`, shown in tutorial 09 on another cohort). The two epithelial rows show the loss itself (`log_diff` -9.68 and
-3.77): they are detected in every SPF mouse and in no germ-free mouse,
which gives `pvalue = 0.1`, the smallest value a 3 vs 3 detection test
can reach.

## Notes

- **Input**: earlier versions of this page ran on raw counts. The
  score-level functions expect normalised, log-transformed expression
  (the atlas's `X`). With raw counts (and LARIS v0.16.2) 4,252 triples
  were tested and none passed FDR < 0.05.
- PIASO's [spatial tutorials](https://piaso.org/tutorials/spatial-xenium/) cover
  the upstream steps (QC, clustering, annotation, regulon analysis)
  that produce the labels crossed here.
- `getCrossCategories(obs, col1, col2)` is PIASO's helper; without PIASO
  the same labels are one line of pandas:
  `obs["class_layer"] = obs["cell_class"].astype(str) + "@" + obs["anatomical_layer"].astype(str)`.
- Crossing shrinks the cells per group. Groups below
  `n_cells_expressed_threshold` contribute little; consider merging rare
  combinations first.
- Strategy 2 (subset to one region, then `compareLARIS` within it) is
  preferable when only one region is of interest, since it avoids the
  group explosion entirely. When raw counts are available and you want to
  compare multiple sub-slide regions or lesions directly (with optional
  slide blocking), see `la.tl.compareLARISCounts(..., regionKey=..., covariates=["slide"])`
  in [tutorial 09](09_comparelaris_counts.md).
- Deconvolved data: LARIS uses discrete labels, so with per-spot
  proportions use the dominant label per spot; where one cell type
  dominates everywhere, region or cluster labels usually carry more
  contrast.
