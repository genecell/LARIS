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
`getCrossCategories` to build the crossed labels. All outputs were
produced by exactly this code with LARIS v0.16.1.

**Data**: the same gut atlas as
[tutorial 03](03_comparelaris_matched_merfish_gut.md)
(Dryad [10.5061/dryad.p5hqbzm0z](https://doi.org/10.5061/dryad.p5hqbzm0z));
`anatomical_layer` holds Mucosa, Submucosa, Muscularis Propria,
Myenteric Plexus and GALT.

## 1. Cross the labels, run per slice

```python
import pandas as pd
import laris as la
import piaso

for s in ileum_slices:              # one slice per mouse here
    sub = load_slice(s)             # raw counts + X_spatial, as in tutorial 03
    sub.obs["class_layer"] = piaso.pp.getCrossCategories(
        sub.obs, "cell_class", "anatomical_layer")
    sub.obs["class_layer"] = pd.Categorical(sub.obs["class_layer"])

    lr_data = la.tl.prepareLRInteraction(sub, lr_df,
                                         use_rep_spatial="X_spatial")
    _, res = la.tl.runLARIS(lr_data, data=sub,
                            use_rep="X_spatial",
                            use_rep_spatial="X_spatial",
                            groupby="class_layer",
                            calculate_pvalues=False,
                            specificity_reference="all")
    results[s] = res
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
    results, conditionMap=cond, referenceCondition="WT",
    sampleToSubject=mouse_of)
```

```text
L1 tested 129; triples tested 5,985 (0 at FDR<0.05)
```

The triple table now answers region-resolved questions directly:

```python
triple_cmp[triple_cmp.pvalue.notna()].nsmallest(8, "pvalue")
```

```text
                        sender                      receiver interaction_name  log_diff  pvalue  pvalue_fdr
                 Immune@Mucosa       Smooth Muscle@Submucosa    Tgfb1::Tgfbr2    4.7097  0.0011      0.1636
        ENS@Muscularis Propria Fibroblast@Muscularis Propria    Tgfb2::Tgfbr2    5.6398  0.0014      0.1636
        Interstitial@Submucosa Fibroblast@Muscularis Propria      Wnt9a::Lrp6   -4.3033  0.0016      0.1636
Smooth Muscle@Myenteric Plexus Fibroblast@Muscularis Propria    Tgfb3::Tgfbr2    4.4359  0.0017      0.1636
 Fibroblast@Muscularis Propria          Fibroblast@Submucosa      Wnt2b::Fzd1   -5.5027  0.0018      0.1636
          Fibroblast@Submucosa Fibroblast@Muscularis Propria      Wnt2b::Lrp6   -4.2905  0.0018      0.1636
                 Immune@Mucosa          Fibroblast@Submucosa    Tgfb1::Tgfbr2    3.6603  0.0021      0.1636
             Fibroblast@Mucosa          Epithelial@Submucosa     Bmp4::Acvr2b    4.2198  0.0022      0.1636
```

With only 3 vs 3 mice (one slice per mouse) and 5,985 tested crossed
triples under strict `all_subjects` routing, no single triple clears
FDR < 0.05 (all top hits sit at `pvalue = 0.0011-0.0022`, `FDR = 0.1636`).
Even so, the leading nominal hits localize the germ-free changes
anatomically: `Tgfb1::Tgfbr2` from mucosa immune cells to submucosa
smooth muscle/fibroblasts, `Tgfb2::Tgfbr2` and `Tgfb3::Tgfbr2` in the
muscularis propria and myenteric plexus, and `Wnt2b`/`Wnt9a` shifts at
the submucosa-muscularis interface. A plain cell-class analysis reports
`Tgfb` up somewhere; the crossed labels show where.

```python
la.pl.plotCompareLARIS(triple_cmp, effect_col="log_diff",
                       pvalue_col="pvalue", fdr_threshold=0.01,
                       label_col="label",      # "sender -> receiver\nLR pair"
                       condition_labels=("SPF", "germ-free"),
                       title="Crossed cell type x layer triples (nominal p < 0.01)")
```

![volcano](images/tut06_volcano.png)

Because every point is now a (cell type @ layer) pair, the volcano reads
anatomically. Aggregating the nominal `p < 0.01` triples by layer shows
where the germ-free changes concentrate; the rate is shown rather than
raw counts because layer pairs contribute very different numbers of
testable triples:

![layer heatmap](images/tut06_layer_heatmap.png)

Mucosa to Submucosa (6/447, 1.3%), Myenteric Plexus to Muscularis
Propria (3/371, 0.8%), and Muscularis Propria to Submucosa (3/440, 0.7%)
stand out against GALT and Submucosa-to-Submucosa (0%). Because no
triple clears FDR < 0.05 at this 3 vs 3 crossed-label resolution, treat
this nominal `p < 0.01` rate map as an exploratory guide to where
changes concentrate, and take calibrated per-LR calls from
[tutorial 09 (`compareLARISCounts`)](09_comparelaris_counts.md) or from
[tutorial 03](03_comparelaris_matched_merfish_gut.md).

The labels are worth plotting on the tissue too, next to the
interaction they localize:

![layers spatial](images/tut06_layers_spatial.png)

Reading one interaction across layers works the same way:

```python
triple_cmp.query("interaction_name == 'H2-Eb1::Cd4'").nsmallest(6, "pvalue")
```

```text
           sender                  receiver  log_diff  pvalue
Epithelial@Mucosa             Immune@Mucosa   -8.3262  0.1000
Epithelial@Mucosa          Immune@Submucosa   -2.9406  0.1000
    Immune@Mucosa          Immune@Submucosa    1.7348  0.1385
 Immune@Submucosa             Immune@Mucosa    1.5707  0.1766
Epithelial@Mucosa               Immune@GALT   -6.1447  0.4000
Epithelial@Mucosa Immune@Muscularis Propria   -2.9072  0.4000
```

The strongest negative `H2-Eb1::Cd4` shifts sit in `Epithelial@Mucosa ->
Immune@Mucosa` (`log_diff = -8.33`) and `Epithelial@Mucosa ->
Immune@GALT` (`-6.14`), the compartments where microbiota-driven
antigen presentation lives. (With one slice per mouse and ~30 groups
these per-triple tests are underpowered; the trend is the point of this
readout, while calibrated per-LR calls come from tutorial 03's matched
estimator or tutorial 09's count-based test.)

## Notes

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
