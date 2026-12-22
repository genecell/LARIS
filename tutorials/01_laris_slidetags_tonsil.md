# LARIS tutorial: spatial ligand–receptor analysis (Slide-tags human tonsil)

The core LARIS pipeline on the Slide-tags human tonsil dataset: compute
spatially diffused ligand-receptor scores, identify spatially specific
interactions per sender-receiver cell-type pair, test whether each is
more specific to its two cell types than random pairs of
expression-matched genes, and visualize them. All outputs shown come
from LARIS v0.17.0 runs of the steps shown, with its defaults.

**Data**: the annotated tonsil object (`adata_tonsil.h5ad`, 5,695 cells ×
25,583 genes, with `obsm['X_spatial']` and `obs['cell_type']`) is
available from Zenodo record
[10.5281/zenodo.19981287](https://doi.org/10.5281/zenodo.19981287).

LARIS lives in the [PIASO](https://github.com/genecell/PIASO) ecosystem.
PIASO is **not** required — every step below runs with LARIS alone — but
if it is installed, its figure style gives the plots a consistent look:

```python
import scanpy as sc
import laris as la

try:                                   # optional: PIASO figure styling
    import piaso
    piaso.settings.set_figure_params()
except ImportError:
    sc.set_figure_params(dpi=96, dpi_save=150, frameon=False)
```

## 1. Load the data and the LR database

```python
adata = sc.read_h5ad("data/adata_tonsil.h5ad")
lr_df = la.datasets.lrDatabase(species="human")
```

```text
5,695 cells x 25,583 genes; 2,951 database LR pairs
```

The tonsil object carries cell-type and region annotations; both are
used below.

```python
sc.pl.embedding(adata, basis="X_umap", color="cell_type", frameon=False)
sc.pl.embedding(adata, basis="X_umap", color="region_name", frameon=False)
```

![umap cell types](images/tut01_umap_celltype.png)
![umap regions](images/tut01_umap_region.png)

The database is a table of ligand-receptor pairs with pathway
annotation; LARIS only needs `ligand` and `receptor`, and the rest is
carried through for your own filtering.

```python
lr_df[["interaction_name", "ligand", "receptor", "pathway_name"]].head()
```

```text
      interaction_name ligand receptor pathway_name
0  TGFB1_TGFBR1_TGFBR2  TGFB1   TGFBR2         TGFb
1  TGFB1_TGFBR1_TGFBR2  TGFB1   TGFBR1         TGFb
2  TGFB2_TGFBR1_TGFBR2  TGFB2   TGFBR2         TGFb
3  TGFB2_TGFBR1_TGFBR2  TGFB2   TGFBR1         TGFb
4  TGFB3_TGFBR1_TGFBR2  TGFB3   TGFBR2         TGFb
```

```text
2,951 database pairs; 1,985 have both genes measured here
```

## 2. Spatially diffused LR scores

`prepareLRInteraction` diffuses ligand and receptor expression over the
spatial k-NN graph (adaptive kernel bandwidth by default, so coordinate
units do not matter) and multiplies the diffused pair. Only the
ligand/receptor genes are ever diffused, so this is fast and light.

```python
lr_data = la.tl.prepareLRInteraction(adata, lr_df,
                                     use_rep_spatial="X_spatial")
```

```text
lr_data: 5,695 cells x 1,985 LR pairs
```

Unmatched database pairs (genes absent from `var_names`) are dropped
with a warning; pass `unmatched='error'` when using a custom database,
where a missing name is more likely a typo.

## 3. Run LARIS

`runLARIS` scores every (sender, receiver, ligand::receptor) combination
and, by default, **tests** each one with the weaker-partner test: is the
pair more specific to the sender and the receiver than random pairs of
genes with the same detection rate, mean and variance in these data?
Nothing has to be prepared for it:

```python
laris_lr, res = la.tl.runLARIS(
    lr_data, adata,
    use_rep="X_spatial", use_rep_spatial="X_spatial",
    groupby="cell_type", sort_by="p_value")
```

```text
Input data: 5695 cells × 1985 LR pairs
  ✓ Identified 1985 top spatially-specific LR pairs
  - Scaling factor: 0.012984 (based on top 100 scores)
  - Direct-contact rule (min_contact_cells=3): 1 of 105 pairs of cell types (a cell type with itself included) have too few touching cells and score 0
Final results: 389,060 sender-receiver-LR combinations
--- Step 5: the weaker-partner test ---
  - Reference genes: 25,282; matched genes per gene: 506
  - Calls (adjusted P < 0.05 within a sender-receiver pair): 249 in 35 of 194 tested pairs
```

(The printed report is abridged here; `res.attrs['laris_test']` holds
all of it.)

The score of a row is the specificity of the ligand in the sender and of
the receptor in the receiver (COSG) times the co-localization of the
pair's map with the neighbourhoods the two cell types share; pairs of
cell types with fewer than three cells in direct contact score 0. The
defaults (`mu=0.25`, adaptive `sigma`, all three neighbourhood sizes at
20, `min_contact_cells=3`) need no tuning. The spatial specificity of the
first table uses an analytic approximation instead of sampled graphs,
and the test ranks genes without sampling, so the whole run is
deterministic - no seed affects it.

With `sort_by="p_value"` the tested rows come first, ordered by p-value,
ties by score, so the head of the table is the strongest evidence (the
default, `sort_by="interaction_score"`, ranks by score):

```python
res.head(10)[["sender", "receiver", "interaction_name", "interaction_score",
             "p_value", "p_value_fdr", "ligand_rank", "receptor_rank"]]
```

```text
  sender            receiver interaction_name  interaction_score  p_value  p_value_fdr  ligand_rank  receptor_rank
 B_naive            FDC_LZDZ       FCER2::CR2           0.016418 0.000004     0.000778     0.001972       0.001972
FDC_LZDZ                 pDC     EFNB2::EPHB1           0.038166 0.000035     0.020132     0.001972       0.005917
 B_naive                 MRC     FCER2::ITGAV           0.002272 0.000035     0.007353     0.001972       0.005917
B_memory                 MRC    COL4A3::ITGAV           0.002260 0.000035     0.003478     0.005917       0.005917
  plasma        T_double_neg      BMP6::ACVR1           0.002178 0.000035     0.011484     0.003945       0.005917
     MRC                 MRC    COL1A1::ITGAV           0.001226 0.000035     0.019257     0.001972       0.005917
B_memory                 MRC       TNR::ITGAV           0.001097 0.000035     0.003478     0.003945       0.005917
B_memory                 MRC    COL4A4::ITGAV           0.000809 0.000035     0.003478     0.005917       0.005917
     pDC T_follicular_helper     PTPRS::NTRK3           0.000186 0.000035     0.008508     0.001972       0.005917
     MRC                 MRC    COL4A4::ITGAV           0.000019 0.000035     0.019257     0.005917       0.005917
```

CD23 (`FCER2`) from naive B cells to CD21 (`CR2`) on follicular dendritic
cells, germinal-centre biology, heads the table: both genes rank first
among their 506 matched genes in their cell types, which gives the
smallest p-value the test can give, 1/507² ≈ 3.9 × 10⁻⁶. The next rows
tie at (3/507)² ≈ 3.5 × 10⁻⁵, several of them extracellular-matrix
ligands (collagens, tenascin R) to integrin αv (`ITGAV`) on marginal
reticular cells (MRC).

A **call** is a tested interaction with `p_value_fdr < 0.05`, the
Benjamini-Hochberg-adjusted p-value within that sender-receiver pair:
the pair is more specific to its sender and receiver cell types than
random pairs of expression-matched genes. 249 interactions pass, in 35 of the 194 pairs of
cell types in contact, and 811 pass the second tier,
`p_value_fdr < 0.10` (11 pass 0.01). A call concerns the pair jointly:
it does not establish that each partner on its own is more specific than
its matched genes, it does not test whether the two proteins bind (the
pairing comes from the database), and it does not test spatial
arrangement within a cell type.

`ligand_rank` and `receptor_rank` are each gene's specificity rank among
its matched genes, as a fraction (1/507 is first; smaller is more
specific). The larger of the two belongs to the weaker partner and sets
the p-value of a tested row of two different genes with a positive
score: P = (larger rank)², an upper bound on the chance that two genes,
drawn at random and independently from the two matched sets, both rank
at least that high.
`test_status` says what happened to each row (`tested`, `score_zero`,
which is tested with P = 1, `low_support`, `no_contact`,
`no_reference`); rows that are not tested (`in_family` is False) have no
adjusted p-value.

The top *scores* are a different list:

```python
res.nlargest(5, "interaction_score")[
    ["sender", "receiver", "interaction_name", "interaction_score",
     "p_value_fdr", "support", "test_status"]]
```

```text
  sender receiver interaction_name  interaction_score  p_value_fdr  support test_status
     pDC      pDC   SEMA3C::PLXNA4             0.8167          NaN   0.0015 low_support
     pDC      pDC     SEMA3C::NRP1             0.5499          NaN   0.0015 low_support
B_memory   plasma     COL4A3::SDC1             0.4454          NaN   0.0045 low_support
   T_CD8    T_CD8        GZMA::F2R             0.4164          NaN   0.0007 low_support
     pDC    T_CD8      CDH1::KLRG1             0.4016          NaN   0.0064 low_support
```

Score and significance answer different questions. The five strongest
interactions are not tested at all: their `support`, the share of
matched gene pairs with positive specificity in the two cell types, is
below 0.01, so a comparison with matched genes would rest on too few
informative pairs, and the rows are not tested. A high
score says the interaction is strong and specific here; the p-value says
it is more specific than expression-matched gene pairs in the same
sender-receiver context. Sort by whichever question you are asking.
[Tutorial 07](07_significance_and_background.md) covers what the test
asks and how to read it.

## 4. Visualize

### Interaction scores on the tissue

```python
la.pl.plotCCCSpatial(lr_data, "X_spatial", "CCL19::CCR7",
                     color_by="score")
```

![spatial score](images/tut01_spatial_score.png)

CCL19::CCR7 lights up the T-zone niches. When the object carries a
tissue image (the scanpy `uns['spatial']` convention, or a cytome image
store), it is drawn underneath automatically; `img=` and `scale_factor=`
accept an explicit registered image (e.g. Stereo-seq ssDNA).

### Dot plot across sender–receiver pairs

The summary plots show the **calls** by default: rows with
`p_value_fdr < 0.05` and a score above 0.01. Every one of them takes
`threshold=`, and below each is drawn twice, at the calls (`0.05`) and at
the second tier (`0.10`), side by side. Here, the four sender-receiver
pairs with the most second-tier rows and their top three each;
`senders` and `receivers` are paired element-wise:

```python
tier2 = res[(res.p_value_fdr < 0.10) & (res.interaction_score > 0.01)]
pairs = tier2.groupby(["sender", "receiver"]).size().nlargest(4).index
senders = [s for s, r in pairs]
receivers = [r for s, r in pairs]
interactions = (tier2.set_index(["sender", "receiver"]).loc[list(pairs)]
                .groupby(level=[0, 1]).head(3).interaction_name.unique().tolist())

for threshold in (0.05, 0.10):
    la.pl.plotCCCDotPlot(res, senders=senders, receivers=receivers,
                         interactions_to_plot=interactions,
                         threshold=threshold, score_max=0.1)
```

![dotplot](images/tut01_dotplot.png)

Colour is the score, on one scale for both panels (`score_max=`; by
default each plot scales to its own largest score), and size the
p-value. CD8 T cells among themselves (MHC class I, `HLA-B` and `HLA-F`,
to CD8), MRC to CD8 T cells (collagen and laminin to integrin α1,
`ITGA1`) and MRC to memory B cells (thrombospondin to CD47, collagen and
laminin to integrin β1) carry the 9 calls. The second tier adds a
whole column, naive B cells to CD4 T cells (`TGFB1::TGFBR1`,
`COL4A3::CD44`, `CD55::ADGRE5`), which has no call at FDR < 0.05.

### Expressing cells by cell type, on the tissue

The same function's default mode highlights the cells expressing an
interaction, coloured by cell type:

```python
la.pl.plotCCCSpatial(lr_data, "X_spatial", "CCL19::CCR7",
                     cell_type="cell_type", highlight_all_expressing=True)
```

![spatial celltype](images/tut01_spatial_celltype.png)

### Heatmap of the calls

```python
for threshold in (0.05, 0.10):
    la.pl.plotCCCHeatmap(res, n_top=200, threshold=threshold)
```

![heatmap](images/tut01_heatmap.png)

With the default filters on, the heatmap counts the calls per
sender-receiver pair: 79 rows with a score above 0.01, in 26 pairs, at
FDR < 0.05; 174 in 51 pairs at FDR < 0.10. Most of the 249 calls have
smaller scores. `n_top` applies only when both filters are off
([§6](#6-filtering-the-summary-views)).

### Faceted dot plot

One panel per sender, with every interaction to the chosen receivers
that passes the filters (calls on top, the second tier below). The
panels share their rows, so give them height:

```python
for threshold in (0.05, 0.10):
    la.pl.plotCCCDotPlotFacet(res, senders=["MRC", "FDC_LZDZ", "B_memory"],
                              receivers=["T_CD8", "FDC_LZDZ", "mDC"],
                              height_single_panel=8, threshold=threshold)
```

![dotplot facet](images/tut01_dotplot_facet.png)

### Ligand, receptor and interaction in one dot plot

`prepareDotPlotAdata` concatenates the LR scores with the expression
object so ligand expression, receptor expression and the interaction
score appear side by side per cell type:

```python
adata_dot = la.pl.prepareDotPlotAdata(lr_data, adata)
la.pl.plotLRDotPlot(adata_dot,
                    interactions_to_plot=interactions[:6],
                    groupby="cell_type")
```

![LR dotplot](images/tut01_lr_dotplot.png)

### Signalling network around one cell type

`plotCCCNetwork` draws one cell type's neighbourhood, in the direction
you ask for. Filtering on the FDR keeps the picture to interactions that
survived testing. Follicular dendritic cells (`FDC_LZDZ`) have calls in
both directions and show what the second tier adds:

```python
for threshold in (0.05, 0.10):
    la.pl.plotCCCNetwork(
        res, "FDC_LZDZ", data=adata, groupby="cell_type",
        interaction_direction="sending",
        edge_width_scale=15,
        filter_significant=True, p_value_col="p_value_fdr", threshold=threshold,
        filter_by_interaction_score=True, threshold_interaction_score=0.001,
        figsize=(11, 10), label_font_size=12, margins=0.1)
```

![network sending](images/tut01_network_sending.png)

```python
for threshold in (0.05, 0.10):
    la.pl.plotCCCNetwork(
        res, "FDC_LZDZ", data=adata, groupby="cell_type",
        interaction_direction="receiving",          # the other direction
        edge_width_scale=15,
        filter_significant=True, p_value_col="p_value_fdr", threshold=threshold,
        filter_by_interaction_score=True, threshold_interaction_score=0.001,
        figsize=(11, 10), label_font_size=12, margins=0.1)
```

![network receiving](images/tut01_network_receiving.png)

The networks draw the rows that pass the threshold and score above
0.001 (`threshold_interaction_score`). At FDR < 0.05 that is 20 calls
sent by follicular dendritic cells, along four edges:
to follicular helper T cells (`CXCL13::CXCR5`, PD-L1 `CD274::PDCD1`,
`F11R::ITGAL` and integrin β8 ligands), to plasma cells
(`WNT5A::FZD6`), to CD8 T cells (`EFNB2::EPHA4`, laminin and collagen to
integrin α1 and CD44) and to plasmacytoid dendritic cells
(`EFNB2::EPHB1`). They receive 7 along two: CD23 from naive B cells
(`FCER2::CR2`, `FCER2::ITGAM`) and complement C3 from MRC (`C3::CR2`,
`C3::ITGAM` and three more). The second tier adds their own loop
(glutamate receptors, `NRG3::ERBB4`, `LAMC2::ITGB4`, `WNT5A::FZD7` and
more), signals to memory and naive B cells, and signals from
germinal-centre B cells (`SLC1A1::GRIA3`, `BMP7::BMPR1A`) and memory B
cells (`ITGA4::VCAM1`): 59 rows sent and 36 received are drawn. Without
the score filter, follicular dendritic cells have 27 calls sent and 21
received at FDR < 0.05, and 109 and 104 rows at FDR < 0.10.

**`edge_width_scale` almost always needs tuning.** Edge width is the
summed interaction score times this factor, and the sum depends on how
many interactions a cell-type pair has and how strong they are - so a
value that suits one dataset will be too thick or too thin on the next.
Here the heaviest edge is the follicular dendritic cells' own loop at
the second tier, which sums to about 0.53 (at FDR < 0.05 the heaviest is
the edge to follicular helper T cells, 0.18), so the default of 30
draws the received calls as hairlines - the edge from naive B cells at
under 2 points and the one from MRC at under 1:

```python
la.pl.plotCCCNetwork(res, "FDC_LZDZ", data=adata, groupby="cell_type",
                     interaction_direction="receiving")   # default width
```

![network default width](images/tut01_network_wide.png)

A quick way to choose: sum the scores of the rows you plot per edge
(`res.groupby(["sender", "receiver"]).interaction_score.sum()` on the
filtered rows) and take `edge_width_scale ~ 8 / max`, which puts the
heaviest edge at roughly 8 points - 15 here, taken from the second tier
so that both panels share it. Long cell-type names can run together on
the circle; `label_font_size=` and `margins=` (the space around the
circle) fix that, as above.

Which cell type to pick matters too. Germinal-centre B cells have only
2 calls at FDR < 0.05 on this dataset, so their network is nearly empty
at the first tier. If a network looks sparse, check how many rows
survive the filters before adjusting the drawing.

### Cumulative network across all cell types

```python
for threshold in (0.05, 0.10):
    la.pl.plotCCCNetworkCumulative(res, data=adata, groupby="cell_type",
                                   threshold=threshold, label_font_size=12)
```

![cumulative network](images/tut01_network_cumulative.png)

The loops are **self-interactions** - a cell type signalling to itself.
At FDR < 0.05 there are three: CD8 T cells (MHC class I to CD8), memory
B cells (`SEMA7A::PLXNC1`, `TNR::ITGB1` and more) and MRC
(`EFNA5::EPHA3`). The second tier adds naive B cells (`FCER2::CR2`,
`TGFB1::TGFBR2`), follicular dendritic cells and plasmacytoid dendritic
cells. Autocrine and within-cell-type signalling is common, so it is
drawn like any other edge, with the same colour-by-sender and
width-by-score. Pass `include_self_interactions=False` to either network
function for a plot restricted to interactions between different cell
types.

## 5. The LR-score object is ordinary AnnData

`lr_data` has cells as rows and LR pairs as columns, so every scanpy
tool works on it directly. Copy across whatever annotations you want to
group by:

```python
lr_data.obs[["cell_type", "region_name"]] = adata.obs[["cell_type", "region_name"]].values
lr_data.obsm["X_spatial"] = adata.obsm["X_spatial"]
lr_data.obsm["X_umap"] = adata.obsm["X_umap"]

top = laris_lr.sort_values("score", ascending=False).index[:10]
sc.pl.dotplot(lr_data, top, groupby="cell_type",
              standard_scale="var", cmap="Spectral_r")
```

![lr dotplot by cell type](images/tut01_lrscore_dotplot_cell_type.png)

```python
sc.pl.dotplot(lr_data, top, groupby="region_name",
              standard_scale="var", cmap="Spectral_r")
```

![lr dotplot by region](images/tut01_lrscore_dotplot_region_name.png)

The same scores on the tissue and on the UMAP, several pairs at once
(`res` is ordered by p-value, so its first nine distinct names are the
nine most significant interactions):

```python
sc.pl.embedding(lr_data, basis="X_spatial", color=top[:4],
                cmap="magma_r", ncols=4, frameon=False)
```

![spatial top 4](images/tut01_spatial_top4.png)

```python
sc.pl.embedding(lr_data, basis="X_umap",
                color=res["interaction_name"].unique()[:9],
                cmap="magma_r", ncols=3, frameon=False)
```

![umap top 9](images/tut01_umap_top9.png)

### Which interactions mark which region

Because `lr_data` is AnnData, COSG can find marker *interactions* for a
grouping exactly as it finds marker genes:

```python
import cosg
cosg.cosg(lr_data, key_added="cosg", mu=100, expressed_pct=0.15,
          remove_lowly_expressed=True, n_genes_user=100,
          groupby="region_name")

sc.pp.pca(lr_data, n_comps=30)
sc.tl.dendrogram(lr_data, groupby="region_name", use_rep="X_pca")
df = pd.DataFrame(lr_data.uns["cosg"]["names"][:6, ]).T
df = df.reindex(lr_data.uns["dendrogram_region_name"]["categories_ordered"])
markers = {idx: list(row.values) for idx, row in df.iterrows()}

sc.pl.dotplot(lr_data, markers, groupby="region_name", dendrogram=True,
              standard_scale="var", cmap="Spectral_r")
```

![cosg region dotplot](images/tut01_cosg_region_dotplot.png)

The result reads as tonsil anatomy without being told any of it: the
**Light Zone** is marked by `IL21::IL21R`, the follicular-helper-to-B
signal that defines it; the **Dark Zone** by BMP7 receptor axes; the
**Marginal Zone** by `COL4A3::CD44` and `FCER2::CR2`; the
**Paracortex**, the T zone, by `CCL19::CCR7` and `CCL21::CCR7`.

## 6. Filtering the summary views

The summary plots take the same filter arguments, so the same result
table can be shown loosely or strictly. With both filters off, `n_top`
takes the top interactions by score - here the 2,000 strongest, down to
a score of 0.0009, in 192 of the 196 sender-receiver pairs:

```python
la.pl.plotCCCHeatmap(res, cmap="plasma", filter_significant=False,
                     filter_by_interaction_score=False, n_top=2000)
```

![heatmap top](images/tut01_heatmap_top.png)

Filtered on FDR and score, the calls with a score above 0.01 (79 rows
in 26 pairs):

```python
la.pl.plotCCCHeatmap(
    res, cmap="Purples", figsize=(6, 5),
    axis_label_fontsize=16, tick_fontsize=12,
    cbar_label_fontsize=16, cbar_tick_fontsize=12,
    filter_significant=True, p_value_col="p_value_fdr", threshold=0.05,
    filter_by_interaction_score=True, threshold_interaction_score=0.01,
    show_borders=False, cluster=True)
```

![heatmap fdr05](images/tut01_heatmap_fdr05.png)

Relaxing the threshold to the second tier, `threshold=0.10`, admits 174
rows with a score above 0.01, in 51 pairs:

![heatmap fdr10](images/tut01_heatmap_fdr10.png)

### A curated set of interactions

When you already know which interactions to show, pass them explicitly.
`senders` and `receivers` are paired element-wise into the columns, and
`interactions_to_plot` are the rows; every cell of that grid whose row
passes the filters gets a dot. Writing the three lists side by side, one
entry per interaction you have in mind, is the readable way to build
them (a repeated entry is drawn once):

```python
for threshold in (0.05, 0.10):
    la.pl.plotCCCDotPlot(
        res,
        interactions_to_plot=["CCL21::CCR7", "C3::CR2", "FCER2::CR2",
                              "PDCD1LG2::PDCD1", "TNFSF13B::TNFRSF13B",
                              "SEMA7A::PLXNC1", "FCER2::CR2", "COL4A3::CD44"],
        senders=["MRC", "MRC", "B_naive", "macrophage", "NK", "B_memory",
                 "B_naive", "B_memory"],
        receivers=["T_CD4", "FDC_LZDZ", "FDC_LZDZ", "T_follicular_helper",
                   "B_memory", "mDC", "B_naive", "B_memory"],
        bubble_size=500, cmap="YlGn",
        filter_significant=True, p_value_col="p_value_fdr", threshold=threshold,
        filter_by_interaction_score=True, threshold_interaction_score=0.01,
        figsize=(8, 6), show_grid=False, score_max=0.2)
```

![ccc dotplot](images/tut01_ccc_dotplot_nogrid.png)

Three of the first six are calls: complement and CD23 on follicular
dendritic cells (`C3::CR2`, `FCER2::CR2`) and semaphorin 7A to plexin C1
on dendritic cells. T-zone homing (`CCL21::CCR7`, FDR 0.054) and the PD-L2
checkpoint from macrophages to follicular helper T cells
(0.072) appear only at the second tier; from follicular dendritic cells,
PD-L1 and PD-L2 to PD-1 are calls (FDR 0.047; see the network above).
BAFF to TACI from NK cells to memory B cells passes neither tier (FDR
0.56). The last two are second-tier rows: `FCER2::CR2` among naive B
cells (FDR 0.095) and `COL4A3::CD44` among memory B cells (0.073);
`SEMA7A::PLXNC1` among memory B cells, a row-column combination the grid
also covers, is a call (FDR 0.022). With the default filters, an
interaction that is not a call at the chosen threshold simply has no
dot.

`show_grid=True` adds guide lines, which helps when the panel is wide
(here at the second tier):

![ccc dotplot grid](images/tut01_ccc_dotplot_grid.png)

## Notes

- **Multi-section objects**: when several sections are tiled into one
  coordinate system, pass `section_key='<obs column>'` to both
  `prepareLRInteraction` and `runLARIS` — every spatial neighbour graph
  (including the contact graph of the test) is then built within
  sections, so no neighbourhood crosses a tile boundary.
- **Targeted panels** (Xenium, MERFISH): few database genes are present,
  so the cell-type specificity spread over LR genes alone is unstable —
  use `runLARIS(..., specificity_reference='all')`. A warning fires
  automatically below 100 database genes.
- **Reproducing v0.16.2**: pass `spatial_weight=3, abundance_weight=1,
  min_contact_cells=0` to `runLARIS` together with
  `background=la.tl.prepareLRBackground(adata, lr_df,
  use_rep_spatial="X_spatial")`; on this dataset that gives the v0.16.2
  scores and its 8 / 48 / 131 calls. For older versions, install them
  (`pip install laris==<version>`).
- **Tissue image overlay** (H&E / ssDNA): see the
  [overlay tutorial](05_tissue_image_overlay.md).
- **Large data / on-disk workflows**: see the
  [cytome guide](04_cytome_guide.md).
- **Comparing conditions**: start with
  [count-based `compareLARISCounts`](09_comparelaris_counts.md) when raw
  integer UMI or transcript counts are available; see the score-level
  [aggregate](02_comparelaris_visium_mi.md) and
  [matched](03_comparelaris_matched_merfish_gut.md) comparison tutorials
  when working from pre-computed `runLARIS` tables or normalized scores.
