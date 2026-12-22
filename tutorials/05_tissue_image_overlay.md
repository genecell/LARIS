# Tissue image overlay on Xenium 5K (H&E, single-cell resolution)

Interaction scores drawn over the tissue image, on a 5,000-plex Xenium
Prime dataset. Two things this covers that a bundled-image platform does
not: a **post-hoc H&E** that must be registered into the assay's
coordinate frame first, and a **large gene panel**, which is where LR
analysis gets interesting (1,154 database pairs are measurable here
against roughly 300 on a standard Xenium panel). All outputs come from
LARIS v0.17.0 runs of the steps shown (run times on 4 threads, on a
shared host).

**Data**: 10x Genomics,
[Xenium Prime 5K FFPE Human Skin](https://www.10xgenomics.com/datasets),
`Xenium_Prime_Human_Skin_FFPE` (human skin melanoma, 112,551 cells,
5,006 genes, Xenium Human 5K Pan Tissue & Pathways Panel). Only five
files are needed, about 1.7 GB in total, rather than the full 7.6 GB
bundle:

```
Xenium_Prime_Human_Skin_FFPE_cell_feature_matrix.h5    44 MB
Xenium_Prime_Human_Skin_FFPE_cells.csv.gz               7 MB
Xenium_Prime_Human_Skin_FFPE_experiment.xenium          2 KB
Xenium_Prime_Human_Skin_FFPE_he_image.ome.tif         1.7 GB
Xenium_Prime_Human_Skin_FFPE_he_imagealignment.csv      1 KB
```

The code below reads them without the common
`Xenium_Prime_Human_Skin_FFPE_` prefix (`cell_feature_matrix.h5`,
`cells.csv.gz`, and so on): remove the prefix, or change the paths.

> For QC, clustering, annotation, regulon analysis and spatial
> visualization of data like this, see PIASO's
> [spatial tutorials](https://piaso.org/tutorials/spatial-xenium/). The
> clustering below is deliberately minimal so the tutorial stays about
> the overlay.

## 1. Load cells and coordinates

```python
import json
import numpy as np
import pandas as pd
import scanpy as sc
import laris as la

D = "data/xenium_5k_skin"
meta = json.load(open(f"{D}/experiment.xenium"))
PIXEL = meta["pixel_size"]                     # microns per image pixel

adata = sc.read_10x_h5(f"{D}/cell_feature_matrix.h5")
adata.var_names_make_unique()
cells = pd.read_csv(f"{D}/cells.csv.gz").set_index("cell_id")
adata.obs = adata.obs.join(cells, how="left")
adata.obsm["X_spatial"] = adata.obs[["x_centroid", "y_centroid"]].to_numpy(float)
print(f"{adata.n_obs:,} cells x {adata.n_vars:,} genes; pixel size {PIXEL} um")
```

```text
112,551 cells x 5,006 genes; pixel size 0.2125 um
```

Cells with fewer than 10 transcripts are dropped. The counts are then
normalised once, to 10,000 per cell, and log-transformed, as in
tutorial 08; the counts stay in
`layers['counts']`. The clusters come from the same values, computed on
a copy so that the clustering's graph stays out of the object LARIS
reads, on one thread (see Notes):

```python
import numba
from threadpoolctl import threadpool_limits

sc.pp.filter_cells(adata, min_counts=10)
adata.layers["counts"] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

work = adata.copy()                                  # for the clustering only
nt = numba.get_num_threads()
numba.set_num_threads(1)
try:
    with threadpool_limits(1):
        sc.pp.pca(work, n_comps=30, random_state=0)
        sc.pp.neighbors(work, random_state=0)
        sc.tl.leiden(work, resolution=0.5, key_added="cluster", flavor="igraph",
                     n_iterations=2, directed=False, random_state=0)
finally:
    numba.set_num_threads(nt)                        # restored even if a step fails
adata.obs["cluster"] = work.obs["cluster"].values
print(f"{adata.obs.cluster.nunique()} clusters, {adata.n_obs:,} cells after QC")
```

```text
12 clusters, 109,709 cells after QC
```

## 2. Run LARIS

The panel is targeted, so use `specificity_reference='all'` (LARIS warns
if you forget and too few database genes are present). `runLARIS` tests
the interactions with its default test
([tutorial 07](07_significance_and_background.md)):

```python
lr_df = la.datasets.lrDatabase(species="human")
lr_df = lr_df[lr_df.ligand.isin(adata.var_names)
              & lr_df.receptor.isin(adata.var_names)]

lr_data = la.tl.prepareLRInteraction(adata, lr_df,
                                     use_rep_spatial="X_spatial")
laris_lr, res = la.tl.runLARIS(lr_data, adata,
                               use_rep="X_spatial",
                               use_rep_spatial="X_spatial",
                               groupby="cluster",
                               specificity_reference="all")
calls = res[res.in_family & (res.p_value_fdr < 0.05)]
print(f"lr_data: {lr_data.n_obs:,} cells x {lr_data.n_vars:,} LR pairs")
print(f"{len(res):,} sender-receiver-LR rows; {len(calls)} at FDR < 0.05 "
      f"({calls.interaction_name.nunique()} distinct LR pairs)")
```

```text
lr_data: 109,709 cells x 1,154 LR pairs
166,176 sender-receiver-LR rows; 53 at FDR < 0.05 (44 distinct LR pairs)
```

```python
res[res.p_value_fdr < 0.05].nlargest(5, "interaction_score")[
    ["sender", "receiver", "interaction_name",
     "interaction_score", "p_value", "p_value_fdr"]]
```

```text
sender receiver interaction_name  interaction_score  p_value  p_value_fdr
     4        4        LCK::CD8A            0.45368  0.00039      0.02392
     5        3    PDGFA::PDGFRA            0.40366  0.00010      0.01941
     3        3       WNT2::FZD1            0.25841  0.00157      0.03294
     3        7      COMP::ITGA3            0.25648  0.00353      0.04676
     8        5     DLL3::NOTCH3            0.21194  0.00039      0.02745
```

`runLARIS` took about 14 seconds, the test included. On this
panel all 5,006 genes are reference genes, so the target is 100 matched
genes per gene and the smallest p-value, for a full set, is
1/101² ≈ 9.8 × 10⁻⁵
([tutorial 07, §6](07_significance_and_background.md#6-the-settings-are-fixed-and-the-floor)).
The 53 calls (98 at FDR < 0.10; 44 distinct LR pairs) fall in 18
sender-receiver pairs; four of these hold 37 of them: 3 → 3 (18 calls),
5 → 3 (11), 3 → 7 (4) and 3 → 11 (4). Of the 53, 33 pair a matrix
ligand (periostin,
laminin γ1, type IV collagens, COMP, thrombospondins 1 and 2, tenascin
C) with an integrin, syndecan-4 or CD47; the others include
`PDGFA::PDGFRA`, `DLL3::NOTCH3`, `WNT2::FZD1` and `THY1` with integrins.
The highest-scoring call, `LCK::CD8A` within cluster 4, comes from a
database entry that lists LCK, a kinase that binds CD8 inside T cells,
in its ligand column: the call says that the pair is specific to
cluster 4, not that one cell signals to another.

Score and test answer different questions. The highest score,
`BMP7::BMPR2` from cluster 0 to cluster 7, is tested but not called: its
receptor ranks only in the top 9% of its matched genes (p = 7.9 × 10⁻³,
adjusted p 0.79). The second, `TNFSF13::TNFRSF17` from cluster 6 to
cluster 10, is not tested: fewer than 1% of its matched gene pairs have
a positive specificity in the two clusters
(`test_status = 'low_support'`).

## 3. Register the post-Xenium H&E

The H&E is imaged after the run, so it sits in its own pixel frame
(rotated about 90 degrees here). 10x ships an affine matrix mapping H&E
pixels to Xenium pixels; applying it makes the image axis-aligned with
the cell coordinates, which is what an extent-based overlay needs. Work
from a pyramid level rather than full resolution.

```python
import tifffile
from scipy import ndimage

M = pd.read_csv(f"{D}/he_imagealignment.csv", header=None).to_numpy(float)
with tifffile.TiffFile(f"{D}/he_image.ome.tif") as tf:
    levels = tf.series[0].levels
    lvl = 4                                    # ~2,237 x 1,167 px
    he = levels[lvl].asarray()
    ds = levels[0].shape[0] / levels[lvl].shape[0]     # 16x downscale

RES = 4.0                                      # microns per output pixel
xy = adata.obsm["X_spatial"]
out_shape = (int(xy[:, 1].max() * 1.02 / RES), int(xy[:, 0].max() * 1.02 / RES))

A = np.linalg.inv(M)                           # Xenium px -> H&E px
k = RES / (PIXEL * ds)
matrix = np.array([[A[1, 1] * k, A[1, 0] * k],
                   [A[0, 1] * k, A[0, 0] * k]])
offset = np.array([A[1, 2] / ds, A[0, 2] / ds])
he_aligned = np.stack([
    ndimage.affine_transform(he[..., ch], matrix, offset=offset,
                             output_shape=out_shape, order=1, cval=255)
    for ch in range(he.shape[-1])], axis=-1).astype(np.uint8)

scale_factor = 1.0 / RES                       # image pixels per micron
print(f"H&E level {lvl} {he.shape} warped into the Xenium frame -> "
      f"{he_aligned.shape} at {RES} um/px, scale_factor {scale_factor}")
```

```text
H&E level 4 (2237, 1167, 3) warped into the Xenium frame -> (1096, 2314, 3) at 4.0 um/px, scale_factor 0.25
```

## 4. Overlay

`img=` takes the registered image and `scale_factor=` its resolution in
image pixels per coordinate unit:

```python
la.pl.plotCCCSpatial(lr_data, "X_spatial", "CXCL12::CXCR4",
                     color_by="score", size=3,      # default 120 hides the H&E
                     img=he_aligned,
                     scale_factor=scale_factor, alpha_img=0.85)
```

![CXCL12 overlay](images/tut05_xenium_cxcl12.png)

The CXCL12::CXCR4 axis concentrates in the dermal and stromal
compartments, with the epidermis largely quiet.

```python
top = res[res.p_value_fdr < 0.05].nlargest(1, "interaction_score").interaction_name.iloc[0]   # LCK::CD8A
la.pl.plotCCCSpatial(lr_data, "X_spatial", top, color_by="score", size=3,
                     img=he_aligned, scale_factor=scale_factor, alpha_img=0.85)
```

![top overlay](images/tut05_xenium_top.png)

The cell-type mode takes the same image arguments, so cluster
highlighting can be read against the histology. It colours the groups
from `lr_data.uns["cluster_colors"]` when that is set, and otherwise from
a default palette whose colours are all different up to 102 groups (up
to v0.17.0 the default repeated colours beyond ten groups, so this page
sets one colour per cluster itself, which also works on earlier
versions):

```python
import scanpy as sc
n = lr_data.obs["cluster"].cat.categories.size
lr_data.uns["cluster_colors"] = sc.pl.palettes.default_20[:n]
la.pl.plotCCCSpatial(lr_data, "X_spatial", top, cell_type="cluster",
                     highlight_all_expressing=True, size=1.5,
                     img=he_aligned, scale_factor=scale_factor, alpha_img=0.85)
```

![celltype overlay](images/tut05_xenium_celltype.png)

## Notes

- **Cluster count and threads.** The minimal clustering of section 1
  (a PCA neighbour graph and Leiden) is not part of LARIS, and its
  result can depend on the number of threads (with the clustering of
  earlier versions of this page, on counts scaled to 100 per cell and
  log-transformed, one thread gave 11 clusters and four gave 13). Here
  one and four threads both gave 12 clusters; the tables
  come from one thread, so set the thread count before clustering if you
  want to reproduce them.
- **Input.** In the earlier v0.17.0 run of this page, LARIS used the
  raw counts and the clustering used counts scaled to 100 per cell and
  log-transformed; with one thread that gave 11 clusters and 28 calls.
  Here both steps use counts scaled to 10,000 per cell and
  log-transformed: 12 clusters and 53 calls. The comparison changes both
  inputs, so it cannot isolate the effect of changing the LARIS input.
- **Bundled images need none of section 3.** For Visium and Visium HD
  read with `scanpy.read_visium`, the image and its scale factors live
  in `uns['spatial']`; `prepareLRInteraction` carries them into
  `lr_data`, and `plotCCCSpatial(..., color_by='score')` draws the
  tissue with no image argument at all. The same is true of images
  stored in a `.cytome` file (cytome 0.2.6 or later).
- **`size=` matters at single-cell resolution.** The default (120) is
  tuned for Slide-seq/Visium spot counts; with 100k+ Xenium cells it
  paints over the histology. Values around 1 to 3 keep the tissue
  readable underneath.
- **Stereo-seq ssDNA and other custom registrations** follow section 4
  directly: supply the registered array and its scale factor.
- `library_id=` selects the tissue in multi-library objects (an
  ambiguous request raises rather than guessing), `alpha_img=` fades the
  image, and `crop=False` keeps the full image extent.
- A missing optional decoder (Pillow, tifffile, imagecodecs) degrades to
  an imageless plot with a warning rather than failing.
