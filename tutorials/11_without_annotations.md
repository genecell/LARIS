# Without annotations: spatially specific LR maps and their modules

The cell type analysis of LARIS needs labels. When there are none, when
they are not trusted, or before choosing them, LARIS still gives two
label-free views of every ligand-receptor pair, and its cell-level maps
can be grouped into modules. This tutorial walks through them on the
Visium HD 16 µm mouse brain of [tutorial 08](08_modalities.md) (68,616
bins). A last section repeats the module step on the Xenium 5K skin of
[tutorial 05](05_tissue_image_overlay.md) and reads the modules against
its H&E. All numbers come from LARIS v0.17.0 and Emergene 1.0.2 runs of
the steps shown (`pip install emergene==1.0.2` to replicate the modules);
the figures are drawn from the tables shown. The Visium HD object holds
log-normalised values; the Xenium section, like tutorial 05, normalises
the counts to 10,000 per cell and log-transforms them.

**Before you start.** The examples were run in one kernel in the order
10, 05, 11. To start here, import NumPy as `np`, pandas as `pd` and
`scipy.sparse` as `sp`, then copy the `random_pairs` function from
[tutorial 10, section 4](10_reading_a_call.md#4-do-the-two-genes-share-territory)
before running section 2. For the skin overlay of section 5, reuse
`he_aligned` and `scale_factor` from tutorial 05, section 3; to build them
here, use the pixel-size setup of tutorial 05, section 1 and run its
section 3 with `xen` in place of `adata` after loading the skin data.

## 1. The first table: how specific each pair's map is

```python
import laris as la
import scanpy as sc

hd = sc.read_h5ad("hd_16um.h5ad")                  # bins x genes, X_spatial set
lr_df = la.datasets.lrDatabase(species="mouse")
lr_df = lr_df[lr_df.ligand.isin(hd.var_names) & lr_df.receptor.isin(hd.var_names)]
lr_hd = la.tl.prepareLRInteraction(hd, lr_df, use_rep_spatial="X_spatial")
first = la.tl.runLARIS(lr_hd, use_rep="X_spatial", by_celltype=False,
                       n_top_lr=lr_hd.n_vars)      # no labels, no expression data
first.head(10)
```

```text
                  ligand receptor   score  n_cells_expressed  Rank
Npy::Pgr15l          Npy   Pgr15l  0.8179                125     0
Col9a3::Sdc1      Col9a3     Sdc1  0.8098                111     1
Slc17a7::Gria2   Slc17a7    Gria2  0.7857              28795     2
Slc17a7::Gria1   Slc17a7    Gria1  0.7722              25869     3
Col9a3::Itga3     Col9a3    Itga3  0.7686               1164     4
App::Cd74            App     Cd74  0.7620               2744     5
Slc17a7::Grin2b  Slc17a7   Grin2b  0.7571              26994     6
Slc17a7::Grin2a  Slc17a7   Grin2a  0.7559              24003     7
Slc17a7::Grin1   Slc17a7    Grin1  0.7553              27785     8
Penk::Oprk1         Penk    Oprk1  0.7512               1163     9
```

With `by_celltype=False`, `runLARIS` returns the first table alone and
needs no expression object; `n_top_lr=lr_hd.n_vars` keeps every one of
the 2,935 pairs (3 seconds).

**How the table is ordered.** `score` (Δ) measures the spatial
coherence of the pair's mapped product: the cosine of the map with its
neighbourhood aggregate, minus μ = 0.25 times an analytic approximation
of that cosine on a shuffled graph (`first.attrs['laris_label_free_order']`
records the rule). Pairs carried by at least 100 bins come first. The
score is descriptive, not a test, and it can rise with the share of bins
that carry the pair and with the smoothing that built the map.

**The top of the table.** Two pairs carried by little more than 100 bins
lead it: neuropeptide Y to `Pgr15l`, and type IX collagen to
syndecan-1. Next come the glutamatergic pairs of the vesicular
transporter VGLUT1 (`Slc17a7`) with AMPA and NMDA receptor subunits,
each carried by 24,000 to 29,000 bins.

## 2. Do the two genes share territory?

`spatialAssociation`
([tutorial 10](10_reading_a_call.md#4-do-the-two-genes-share-territory))
centres each gene and compares the two smoothed maps symmetrically,
leaving out the products in which both contributions came from one bin;
its z divides the statistic by its standard deviation under independent
random placement of the two genes, and is descriptive:

```python
assoc = la.tl.spatialAssociation(hd, lr_df, use_rep_spatial="X_spatial")
assoc.head(10)[["spatial_association", "spatial_association_z",
                "n_cells_ligand", "n_cells_receptor"]]
```

```text
                 spatial_association  spatial_association_z  n_cells_ligand  n_cells_receptor
Slc17a7::Gria2                 0.083                111.874           23137             21999
Slc17a6::Grm1                  0.069                 92.800            4958              6130
Slc17a7::Grin2a                0.059                 80.011           23137              9069
Aldh1a2::Crabp2                0.058                 78.683             768               245
Slc17a7::Grin2b                0.057                 77.363           23137             14966
Slc17a7::Gria3                 0.053                 71.967           23137              9376
Slc17a6::Grm4                  0.049                 65.483            4958              2803
Slc17a7::Grin1                 0.047                 63.654           23137             17692
Ptgds::Ptgdr                   0.040                 53.585           11332                62
Slc5a7::Chrnb4                 0.038                 50.565             144                52
```

All pairs took 5 seconds (2,907 have a z). As on the tonsil, look at
randomly paired genes of the same tissue, here 2,000 pairs built from
this object with the `random_pairs` helper of
[tutorial 10](10_reading_a_call.md#4-do-the-two-genes-share-territory)
(the construction of
[tutorial 07](07_significance_and_background.md#5-runs-on-altered-data-and-on-random-gene-pairs)):

```python
pairs = random_pairs(hd, lr_df)
assoc_random = la.tl.spatialAssociation(hd, pairs, use_rep_spatial="X_spatial")
```

| pairs | z > 3 | z < −3 |
|---|---|---|
| 2,000 randomly paired genes | 177 (8.85%) | 113 (5.65%) |
| 2,907 LR pairs with a z | 582 (20.0%) | 256 (8.8%) |

Randomly paired genes exceed 3 more often here than on the tonsil
(8.85% against 3.25%). The tail fractions are descriptive and set no
cut-off.

![score against association](images/tut11_score_vs_association.png)

The two label-free views measure different things (Spearman 0.20 over
the 1,374 pairs carried by at least 100 bins, all with a score and a z):

- **`score` describes how spatially coherent a pair's mapped product
  is.** `Npy::Pgr15l` leads the first table, with a small association
  (z = 1.6).
- **The association describes whether the two genes are high in the
  same places.** `Slc17a7::Gria2` is high on both measures (score 0.79,
  z = 112). The glutamate transporter `Slc1a2` with the receptors `Grm1`
  and `Grin1` has a coherent map (score 0.68 and 0.70) and strongly
  negative z (−52 and −43): the two genes are high in different places.
- **Neither measure is a test**, and neither shows signalling; nor does
  the cell type test, which compares a pair's specificity with matched
  genes.

## 3. Modules of LR maps

Pairs whose maps look alike can be grouped. We follow Figure S1B of the
paper for finding modules: Emergene's `identifyGeneModule` runs on the
log1p maps of the first 250 pairs of the first table, all carried by at
least 107 bins, at resolution 1.8. It treats each map as a feature over
the bins, scales each bin across the maps, embeds the 250 maps
(truncated SVD, 30 components) and finds modules by Leiden clustering of
their five-nearest-neighbour graph. Here every module is displayed by
its mean log1p map (Figure S1B scored modules with PIASOscore and showed
four of them), and these means are ordered with the clustering procedure
of Figure S1F (1 − Pearson, average linkage, optimal leaf ordering):

```python
import numba
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform
from threadpoolctl import threadpool_limits
import emergene                                    # pip install emergene==1.0.2

def log_maps(lr_data):
    lr_log = lr_data.copy()
    X = sp.csr_matrix(lr_log.X, dtype=np.float64)
    X.data = np.log1p(X.data)
    lr_log.X = X
    return lr_log

def modules_of(lr_log, pairs, resolution=1.8):
    nt = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        with threadpool_limits(1):                 # the module step depends on the thread count
            mods = emergene.tl.identifyGeneModule(lr_log, pairs, resolution=resolution)
    finally:
        numba.set_num_threads(nt)                  # restored even if the call fails
    return mods["Module"].astype(str)

def module_scores(lr_log, module_of_pair):
    cols = {}
    for m, members in module_of_pair.groupby(module_of_pair).groups.items():
        cols[m] = np.asarray(lr_log[:, list(members)].X.mean(axis=1)).ravel()
    S = pd.DataFrame(cols, index=lr_log.obs_names)
    C = np.corrcoef(S.to_numpy().T)
    D = squareform(np.clip(1.0 - C, 0.0, 2.0), checks=False)
    Z = linkage(D, method="average")
    order = [S.columns[i] for i in leaves_list(optimal_leaf_ordering(Z, D))]
    return S[order]

lr_log = log_maps(lr_hd)
modules = modules_of(lr_log, list(first.index[:250]))
S = module_scores(lr_log, modules)                 # bins x modules
```

![modules](images/tut11_hd_modules.png)

The module step took about 13 seconds (12.9 to 13.8 in three runs) and
found 17 modules of 6 to 24 pairs. Each panel is titled with the
module's two highest-ranked pairs and has its own colour scale (up to
its 99.5th percentile), so compare spatial patterns within a panel, not
intensities between panels. The modules were found without any label;
the anatomical names below are interpretations consistent with their
maps, not annotations:

- **A central domain** (consistent with the thalamus). `Module0`, 24
  pairs: `Slc17a7`, `Slc1a2` and `Slc17a6` to `Grm1`, and `Slc6a11` to
  `Gabra4`, among others.
- **Curved bands and peripheral regions** (consistent with cortex and
  hippocampus). `Module8`: `Slc17a7` and `Slc1a2` with AMPA and NMDA
  subunits; `Module10`: nine of its 12 pairs include `Slc17a7`, three
  with kainate (`Grik`) genes, five with metabotropic (`Grm`) genes and
  one with `Gria4`.
- **GABA pairs.** `Module3`: `Gad1`, `Gad2` and the GABA transporters
  `Slc32a1` and `Slc6a1`, database proxies for GABA, to GABA-A (12
  entries) and GABA-B (6) receptor subunits.
- **A band.** `Module5`: proenkephalin (`Penk`) to opioid receptors,
  with somatostatin and GABA entries.
- **Edges of the section.** `Module6` and `Module7`: osteopontin,
  collagens, fibronectin and vitronectin to integrins; a vascular or
  meningeal origin is an interpretation.
- `Module9`: `App::Cd74`, `Apoe::Trem2` and `Apoe::Tyrobp` among 13
  pairs, genes typical of microglia (again an interpretation).
- **Glutamate transport and metabolism.** Modules 11, 13 and 16: the
  transporters `Slc1a2` and `Slc1a3` and the enzyme glutaminase (`Gls`,
  10 of `Module11`'s 12 pairs), database proxies for glutamate, with
  glutamate receptors.

Modules can share genes, and a database entry can stand for a molecule
by a gene that makes or carries it. A module groups maps that look
alike. It is not a pathway and not a test, and nothing here says that
the pairs in it signal. We do not rank or select modules by Moran's I:
smooth gradients also score high on it (a map of one coordinate scores
near 1), so it does not measure biological importance.

## 4. Labels afterwards

If labels exist, compare them with the modules after the fact. Here the
16 clusters of tutorial 08:

```python
by_cluster = S.groupby(hd.obs["cluster"].astype(str).to_numpy()).mean()
by_cluster = by_cluster.loc[sorted(by_cluster.index, key=int)]   # clusters 0, 1, 2, ...
z = (by_cluster - by_cluster.mean()) / by_cluster.std(ddof=0)   # per module, over clusters
```

![modules by cluster](images/tut11_hd_modules_by_cluster.png)

The cluster where each module's mean is highest, and the next highest:

| module | highest | next |
|---|---|---|
| `Module0` (central domain) | 8, the domain of tutorial 08's calls | 11 |
| `Module8`, `Module10` (`Slc17a7`) | 0 | 9 |
| `Module2`, `Module12` (neurexins, `Cadm3`, `Ptprs` and partners) | 9 | 0 |
| `Module6`, `Module7` (matrix to integrins) | 4 | 15 |
| `Module3`, `Module5` (GABA, `Penk`) | 6 | 11 |
| `Module11` (`Gls`) | 12 | 0 |
| `Module13` (`Slc1a2`) | 12 | 13 |
| `Module16` (`Slc1a3`) | 13 | 12 |

The modules were found without the clusters, which come from expression
and are compared only afterwards: the comparison is descriptive. The
cell type analysis can then test pairs between clusters of interest.

## 5. The same on a single-cell panel, against the H&E

The Xenium 5K skin of tutorial 05, loaded and normalised as in its
section 1 (cells with fewer than 10 transcripts dropped; 10,000 per
cell, then log1p), but without the clustering (109,709 cells, 5,006
genes, 1,154 LR pairs):

```python
D = "data/xenium_5k_skin"                              # the files of tutorial 05
xen = sc.read_10x_h5(f"{D}/cell_feature_matrix.h5")
xen.var_names_make_unique()
cells = pd.read_csv(f"{D}/cells.csv.gz").set_index("cell_id")
xen.obs = xen.obs.join(cells, how="left")
xen.obsm["X_spatial"] = xen.obs[["x_centroid", "y_centroid"]].to_numpy(float)
sc.pp.filter_cells(xen, min_counts=10)                 # 109,709 cells
xen.layers["counts"] = xen.X.copy()
sc.pp.normalize_total(xen, target_sum=1e4)
sc.pp.log1p(xen)

lr_df_human = la.datasets.lrDatabase(species="human")
lr_df_human = lr_df_human[lr_df_human.ligand.isin(xen.var_names)
                          & lr_df_human.receptor.isin(xen.var_names)]
lr_x = la.tl.prepareLRInteraction(xen, lr_df_human, use_rep_spatial="X_spatial")
first_x = la.tl.runLARIS(lr_x, use_rep="X_spatial", by_celltype=False,
                         n_top_lr=lr_x.n_vars)
lr_x_log = log_maps(lr_x)
modules_x = modules_of(lr_x_log, list(first_x.index[:250]))
S_x = module_scores(lr_x_log, modules_x)
first_x.head(8)
```

```text
              ligand receptor   score  n_cells_expressed  Rank
LAMB3::ITGA6   LAMB3    ITGA6  0.7900               5465     0
LAMB3::ITGB4   LAMB3    ITGB4  0.7712               1725     1
LAMA3::ITGB4   LAMA3    ITGB4  0.7561               1292     2
LAMA3::CD44    LAMA3     CD44  0.7472              17870     3
CXCL9::CXCR3   CXCL9    CXCR3  0.7433               8244     4
LAMA3::ITGA6   LAMA3    ITGA6  0.7424               2535     5
COL4A5::CD44  COL4A5     CD44  0.7374               2582     6
LAMC1::CD44    LAMC1     CD44  0.7340              63419     7
```

Fifteen modules of 10 to 32 pairs. Each panel below marks the cells
whose module score is above its 90th percentile (with ties, fewer than
a tenth of the cells) over the registered H&E of tutorial 05 §3
(`he_aligned`, `scale_factor`):

```python
import matplotlib.pyplot as plt

xy = xen.obsm["X_spatial"]
size = modules_x.value_counts()
rank = pd.Series(np.arange(len(first_x)), index=first_x.index)
nrow = int(np.ceil(S_x.shape[1] / 4))
fig, axes = plt.subplots(nrow, 4, figsize=(17.6, 2.6 * nrow))
for ax in axes.ravel():
    ax.axis("off")
for ax, m in zip(axes.ravel(), S_x.columns):
    v = S_x[m].to_numpy()
    keep = v > np.quantile(v, 0.90)                # above the 90th percentile
    ax.imshow(he_aligned)
    ax.scatter(xy[keep, 0] * scale_factor, xy[keep, 1] * scale_factor, s=0.4,
               color="#0072B2", alpha=0.7, linewidths=0, rasterized=True)
    top2 = rank.reindex(modules_x[modules_x == m].index).sort_values().index[:2]
    ax.set_title(f"{m} ({size[m]} pairs)\n" + ", ".join(top2), fontsize=8)
fig.tight_layout()
```

![xenium modules over the H&E](images/tut11_xenium_modules_he.png)

Some modules concentrate along the left edge, compatible with an
epidermal pattern:

- `Module13` (10 pairs), the clearest, with little signal elsewhere:
  `EREG` with `EGFR` and `ERBB2`, among BMP and other entries;
- `Module10` (11 pairs) and `Module7` (16 pairs), with substantial signal
  elsewhere too: `LAMC2` with `ITGA6`, `ITGB4` and `ITGA3`, and `COL4A5`
  with integrins (Module10); `HBEGF` and `TGFA` with `EGFR` and `ERBB2`,
  and `JAG1` with Notch receptors (Module7).

`Module5` (17 pairs) holds the four combinations of `LAMA3` and `LAMB3`
with `ITGA6` and `ITGB4`, genes of laminin-332 and integrin α6β4
(separate gene pairs cannot show the assembled proteins), but its cells
lie mostly in the right part of the section, with a thinner band along
the lower left edge. `Module4` (19 pairs, among them `CXCL9::CXCR3`,
`CXCL10::CXCR3` and `CXCL11::CXCR3`) concentrates along the lower edge
of the central region and on the right. None of this shows active
signalling. The whole Xenium section, with loading and the image, took
about 18 seconds.

## Notes

- **Cost.** On the Visium HD object the first table took 3 seconds, the
  association 5 and the modules 13 (4 threads; the module step on one).
- **Thread count.** Emergene's module step (SVD, neighbour graph, Leiden)
  depends on the number of threads, which is why it runs on one here.
  Two runs of this code gave identical module assignments on both
  tissues (the same digest of the pair-to-module table).
- **Resolution.** A higher `resolution` gives more, smaller modules.
  Choose it before looking at the modules, and report it.
- **The first 250 pairs** follow the first table's order, which puts
  pairs carried by at least 100 bins first. On a tissue with few
  well-carried pairs, check `n_cells_expressed` before choosing how many
  to group.
