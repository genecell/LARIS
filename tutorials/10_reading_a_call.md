# Reading a call: which cells carry it, and do the two genes share territory?

A call of the cell type test says that a pair is more specific to its
sender and receiver than random pairs of expression-matched genes
([tutorial 07](07_significance_and_background.md)). Before a call goes
into a figure, two more questions are worth asking, and LARIS v0.17.0
answers both without changing the score or the test:

1. **Which cells carry the row's spatial evidence?** `traceLARIS` sorts
   the overlap behind a row's spatial factor by the cells that supplied
   the ligand and the receptor.
2. **Do the two genes share territory, whatever the labels?**
   `spatialAssociation` describes it without cell types, with a z against
   random placement in closed form.

All numbers come from LARIS v0.17.0 runs of the steps shown, on the
Slide-tags tonsil of tutorials 01 and 07 (Zenodo
[10.5281/zenodo.19981287](https://doi.org/10.5281/zenodo.19981287)); the
figures are drawn from the tables shown.

## 1. Four calls

```python
import pandas as pd
import laris as la
import scanpy as sc

adata = sc.read_h5ad("adata_tonsil.h5ad")
lr_df = la.datasets.lrDatabase(species="human")
lr_df = lr_df[lr_df.ligand.isin(adata.var_names)
              & lr_df.receptor.isin(adata.var_names)]
lr_data = la.tl.prepareLRInteraction(adata, lr_df, use_rep_spatial="X_spatial")
_, res = la.tl.runLARIS(lr_data, adata, use_rep="X_spatial",
                        use_rep_spatial="X_spatial", groupby="cell_type",
                        sort_by="p_value")
calls = res[res.in_family & (res.p_value_fdr < 0.05)]       # 249 calls

pick = [("B_naive", "FDC_LZDZ", "FCER2::CR2"), ("FDC_LZDZ", "pDC", "EFNB2::EPHB1"),
        ("B_memory", "MRC", "COL4A3::ITGAV"), ("MRC", "B_memory", "LAMA5::CD44")]
ex = pd.concat([calls[(calls.sender == s) & (calls.receiver == r)
                      & (calls.interaction_name == n)] for s, r, n in pick])
ex[["sender", "receiver", "interaction_name", "interaction_score", "p_value",
    "p_value_fdr", "ligand_rank", "receptor_rank", "family_size", "family_calls"]]
```

```text
  sender receiver interaction_name  interaction_score  p_value  p_value_fdr  ligand_rank  receptor_rank  family_size  family_calls
 B_naive FDC_LZDZ       FCER2::CR2           0.016418 0.000004     0.000778     0.001972       0.001972        200.0           4.0
FDC_LZDZ      pDC     EFNB2::EPHB1           0.038166 0.000035     0.020132     0.001972       0.005917        575.0           1.0
B_memory      MRC    COL4A3::ITGAV           0.002260 0.000035     0.003478     0.005917       0.005917        298.0           3.0
     MRC B_memory      LAMA5::CD44           0.000021 0.005042     0.049066     0.071006       0.069034        399.0          41.0
```

Four of the 249 calls, chosen to differ: CD23 (`FCER2`) from naive B
cells to CD21 (`CR2`) on follicular dendritic cells (FDC), the call at
the top of the table; ephrin-B2 from FDCs to `EPHB1` on plasmacytoid
dendritic cells (pDC), the only call of its sender-receiver pair; type IV
collagen from memory B cells to integrin αv on marginal reticular cells
(MRC); and `LAMA5::CD44` from MRCs to memory B cells, the call whose
weaker partner ranks lowest (tutorial 07, §3).

## 2. What the spatial part of a score is made of

The score of a row (ligand L from sender A, receptor R on receiver B)
multiplies the specificity of L to A and of R to B with a spatial factor:
how much the LR map of `prepareLRInteraction` overlaps the map of the
neighbourhoods that A and B share. At each cell the default LR map
multiplies the smoothed ligand by the smoothed receptor, and sets the
product to zero where neither gene is detected. That overlap is a sum
over pairs of source cells, one supplying L and one supplying R, and
`traceLARIS` divides it by who supplied the expression. It describes one
part of the calculation; it does not divide the final score into
contributions.

- **same cell**: products supplied by one and the same cell, of any type,
  are set aside first;
- **named**: for different types A and B, L from a cell of type A and R
  from another cell of type B;
- **reverse**: L from a cell of type B and R from a cell of type A;
- **other**: every remaining pair of distinct cells: both of type A, both
  of type B, or at least one outside A and B.

When A and B are the same type, two distinct cells of that type count as
named and there is no reverse share (it is missing); a row with one gene
on both sides between two types counts both directions as named.
Wherever the overlap is positive, the defined shares add up to 1.

```python
trace = la.tl.traceLARIS(lr_data, adata, ex, groupby="cell_type",
                         neighbours=True)
trace[["sender", "receiver", "ligand", "receptor", "named_share",
       "reverse_share", "same_cell_share", "other_share"]]
```

```text
  sender receiver ligand receptor  named_share  reverse_share  same_cell_share  other_share
 B_naive FDC_LZDZ  FCER2      CR2        0.150          0.014            0.099        0.737
FDC_LZDZ      pDC  EFNB2    EPHB1        0.157          0.000            0.004        0.839
B_memory      MRC COL4A3    ITGAV        0.198          0.001            0.073        0.728
     MRC B_memory  LAMA5     CD44        0.063          0.005            0.103        0.829
```

![shares](images/tut10_shares.png)

**Left:** the four calls. **Right:** all 249 calls, traced together in
under a second; the reverse box holds the 221 calls between two
different cell types, since the 28 calls within one cell type have no
reverse share:

```python
tr_all = la.tl.traceLARIS(lr_data, adata, calls, groupby="cell_type")
tr_all[["named_share", "reverse_share", "same_cell_share",
        "other_share"]].median()
```

In these four, and in 245 of the 249 calls, the named cells supply less
than half of the overlap. Over the 249 calls the median named share is
0.14, the median same-cell share 0.09 and the median other share 0.73;
the named share is smaller than the other share in 235 of them. That is how the
score is built, not a fault. The spatial factor asks whether L and R,
from any cell, are high where A and B are neighbours, and the direction
from A to B comes from the two genes' specificity. The trace shows how
much of that evidence the named cells supply themselves.

Two more columns give each gene's sources over the whole overlap,
named products included:

```python
trace[["ligand", "receptor", "ligand_from_sender", "receptor_from_receiver",
       "top_ligand_source", "top_receptor_source"]]
```

```text
ligand receptor  ligand_from_sender  receptor_from_receiver top_ligand_source top_receptor_source
 FCER2      CR2               0.793                   0.209           B_naive             B_naive
 EFNB2    EPHB1               0.334                   0.616 B_germinal_center                 pDC
COL4A3    ITGAV               0.315                   0.622           B_naive                 MRC
 LAMA5     CD44               0.293                   0.216           B_naive             B_naive
```

`ligand_from_sender` is the share of the overlap in which L comes from
a cell of the sender type, `receptor_from_receiver` the same for R; both
include products from a single cell. In `FCER2::CR2` the ligand comes
from naive B cells in 79% of the overlap, but the receptor from FDCs in
only 21%, and the largest source of the receptor is naive B cells. The
test ranks `CR2` first among its matched genes in FDCs, while 79% of the
receptor side of the overlap comes from other cells. `COL4A3::ITGAV`, a call from memory B cells,
has naive B cells as the largest source of its ligand; memory B cells
supply the ligand in 32% of the evidence.

How many cells carry the named share, and how much of the overlap comes
from named pairs of directly neighbouring cells:

```python
trace[["ligand", "receptor", "n_effective_senders", "n_effective_receivers",
       "named_share_neighbours", "n_expressing_neighbour_pairs", "remarks"]]
```

```text
ligand receptor  n_effective_senders  n_effective_receivers  named_share_neighbours  n_expressing_neighbour_pairs                   remarks
 FCER2      CR2                 6.49                   4.48                    0.15                            30
 EFNB2    EPHB1                 1.87                   1.71                    0.00                             3 few_senders,few_receivers
COL4A3    ITGAV                14.65                   7.67                    0.19                            90
 LAMA5     CD44                 3.72                  13.42                    0.06                            33          same_cell_larger
```

`n_effective_senders` and `n_effective_receivers` measure how many
cells of the two types carry the named share, as (sum of weights)² /
(sum of squared weights): k equal cells give k, and one dominant cell gives a
value near 1. They are effective numbers, a measure of concentration,
not counts of cells. `named_share_neighbours` is a share of the whole
overlap, like `named_share`: for `FCER2::CR2` 0.145 of the overlap comes
from named pairs of direct neighbours, nearly all of its named share of
0.150. `n_expressing_neighbour_pairs` is a plain count: pairs of
directly neighbouring cells, one of type A holding L and one of type B
holding R.

- `EFNB2::EPHB1` rests on effectively about two cells on each side
  (1.87 and 1.71; `few_senders` and `few_receivers` are set below 2).
  Three adjacent FDC–pDC pairs express the respective genes, but they
  contribute zero to this weighted overlap: the named contribution comes
  from other cell pairs.
- `COL4A3::ITGAV` is carried by effectively about 15 memory B cells and
  8 MRCs, with 90 expressing neighbouring pairs.
- `LAMA5::CD44` gets more of its evidence from cells that hold both genes
  than from the named pair (`same_cell_larger`).

Over the 249 calls, `same_cell_larger` is set on 109, `few_senders` on
63, `few_receivers` on 53, `reverse_larger` on 9 and `no_named_support`
on 2; 115 calls have no remark.

> **A share is not an error rate.** A rare cell type can supply a small
> share even when its expression is specific. Do not use a share as a
> weight, as a filter with a fixed cut-off, or as a second p-value. Use
> the trace to read a call, and to choose what to show.

## 3. The cells, on the tissue

The trace's summaries point at cells, so look at them:

```python
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

xy = adata.obsm["X_spatial"]
ct = adata.obs["cell_type"].astype(str).to_numpy()

def carriers(gene):
    v = adata[:, gene].X
    v = v.toarray().ravel() if sp.issparse(v) else np.asarray(v).ravel()
    return v > 0

fig, axes = plt.subplots(2, 2, figsize=(10, 9.4))
for row, (s, r, n) in enumerate(pick[:2]):
    lig, rec = n.split("::")
    for col, (gene, typ, colour, role) in enumerate(((lig, s, "#0072B2", "sender"),
                                                      (rec, r, "#D55E00", "receiver"))):
        ax, has = axes[row, col], carriers(gene)
        own = has & (ct == typ)
        ax.scatter(*xy.T, s=1.2, color="#E6E6E6", linewidths=0, rasterized=True)
        ax.scatter(*xy[has & ~own].T, s=3, color="#7F7F7F", linewidths=0, rasterized=True,
                   label=f"{gene} in other cells ({(has & ~own).sum():,})")
        ax.scatter(*xy[own].T, s=6, color=colour, linewidths=0, rasterized=True,
                   label=f"{gene} in {typ} ({own.sum():,})")
        ax.set_title(f"{n}: {gene} ({role}, {typ})", fontsize=10)
        ax.set_aspect("equal"); ax.axis("off")
        ax.legend(fontsize=8, frameon=False, loc="lower left", markerscale=3)
fig.tight_layout()
```

![carriers](images/tut10_carriers.png)

- `FCER2` is detected in 256 of the 1,067 naive B cells and in 212 other
  cells.
- `CR2` is detected in 105 of the 111 FDCs and in 2,128 cells of other
  types.
- `EFNB2` sits in 68 of the 111 FDCs, in the follicles.
- `EPHB1` sits in 50 of the 64 pDCs, scattered over the section.

The second pair has few places where the two meet, which the trace's
effective numbers already said.

## 4. Do the two genes share territory?

`spatialAssociation` describes, without cell types, whether the two
genes are high in the same places:

- LARIS centres each gene's expression and compares the two smoothed
  maps symmetrically, removing the products in which both contributions
  came from one cell, so co-expression is not read as spatial
  association.
- The statistic is undefined if either gene has no variation, and
  independent random placement of the two genes has mean zero.
- `spatial_association_z` divides the statistic by its standard
  deviation under that placement model, which has a closed form. It is
  descriptive: real genes can share cell types or anatomy even when
  paired at random, so z alone does not test a biological relationship.
- It works on values per unit of depth without the log; this tonsil's
  `.X` holds log1p values, and the function undoes the log and records
  that it did.

```python
assoc = la.tl.spatialAssociation(adata, lr_df, use_rep_spatial="X_spatial")
assoc.loc[[n for _, _, n in pick],
          ["spatial_association", "spatial_association_z",
           "n_cells_ligand", "n_cells_receptor"]]
```

```text
               spatial_association  spatial_association_z  n_cells_ligand  n_cells_receptor
FCER2::CR2                  0.0242                 8.6780             468              2233
EFNB2::EPHB1               -0.0064                -2.2823             234               213
COL4A3::ITGAV               0.0031                 1.1212             906               583
LAMA5::CD44                -0.0022                -0.7898             228              2554
```

All 1,985 pairs took 3 seconds. Real genes follow cell types and
regions, so randomly paired genes often reach several standard
deviations. Look at what randomly paired genes do on your own tissue,
for example with the 2,000 pairs of tutorial 07 (§5), and summarise the
called LR pairs once each:

```python
import numpy as np
import scipy.sparse as sp

def random_pairs(data, lr_df, n_genes=2000, seed=0):
    nnz = np.asarray((sp.csr_matrix(data.X) != 0).sum(axis=0)).ravel()
    used = set(lr_df.ligand) | set(lr_df.receptor)
    cand = np.array([g for g, n in zip(data.var_names, nnz)
                     if g not in used and n >= 20])
    rng = np.random.default_rng(seed)
    genes = rng.choice(cand, n_genes, replace=False)
    h = n_genes // 2
    return pd.DataFrame({
        "ligand": np.repeat(genes[:h], 2),
        "receptor": np.concatenate([rng.permutation(genes[h:]),
                                    rng.permutation(genes[h:])]),
    }).drop_duplicates()

pairs = random_pairs(adata, lr_df)          # needs at least 2,000 such genes
assoc_random = la.tl.spatialAssociation(adata, pairs, use_rep_spatial="X_spatial")
called_z = assoc.loc[calls.interaction_name.unique(), "spatial_association_z"]
```

Count the tails over the pairs with a finite z: on another tissue the
random pairs need not be 2,000 after duplicates are dropped.

![association](images/tut10_association.png)

| pairs | z > 3 | z < −3 |
|---|---|---|
| 2,000 randomly paired genes | 65 (3.25%) | 42 (2.1%) |
| 1,985 LR pairs | 96 (4.8%) | 41 (2.1%) |
| 176 called LR pairs | 25 (14.2%) | 7 (4.0%) |

Called LR pairs have z above 3 more often than randomly paired genes
(14.2% against 3.25%), and most of them do not; these tail fractions are
descriptive and set no cut-off. The two summaries measure different
properties:

- `FCER2::CR2` has a high positive association (z = 8.7): the B
  follicles hold both genes.
- `EFNB2::EPHB1` has a negative association (z = −2.3) despite its cell
  type call: FDCs and pDCs sit in different places. Neither summary shows
  that a signal passes between them.
- `COL4A3::ITGAV` (1.1) and `LAMA5::CD44` (−0.8) have small values on
  this measure.

Neither method is a check of the other.

The same columns can be added to the first table of `runLARIS` with
`spatial_association=True`; they never change its order or the cell
type analysis.

## 5. The four calls together

```python
tab = ex[["sender", "receiver", "interaction_name", "p_value_fdr"]].reset_index(drop=True)
tab["weaker_rank"] = ex[["ligand_rank", "receptor_rank"]].max(axis=1).to_numpy()
for c in ["named_share", "same_cell_share", "n_effective_senders",
          "n_effective_receivers", "remarks"]:
    tab[c] = trace[c].to_numpy()          # the trace keeps the order of its rows
tab["association_z"] = tab.interaction_name.map(assoc["spatial_association_z"])
tab.round(3)
```

```text
  sender receiver interaction_name  p_value_fdr  weaker_rank  named_share  same_cell_share  n_effective_senders  n_effective_receivers                   remarks  association_z
 B_naive FDC_LZDZ       FCER2::CR2        0.001        0.002        0.150            0.099                6.490                  4.480                                    8.678
FDC_LZDZ      pDC     EFNB2::EPHB1        0.020        0.006        0.157            0.004                1.866                  1.706 few_senders,few_receivers         -2.282
B_memory      MRC    COL4A3::ITGAV        0.003        0.006        0.198            0.073               14.646                  7.670                                    1.121
     MRC B_memory      LAMA5::CD44        0.049        0.071        0.063            0.103                3.720                 13.418          same_cell_larger         -0.790
```

- **`FCER2::CR2`.** Both partners rank first among their matched genes;
  the named share is carried by several cells on each side; and the two
  genes have a high positive association. Most of the receptor's evidence comes from
  cells other than FDCs, naive B cells first, which a figure of this call
  should show.
- **`EFNB2::EPHB1`.** A call whose named share rests on effectively
  about two cells on each side; its three adjacent FDC–pDC pairs that
  express the genes contribute nothing to the weighted overlap. Show the
  cells before showing the call.
- **`COL4A3::ITGAV`.** Carried by many cells, but the largest source of
  the ligand is naive B cells, not the named memory B cells.
- **`LAMA5::CD44`.** Its weaker partner ranks lowest among the calls, and
  cells that hold both genes supply more of its evidence than the named
  pair.

None of this says whether the two proteins bind here: the database
supplies a prior annotation of the pairing, which cannot establish
binding in this tissue. Nor does it say whether one cell type acts on
the other, or how often such a call is wrong. It says what each call
rests on.

## Notes

- **Cost.** `traceLARIS` on all 249 calls took 0.95 seconds, and
  `spatialAssociation` on 1,985 pairs 2.9 seconds (4 threads).
- **Same cells, same settings.** `traceLARIS` checks that the two
  objects describe the same cells, rebuilds the LR map from the settings
  recorded on `lr_data`, and compares it with the stored one before
  reporting. Pass the `groupby` and neighbourhood settings of the
  `runLARIS` call you are reading.
- **Depth.** `spatialAssociation` reads what `.X` holds from all its
  genes. With counts in a layer, pass `counts_layer=`; with a library
  size in `.obs`, `library_size=` adds a depth-adjusted column.
