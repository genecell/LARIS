# LARIS across modalities: Slide-tags, Visium HD and Stereo-seq

One pipeline, three spatial technologies at very different resolutions
and scales. Every number and figure below comes from LARIS v0.17.0 runs
of the steps shown (the costs in section 4 on 4 threads).

| | Slide-tags tonsil | Visium HD 16 µm | Stereo-seq |
|---|---|---|---|
| tissue | human tonsil | mouse brain | mouse embryo E16.5 |
| unit | single cell | 16 µm bin | cell bin |
| spots | 5,695 | 68,616 | 121,767 |
| genes | 25,583 | 19,059 | 28,192 |
| groups | 14 cell types | 16 clusters | 25 annotations |
| sender-receiver pairs in contact | 194 | 256 | 391 |
| pairs with a call (FDR < 0.05) | 35 | 34 | 162 |
| interactions, FDR < 0.05 | 249 | 168 | 3,481 |
| interactions, FDR < 0.10 | 811 | 254 | 6,643 |
| distinct LR pairs called (FDR < 0.05) | 176 | 101 | 488 |

![summary](images/tut08_summary.png)

The pipeline does not change between them. What changes is what a
"group" means (annotated cell types, unsupervised clusters of bins, or
anatomical annotations), and LARIS treats all three the same way: it
scores how specific each ligand-receptor pair is to two groups that
share neighbourhoods, and tests whether the pair is more specific to the
two groups than random pairs of expression-matched genes.

## 1. Visium HD (16 µm bins, mouse brain)

Bins are not cells: at 16 µm each bin mixes a small number of cells, so
groups here are spatial domains found by clustering rather than pure cell
types. That is a legitimate use of LARIS, with one caveat covered in
section 3.

```python
import laris as la
import scanpy as sc

adata = sc.read_h5ad("hd_16um.h5ad")          # bins x genes, X_spatial set
lr_df = la.datasets.lrDatabase(species="mouse")
lr_df = lr_df[lr_df.ligand.isin(adata.var_names)
              & lr_df.receptor.isin(adata.var_names)]

lr_data = la.tl.prepareLRInteraction(adata, lr_df, use_rep_spatial="X_spatial")
laris_lr, res = la.tl.runLARIS(lr_data, adata, use_rep="X_spatial",
                               use_rep_spatial="X_spatial",
                               groupby="cluster")
res[res.p_value_fdr < 0.05].nlargest(3, "interaction_score")
```

```text
sender receiver interaction_name  interaction_score  p_value_fdr
     8        8    Slc17a6::Grm1            0.69839      0.01533
    13        8  Slc6a11::Gabra4            0.67456      0.00056
     4        8  Slc6a13::Gabrb2            0.61473      0.02057
```

![visium hd](images/tut08_hd_spatial.png)

The top calls are glutamate and GABA axes converging on cluster 8, the
central domain of this section (the thalamus, by position and by
`Slc17a6`), which receives a third of the 168 calls: `Slc17a6` (VGLUT2,
the glutamate transporter of excitatory neurons) to the metabotropic
glutamate receptor `Grm1` within cluster 8, and GABA transporters to
GABA-A receptor subunits on cluster 8, `Slc6a11` (GAT3, the astrocyte
GABA transporter) from cluster 13 to `Gabra4` and `Slc6a13` (GAT2) from
cluster 4 to `Gabrb2`. `Slc6a11::Gabrd` is called too; the α4 and δ
subunits form the extrasynaptic GABA-A receptors of thalamic neurons.
In this database, as in CellChat's, a neurotransmitter is represented by
the genes that make or carry it. Without any brain biology as input, the
calls place these pairs within cluster 8 and from clusters 4 and 13 to
cluster 8; as everywhere, a call does not show that a signal passed.

## 2. Stereo-seq (cell bins, whole mouse embryo)

The largest object here, and the one where annotations are anatomical
rather than cell-type-level. The file keeps its raw counts in a layer.
Twelve suspected rRNA-like features are excluded before normalising;
their sequence annotations and count patterns motivated this precaution
(section 3 shows how to find them):

```python
adata = sc.read_h5ad("E16.5_E1S1.MOSTA.h5ad")
adata.X = adata.layers["count"].copy()

rrna_like = ["Gm42418", "Cdk8", "Lars2", "Gm26561", "Zc3h7a", "Gphn",
             "Jarid2", "Il31ra", "Camk1d", "Cmss1", "Cd44", "Gm19951"]
adata = adata[:, ~adata.var_names.isin(rrna_like)].copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.obsm["X_spatial"] = adata.obsm["spatial"][:, :2].astype(float)

lr_df = la.datasets.lrDatabase(species="mouse")
lr_df = lr_df[lr_df.ligand.isin(adata.var_names)
              & lr_df.receptor.isin(adata.var_names)]

lr_data = la.tl.prepareLRInteraction(adata, lr_df, use_rep_spatial="X_spatial")
laris_lr, res = la.tl.runLARIS(lr_data, adata, use_rep="X_spatial",
                               use_rep_spatial="X_spatial",
                               groupby="annotation")
res[res.p_value_fdr < 0.05].nlargest(3, "interaction_score")
```

```text
       sender             receiver interaction_name  interaction_score  p_value_fdr
Adrenal gland        Adrenal gland      Dhcr7::Rora            0.42570      0.04945
     Meninges Dorsal root ganglion  Slc6a13::Gabbr2            0.24638      0.03052
     GI tract               Kidney    Col6a4::Itga9            0.23123      0.03098
```

![stereo-seq](images/tut08_mosta_spatial.png)

The three highest-scoring calls are `Dhcr7::Rora` within the adrenal
gland, `Slc6a13::Gabbr2` from the meninges to the dorsal root ganglion
and `Col6a4::Itga9` from the GI tract to the kidney. Database entries
can stand for a molecule by a gene that makes or carries it (`Dhcr7`,
7-dehydrocholesterol reductase, for a sterol that RORα binds; `Slc6a13`,
the GABA transporter GAT2, for GABA), or for a complex by one subunit,
and a call does not show that a signal passed between the domains. The
figure shows the genes of the first two.

Of the 1,826,250 rows, 235,672 enter an adjustment; 3,481 pass FDR <
0.05, in 162 of the 391 sender-receiver pairs in contact. 2,507 of the
calls (72%) have cartilage, cartilage primordium, bone,
connective tissue or meninges as sender or receiver, and 1,590
(46%) are entries the database annotates `ECM-Receptor` with an
integrin receptor. An embryo's anatomical domains differ strongly in
expression, so many genes are specific to one domain, and many pairs of
genes specific to two touching domains pass. A call says exactly that:
the pair is more specific to its two domains than random pairs of
expression-matched genes. It does not say that the two domains signal
to each other. Senders and receivers here are anatomical domains and a
bin mixes cells, so read them as regions, not cell types.

## 3. Reading results from binned data

A few habits matter more at bin resolution than at single-cell
resolution, because a bin mixes cell types and mixed labels blur
cell-type specificity.

**Check for genes counted in nearly every bin.** Do this on the raw
counts, before normalising. A gene with many counts in almost every bin
of every tissue is either very abundant everywhere (haemoglobin in an
embryo, ribosomal proteins, actin) or a mapping artefact:

```python
import numpy as np
import pandas as pd

raw = sc.read_h5ad("E16.5_E1S1.MOSTA.h5ad")
counts = raw.layers["count"]
per_bin = np.asarray(counts.sum(axis=0)).ravel() / raw.n_obs
groups = raw.obs["annotation"].astype(str)
detected = pd.DataFrame(
    {g: np.asarray((counts[(groups == g).values] > 0).mean(axis=0)).ravel()
     for g in groups.unique()}, index=raw.var_names)
suspects = raw.var_names[(per_bin >= 10) & (detected.min(axis=1) >= 0.75)]

total = np.asarray(counts.sum(axis=1)).ravel()
share = lambda g: np.asarray(counts[:, raw.var_names.get_loc(g)].todense()).ravel() / total
ref = share("Gm42418")                       # annotated as a ribosomal RNA element
follows = pd.Series({g: np.corrcoef(share(g), ref)[0, 1] for g in suspects})
```

On this embryo 22 genes have at least 10 counts per bin and are detected
in at least 75% of the bins of every annotation. `follows` separates them
into two groups:

- Twelve, `Gm42418` and eleven genes whose share rises and falls with
  it across bins (correlation 0.40 to 0.80). They are the `rrna_like` genes
  of section 2, suspected ribosomal-RNA-like features. In the mm10
  RepeatMasker annotation, `Gm42418` is itself a ribosomal RNA element,
  and the ten others that could be located carry a fragment of
  ribosomal RNA sequence in the gene body (`Gm26561` could not be
  located; of 14 ordinary genes checked the same way, one carries such
  a fragment), so they may collect ribosomal RNA reads wherever those are
  captured; neither the annotation nor the pattern proves the origin of
  the reads. Together they are 20% of all counts in the file, and from
  8% (heart) to 55% (bone) of a bin's counts.
- The other ten go the other way (-0.08 to -0.28): four haemoglobin
  genes and six housekeeping genes (`Actb`, `Eef1a1`, `Tmsb4x`, `Rpl41`,
  `Rplp1`, `Rpsa`). They are real and stay in.

Two of the twelve, `Cd44` and `Il31ra`, are in the ligand-receptor
database. Broad receptor detection can make the pair map resemble its
ligand map, and large count shares can affect the scale of other genes.
The check is worth running on data that capture some ribosomal RNA.

**Check `pair_breadth`.** It reports the fraction of sender-receiver
combinations in which a pair was called. It is descriptive: a pair
called in many sender-receiver pairs is less specific to any one of
them:

```python
res.loc[res.p_value_fdr < 0.05, ["interaction_name", "pair_breadth"]] \
   .drop_duplicates().nlargest(5, "pair_breadth")
```

On these objects the maxima are 0.027 (Visium HD, `Ptn::Ptprz1`, called
in 7 of 256 pairs) and 0.11 (Stereo-seq, `Col1a2::Itgav`, called in 43
of 391 pairs). No value of `pair_breadth` has an established meaning as
a cut-off; a broadly called pair is worth a look before it goes in a
figure.

**Read the test's report** (`res.attrs['laris_test']`). It gives the
reference genes and the matched genes per gene (18,577 and 372 on the
Visium HD object, 26,737 and 535 on the Stereo-seq one), the LR genes
the test cannot rank because they lie outside the reference genes,
detected in fewer than 3 bins (29 and 24), and the LR genes whose matched
set is truncated because fewer than k/2 reference genes lie on one side
of them in detection and mean, the most abundant or the rarest genes (33
and 14, against 14 on the tonsil). Truncated rows are tested with a
smaller set and so a higher p-value floor.

**Coming from an earlier version.** Interactions at FDR < 0.05:

| object | v0.13.0 | v0.16.2 | v0.17.0 |
|---|---|---|---|
| Slide-tags tonsil | 968 | 48 | 249 |
| Visium HD 16 µm | 683 | 88 | 168 |
| Stereo-seq | – | 313 | 3,481 |

The Stereo-seq v0.13.0 count was made on the uncorrected input (see the
notes below) and is left out. The counts changed for two different
reasons. v0.15.0 changed the adjustment to avoid selecting rows on a
positive observed score: up to v0.14.1 Benjamini-Hochberg
covered the rows with a positive score, while each p-value counted the
pseudo-pairs that score zero, so choosing the tested rows by the
observed score made the adjustment anti-conservative. v0.17.0 changes
the score and the test: the weaker-partner test asks whether a pair is
more specific to its two groups than random pairs of expression-matched
genes, a different question from the matched-gene test of v0.15 and
v0.16, so the counts are not a measure of power
([tutorial 07](07_significance_and_background.md#8-the-earlier-tests)).

## 4. Cost

Measured on 4 threads (`LARIS_NUM_THREADS=4`), on a shared 20-core host
(load average about 3):

| dataset | spots | genes | `prepareLRInteraction` | `runLARIS` (score and test) |
|---|---|---|---|---|
| Slide-tags tonsil | 5,695 | 25,583 | 0.4 s | 16 s |
| Visium HD 16 µm | 68,616 | 19,059 | 3.6 s | 31 s |
| Stereo-seq | 121,767 | 28,192 | 9.8 s | 77 s |

Nothing has to be built beforehand. The test ranks every gene of the
data, so it reads the whole expression matrix (a cytome is read into
memory for it; [tutorial 04](04_cytome_guide.md)), and
`calculate_pvalues=False` skips it when only a ranking is needed. The
matched-gene background of earlier versions is needed only for the
matched-gene test.

## Notes

- Both objects here were clustered rather than annotated by cell type
  (Visium HD) or carry anatomical annotations (Stereo-seq). LARIS does
  not require cell types specifically; it requires a grouping.
- Data: Visium HD mouse brain is the 10x public dataset; Stereo-seq is
  MOSTA E16.5_E1S1 (Chen et al. 2022).
- Earlier versions of this tutorial ran the Stereo-seq section on the raw
  counts with the twelve `rrna_like` genes left in. Its three headline
  calls were then `Cd44` pairs, which reflected the artefact; this
  version replaces them.
- See [tutorial 07](07_significance_and_background.md) for what the
  p-value does and does not claim.
