# Cytome usage guide: LARIS end to end on disk

LARIS accepts a [cytome](https://github.com/genecell/cytome) dataset (a
single-file, SQLite-backed format from the PIASO ecosystem) anywhere an
expression AnnData is expected, and for large data the whole pipeline can
stay on disk: scores are computed in blocks and written to an **LR
cytome** rather than materialised in memory. Install with
`pip install laris[cytome]`. All outputs below come from LARIS v0.17.0
runs of the steps shown (tonsil data; the costs in section 6 were
measured with v0.16.1, and `prepareLRInteraction` computes the same
scores in v0.17.0).

## 1. Convert once

```python
import cytome
import laris as la

ds = cytome.from_anndata(adata, output="tonsil.cytome")
ds.close()
```

```text
tonsil.cytome: 60 MB on disk
```

## 2. Prepare LR scores — from the file, to a file

Give `prepareLRInteraction` the path. With a cytome input the return
follows the input (`return_type='auto'`): the scores are streamed to
disk as `tonsil.lr.cytome`, never fully in memory. Only the
ligand/receptor gene subset is ever read from the source file.

```python
lr_df = la.datasets.lrDatabase(species="human")
lr_path = la.tl.prepareLRInteraction("tonsil.cytome", lr_df)
lr_path
```

```text
'tonsil.lr.cytome'
```

The LR cytome reuses the registered RNA modality with the
ligand–receptor pairs as its feature table, and carries a single score
layer (there are no counts to store), so every cytome reader works on it
unchanged:

```python
ds = cytome.open(lr_path)
ds.list_matrices()
```

```text
['RNA_lrscore']
```

Options: `return_type='anndata'` to get an in-memory object from a
cytome source anyway; `output=` to choose the path; `overwrite=True` to
replace an existing file (never silent); `block_size=` to bound peak
memory for the AnnData path too.

## 3. Run LARIS from the files

Both arguments of `runLARIS` accept paths. The default test, the
weaker-partner test ([tutorial 07](07_significance_and_background.md)),
ranks every gene of the data by its specificity to each cell type, so it
needs the whole expression matrix: with a cytome source, `runLARIS`
reads the file into memory for it and says so.

```python
laris_lr, res = la.tl.runLARIS(
    lr_path, data="tonsil.cytome",
    use_rep="X_spatial", use_rep_spatial="X_spatial",
    groupby="cell_type")
```

```text
  - The weaker-partner test scores every gene: the cytome is read into memory (calculate_pvalues=False or test='matched-gene' keep it on disk)
  - Calls (adjusted P < 0.05 within a sender-receiver pair): 249 in 35 of 194 tested pairs
```

`cosg_backend='stream'` asks for the expression to stay on disk, which
this test cannot do, so with the default test it raises an error that
names the two ways to keep the data on disk:

- **Scores only**, `calculate_pvalues=False`. Cell type specificity is
  then computed by streaming the expression from disk in chunks
  (`cosg.run_cosg_cytome`), and no cells × genes matrix is built.
- **The matched-gene test** of v0.15 and v0.16. Its background takes the
  path too: it streams the per-gene statistics in one pass over the file
  and then loads only the genes its tables need (the candidate pool and
  the LR genes), and `runLARIS` streams the specificity.

```python
bg = la.tl.prepareLRBackground("tonsil.cytome", lr_df,
                               use_rep_spatial="X_spatial")
laris_lr, res_mg = la.tl.runLARIS(
    lr_path, data="tonsil.cytome",
    use_rep="X_spatial", use_rep_spatial="X_spatial",
    groupby="cell_type", background=bg)
```

```text
  - cytome stats pass over 25,583 genes (sparse gene blocks, stored dtype)...
  - pool grown 4,000 -> 4,279 genes so every LR gene has matched peers above it
  - side repair: pool 4,279 -> 4,383 genes (k/2 detected peers on each side of every LR gene where the transcriptome has them)
  - candidate pool: 4,383 genes (quantile grid over mean/variance)
  - loading 5,145 table genes (pool + LR) from cytome...
  - diffusing 5,145 genes through the 20-NN kernel graph...
  - building spatial-specificity graph and Gram tables...
  - done: 5,145 genes, support per pair up to 40,000 (floor 2.50e-05); 6 LR gene(s) with a truncated matched set
```

The default test calls 249 interactions at FDR < 0.05 (811 at FDR <
0.10) and the matched-gene test 27 (138); the two tests ask different
questions ([tutorial 07](07_significance_and_background.md#8-the-earlier-tests)).
On 4 threads the default run took 17 seconds and the scores-only run
12; the background took 58 seconds and the matched-gene run 115.

`cosg_backend='memory'` forces the in-memory path; `'auto'` streams for
cytome sources whenever the test allows it, so AnnData users see no
change.

## 4. Read the LR scores back when needed

```python
lr_back = la.pp.readLRCytome(lr_path)
```

```text
readLRCytome -> AnnData (5695, 1985), obsm ['X_pca', 'pca', 'X_spatial', 'spatial', 'X_umap', 'umap']
```

Embeddings come back under both their scanpy (`X_spatial`) and short
(`spatial`) spellings; tissue images stored in the cytome (cytome ≥
0.2.6) arrive in `uns['spatial']`, so `plotCCCSpatial` overlays them with
no extra argument. The plotting functions also accept the LR cytome path
directly as `lr_data=`.

## 5. The guarantee

The cytome path is not an approximation. The LR scores are exactly equal
to the AnnData path's:

```python
lr_mem = la.tl.prepareLRInteraction(adata, lr_df)     # AnnData path
np.array_equal(lr_back.X.toarray(), lr_mem.X.toarray())
```

```text
True
```

So are the results of the default test, which reads the cytome into
memory:

```python
_, res_mem = la.tl.runLARIS(lr_mem, adata, use_rep="X_spatial",
                            use_rep_spatial="X_spatial", groupby="cell_type")
```

Joined on sender, receiver and interaction, the two tables are exactly
equal (missing values in the same places) on `interaction_score`,
`p_value`, `p_value_fdr`, `ligand_rank`, `receptor_rank`, `support`,
`in_family` and `test_status`, for all 389,060 rows; and so are those
of the matched-gene test, with the background built from the
file, when the cell type specificity is computed in memory:

```python
bg_mem = la.tl.prepareLRBackground(adata, lr_df, use_rep_spatial="X_spatial")
_, res_mem_mg = la.tl.runLARIS(lr_mem, adata, use_rep="X_spatial",
                               use_rep_spatial="X_spatial", groupby="cell_type",
                               background=bg_mem)
_, res_cy_mg = la.tl.runLARIS(lr_path, data="tonsil.cytome", use_rep="X_spatial",
                              use_rep_spatial="X_spatial", groupby="cell_type",
                              background=bg, cosg_backend="memory")
```

on `interaction_score`, `p_value`, `p_value_fdr` and `null_support`.

Streamed specificity (scores only, or the matched-gene test with the
default `cosg_backend='auto'`) is computed by `cosg.run_cosg_cytome`,
which accumulates in float32. The scores then agree to float32
precision, and the 200 highest-scoring rows are the same. With the
matched-gene test, 6 of the 389,060 p-values and 13 adjusted p-values
differ, the adjusted ones all above 0.65, and the calls at FDR < 0.05
and < 0.10 are identical. The maximum absolute differences were
approximately 1.23 × 10⁻⁷ for scores (relative 1.99 × 10⁻⁶),
2.5001 × 10⁻⁵ for the six changed p-values and 4.523 × 10⁻⁴ for the 13
changed adjusted p-values.

## 6. What it costs, measured

These costs are those of `prepareLRInteraction` alone, measured with
v0.16.1, which computes the same scores; they do not cover `runLARIS`,
whose default test reads the whole expression matrix into memory
([section 3](#3-run-laris-from-the-files)). Each path was run in its own process, so the peak memory is the process's
own, not whatever was already resident:

```python
# in memory
adata = sc.read_h5ad("adata.h5ad")
lr_data = la.tl.prepareLRInteraction(adata, lr_df, use_rep_spatial="spatial")

# streaming, never holding the full matrix
la.tl.prepareLRInteraction("adata.cytome", lr_df, use_rep_spatial="spatial",
                           return_type="cytome", output="adata_lr.cytome",
                           block_size=512)
```

On this 5,695-cell tonsil the two are close:

```text
h5ad 240.6 MB -> cytome 60.4 MB (conversion 2.0 s)
in memory : 0.78 GB peak, 0.6 s
streaming : 0.55 GB peak, 1.0 s
```

Of that peak RSS, 0.36 GB is Python with scanpy and LARIS imported; the
matrix is small at this size, so use whichever path is convenient. The
difference appears as the data grow. On the Xenium data of the runtime
benchmark (subsets of 5,000 to 500,000 cells, 5,101 genes), measured the
same way:

![paths](images/tut04_paths.png)

| cells | in memory | streaming |
|---|---|---|
| 5,000 | 0.41 GB, 0.2 s | 0.38 GB, 0.4 s |
| 100,000 | 1.11 GB, 2.2 s | 0.57 GB, 6.1 s |
| 500,000 | 3.83 GB, 14.0 s | 1.35 GB, 34.9 s |

The in-memory path holds the expression matrix and all the scores; the
streaming path holds blocks of them, so its peak grows far more slowly
(2.8x lower at 500,000 cells) for about 2.5 times the wall time. That is
why the on-disk path matters at Visium HD, Stereo-seq and atlas scale,
and the file is also 4x smaller on disk.

## Notes

- `laris.pp.readCytome(path, genes=[...])` streams an arbitrary gene
  subset into an AnnData — useful outside the LR workflow too.
- `laris.pp.readCytome(path)` without `genes` reads the whole file, with
  genes named as on every LARIS path on a cytome (`gene_name_column='auto'`:
  the `symbol` column, gaps filled from `gene_id`). For this tonsil file
  those are the original symbols, and the 10x Ensembl ids are in
  `var['gene_id']`. Until v0.16.1 a whole-file read returned the Ensembl
  ids, so `prepareLRInteraction` found no pair in it.
- Works across cytome generations: files written before and after the
  cytome 0.3.0 layer-naming change (`{modality}_counts` reserved for raw
  integer counts) both resolve automatically; pass `layer=` to override.
- On-disk mode matters most at Visium HD / Stereo-seq / atlas scale; on
  a 5,695-cell tonsil it is simply equivalent (section 6).
