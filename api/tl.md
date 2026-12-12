# `laris.tl`: Analysis

<!-- Generated from the docstrings by tools/make_api_docs.py; do not edit by hand. -->

LR scores, the matched-gene background and exact P values, cross-condition comparison, decoy controls.

| Function | Summary |
|---|---|
| [`prepareLRInteraction`](#preparelrinteraction) | Calculate ligand-receptor interaction scores using spatial neighborhood information. |
| [`prepareLRBackground`](#preparelrbackground) | Build the matched-gene background for factorized null p-values. |
| [`permuteLRPairs`](#permutelrpairs) | Build a decoy LR database: the calibration control for this test. |
| [`decoyFDR`](#decoyfdr) | Empirical pairing-FDR for each target row, by target-decoy estimation. |
| [`computeDecoyFDR`](#computedecoyfdr) | One-call target-decoy FDR: build the decoy, run it, return q_decoy. |
| [`decoyReport`](#decoyreport) | Dataset-level summary of what the database contributes over chance. |
| [`LRBackground`](#lrbackground) | Product of `prepareLRBackground`; consumed by `runLARIS`. |
| [`runLARIS`](#runlaris) | Identify spatially-specific ligand-receptor interactions using LARIS algorithm. |
| [`compareLARIS`](#comparelaris) | Compare LARIS cell-cell communication results across conditions. |
| [`compareLARISMatched`](#comparelarismatched) | Compare conditions on cell-level LR scores at matched cell states. |
| [`compareLARISCounts`](#comparelariscounts) | Differential ligand-receptor testing on raw spatial counts via QL-NB GLM. |
| [`BothComparisons`](#bothcomparisons) | Result container returned by `compareLARISCounts` for `estimand='both'`. |
| [`combineComparisons`](#combinecomparisons) | Combine two comparison tables into one p-value per interaction. |
| [`buildJointEmbedding`](#buildjointembedding) | Build a joint expression embedding across samples, in `obsm[key_added]`. |
| `readCytome` | Same function as [`la.pp.readCytome`](pp.md#readcytome). |

---

<a id="preparelrinteraction"></a>

### `la.tl.prepareLRInteraction`

```python
la.tl.prepareLRInteraction(
    data,
    lr_df=None,
    number_nearest_neighbors=20,
    use_rep_spatial='X_spatial',
    unmatched='drop',
    sigma='adaptive',
    return_type='auto',
    output=None,
    overwrite=False,
    block_size=None,
    section_key=None,
    mask_unexpressed=True,
)
```

Calculate ligand-receptor interaction scores using spatial neighborhood information.

This function computes diffused ligand-receptor interaction scores by considering
the spatial context of each cell. It uses k-nearest neighbors to create a spatial
neighborhood graph and calculates element-wise multiplication of diffused ligand
and receptor expression levels.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `data` | AnnData, str, Path or cytome.CytomeDataset | Gene expression with spatial coordinates in `.obsm[use_rep_spatial]`: an AnnData, a path to a `.cytome`/`.db` file, or an open cytome dataset. Only the ligand/receptor genes are ever read. |
| `lr_df` | pd.DataFrame | DataFrame containing ligand-receptor pairs with columns 'ligand' and 'receptor'. |
| `number_nearest_neighbors` | int, default=20 | Number of nearest neighbors to consider for spatial diffusion. Matches the tutorial and manuscript settings, and the two neighbourhood sizes in `runLARIS`. Pass 10 for pre-v0.10.0 behaviour. Distance ties on regular lattices are resolved by the distance-pure whole-shell rule (keeping or dropping an entire equidistant ring as one unit so the graph is invariant under all rigid motions `E(d)`): without self, exact hexagonal lattices close rings at `k in {6, 12, 18, 30, 36}` (`k=20` yields 18 neighbours; 19 with self) and square lattices close rings at `k in {4, 8, 12, 20, 24}` (`k=20` yields 20 without self; 21 with self). |
| `use_rep_spatial` | str, default='X_spatial' | Key in `.obsm` containing spatial coordinates. |
| `unmatched` | {'drop', 'error'}, default='drop' | How to handle ligand or receptor names in `lr_df` that are absent from the data's `var_names`. With 'drop', unmatched pairs are removed and a UserWarning summarises how many were dropped and lists example missing names; this is convenient for targeted panels (e.g. Xenium, MERFISH) where most database genes are legitimately absent. With 'error', a ValueError is raised instead, which is safer when supplying a custom database where a missing name likely indicates a typo. |
| `sigma` | float or 'adaptive', default='adaptive' | Bandwidth of the exponential kernel converting spatial k-NN distances into diffusion weights (`exp(-d / sigma)`). 'adaptive' uses half the mean k-NN edge distance, making the result independent of coordinate units (pixels vs micrometres) and platform spot spacing. Pass a number for an absolute bandwidth in coordinate units. |
| `return_type` | {'auto', 'anndata', 'cytome'}, default='auto' | Format of the returned LR-score object. 'auto' follows the input: an AnnData in gives an AnnData back, a cytome in gives an LR cytome back. This keeps large analyses on disk - materialising the scores for a 500k-cell dataset in memory is exactly what a cytome input is trying to avoid - while small AnnData workflows are unchanged. |
| `output` | str, optional | Where to write the LR cytome. Defaults to the input path with a `.lr` infix (`sample.cytome` -> `sample.lr.cytome`). Required when writing a cytome from an in-memory AnnData. |
| `overwrite` | bool, default=False | Allow replacing an existing `output` file. |
| `block_size` | int, optional | Number of cells to diffuse and score at a time. Bounds peak memory to roughly `block_size x n_lr_pairs` instead of `n_cells x n_lr_pairs`. Defaults to a single pass for AnnData output and 10,000-cell blocks when writing a cytome. Results are identical for any block size. |
| `section_key` | str, optional | Column in `.obs` identifying which tissue section each cell belongs to. When several sections are tiled into one coordinate system, the spatial k-NN otherwise joins cells that are close on the slide but came from different sections. With `section_key` the neighbour graph is built independently within each section, so no edge crosses a boundary (GitHub issue #8). Leave as None for a single section. |
| `mask_unexpressed` | bool, default=True | True gives the LARIS score: a cell keeps its value for a pair only if the ligand or the receptor is detected in that cell. Every result of `runLARIS` is defined for this score.<br><br>False returns the plain product of the two diffused maps in every cell. Use it to *display* where a ligand and a receptor meet, or to compare the map with an external reference. On sparse data the masked score is zero in most cells (at 16 um Visium HD resolution a pair can be non-zero in under 5% of the spots), which hides most of that map. For a map with a chosen physical range, also pass `sigma` in coordinate units and a `number_nearest_neighbors` large enough to reach about three bandwidths (the kernel is `exp(-d / sigma)`, and neighbours beyond the k-th get no weight).<br><br>The unmasked map is far less sparse, so for large data write it to a cytome (`return_type='cytome'`). The setting is recorded with the scores, and `runLARIS` refuses to compute P values from an unmasked map, because its null distributions are built for the masked score. (Added after v0.15.0.) |
| `adata` | deprecated | Former name of `data`. |

**Returns**

- **AnnData or str**

  With `return_type='anndata'`, a new AnnData object:

  - `.X`: Sparse matrix of LR interaction scores (cells x LR pairs)
  - `.var_names`: Ligand-receptor pair names in format "ligand::receptor"
  - `.obs`: Cell metadata copied from the input
  - `.obsm`: Spatial and other representations copied from the input

  With `return_type='cytome'`, the path to the written LR cytome:
  a dataset whose features are LR pairs, carrying a single
  `RNA_lrscore` layer (and no counts, because there are none).
  Read it back with `laris.pp.readLRCytome`, or pass it
  straight to `laris.tl.runLARIS` as `lr_data`.

**Examples**

```python
>>> import laris as la
>>> import pandas as pd
>>>
>>> # Define ligand-receptor pairs
>>> lr_df = pd.DataFrame({
...     'ligand': ['Tgfb1', 'Vegfa'],
...     'receptor': ['Tgfbr1', 'Kdr']
... })
>>>
>>> # Calculate LR integration scores
>>> lr_data = la.tl.prepareLRInteraction(adata, lr_df)
>>> print(lr_data.shape)  # (n_cells, n_lr_pairs)
>>>
>>> # Straight from a cytome: scores stay on disk
>>> path = la.tl.prepareLRInteraction("sample.cytome", lr_df)
```

---

<a id="preparelrbackground"></a>

### `la.tl.prepareLRBackground`

```python
la.tl.prepareLRBackground(
    data,
    lr_df=None,
    n_pool=4000,
    augment_pool=True,
    n_matched_genes='auto',
    matching='balanced',
    exclude_self=True,
    number_nearest_neighbors=20,
    use_rep_spatial='X_spatial',
    sigma='adaptive',
    use_rep_gsp=None,
    n_nearest_neighbors_gsp=20,
    sigma_gsp='adaptive',
    layer=None,
    section_key=None,
    block_size=512,
    verbosity=1,
)
```

Build the matched-gene background for factorized null p-values.

One background serves every `runLARIS` call on the same cells: the
Gram tables depend only on the spatial graphs and the gene pool, not on
the cell-type grouping or on `mu` / `spatial_weight`, so parameter
sweeps and different `groupby` choices reuse it unchanged.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `data` | AnnData, str or cytome dataset | The same expression object passed to `prepareLRInteraction` (`layer` selects a layer): an AnnData, or a cytome path or open dataset. |
| `lr_df` | DataFrame | The LR database subset used for the analysis ('ligand'/'receptor' columns). Needed to know which genes require matched sets and which gene combinations are real database pairs (excluded from nulls). |
| `n_pool` | int | Candidate pool size U. The Gram tables are U x U; the default keeps them ~130 MB each in float64. |
| `augment_pool` | bool, default=True | Repair the candidate pool so that every ligand and receptor has peers on both sides by expression. Two rules:<br><br>• *saturation*: genes whose matched set would lie entirely below them contribute their own nearest neighbours from the whole transcriptome (the quantile grid is rank-uniform and starves the extreme top of the abundance range; such a gene would beat its own null arithmetically);<br>• *side repair* (v0.15.0): every LR gene gets k/2 candidates below and k/2 above it by mean, taken from the genes nearest to it, and only genes detected in at least one cell are candidates. A gene the whole transcriptome cannot serve on one side gets a smaller set that still straddles it (see `matching`).<br><br>Set False to reproduce the v0.12.0 pool exactly. |
| `n_matched_genes` | int or 'auto', default='auto' | Matched genes per side (k). The factorized support per pair is at most k**2 and the exact p-value floor is 1/(k**2+1) before exclusions; a row's own support is reported in its `null_size` column. Within a sender-receiver pair BH can call an isolated interaction at the floor only if 1/(k**2+1) <= 0.05/m with m tested LR pairs, i.e. k**2 >= 20 m. 'auto' sizes k to the database: the smallest k with k**2 >= 20 x (number of LR pairs present in the data), clipped to [100, 200] (v0.15.0; earlier versions used 100, which cannot call an isolated hit among more than 500 tested pairs). Only the null assembly grows with k (as k**2); the Gram tables do not depend on it. |
| `matching` | {'balanced', 'knn'}, default='balanced' | How the k matched genes are chosen around each LR gene in (mean, variance) space. 'balanced' takes k/2 nearest pool genes below the gene's mean and k/2 above, so the matched set straddles it. A gene with fewer than k/2 candidates on one side, even after the side repair, gets t = min(k/2, below, above) on each side: a smaller set that still straddles it, reported as `edge_limited` (up to the v0.15.0 tag the short side was backfilled from the other side, and such pairs were left untested). 'knn' takes the k nearest regardless of side (the pre-v0.13 behaviour); it cannot straddle a gene at the edge of the pool and is **deprecated**. |
| `exclude_self` | bool, default=True | Never put an LR gene into its own matched set. |
| `number_nearest_neighbors`, `use_rep_spatial`, `sigma` | int, str, float or 'adaptive' | The diffusion graph: must match the `prepareLRInteraction` call (defaults 20, 'X_spatial', 'adaptive'). `sigma` is the diffusion kernel's bandwidth, 'adaptive' or a number in coordinate units; up to v0.15.0 the background always used 'adaptive'. `runLARIS` compares these with the settings `prepareLRInteraction` records on its output and refuses a mismatch before any work. |
| `use_rep_gsp`, `n_nearest_neighbors_gsp`, `sigma_gsp` | str, int, float or 'adaptive' | The spatial-specificity graph: must match `runLARIS`'s `use_rep` / `n_nearest_neighbors` / `sigma` (defaults: as `use_rep_spatial`, 20, 'adaptive'). `runLARIS` checks them before any work. |
| `layer` | str, optional | Layer holding the expression values (default: `.X`); must match what `prepareLRInteraction` read. For a cytome source it names the cytome layer; None reads whichever matrix the file records as `adata.X`. |
| `section_key` | str, optional | Column of `.obs` naming each cell's tissue section, as passed to `prepareLRInteraction`: the neighbour graphs are then built within sections. |
| `block_size` | int, default=512 | Cells per block when diffusing the table genes (bounds peak memory; results do not depend on it). |
| `verbosity` | int, default=1 | 1 prints progress; 0 is silent. |
| `adata` | deprecated | Former name of `data`. |

**Returns**

- **LRBackground**

  The candidate pool, every LR gene's matched sets, and the diffused
  profiles and Gram tables that score any pseudo-pair; pass it to
  `runLARIS(..., background=)`. `params` records the settings it
  was built with.

**Notes**

An AnnData and a cytome of the same data give the **same background,
bit for bit**: the pool and matched sets are chosen once, by one
function, from per-gene statistics over every gene, and the tables are
built by one builder. The cytome path only reads the data in bounded
gene blocks (v0.14.1; up to v0.14.0 the two could differ, see the
changelog).

---

<a id="permutelrpairs"></a>

### `la.tl.permuteLRPairs`

```python
la.tl.permuteLRPairs(
    lr_df,
    data=None,
    random_seed=0,
    preserve_genes=True,
    method='degree',
)
```

Build a decoy LR database: the calibration control for this test.

LARIS's p-value is a *competitive* test in the sense of Goeman &
Bühlmann (2007): it asks whether a real ligand-receptor pair beats
expression-matched genes. The null distribution of a competitive test
is generated by permuting **gene identity**, not sample labels.

Shuffling cell-type labels or spatial coordinates is the calibration
procedure for a *self-contained* test (the design CellPhoneDB and
CellChat use), and it is not this test's null. Under a label shuffle
every group converges to the tissue average, so the cell-type factors
become a constant that cancels between the observed score and the
null, leaving a comparison of spatial co-expression that real
database pairs win on merit. Such a run can therefore return *more*
calls than the real one, and that is not evidence of a defect. See
tutorial 07.

This function builds the control that does apply: a database of the
same size in which the pairings are random. Every returned pair is a
decoy, so a correctly calibrated run over it should yield p-values
that are close to uniform and essentially no FDR-significant calls,
at any dataset size.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `lr_df` | pandas.DataFrame | The real database, with 'ligand' and 'receptor' columns. Its size sets the size of the decoy database so that the multiple-testing burden matches. |
| `data` | AnnData, optional | If given, decoy genes are drawn from `data.var_names`. Without it they are drawn from the genes appearing in `lr_df`. |
| `random_seed` | int, default=0 | Seed for the pairing. |
| `preserve_genes` | bool, default=True | Draw ligands from the real ligand pool and receptors from the real receptor pool, re-pairing them at random. This keeps the marginal expression distribution of each side realistic and changes only the pairing, which is the thing being tested. Set False to draw both sides from all available genes. Ignored when `method='degree'`, which always reuses the real genes. |
| `method` | {'degree', 'uniform'}, default='degree' | How the decoys are drawn.<br><br>`'degree'` rewires the real database by repeated double-edge swaps: pick two pairs (L1,R1) and (L2,R2) and replace them with (L1,R2) and (L2,R1). Every gene therefore appears in **exactly as many decoy pairs as real ones**, and only the pairing changes.<br><br>This matters more than it sounds. Curated databases are strongly hub-structured - in CellChatDB's human table restricted to a tonsil, ITGB1 appears in 55 pairs and the median gene in 2, with the top 10% of genes carrying ~40% of the pairs. Drawing decoys uniformly flattens that: it under-samples the broadly expressed integrin and collagen hubs, which are individually unremarkable and dilute the real database's hit rate, and over-samples rare cell-type-restricted genes, which are not. A uniform decoy is therefore an *easier* database than the real one and will overstate the false-positive rate.<br><br>`'uniform'` is the naive version, kept because it is the obvious thing to try and the comparison between the two is informative. |

**Returns**

- **pandas.DataFrame**

  Columns 'ligand', 'receptor' and 'interaction_name', containing no
  pair present in `lr_df`.

**Examples**

```python
>>> decoy = la.tl.permuteLRPairs(lr_df, adata, random_seed=0)
>>> bg_d = la.tl.prepareLRBackground(adata, decoy,
...                                  use_rep_spatial="X_spatial")
>>> lr_d = la.tl.prepareLRInteraction(adata, decoy,
...                                   use_rep_spatial="X_spatial")
>>> _, res_d = la.tl.runLARIS(lr_d, adata, groupby="cell_type",
...                           background=bg_d)
>>> (res_d.p_value_fdr < 0.05).sum()      # should be ~0
```

---

<a id="decoyfdr"></a>

### `la.tl.decoyFDR`

```python
la.tl.decoyFDR(
    target_res,
    decoy_res,
    p_col='p_value',
    pseudocount=1.0,
)
```

Empirical pairing-FDR for each target row, by target-decoy estimation.

The factorized p-value certifies that a pair's expression is arranged
with respect to the tested cell types beyond expression-matched
chance. It does not certify the *pairing*: a degree-preserving
rewiring of the database reproduces part of the calls (tonsil,
v0.15.0: 50 against the real database's 95 at FDR < 0.05), because
for marker-structured pairs the pairing is unidentifiable from
expression and coordinates alone. See tutorial 07.

This function measures that error rate empirically, the way
proteomics has done for two decades (target-decoy search, Elias &
Gygi 2007): run the same pipeline on a decoy database whose pairings
are scrambled but whose genes and degrees are identical
(`permuteLRPairs` with `method='degree'`), and estimate, at
each threshold t,

```text
FDR(t) = (decoy rows with p <= t, +pseudocount) / n_decoy
         -------------------------------------------------
         (target rows with p <= t)               / n_target
```

monotonized into a q-value (minimum over all looser thresholds) and
clipped to 1. The +1 pseudocount keeps the estimate conservative
when decoy counts are small.

Because the degree decoy re-pairs real genes, a fraction of decoys
may be genuine unannotated interactions; on tonsil this contamination
measures 0.3% (pathway-sharing check), so the estimate is effectively
unbiased there, and in general it errs conservative.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `target_res`, `decoy_res` | pandas.DataFrame | Results from `runLARIS` on the real and decoy databases, run with the same settings and (ideally) the same background. Rows of `decoy_res` whose pair coincides with a real database pair should be excluded first (`computeDecoyFDR` does this). |
| `p_col` | str, default='p_value' | Column holding the raw p-values. Raw, not BH-adjusted: the two runs have different multiplicity structures, and the raw p is the comparable scale. |
| `pseudocount` | float, default=1.0 | Added to the decoy count at every threshold. |

**Returns**

- **pandas.Series**

  `q_decoy`, aligned to `target_res.index`; NaN where the
  target p is NaN.

---

<a id="computedecoyfdr"></a>

### `la.tl.computeDecoyFDR`

```python
la.tl.computeDecoyFDR(
    data,
    lr_df,
    target_res,
    background,
    random_seed=0,
    prepare_kwargs=None,
    run_kwargs=None,
    verbosity=1,
)
```

One-call target-decoy FDR: build the decoy, run it, return q_decoy.

Builds a degree-preserving decoy database, runs it through
`prepareLRInteraction` + `runLARIS` against the *same* background
(valid because the rewiring preserves the exact gene multiset, so
every per-gene matched set is identical), drops decoy rows whose
pair coincides with a real one, and returns
`(q_decoy, decoy_res)`.

`prepare_kwargs` and `run_kwargs` must repeat the settings of the
target run (`use_rep_spatial`, `groupby`, ...); they are passed
through verbatim.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `data` | AnnData, str or cytome dataset | The expression data of the target run. |
| `lr_df` | pandas.DataFrame | The real LR database of the target run ('ligand'/'receptor' columns); it is rewired into the decoy. |
| `target_res` | pandas.DataFrame | The target run's results (`runLARIS`'s cell-type table), whose raw `p_value` the q-values are computed for. |
| `background` | LRBackground | The target run's background. The decoy keeps every gene and degree, so the same matched sets and tables apply. |
| `random_seed` | int, default=0 | Seed of the rewiring. |
| `prepare_kwargs` | dict, optional | Keyword arguments for `prepareLRInteraction` on the decoy database; repeat the target run's settings. |
| `run_kwargs` | dict, optional | Keyword arguments for `runLARIS` on the decoy database; repeat the target run's settings. |
| `verbosity` | int, default=1 | 1 prints the decoy's size; 0 is silent. |

**Returns**

- **`q_decoy` : pandas.Series**

  The target-decoy q-value of every target row
  (`decoyFDR`), aligned to `target_res.index`.

- **`decoy_res` : pandas.DataFrame**

  The decoy run's results, without rows whose pair coincides with a
  real database pair.

**Examples**

```python
>>> q, dec = la.tl.computeDecoyFDR(
...     adata, lr_df, res, background=bg,
...     prepare_kwargs={"use_rep_spatial": "X_spatial"},
...     run_kwargs={"use_rep": "X_spatial",
...                 "use_rep_spatial": "X_spatial",
...                 "groupby": "cell_type"})
>>> res["q_decoy"] = q
```

---

<a id="decoyreport"></a>

### `la.tl.decoyReport`

```python
la.tl.decoyReport(
    target_res,
    decoy_res,
    thresholds=(0.05, 0.01),
    p_col='p_value',
    fdr_col='p_value_fdr',
    verbosity=1,
)
```

Dataset-level summary of what the database contributes over chance.

`p_value` answers: *is this pair's expression arranged specifically
with respect to these two cell types, beyond expression-matched
chance?* It does not answer *does this ligand bind this receptor
here?* - the pairing is asserted by the database, not measured from
the data. A degree-preserving rewiring of the database, scored
identically, quantifies the difference: whatever it recovers is what
chance pairing alone achieves on this dataset.

This returns (and by default prints) that comparison at the dataset
level, which is the scale at which it is informative - the per-row
q-value from `decoyFDR` is close to constant within a dataset,
so a single figure carries nearly all of the signal.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `target_res`, `decoy_res` | pandas.DataFrame | `runLARIS` results for the real and decoy databases, same settings, ideally the same background. See `computeDecoyFDR`, which produces `decoy_res`. |
| `thresholds` | tuple of float, default=(0.05, 0.01) | FDR thresholds to report. |
| `p_col` | str, default='p_value' | Column holding the raw p-values (for the q-values). |
| `fdr_col` | str, default='p_value_fdr' | Column holding each run's own FDR (for the call counts). |
| `verbosity` | int, default=1 | 1 prints the report; 0 returns it silently. |

**Returns**

- **dict**

  `per_threshold` (target calls, decoy calls, and the estimated
  pairing-FDR at each threshold), `q_min`, and `n_rows`.

**Examples**

```python
>>> q, dec = la.tl.computeDecoyFDR(adata, lr_df, res, background=bg,
...                                prepare_kwargs=..., run_kwargs=...)
>>> rep = la.tl.decoyReport(res, dec)
```

---

<a id="lrbackground"></a>

### `la.tl.LRBackground`

Product of `prepareLRBackground`; consumed by `runLARIS`.

`gene_index` lists the U genes covered by the tables (candidate pool
plus every LR gene, so real pairs resolve against the same tables).
`P` is their diffused matrix (**cells x U**, dense float32,
C-contiguous) using the same kernel graph as
`prepareLRInteraction`. The cells-major layout is deliberate: every
consumer gathers cells, and that is a contiguous copy here. The Gram tables are
over the *gsp* graph that `runLARIS` builds for spatial specificity.

`P_det` is `P` on the entries whose raw count is non-zero (sparse
CSR, cells x U, genes ascending): the detected part of every profile,
which is all the masked pseudo-pair profiles need. It replaces the dense
`Q = P - P_det` that versions up to 0.14 stored (a second cells x U
float32 array: 7.9 GB at 500,000 cells and 4,240 genes); `Q` is still
available as a property, rebuilt exactly on demand.

Built by `prepareLRBackground`; not meant to be constructed
directly.

**Attributes**

| Parameter | Type | Description |
|---|---|---|
| `gene_index` | pandas.Index | The U table genes: the candidate pool plus every LR gene. |
| `P` | numpy.ndarray | Diffused profiles, cells x U, float32, C-contiguous. |
| `P_det` | scipy.sparse.csr_matrix | `P` on the entries whose raw count is non-zero. |
| `G_W`, `G_W2` | numpy.ndarray | Edge Gram tables (U x U, float64) over the spatial-specificity graph W and over W'W. |
| `G_dot`, `G_sq` | numpy.ndarray | Moment Gram tables (U x U, float64): sums over cells of products of profiles and of squared profiles. |
| `R` | float | Analytic expectation of a random-graph row's squared weights, times the number of cells (the shuffled-graph baseline). |
| `n_cells` | int | Number of cells. |
| `matched_ligand`, `matched_receptor` | dict of str to numpy.ndarray | Every ligand's and receptor's matched genes, as positions in `gene_index`: k genes, or fewer for a gene whose set is truncated (possibly none). |
| `db_pairs` | frozenset of tuple | The database's (ligand, receptor) pairs; never used as pseudo-pairs. |
| `match_frac_below` | dict of str to float | Per LR gene, the fraction of its matched set with a lower mean (1.0: every match is weaker, the null is easy; NaN: empty set). |
| `edge_limited` | int | Number of LR genes whose matched set is truncated (fewer than k/2 candidates on one side even after the side repair). |
| `params` | dict | The settings the background was built with. |
| `edge_genes` | frozenset of str or None | The LR genes whose matched set is truncated (None for backgrounds built before v0.15.0). |

---

<a id="runlaris"></a>

### `la.tl.runLARIS`

```python
la.tl.runLARIS(
    lr_data,
    data,
    use_rep='X_spatial',
    n_nearest_neighbors=20,
    random_seed=27,
    n_repeats=None,
    mu=0.25,
    sigma='adaptive',
    n_cells_expressed_threshold=100,
    n_top_lr=4000,
    by_celltype=True,
    groupby='CellTypes',
    use_rep_spatial='X_spatial',
    number_nearest_neighbors=20,
    mu_celltype=100,
    sigma_celltype='adaptive',
    expressed_pct_celltype=0.1,
    remove_lowly_expressed_celltype=True,
    calculate_pvalues=True,
    layer_celltype=None,
    n_neighbors_permutation=30,
    n_permutations=1000,
    chunk_size=50000,
    prefilter_fdr=True,
    prefilter_threshold=0.0,
    score_threshold=1e-06,
    spatial_weight=3.0,
    use_conditional_pvalue=None,
    rescale=True,
    cosg_backend='auto',
    specificity_reference='lr',
    section_key=None,
    background=None,
    min_null_support='auto',
    sort_by='interaction_score',
    min_cells_celltype=3,
)
```

Identify spatially-specific ligand-receptor interactions using LARIS algorithm.

LARIS (Ligand And Receptor Interaction in Spatial transcriptomics) identifies LR pairs
that show spatial specificity by comparing observed spatial correlation patterns
with randomized null distributions. When `by_celltype=True`, the function also
computes cell type-specific interaction scores with optional statistical testing.

This is the main analytical function of the LARIS package, providing:

1. **Spatial Specificity Analysis**: Identifies LR pairs that show non-random
   spatial co-localization patterns (higher scores = stronger spatial organization)

2. **Cell type-specific Scores**: Integrates spatial specificity with cell type
   expression specificity and spatial co-localization to identify which sender-
   receiver cell type pairs are communicating via which LR pairs

3. **Statistical Testing**: P values with FDR correction for the cell
   type-specific scores. The documented test compares every LR pair with
   expression-matched gene pairs and needs `background=` (an
   `LRBackground` from `prepareLRBackground`, or `'auto'`).
   Without it an older sampled test runs, and a warning says so.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `lr_data` | AnnData, str or cytome dataset | LR interaction scores from `prepareLRInteraction()`: an AnnData, or an LR-score cytome (path or open dataset).<br><br>Required contents:<br>• `.X`: Diffused LR scores (cells × LR pairs)<br>• `.var_names`: LR pair names ("ligand::receptor")<br>• `.obsm[use_rep]`: Spatial coordinates or other representation |
| `data` | AnnData, str or cytome dataset, optional | The expression data the LR scores were computed from, with spatial information (an AnnData, or a cytome path or open dataset). **Required when `by_celltype=True`**.<br><br>Required contents (when by_celltype=True):<br>• `.obs[groupby]`: Cell type annotations<br>• `.obsm[use_rep_spatial]`: Spatial coordinates<br>• `.X`: Gene expression (cell type specificity and its detection gate) |
| `use_rep` | str, default='X_spatial' | Key in `lr_adata.obsm` for coordinates to use in spatial specificity analysis. Typically spatial coordinates, but could be other representations. |
| `n_nearest_neighbors` | int, default=20 | Number of spatial neighbors for building the adjacency matrix in the spatial specificity analysis. Larger values capture broader spatial patterns. Note the physical area spanned by k neighbors differs between platforms (a k of 20 covers a much smaller area at 8 um Visium HD than at Stereo-seq bin50); rankings are robust across k = 3-50, but top-hit identity shifts at very small k. (Changed from 10 to 20 in v0.10.0 to match the published analyses; pass n_nearest_neighbors=10 to reproduce pre-0.10 results.) |
| `random_seed` | int, default=27 | Random seed for reproducibility of permutation tests. |
| `n_repeats` | int, default=3 | Number of random permutations to generate the null distribution for spatial specificity scoring. More repeats give more stable estimates. |
| `mu` | float, default=0.25 | Strength of the null subtraction in the spatial specificity score: `score = cos_observed - mu * cos_shuffled`. Larger values subtract the randomized-background signal more strongly and are more conservative; mu=1 corresponds to the plain difference Delta = cos_observed - cos_shuffled. The default 0.25 matches the value used in the LARIS manuscript analyses. Not to be confused with `mu_celltype`, which is the (unrelated) COSG regularization parameter for cell type specificity. (Changed from 1 to 0.25 in v0.10.0; pass mu=1 to reproduce pre-0.10 results.)<br><br>With the default 0.25 only a quarter of the random-graph expectation is removed, so a pair keeps most of its score when the cells' positions carry no information (on a tonsil dataset the median score fell by 9% after all coordinates were permuted). The score ranks pairs; it is not a test of spatial structure on its own. |
| `sigma` | float or 'adaptive', default='adaptive' | Bandwidth of the exponential kernel converting spatial k-NN distances to edge weights in the spatial specificity step (`exp(-d / sigma)`). 'adaptive' uses half the mean k-NN edge distance, which makes results independent of coordinate units (chip pixels, image pixels, or micrometres) and platform spot spacing, and matches the kernel used by prepareLRInteraction and the cell-type co-localization step. A numeric value is an absolute distance in coordinate units. (Changed from a fixed 100 to 'adaptive' in v0.10.0; pass sigma=100 to reproduce pre-0.10 results, which assumed roughly-micrometre coordinates.) |
| `remove_lowly_expressed` | bool, optional | Deprecated; has no effect, and never had in any release: runLARIS ranks every LR pair it is given. Passing it, with any value, raises a FutureWarning; it will be removed in a future version. The expression filter that acts is the per-cell-type detection gate, `remove_lowly_expressed_celltype` / `expressed_pct_celltype` / `min_cells_celltype`. |
| `expressed_pct` | float, optional | Deprecated; has no effect, see `remove_lowly_expressed`. To change the per-cell-type detection threshold, use `expressed_pct_celltype`. |
| `n_cells_expressed_threshold` | int or float, default=100 | Minimum number of cells expressing an LR pair for it to be ranked. Pairs below this threshold receive a penalty in ranking. A value >= 1 is an absolute cell count; a float in (0, 1) is interpreted as a fraction of the total number of cells (e.g. 0.001 = 0.1% of cells), which scales better across platforms with very different cell/bin counts (e.g. 8 um Visium HD bins). The penalty affects the ranking only. The cell-type interaction score always uses the pair's actual spatial specificity (v0.15.0; earlier versions also fed the penalised ranking value into the score, which zeroed every pair below the threshold). |
| `n_top_lr` | int, default=4000 | Number of top-ranked spatially-specific LR pairs to return. With `background=` and `calculate_pvalues=True` every LR pair is still *tested*: the cell-type analysis and the FDR run over all pairs, and only the returned tables are restricted to the top `n_top_lr`. Selecting pairs by their own spatial specificity before testing would bias the p-values (the selection would be on the outcome), so `n_top_lr` only limits what is reported. |
| `by_celltype` | bool, default=True | Whether to compute cell type-specific interaction scores. If False, only returns spatial specificity results (much faster). If True, `data` must be provided. The Other Parameters configure this cell-type analysis and its P values; they are used only when `by_celltype=True`. |

**Other Parameters**

| Parameter | Type | Description |
|---|---|---|
| `groupby` | str, default='CellTypes' | Column in `adata.obs` defining cell type groups. |
| `use_rep_spatial` | str, default='X_spatial' | Key in `adata.obsm` for spatial coordinates (for cell type analysis). |
| `number_nearest_neighbors` | int, default=20 | Number of spatial neighbors for cell type co-localization analysis. (Changed from 10 to 20 in v0.10.0 for consistency with n_nearest_neighbors; pass number_nearest_neighbors=10 to reproduce pre-0.10 results.) |
| `mu_celltype` | float, default=100 | Regularization parameter for COSG cell type specificity calculation. Higher values more strongly penalize broadly expressed genes. This is COSG's lambda-style regularizer and is unrelated to `mu` (the null-subtraction strength in the spatial specificity step). |
| `sigma_celltype` | float or 'adaptive', default='adaptive' | Kernel bandwidth for the cell-type co-localization spatial graph, with the same semantics as `sigma`. 'adaptive' reproduces the pre-0.10 behaviour of this step. |
| `expressed_pct_celltype` | float, default=0.1 | Detection gate of the cell type analysis: a gene's specificity in a cell type is set to 0 when fewer than `max(ceil(expressed_pct_celltype * n), min_cells_celltype)` of the type's n cells express it, so every interaction that needs it there scores 0. Must be in [0, 1]. |
| `remove_lowly_expressed_celltype` | bool, default=True | Whether to apply the detection gate. The gate acts after cell type specificity is normalised (since v0.16.2), so it only removes interactions: changing `expressed_pct_celltype` or `min_cells_celltype` never rescales an interaction that passes both settings (up to the run-wide `rescale` factor). Up to v0.16.1 the gate was applied inside COSG before normalisation, so the threshold also changed the scale of every gene that passed it. False scores every gene in every cell type; results are then identical to v0.16.1. |
| `mask_threshold` | float, optional | Deprecated; has no effect, and never had in any release. Passing it raises a FutureWarning; it will be removed in a future version. |
| `calculate_pvalues` | bool, default=True | Whether to perform permutation testing for statistical significance. Set to False for faster exploratory analysis. |
| `layer_celltype` | None, optional | Must be None. Up to v0.16.1 a layer name was accepted but ignored: cell type specificity always used the expression in `.X`. A layer name now raises a ValueError instead of being ignored silently; put the expression you want in `.X`. |
| `n_neighbors_permutation` | int, default=30 | Number of similar interactions to use as background controls for permutation testing. These are selected based on similarity of diffused score profiles. |
| `n_permutations` | int, default=1000 | **Legacy path only, and ignored when `background=` is given.**<br><br>Without a background, p-values come from sampling `n_permutations` draws from a resampled-pair null, and the floor is `1/(n_permutations+1)`.<br><br>With a background the null is *enumerated exactly* - every one of the `n_matched_genes ** 2` pseudo-pairs is scored and the p-value is the exact tail `(exceed + 1) / (support + 1)`. There is no sampling, no seed and nothing for this parameter to do: the floor is `1/(n_matched_genes ** 2 + 1)` and `n_matched_genes` is the only knob that moves it. Passing this parameter together with `background=` raises a `FutureWarning`. |
| `chunk_size` | int, default=50000 | Number of interactions to process simultaneously during permutation. Larger values are faster but use more memory. |
| `prefilter_fdr` | bool, default=True | **Legacy (no-background) path only.** With `background=` the interactions that Benjamini-Hochberg covers are fixed by the null (see `min_null_support`) and this parameter is ignored.<br><br>In the legacy path, True restricts BH to rows whose score exceeds `prefilter_threshold`. Restricting the tested rows by the observed score is only valid with a p-value that conditions on the same event, so the legacy path then uses the conditional p-value (`use_conditional_pvalue`). |
| `prefilter_threshold` | float, default=0.0 | Minimum interaction score for FDR testing in the legacy path (if prefilter_fdr=True). Ignored with `background=`. |
| `score_threshold` | float, default=1e-6 | Scores below this are set to exactly 0.0. With `background=` the same rule is applied to every pseudo-pair, so a pseudo-pair counts as non-zero (`null_support`) under exactly the condition an observed score does. |
| `spatial_weight` | float, default=3.0 | Exponent applied to the (non-negative-clamped) spatial specificity score before it multiplies the cell-type interaction score: `interaction_score *= max(delta, 0) ** spatial_weight`. **Despite the name this is a power, not a multiplicative weight** - raising it changes the score non-linearly.<br>• 0: Ignore spatial specificity entirely<br>• 1: Linear influence<br>• >1: Stronger emphasis on spatially specific LR pairs (the default 3 is the generally recommended setting and matches the tutorial); increase it further to sharpen the ranking toward pairs with strong spatial structure, decrease toward 1 when spatial specificity estimates are noisy (e.g. very sparse data)<br>• <1: Weaker emphasis Negative spatial specificity scores are clamped to 0 before powering (v0.10.0): a pair whose spatial pattern is indistinguishable from or weaker than the random background contributes no interaction score, instead of producing NaN (fractional weights) or a sign flip (even weights). (Changed from 1.0 to 3.0 in v0.10.0; pass spatial_weight=1.0 to reproduce pre-0.10 results.) |
| `use_conditional_pvalue` | bool or None, default=None | **Legacy (no-background) path only.** When True:<br>• Interactions with score=0 get p-value=1.0<br>• Non-zero scores are compared only to non-zero background scores None (default) uses the conditional p-value exactly when `prefilter_fdr=True`, which is the combination that keeps the FDR valid: a test restricted to non-zero scores needs a p-value that conditions on the score being non-zero. Passing False together with `prefilter_fdr=True` warns and uses the conditional p-value. |
| `rescale` | bool, default=True | Rescale interaction scores so that the mean of the top-100 scores is 0.1. The applied factor is dataset-dependent and is recorded in `lr_adata.uns['laris_scale_factor']` and `celltype_results.attrs['laris_scale_factor']` (1.0 when rescale=False), so separate runs can be put back on a common scale by dividing scores by their respective factors. Because the factor varies between runs (and with subsampling), never compare or subtract rescaled `interaction_score` values across runs directly.<br><br>More generally, `interaction_score` is relative to the set of LR pairs in a run. Three steps use that set: the co-localization factor of each sender-receiver pair is normalised over the run's LR pairs; with `specificity_reference='lr'` cell type specificity is normalised over the run's ligand and receptor genes; and the rescaling uses the run's top scores. Adding or removing pairs therefore changes the scores of the pairs that stay, whatever `rescale` and `specificity_reference` are set to. Compare scores within one run; across runs or conditions use `compareLARIS`. |
| `cosg_backend` | {'auto', 'memory', 'stream'}, default='auto' | How to compute cell type specificity. 'stream' reads the expression in chunks from a cytome via `cosg.run_cosg_cytome`, so no cells x LR-genes AnnData is built; 'memory' materialises the ligand/receptor gene subset. 'auto' streams for cytome sources and uses memory otherwise, so AnnData workflows are unaffected. The two agree to float32 precision. |
| `specificity_reference` | {'lr', 'all'}, default='lr' | Which genes set the scale when cell type specificity is normalised. `cosg.iqrLogNormalize` divides each cell type's scores by that cell type's `q0.95 - q0.75` spread over the genes it is given, so the reference set matters. 'lr' uses the ligand/receptor genes, which makes results independent of whatever *other* genes are in the object - subsetting to highly variable genes changes nothing. 'all' uses every gene, which instead makes this term independent of which LR database you look up (the co-localization factor and the rescaling still depend on the pairs in the run; see `rescale`). Gene rankings within a cell type are identical either way (the transform is monotone); what changes is the relative scale between cell types, and therefore the ranking of sender-receiver pairs. 'lr' is the default and matches the published results; prefer 'all' when very few database genes are present, as on targeted panels, where the spread over a handful of LR genes is unstable (a warning fires below 100). |
| `section_key` | str, optional | Column in `.obs` identifying which tissue section each cell belongs to. Several sections tiled into one coordinate system otherwise share a spatial k-NN, so cells near a tile edge acquire neighbours from the adjacent section. With `section_key` every neighbour graph in the pipeline - the spatial specificity step, its randomised background, and the cell-type co-localization step - is built independently within each section (GitHub issue #8). Pass the same column to `prepareLRInteraction`. |
| `background` | LRBackground, 'auto', 'legacy' or None, default=None | Which null the cell-type P values use.<br><br>• An `LRBackground` from `prepareLRBackground`, built on the same cells and graph settings: with `calculate_pvalues=True` every LR pair gets an exact P value against its expression-matched null (the factorized matched-gene test, the one the tutorials and the manuscript describe): `p_value`, `p_value_fdr` and the diagnostic columns described under Returns. Its diffusion and spatial-specificity graphs must be the ones the LR scores and this call use; a mismatch raises before any work. Build it once and reuse it across calls: it does not depend on `groupby`, `mu` or `spatial_weight`.<br>• `'auto'`: runLARIS builds that background itself, with the LR pairs of `lr_data`, the graph settings recorded on it and the defaults of `prepareLRBackground`. Convenient for a single call; it is rebuilt every time, which costs far more time and memory than the rest of runLARIS. Needs `data`. (Added after v0.15.0.)<br>• `None` (the default) or `'legacy'`: the older test, which samples comparison pairs. `None` warns that this is not the documented test; `'legacy'` chooses it without the warning. A future major version will make `'auto'` the default.<br><br>The null that was used is recorded in `celltype_results.attrs['laris_null']`: 'matched-gene', 'legacy', or 'none' when no P values were computed. |
| `min_null_support` | int or 'auto', default='auto' | With `background=`: within each sender-receiver pair, Benjamini-Hochberg covers every LR pair whose matched-gene null has at least `max(1, min_null_support)` non-zero pseudo-pairs (`null_support`). Rows below that get p-value 1.0 and are not tested. 'auto' (v0.15.0) is 2 x `n_matched_genes` of the background (400 at k = 200): below that, the non-zero part of the null can come from a single matched gene's row or column of the k x k cross, and a tiny score beats an otherwise all-zero null - the test would measure whether the pair clears the 10% detection gate, not its strength. Pass 0 to test every row with a non-zero null.<br><br>The p-value is the exact tail `(exceed + 1) / (n_valid + 1)` over all valid pseudo-pairs, zeros included. That is a valid p-value only if the set of tested rows is not chosen by the observed score, so that set is defined by the null alone: a row whose null is identically zero cannot reach significance and is left out, every other row is in, whatever its own score (v0.15.0; earlier versions tested only the rows with a positive score, which inflated the FDR). `min_null_support` is a property of the null, fixed in advance, so any value keeps the FDR valid. |
| `sort_by` | {'interaction_score', 'p_value'}, default='interaction_score' | Order of the cell-type results. 'interaction_score' ranks by the score, descending, as in earlier versions. 'p_value' ranks by the p-value, ascending, ties by the score, so the head of the table is the strongest evidence; it needs `calculate_pvalues=True`. The order changes no value. |
| `min_cells_celltype` | int, default=3 | Minimum number of expressing cells of the detection gate, whatever `expressed_pct_celltype` is (COSG's `expressed_min_num_cells_in_target_group`; up to v0.16.1 fixed at 3). 0 leaves only the percentage. Last in the signature (added in v0.16.2), so no earlier positional argument moved. |
| `lr_adata`, `adata` | deprecated | Former names of `lr_data` and `data`. |

**Returns**

- **pd.DataFrame or Tuple[pd.DataFrame, pd.DataFrame]**

  If `by_celltype=False`:
      Single DataFrame with spatial specificity results:

  ```text
  Columns:
  - 'ligand': Ligand gene name
  - 'receptor': Receptor gene name  
  - 'score': LARIS spatial specificity score
  - 'Rank': Rank (0 = highest scoring)

  Index: LR pair names ("ligand::receptor")
  Sorted stably with pairs meeting ``n_cells_expressed_threshold``
  first, then by ``score`` (descending) within each tier, breaking
  exact ties by LR pair name (ascending).
  ```

  If `by_celltype=True`:
      Tuple of (laris_lr, celltype_results) where:

  ```text
  - **laris_lr**: DataFrame as described above

  - **celltype_results**: DataFrame with cell type-specific scores:

    Columns:
    - 'sender': Cell type sending the ligand
    - 'receiver': Cell type receiving the signal
    - 'ligand': Ligand gene name
    - 'receptor': Receptor gene name
    - 'interaction_name': "ligand::receptor"
    - 'interaction_score': Integrated LARIS score. It is
      relative to the LR pairs of the run (see ``rescale``):
      compare scores within one run only.
    - 'p_value': P value (if calculate_pvalues=True). With
      ``background=``, the exact tail of the row's score among
      its expression-matched pseudo-pairs in the same
      sender-receiver pair.
    - 'p_value_fdr': Benjamini-Hochberg FDR within each
      sender-receiver pair (if calculate_pvalues=True). With
      ``background=``, a row with ``p_value_fdr < 0.05`` is an
      interaction whose score exceeds that of expression-matched
      gene pairs in the same sender-receiver context, at an FDR
      of 5% within that context. Pairs of the two cell types'
      marker genes are part of that null, so a call certifies
      specificity beyond cell-type identity; it does not test
      whether the two proteins bind (the pairing comes from the
      database).
    - 'nlog10_p_value_fdr': -log10(FDR) for visualization

    With ``background=``, these diagnostic columns are added:

    - 'null_support': how many of the row's pseudo-pairs scored
      above zero. This is the null's *effective* resolution: a
      row backed by 100 non-zero pseudo-pairs cannot really
      resolve the 1e-4 its p-value may report. See
      ``min_null_support``.
    - 'null_size': how many pseudo-pairs the row's null has: k**2
      minus the database pairs inside it, fewer when a gene's
      matched set is truncated. The p-value floor is
      1/(null_size + 1).
    - 'edge_limited': True when the ligand or the receptor has a
      truncated matched set (one of the few most or least
      abundant genes, without k/2 peers on one side; see
      ``prepareLRBackground(matching=)``). The set still
      straddles the gene, so the row is tested as usual.
    - 'ligand_rank', 'receptor_rank': descriptive partner ranks.
      ``ligand_rank`` is the observed pair's rank among the
      ligand's matched genes, each paired with the observed
      receptor: (1 + number of those pairs scoring at least as
      high) / (1 + number of valid pairs). ``receptor_rank`` is
      the same with the receptor's matched genes and the observed
      ligand. 1/(k + 1) means the gene beats all of its peers
      given its partner; a call that leans on one partner (a
      specific ligand acting through a broadly expressed
      receptor) has a small rank on that side only. Resolution
      1/(k + 1), so not a test; 1.0 for a row whose score is 0.
    - 'null_matchability': the larger of the two genes'
      saturation values - the fraction of a gene's matched set
      whose mean lies below the gene itself. 0.5 is ideal; 1.0
      means every matched gene is weaker, so every pseudo-pair
      is weaker than the real pair and the p-value overstates.
      The pool augmentation in ``prepareLRBackground`` normally
      prevents this; values near 1 among called rows mean it was
      disabled or could not reach that gene.
    - 'pair_breadth': the fraction of tested sender-receiver
      combinations in which this pair is called at FDR < 0.05.
      Genuine cell-type-specific results are narrow (medians of
      1-2% measured across four datasets); a pair called across
      more than ~25% of the grid carries no cell-type
      information, however real its expression - typically a
      tissue-ubiquitous pair.

    Sorted by ``interaction_score`` (descending) by default; with
    ``sort_by='p_value'``, by ``p_value`` (ascending), ties by
    ``interaction_score`` (descending).
  ```

**Raises**

- **ValueError**

  If by_celltype=True but adata is not provided, or if required data
  is missing from adata or lr_adata.

- **ImportError**

  If required helper functions are not available.

**See also:** `prepareLRInteraction`

**Examples**

**Example 1: Quick spatial specificity analysis (no cell types)**

```python
>>> import laris as la
>>> 
>>> # Prepare LR scores
>>> lr_adata = la.tl.prepareLRInteraction(adata, lr_df)
>>> 
>>> # Identify spatially-specific LR pairs only
>>> laris_lr = la.tl.runLARIS(
...     lr_adata,
...     by_celltype=False,
...     n_top_lr=1000
... )
>>> 
>>> print(laris_lr.head())
```

**Example 2: Full analysis with cell type-specific scores**

```python
>>> # Full LARIS analysis with cell types and the matched-gene test
>>> bg = la.tl.prepareLRBackground(adata, lr_df)
>>> laris_lr, celltype_results = la.tl.runLARIS(
...     lr_adata,
...     adata,
...     by_celltype=True,
...     groupby='cell_type',
...     calculate_pvalues=True,
...     background=bg
... )
>>> 
>>> # Filter for significant interactions
>>> sig_results = celltype_results[
...     celltype_results['p_value_fdr'] < 0.05
... ]
>>> 
>>> print(f"Found {len(sig_results)} significant interactions")
```

**Example 3: Fast exploratory analysis (no p-values)**

```python
>>> laris_lr, celltype_results = la.tl.runLARIS(
...     lr_adata,
...     adata,
...     by_celltype=True,
...     calculate_pvalues=False  # Much faster!
... )
```

**Example 4: The legacy sampled test, with conservative settings**

```python
>>> laris_lr, celltype_results = la.tl.runLARIS(
...     lr_adata,
...     adata,
...     by_celltype=True,
...     background='legacy',          # the older test, chosen explicitly
...     use_conditional_pvalue=True,  # Robust for sparse data
...     n_permutations=5000,
...     prefilter_fdr=True,
...     prefilter_threshold=0.01  # Only test score > 0.01
... )
```

**Example 5: Emphasize spatial specificity**

```python
>>> laris_lr, celltype_results = la.tl.runLARIS(
...     lr_adata,
...     adata,
...     by_celltype=True,
...     spatial_weight=2.0  # Square the spatial scores
... )
```

---

<a id="comparelaris"></a>

### `la.tl.compareLARIS`

```python
la.tl.compareLARIS(
    data,
    conditionMap=None,
    referenceCondition=None,
    sampleToSubject=None,
    scoreCol='interaction_score',
    minSubjectsObserved=2,
    minCellTypePairs=3,
    pseudocount=1e-06,
    fdrMethod='fdr_bh',
    level='both',
    logPseudocount='sizefactor',
    universe=None,
    fdrScope='global',
    fdrLevel=0.05,
    screen='simes',
    variancePrior='auto',
    discreteFilter='tarone',
    conditionKey=None,
    sampleKey=None,
    subjectKey=None,
    use_rep='X_pca',
    n_anchors=100,
    k_anchor=10,
    anchor_balance=True,
    random_seed=0,
)
```

Compare LARIS cell-cell communication results across conditions.

One entry point, two estimators, **selected by the input type**:

- `dict` of per-sample results tables (from
  `runLARIS(by_celltype=True)`) -> the **aggregate estimator**.
- `AnnData` of cell-level LR scores (per-sample
  `prepareLRInteraction` outputs concatenated, with a joint
  embedding in `.obsm`) -> the **matched estimator**.

**Which estimator, when.** They answer different questions and
neither subsumes the other:

- *Input needed*: aggregate - results tables only; matched -
  cell-level scores and a joint embedding.
- *Estimand*: aggregate - change in the subject's interaction profile,
  composition included; matched - change in LR score at *matched cell
  states*.
- *Resolution*: aggregate - per (sender, receiver, LR) triple, so
  directional claims; matched - per LR pair.
- *Composition shifts*: aggregate - part of the effect; matched -
  controlled away.
- *Typical power*: aggregate - conservative at small n; matched -
  higher (cell-level information).

Use the **aggregate** estimator when only result tables are available
(e.g. shared by a collaborator), when you need sender-to-receiver
claims, or as a fast first pass. Use the **matched** estimator when
cell-level data exists, when cell-type composition plausibly differs
between conditions (usual in disease), or when n is small and power
matters. Their disagreements are informative rather than
contradictory: an aggregate hit that vanishes at matched states
changed *compositionally*. When both inputs exist, run both and
combine with `combineComparisons` - the intersection carries
the strongest claims.

Note the two estimators can test different numbers of LR pairs on the
same cohort: detection is assessed on the input each one sees (after
cell-type aggregation and masking for the aggregate path, on the cells
entering the profiles for the matched path), and only the tests
actually performed enter the multiplicity correction. To fix the
tested set explicitly, pass `universe`.

**What the FDR covers.** LR level: BH over all tested LR pairs.
Triple level, set by `fdrScope`: 'global' (default) is BH over all
tested triples, and its adjusted values can be thresholded at any
level; 'stagewise' controls the FDR over the reported LR pairs and the
error of the triples called inside them, but its adjusted values are
valid only at `fdrLevel`; 'per_lr_pair' (the 0.15.0 behaviour) runs BH
separately inside each LR pair, which controls the FDR within each
pair but not over the reported list - under no change, each pair has
up to `fdrLevel` chance of a call, so with hundreds of pairs some call
is likely.

**Rows not detected in every subject** (since S1a) are tested on the
detection counts (Fisher's exact), not on magnitudes: their values in
the subjects that miss them are a floor, and depth decides what is
detected. Detection calls are depth-sensitive; check the depth of the
groups before reading them as biology.

**Depth.** Neither estimator models sequencing or detection depth.
The 'sizefactor' normalisation removes a per-sample scale factor, but
depth also changes which interactions are detected and bends the
score scale in a sample-specific way; the 'auto' fallback (sparse
tables) and the matched estimator are not protected against it. For
example, in a MERFISH mouse colitis cohort whose inflamed mice had
15-39% fewer counts per cell than the healthy ones (depending on cell
type), 3 v 3 splits of the six inflamed mice were compared with the
counts of one group thinned by those ratios (10 splits, each group
thinned in turn, three thinning draws). The LR-level test made FDR
calls in 18 of the 60 comparisons and the matched estimator in 40,
every call lower in the thinned group. These tables were too sparse
for size factors, so the 'auto' fallback was in effect. Compare depth
between the groups (counts or genes per cell, within cell types)
before reading effects that go in its direction.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `data` | dict or AnnData | Either `{sample_name: celltype_results_df}` (aggregate) or a concatenated cell-level LR-score AnnData (matched). The keyword `results=` remains as a deprecated alias. |
| `conditionMap` | dict | Aggregate input only: `{sample_name: condition_label}`. |
| `referenceCondition` | str | The condition every other condition is compared against. Required for both estimators. |
| `sampleToSubject` | dict, optional | Aggregate input only: `{sample_name: subject_id}`. Required when samples include technical replicates (slices of one animal); slices of one subject are averaged before testing. If None, each sample is treated as its own subject (a warning is emitted). |
| `scoreCol` | str | Aggregate input only: score column in the results tables. |
| `minSubjectsObserved` | int, default=2 | Minimum subjects per condition for a testable contrast. |
| `minCellTypePairs` | int | Retired; accepted for backward compatibility and ignored. |
| `pseudocount` | float | Aggregate input only: floor for the descriptive log2FC columns. |
| `fdrMethod` | str, default='fdr_bh' | Multiple-testing correction, over the tests actually performed. |
| `level` | {'both', 'lr', 'triple'}, default='both' | Aggregate input only: which output tables to compute. 'lr' is the fast first pass on large cohorts. |
| `logPseudocount` | 'sizefactor', 'auto' or float, default='sizefactor' | Normalisation before the log used for testing. 'sizefactor' (aggregate input; the default since S1a) divides each sample by a median-of-ratios size factor over the rows non-zero in every sample (Anders & Huber 2010) and adds one floor shared by all samples (half the 5th percentile of the pooled non-zero normalised scores). It cancels any per-sample multiplicative factor exactly, and unlike 'auto' it keeps its scale when depth empties a sample's low tail. With fewer than 50 rows non-zero in every sample it falls back to 'auto' with a warning, and the comparison is then not protected against depth differences between the groups; the matched estimator treats it as 'auto'. 'auto' (the 0.15.0 default) is a per-sample floor - half the 5th percentile of the sample's non-zero scores - with the sample's median log-score subtracted. A float (e.g. 1e-8) gives the fixed-floor behaviour of earlier versions. |
| `universe` | sequence of str, optional | Restrict testing (and hence the FDR burden) to these interaction names, for both estimators. This is the clean way to make two runs - or the two estimators - answer over the *same* set of hypotheses: pass the same universe to both. Interactions in the universe but absent from the data are simply not testable; interactions outside it are dropped before any test. |
| `fdrScope` | {'global', 'stagewise', 'per_lr_pair'}, default='global' | Aggregate input only: multiplicity at the triple level (see "What the FDR covers" above). 'global': BH over all estimable triples (valid at any threshold). 'stagewise' (Heller et al. 2009; stageR, Van den Berge et al. 2017): each LR pair is screened with the Simes combination of its triples' P values (a test of "no triple of this pair changes"), screens are BH-adjusted at `fdrLevel`, and inside each passing pair the triples are Holm-adjusted at the level the screen allows; `pvalue_fdr <= fdrLevel` is the call, rows of pairs that do not pass get 1, and the adjusted values are valid only at `fdrLevel`; it requires `fdrMethod='fdr_bh'`. Extra stage-wise columns: `pvalue_screen`, `pvalue_screen_fdr`. Every row carries `fdr_scope`. |
| `fdrLevel` | float, default=0.05 | Aggregate input: the alpha of the Tarone pre-filter (`discreteFilter`), and for 'stagewise' the level the stage-wise adjustment is computed for (its `pvalue_fdr` values are valid only at this level). |
| `screen` | {'simes', 'lr'}, default='simes' | Aggregate input, 'stagewise' only: 'lr' screens with the Level-1 LR test instead of Simes (needs `level='both'`). Offered for comparison: the LR test also moves with composition, so it tests another null than the stage-wise guarantee assumes. |
| `variancePrior` | {'auto', 'trend', 'constant'}, default='auto' | Both estimators. Prior for the moderated t. 'trend': the prior variance follows a smooth trend in each row's mean centred value over all subjects of the contrast, exactly as limma's `eBayes(trend=TRUE)` (natural spline, limma 3.58.1 `fitFDist`); without it, low-abundance rows of the aggregate tables - whose variance is larger - are under-shrunk and give too many small P values (wild-type-only knockout splits, triples: 8.6% of the lowest third at P < 0.05 against 1.4% of the highest; 4.9% and 3.7% with the trend). 'constant': one prior variance (limma `eBayes(trend=FALSE)`). 'auto' (default): the trend on the aggregate path when the 'sizefactor' normalisation is in effect, the constant prior otherwise and always on the matched path - where the trend gives profiles near the floor a small prior variance and turns depth-driven shifts into calls (2 of 10 knockout null splits). Both follow limma when the fitted prior df is infinite (every row takes the prior variance) and cap the t degrees of freedom at the pooled residual df. The prior used is in the `variance_prior` column. No prior corrects depth differences between the groups. |
| `discreteFilter` | {'tarone', 'none'}, default='tarone' | Both estimators, every BH family (Level 1, Level 2 under every `fdrScope` - for 'stagewise', the kept rows form both the screen families and the confirmation - and the matched table). Tarone's (1990) margin-only Bonferroni-attainability pre-filter (Gilbert 2005, JRSS-C 54:143). The kept set depends only on label-blind margins, so BH on it stays valid at any threshold. It removes detection-test rows that cannot be called at small sample sizes. Whenever a Fisher row's smallest attainable P is at most the threshold (e.g. 4 v 4 or 6 v 3 subjects) it can also drop rows that plain BH would call at a high rank; use discreteFilter='none' for plain BH. The threshold is `fdrLevel` (the 5% level on the matched path). Excluded rows keep their raw `pvalue` and get `pvalue_fdr` = NaN; every row carries `pvalue_min`, its smallest attainable P (0 for the moderated t). `combineComparisons` uses the raw `pvalue`. |
| `conditionKey`, `sampleKey`, `subjectKey`, `use_rep`, `n_anchors`, `k_anchor`, `anchor_balance`, `random_seed` | see compareLARISMatched | Matched input only; see `compareLARISMatched` for their meaning. `conditionKey` and `sampleKey` are required for AnnData input. |
| `results` | deprecated | Former name of `data`. |

**Returns**

- **tuple of pd.DataFrame**

  Aggregate input: `(lr_comparison, triple_comparison)`.
  Matched input: `(comparison, per_subject_profiles)`.
  In both, the first element carries `interaction_name`,
  `log_diff`, `pvalue`, `pvalue_fdr`, subject and detection
  counts, and `test_method`.

**Examples**

```python
>>> # aggregate: from per-sample runLARIS results
>>> lr_cmp, triple_cmp = la.tl.compareLARIS(
...     {"s1": res1, "s2": res2, ...},
...     conditionMap={"s1": "control", "s2": "disease", ...},
...     referenceCondition="control",
...     sampleToSubject={"s1": "mouse1", ...})
>>>
>>> # matched: from concatenated cell-level LR scores
>>> cmp_, profiles = la.tl.compareLARIS(
...     lr_all, conditionKey="genotype", referenceCondition="WT",
...     sampleKey="sample", subjectKey="mouse", use_rep="X_joint")
>>>
>>> # both available: combine into one calibrated p-value per pair
>>> combined = la.tl.combineComparisons(lr_cmp, cmp_)
```

---

<a id="comparelarismatched"></a>

### `la.tl.compareLARISMatched`

```python
la.tl.compareLARISMatched(
    lr_data,
    conditionKey,
    referenceCondition,
    sampleKey,
    subjectKey=None,
    use_rep='X_pca',
    n_anchors=100,
    k_anchor=10,
    anchor_balance=True,
    logPseudocount='auto',
    minSubjectsObserved=2,
    fdrMethod='fdr_bh',
    random_seed=0,
    universe=None,
    variancePrior='auto',
    discreteFilter='tarone',
)
```

Compare conditions on cell-level LR scores at matched cell states.

Complements `compareLARIS`, which tests subject aggregates of
the cell-type-level results: this function works one level lower, on
the cells x LR-pairs score matrix from
`prepareLRInteraction`, and controls for differences in
cell-state composition between samples. Each subject's scores are
per-sample centred (the same scale-equivariant transform as
compareLARIS), evaluated at a common set of expression-space anchors
using the subject's own cells only, and the resulting per-subject
profiles are compared across conditions with the moderated t.

Because every subject is read at the same anchors, a condition that
merely has *more* of some cell state does not shift the comparison -
the estimand is the LR score *at matched states*. And because each
profile uses only its own subject's cells, profiles are independent
across subjects, which is what makes the between-subject test valid
(see the module docstring for the two designs that violated this and
failed their negative controls).

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `lr_data` | AnnData | Cell-level LR scores for ALL samples concatenated: the `lr_data` objects from per-sample `prepareLRInteraction` runs, stacked with matching `var_names`. `.obs` must carry `conditionKey` and `sampleKey` (and `subjectKey` if given); `.obsm[use_rep]` must hold a joint embedding computed across all samples (e.g. Harmony-corrected PCA of the expression data). Raw per-sample score scales do not matter - the per-sample centring removes them exactly. |
| `conditionKey` | str | `.obs` column with the condition label. |
| `referenceCondition` | str | The condition every other condition is compared against. |
| `sampleKey` | str | `.obs` column identifying the sample (section/puck) - the unit of the centring transform. |
| `subjectKey` | str, optional | `.obs` column identifying the biological subject - the unit of inference. Defaults to `sampleKey` (one sample per subject). Slices of one subject are pooled into one profile. |
| `use_rep` | str, default='X_pca' | `.obsm` key of the joint embedding used for anchor matching. |
| `n_anchors` | int, default=100 | Number of k-means anchors spanning the embedding. |
| `k_anchor` | int, default=10 | Cells of each subject averaged per anchor. Small values follow local structure; large values smooth toward the subject mean (`k_anchor -> n_cells` degenerates to the unstandardised mean). |
| `anchor_balance` | {'condition', 'subject', False}, default=True | `True` or `'condition'`: fit the anchor k-means on an equal number of cells from each condition. Without it the anchors follow pooled cell density, so the larger condition's states dominate the matched effect - which is what this estimator is meant to condition away. `'subject'`: an equal number of cells from each subject, so that one large section does not place the anchors. `False`: pooled cells. See `_anchor_points`. |
| `logPseudocount` | 'auto' or float, default='auto' | Passed to the per-sample centring; see `compareLARIS`. `'sizefactor'` (the compareLARIS default) is treated as 'auto' here: size factors are defined on the aggregate tables. |
| `minSubjectsObserved` | int, default=2 | Minimum subjects per condition for a testable contrast. |
| `fdrMethod` | str, default='fdr_bh' | Multiple-testing correction, over the tests actually performed. |
| `random_seed` | int, default=0 | Seed for the k-means anchors and, with `anchor_balance`, for the cell subsample they are fitted on. The calls depend on it, on the order of the cells and, with `anchor_balance`, even on the names of the conditions, whose sorted order sets the order of the draws. On the colitis data there were 112 to 156 calls over six runs (four seeds and two alternate cell orders); 76 of them were called in all six runs, and most of the rest sat near the FDR threshold. Keep these fixed, and report the calls that hold over several seeds. |
| `universe` | sequence of str, optional | Restrict testing and the FDR burden to these interaction names; the centring and profiles are still computed on the full data, so effect sizes do not change. See `compareLARIS`. |
| `variancePrior` | {'auto', 'trend', 'constant'}, default='auto' | Prior for the moderated t. 'auto' (default) is the constant prior on this path. 'trend' (limma `eBayes(trend=TRUE)`) is not recommended here and warns: profiles near the floor have compressed variance, the trend gives them a small prior variance, and their depth-driven shift becomes significant - on wild-type-only knockout splits it called pairs in 2 of 10 null splits (up to 34% of pairs at P < 0.05, all in the direction of the depth difference), against 0 of 10 with the constant prior. |
| `discreteFilter` | {'tarone', 'none'}, default='tarone' | Before BH: Tarone's (1990) margin-only Bonferroni-attainability pre-filter (Gilbert 2005, JRSS-C 54:143). The kept set depends only on label-blind margins, so BH on it stays valid at any threshold. It removes detection-test rows that cannot be called at small sample sizes. Whenever a Fisher row's smallest attainable P is at most the threshold (e.g. 4 v 4 or 6 v 3 subjects) it can also drop rows that plain BH would call at a high rank; use discreteFilter='none' for plain BH. The threshold used is the 5% level. |

**Returns**

- **`(comparison, profiles)` : tuple of pd.DataFrame**

  `comparison` has one row per (comparison, LR pair) with
  `log_diff` (difference of mean anchor-standardised profiles),
  `pvalue` (moderated t when every subject detects the pair in
  its profile cells, otherwise Fisher's exact on subject detection
  counts),
  `pvalue_fdr`, subject and detection counts, and
  `test_method`. `profiles` holds the per-subject standardised
  profiles (subjects x LR pairs) for inspection and plotting.

**Notes**

A subject whose cells do not cover part of the embedding still
answers at every anchor (its nearest cells are used, however far);
with strongly disjoint state distributions the profile leans on
extrapolation. Inspect `profiles` and the embedding overlap before
trusting fine effects in that situation.

**Depth.** This estimator is not protected against depth differences
between the groups. Each profile averages `log(score + eps)` over
cells, and a shallower subject has more cells at the floor, so its
profile sits lower even when a per-sample scale factor is removed
exactly. On wild-type-only knockout splits the median effect of the
tested pairs was ordered by the depth difference of the groups and
every P < 0.05 row of the worst splits went in its direction (none
reached FDR 0.05 under the constant prior; with variancePrior='trend',
2 of 10 splits did). In the colitis depth test described under
`compareLARIS`, it made FDR calls in 40 of the 60 comparisons,
every call lower in the thinned group. In the healthy-against-inflamed
comparison, after the healthy mice were thinned to the inflamed depth,
none of the 140 pairs it had called lower in the inflamed mice was
called again, in any of four thinning draws. Compare depth between the
groups (counts or genes per cell, within cell types) before reading
effects that go in its direction.

---

<a id="comparelariscounts"></a>

### `la.tl.compareLARISCounts`

```python
la.tl.compareLARISCounts(
    data,
    lr_df,
    conditionKey=None,
    referenceCondition=None,
    sampleKey=None,
    subjectKey=None,
    conditionMap=None,
    sampleToSubject=None,
    covariates=None,
    contrast=None,
    groupby=None,
    level='both',
    estimand='total',
    layer=None,
    use_raw=False,
    librarySize=None,
    normFactors='rTMM',
    species='auto',
    checkIntegers=True,
    use_rep_spatial='X_spatial',
    number_nearest_neighbors=20,
    sigma='adaptive',
    regionKey=None,
    regionWeights='full_slide',
    includeSelfPairs=False,
    divisorMode='adaptive',
    memoryBudgetMB=256.0,
    strataKey=None,
    strataMode='niche',
    use_rep=None,
    nStrata=10,
    strataBalance='subject',
    strataGraph='restricted',
    minCellsPerStratum=10,
    strataWeights='pooled_exposure',
    random_seed=0,
    minExpectedEffectiveCount=1.0,
    abundanceTrend=True,
    variancePrior=None,
    robust=False,
    winsorTailP=(0.05, 0.1),
    poissonBound=True,
    dispInterval=(0.0, 4.0),
    dispTol=1e-05,
    minDispRowSum=5.0,
    priorCount=0.125,
    fdrScope='global',
    fdrLevel=0.05,
    fdrMethod='fdr_bh',
    screen='simes',
    universe=None,
    returnEffectiveCounts=False,
)
```

Differential ligand-receptor testing on raw spatial counts via QL-NB GLM.

Computes exact quadratic spatial co-expression counts `N_{g,s}` and
multinomial exposures `E_{A,B,s}` on the diffusion kernel
`G_s = W_s^T W_s` (omitting `diag(G_s)` by default via
`includeSelfPairs=False` for strictly intercellular pairs `i != j`),
applies non-LR TMM composition normalisation (excluding both `lr_df` and
under `species='auto'` the matched shipped LR database), divides by the
analytic Poisson quadratic variance-to-mean ratio `d_{g,s}` (doubled for
homotypic `L = R, A = B`), filters with the label-blind pooled Bourgon
rule `mu_hat_g * min_s E_tilde_{g,s} >= minExpectedEffectiveCount`, and
tests with a quasi-likelihood negative binomial deviance F-test using a
6-component constant-mean-precision conjugate Inverse-chi2 mixture prior by
default (`variancePrior='mixture'`, `d0 in {1, 3, 9, 27, 81, inf}`,
Jeffreys `Dirichlet(0.5)` smoothing scaled by effective sample size
`G_eff = min(G_eff_graph, G_eff_resid)`, and exact log-space mixture-F
posterior predictive P-values). Exact `edgeR 4.0.16` (`legacy=TRUE`)
variance priors remain available via `variancePrior='limma'`
(`limma::fitFDist`) and `variancePrior='limma_robust'` / `robust=True`
(`limma 3.58.1::fitFDistRobustly` with pure-NumPy Cleveland `clowess`).
All modes use an abundance trend on
`A_g = log2(mu_hat_g * mean_s E_tilde_{g,s})` and `poisson.bound=True`.
In default `'mixture'` mode (LARIS's own validated test, not `edgeR`'s
single-prior QL F), component prior df are capped conjugately at
`max(G_eff - 1, 0) * (S - p)` (`df_total <= G_eff * (S - p)`); in
`'limma'` / `'limma_robust'` modes, `df.total` is capped at
`G_tested * (S - p)`. `pvalue_unmoderated` is always returned beside
`pvalue`, and `signed_z` is the common-scale signed standard normal
score `sign(log2fc_shrunk) * Phi^{-1}(1 - pvalue / 2)`.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `data` | AnnData, dict[str, AnnData], or sequence of AnnData | Spatial transcriptomics count object(s) containing raw non-negative integer counts (in `.X`, `.layers[layer]`, or `.raw.X`) and spatial coordinates in `.obsm[use_rep_spatial]`. |
| `lr_df` | pd.DataFrame | Ligand-receptor database with columns `'ligand'` and `'receptor'`. Output `interaction_name` is always `'ligand::receptor'` (matching `prepareLRInteraction`, guaranteeing unique row keys for stagewise screening and `combineComparisons`). If `lr_df` carries an `'interaction_name'` column (e.g. shared CellChat complex names), it is preserved in `complex_name` when any entry differs from `'ligand::receptor'`. Every gene named in `lr_df` (before any `universe` or pair-matching filter) is excluded from the TMM non-LR reference. |
| `conditionKey` | str, optional | Column in `.obs` naming experimental condition (alternative to `conditionMap`). |
| `referenceCondition` | str | Reference (baseline) condition level. |
| `sampleKey` | str, optional | Column in `.obs` identifying physical sections / capture areas. Spatial graphs `W_k` are always constructed strictly within each physical section (block-diagonal across technical-replicate slices). Required when `data` is a single concatenated `AnnData`. |
| `subjectKey` | str, optional | Column in `.obs` identifying independent biological replicates (or lesion/unit IDs). When omitted (and `sampleToSubject` is None), each section is treated as its own subject with a warning. |
| `conditionMap` | dict[str, str], optional | Mapping `sample_id -> condition` (or `subject_id -> condition`). |
| `sampleToSubject` | dict[str, str], optional | Mapping `sample_id -> subject_id` for dict/sequence input. |
| `covariates` | sequence of str, optional | Subject-level blocking/nuisance column(s) in `.obs` (e.g. `['slide']` for `~ 1 + condition + slide`). Columns with `category`, `object`, string, or `bool` dtype are encoded as categorical factors (even when category labels are integers); floating columns are treated as continuous; plain integer columns are treated as continuous with a warning (cast discrete batch codes to `category` or `str`). |
| `contrast` | str or np.ndarray, optional | Specific condition name, design column name, contrast vector `(p,)`, or contrast matrix `(p, q)`. Default None tests every non-reference condition against `referenceCondition`. |
| `groupby` | str, optional | Cell-type column in `.obs` for sender-receiver triple testing. When None, only untyped LR-level counts are tested (`level='lr'`). |
| `level` | {'both', 'lr', 'triple'}, default='both' | Granularity to test. Forced to `'lr'` when `groupby is None`. |
| `estimand` | {'total', 'matched', 'both'}, default='total' | `'total'` tests total effective signaling rate `U` (includes micro-environment composition differences). `'matched'` tests the count-based post-stratified state-matched signaling rate `M` across common-support spatial niches/states using moment-matched harmonic effective exposure `E_eff`. `'both'` runs both estimands in a single pass and returns a frozen, non-iterable `BothComparisons` exposing `.total` / `.matched` (and backwards-compatible mapping lookup `['total']` / `['matched']`, `.keys()`, `.values()`, `.items()`, `.get()`; pass `res.total[0], res.matched[0]` to `combineComparisons`). |
| `layer` | str, optional | Layer holding raw integer counts (mutually exclusive with `use_raw`). |
| `use_raw` | bool, default=False | Read raw integer counts from `adata.raw.X`. |
| `librarySize` | str or np.ndarray, optional | Cell-level total counts `s_i`. Default None sums *all* features in the count matrix (or the shared gene intersection, with a warning, when input sections have differing gene panels) before subsetting to LR genes. Drop blank/negative control probes beforehand if they should not enter `s_i`. |
| `normFactors` | {'rTMM', 'TMM', 'none'}, dict, pd.Series, pd.DataFrame, or np.ndarray, default='rTMM' | Composition normalisation factors `f_{s,t}` (geometric mean 1.0).<br><br>• `'rTMM'` (default): All-pairs robust housekeeping redescending M-estimator building on the all-pairs GMPR structure (Chen et al. 2018, *PeerJ* 6:e4600: geometric mean of pairwise sample ratios, eliminating single-reference choice and tie dependence). Replaces the pairwise median with a total-variance precision-weighted Tukey biweight (`c_loc = 3.5`) initialised at the antisymmetric Half-Sample Mode with biological variance `sig_bio^2` added to multinomial Poisson variance `v_pois = (L - x)/(L * x * ln(2)^2)`, plus label-blind one-sided excess-variance housekeeping weights (`S >= 4`, 3 IRLS passes). Uses exact all-pairs Hodge consensus for `S <= 24` and an `O(S * G)` scale-/order-/automorphism-invariant cohort median-profile M-estimator for `S > 24`. Zero counts in either sample of a pair are excluded from that pairwise ratio (same zero handling as TMM and GMPR). Limits: unstable starting around 30% of reference genes shifted one way 2-fold, breaks down near 40% like other normalisers, slightly more biased than `'TMM'` in sparse depth-confounded pseudobulks, and 1.5-fold shifts are hardly corrected by any method.<br>• `'TMM'`: exact Robinson-Oshlack TMM (matching `edgeR::calcNormFactors(method='TMM')`; note that symmetric 30% rank-trimming incurs residual bias under large one-sided non-LR programme shifts with biological variance, e.g. `-0.37` log2 at reference SD `0.25` with 20% of genes tripled).<br><br>Applied on non-LR pseudobulk counts against total library sizes `sum(s_i)` per subject, per cell type (for `U` triples), per retained stratum (for `M` LR), and per `(type, retained stratum)` (for `M` triples), using *only* cells inside retained strata for `M`. If *any* subject has `< 20` cells, `< 10,000` non-LR counts, or `< 30` jointly positive non-LR genes in a group, the *entire* group falls back with a `UserWarning` and affected rows are flagged with `norm_fallback=True`: `U` cell types take the equal-weight coordinate-wise median of log factors across qualifying types when `>= 3` types qualify, else `1.0` (never library-weighted average or raw all-cell `f_subj`); `M` strata fall back to stratum post-stratified factors across retained strata (or `1.0`); `M` `(type, stratum)` groups pool own-type strata first (`type_post_stratified`), then fall back to the `>= 3` equal-weight median (or `1.0`). If the panel has `< 30` non-LR genes, falls back to `1.0` with a warning (the cliff sits at 30-gene panels). When passed as a `pd.Series` or `pd.DataFrame` (rows = subjects, columns = types), entries are aligned strictly by label, never by position; 1D/2D `np.ndarray` follows lexicographic `sorted(subjects)` / `sorted(types)`. |
| `species` | {'auto', 'human', 'mouse'} or None, default='auto' | Shipped LR database excluded from the non-LR reference pool in addition to all genes named in `lr_df`, so pre-filtering `lr_df` to measured pairs (or testing a single pathway) never leaks unpaired LR database genes into composition normalisation. `'auto'` matches exact symbol casing first (requiring `>= 3` overlaps and `>= 2x` dominance over the other species; silent with no extra exclusion on synthetic gene names, loud warning on mixed-species or non-standard casing). Argument matching is case-insensitive (e.g. `'Auto'` / `'Mouse'`). Pass `None` to exclude only genes named in `lr_df`. Recorded in `.attrs`. |
| `checkIntegers` | bool, default=True | Require non-negative integer values (`max\|X - round(X)\| <= 1e-6`). |
| `use_rep_spatial` | str, default='X_spatial' | Key in `.obsm` containing 2D/3D spatial coordinates. |
| `number_nearest_neighbors` | int, default=20 | Target number of nearest neighbours (including self) for `W_k`. Equidistant distance ties at the `k`-th place (within relative tolerance `1e-7`) are kept or dropped whole as one shell so `W_k` is strictly invariant under all rigid motions `E(d)`: on exact hexagonal lattices `k=20` yields 19 neighbours with self (18 without; rings without self close at `k in {6, 12, 18, 30, 36}`); on exact square lattices `k=20` yields 21 with self (20 without; rings without self close at `k in {4, 8, 12, 20, 24}`). `.attrs['n_tied_shell_spots']` counts spots with a tied shell in the `U` kernels. |
| `sigma` | float or 'adaptive', default='adaptive' | Exponential kernel bandwidth (`exp(-d / sigma)`); `'adaptive'` uses half the mean k-NN edge distance within each physical section. |
| `regionKey` | str, optional | Column in `.obs` identifying annotated regions/lesions (or a boolean mask of retained core spots) embedded in larger slides. With `regionWeights='full_slide'`, `W_k` is built on *all* cells in the physical section (including unannotated `NaN`/`False` background cells) before summing over region spots `u in R`; marginal rates `r_L, r_R` then weight cells by column sums `w_j = (W_{k,R}^T 1)_j`. With `regionWeights='within_region'`, `W_{k,R}` is built strictly on the cells inside region `R` (zero external diffusion). |
| `regionWeights` | {'full_slide', 'within_region'}, default='full_slide' | How `W` handles boundaries when `regionKey` is supplied. |
| `includeSelfPairs` | bool, default=False | Whether to retain same-cell / same-spot diagonal pairs (`i == j`) in `G = W^T W`. Defaults to `False` (exact Hoeffding U-statistic on distinct pairs `i != j`), which measures strictly intercellular signaling, prevents diagonal-share (`p_diag`) Simpson's paradox on column-restricted strata (where narrowing/fragmenting a stratum shifts `p_diag` and creates spurious drops on mutually exclusive paracrine pairs), yields exact TMM invariance for `A == B`, and leaves cross-type triples (`A != B`) unchanged. Set to `True` to include same-spot co-expression (e.g. coarse 55 um multi-cell Visium spots matching the V-statistic `W^T W` definition). |
| `divisorMode` | {'adaptive', 'uniform'}, default='adaptive' | How the Poisson variance-to-mean effective-count divisor `d_{g,s}` is computed. `'adaptive'` (default) scales the two linear-in-depth variance terms by label-blind subject-pooled exact unbiased pairwise spatial concentration factors `(kappa_1, kappa_2)` accumulated in the same memory-bounded `G = W^T W` streaming pass via exact `V_i^2 - U_i = (sum_j G^*_{ij} C_j)^2 - sum_j (G^*_{ij})^2 C_j` (strictly non-negative on integer counts, exact factorial self-terms for homotypic `L == R, A == B` under `includeSelfPairs=True`), normalised by the exact per-subject Poisson factorial baseline `(S_{R,s} - m_sub) / sum_sB_s` (so true DE, complete KO, high biological dispersion, sequencing-depth ratios, and normalisation factors cancel identically) and shrunk toward `1.0` with prior pseudo-count `tau = 10`. Stays close to exact `Var(N) / E[N]` on confined stripes, one-confined / one-ubiquitous pairs, salt-and-pepper, sharp disjoint borders, and homotypic pairs while preserving exact per-subject depth scaling `a_s, b_s` and `M(1 stratum) == U`. Notes: runs `~1.0-1.2x` uniform time on small cohorts, `~1.2-1.9x` whole-run wall time on large tissues (e.g. 900k-cell colitis Fig. 5: 312 s -> 593 s single-session; `~2.1-2.8x` on the `_stream_geometry_scalars` CPU pass on 100k-200k cells), with additional working memory beyond `memoryBudgetMB` for the section's LR count matrices and per-block dense variance arrays (e.g. `+114 MB` RSS on a 100k-cell, 4-type tissue); the third variance term `c_s` remains uniform (exact `Var(N) / (d * E[N])` sits in `[0.886, 1.062]` on sparse data); with `regionKey` + `regionWeights='full_slide'` the receptor total is column-sum weighted so the factorial identity holds to `O(1 / S_R)`; and integer counts are recommended (non-integer inputs under `checkIntegers=False` can yield negative `V^2 - U` entries that are clipped to zero). `'uniform'` uses the closed-form constant-rate divisor `r_R f_B a_s + r_L f_A b_s + c_s`. |
| `memoryBudgetMB` | float, default=256.0 | Memory budget (MB) for row-block streaming of `G = W^T W`. One unified code path is always executed regardless of dataset size. |
| `strataKey` | str, optional | Pre-computed discrete micro-environment/state column in `.obs` (e.g. `'Leiden_neigh'`). Active when `estimand in {'matched', 'both'}`. |
| `strataMode` | {'niche', 'transcriptomic'}, default='niche' | Strata construction mode when `strataKey` is None. Default `'niche'` clusters leave-one-out uniform k-NN neighbourhood composition (`1/(k - 1)` over typed non-self neighbours, UMVUE with `n_eff = k - 1` and conditionally independent of a cell's own label given local niche composition; or `1/(k - 1)` mean of `use_rep` when `groupby` is None). `'transcriptomic'` clusters `obsm[use_rep]` directly. Under both modes, a warning is emitted if median top cell-type purity exceeds 0.85 with `strataGraph` in `{'restricted', 'rebuilt'}`. |
| `use_rep` | str, optional | Embedding key in `.obsm` used when `strataMode='transcriptomic'` or when `strataMode='niche'` with `groupby is None`. |
| `nStrata` | int, default=10 | Number of Lloyd k-means strata (`n_init=100`) when `strataKey` is None (automatically capped at the number of distinct feature vectors in the clustering input). Set `nStrata` strictly above the number of major histological compartments (default `10`) so compartment interfaces form their own boundary stratum rather than diluting rare interior compartments via Bayes base-rate shifts. `nStrata=1` reduces `M` identically to `U` when each physical section constitutes a single unit (or under `regionWeights='within_region'` or `strataGraph='full_section'`); with `regionKey` under `regionWeights='full_slide'` or multi-subject sections, `U` keeps external full-section columns whereas `strataGraph='restricted'` / `'rebuilt'` restrict transcripts strictly inside each unit. |
| `strataBalance` | {'subject', 'condition', 'pooled'}, default='subject' | Exact weighting rule for Lloyd k-means strata construction (using `sample_weight` and exact `math.fsum` aggregation over all cells whenever `n_unique <= 10,000 * n_subjects`, so no cells are discarded from larger subjects; discrete `groupby` niches are losslessly deduplicated via exact integer `gcd` reduction with columns ordered by a six-level exact-integer label-free signature). When `n_unique` exceeds `10,000 * n_subjects` for discrete `groupby` niches (or total cells exceed `10,000 * n_subjects` for continuous `use_rep`), falls back to bounded-memory streaming feature-hash selection preserving exact `1 / m_b` bucket weights. Neither section names nor coordinate bytes ever enter the k-means input. Both `'subject'` and `'pooled'` are strictly label-blind; `'condition'` weights conditions equally and is invariant to condition-name strings. |
| `strataGraph` | {'restricted', 'rebuilt', 'full_section'}, default='restricted' | How stratum spatial graphs are formed for `M`. Default `'restricted'` extracts the exact diagonal block `G_full[im, im]` via column-sliced `W_full[:, im]` (with `diag(G)` dropped when `includeSelfPairs=False` and `row_nnz >= 2` row pruning): fixed physical bandwidth `sigma`, zero outside-stratum transcripts read, zero phantom long-range edges, and no per-stratum KDTree rebuilds. `'rebuilt'` rebuilds a fresh `k`-NN graph strictly on cells inside stratum `m`. `'full_section'` slices focal rows `W_full[im, :]` retaining cross-border neighbour weights. |
| `minCellsPerStratum` | int, default=10 | Minimum cells required in *every* subject to retain a stratum in the common support for `M`. |
| `strataWeights` | {'pooled_exposure', 'equal', 'geometric'}, default='pooled_exposure' | Label-blind reference stratum weighting rule `w_tilde_m` (summing to 1 over retained strata with positive exposure in every subject) for `M`: `'pooled_exposure'` weights stratum `m` by `sum_s E_adj_{s,m}`; `'equal'` assigns `1 / M_used` to each active stratum; `'geometric'` weights by the geometric mean `(prod_s E_adj_{s,m})^(1/S)`. |
| `random_seed` | int, default=0 | Random seed for deterministic weighted Lloyd k-means strata (and the streaming feature-hash fallback when `n_unique > 10,000 * n_subjects`) in `M`. Estimated strata can vary across seeds, especially in tissue without distinct spatial compartments; report calls that hold across several seeds (or supply fixed compartments via `strataKey`). |
| `minExpectedEffectiveCount` | float, default=1.0 | Label-blind pooled Bourgon filter threshold: `mu_hat_g * min_s E_tilde_{g,s} >= minExpectedEffectiveCount`. |
| `abundanceTrend` | bool, default=True | Fit an empirical-Bayes variance trend on `A_g = log2(mu_hat_g * mean_s E_tilde_{g,s})` (`lowess(span=0.4)` when `variancePrior='limma_robust'` / `robust=True`, natural cubic spline when `variancePrior` is `'mixture'` or `'limma'`). |
| `variancePrior` | {'mixture', 'limma', 'limma_robust'}, optional | Empirical-Bayes QL dispersion prior. When `None` (default), selects `'mixture'` if `robust=False` and `'limma_robust'` if `robust=True`.<br><br>• `'mixture'` (default): LARIS's own 6-component constant-mean-precision conjugate Inverse-chi2 mixture (`d0 in {1, 3, 9, 27, 81, inf}`, `E[1/sigma^2] = 1/s0^2` centered at the `fitFDist` trend; distinct from `edgeR`'s single-prior test) fitted via EM-safeguarded damped softmax-Newton under a composite likelihood weighted by `G_eff = min(G_eff_graph, G_eff_resid)` with symmetric Jeffreys `Dirichlet(0.5)` smoothing (warning if `max_iter=2000` is hit without convergence). Component prior df are capped conjugately at `d0_eff = min(d0_m, max(G_eff - 1, 0) * (S - p))` inside both `s2_post` and `df_total` so moderation vanishes cleanly to the exact unmoderated QL F-test as `G_eff -> 1`. Returns exact log-space mixture-F posterior predictive P-values with per-component Poisson flooring. `G_eff_graph` accounts for shared ligand/receptor genes in `O(G)` time (identical rule for LR pairs and triples), while `G_eff_resid` measures effective independent rows from signed NB deviance residuals orthogonal to `col(design)` in `O(G * df_resid^2)` time (note: a low `G_eff_resid` reflects either inter-subject co-expression *or* one noisier subject inflating residual variance across rows simultaneously). On very small tables (`< 20` rows) or tables with a discrete hypervariable minority (e.g. 10% of rows at 16x variance), check `pvalue_unmoderated` alongside `pvalue`. Diagnostics are stored in `df.attrs` (`g_eff`, `g_eff_graph`, `g_eff_resid`, `mixture_weights`, `mixture_df_grid`).<br>• `'limma'`: non-robust `limma::fitFDist` (exact parity with `edgeR 4.0.16::glmQLFit(legacy=TRUE, robust=FALSE)`).<br>• `'limma_robust'`: pure-NumPy port of `limma 3.58.1::fitFDistRobustly` (Phipson et al. 2016; Cleveland `clowess` trend). On tiny `10-12` row tables, `df2.shrunk` agrees with `limma` within `~1.1%` (`P` within `~3.8e-3`), matching `limma`'s own `~1.2%` sensitivity to 1-ULP input perturbations.<br><br>Note: `pvalue_unmoderated` (plus raw `deviance_diff`, `ql_s2`, and `df_resid`) is always returned for direct unmoderated checks. |
| `robust` | bool, default=False | Convenience shortcut selecting `variancePrior='limma_robust'` when `variancePrior=None`. Passing `robust=True` alongside an explicit `variancePrior` other than `'limma_robust'` raises `ValueError`. |
| `winsorTailP` | tuple of (float, float), default=(0.05, 0.10) | Lower and upper tail Winsorisation probabilities passed to `fitFDistRobustly` when `variancePrior='limma_robust'` (or `robust=True`). |
| `poissonBound` | bool, default=True | Enforce `edgeR::glmQLFTest(poisson.bound=TRUE)` floor on rows where `any_s(ql_post_g * (1 + alpha * mu_{g,s}) < 1)`. |
| `dispInterval` | tuple of (float, float), default=(0.0, 4.0) | Search interval for common NB dispersion `alpha` (optimised on `alpha^(1/4)` as in `edgeR::dispCoxReid`). |
| `dispTol` | float, default=1e-5 | Tolerance passed to Brent optimisation of `alpha^(1/4)`. |
| `minDispRowSum` | float, default=5.0 | Minimum `sum_s N_tilde_{g,s}` for inclusion in common dispersion fit (mirrors `edgeR::dispCoxReid(min.row.sum=5)`; all qualifying rows are kept without the 10,000-row systematic subset). |
| `priorCount` | float, default=0.125 | Prior count added via `edgeR::addPriorCount` for `log2fc_shrunk` (and `signed_z` sign). Deviance F-tests always use unshrunk MLEs. |
| `fdrScope` | {'global', 'stagewise'}, default='global' | Multiplicity rule. `'global'` pools all tested rows across all comparisons into a single BH family (matching `compareLARIS`). `'stagewise'` screens triple families across comparisons and requires `fdrMethod='fdr_bh'`. |
| `fdrLevel` | float, default=0.05 | Target FDR level for `fdrScope='stagewise'`. |
| `fdrMethod` | str, default='fdr_bh' | `statsmodels.stats.multitest.multipletests` correction method. |
| `screen` | {'simes', 'lr'}, default='simes' | Screening P-value for `fdrScope='stagewise'`. |
| `universe` | sequence of str, optional | Optional subset of `interaction_name` strings to restrict testing to. |
| `returnEffectiveCounts` | bool, default=False | Attach effective-count diagnostics in `df.attrs['effective_counts']`. For `estimand='total'` (`U`), keys are `subjects`, `row_keys`, `N_raw`, `E_raw`, `E_adj`, `d`, `N_eff`, `E_eff`, and `passed_filter`. For `estimand='matched'` (`M`), keys are `subjects`, `strata`, `row_keys`, `N_eff`, `E_eff`, `M_hat`, `mu_bar`, `w_tilde`, `d_weighted`, `n_strata`, and `passed_filter`. |

**Returns**

- **tuple of (pd.DataFrame, pd.DataFrame) or BothComparisons**

  When `estimand='total'` or `estimand='matched'`, returns
  `(lr_results, triple_results)` sorted by ascending `pvalue` (the
  skipped level is empty when `level='lr'` / `groupby is None` or
  `level='triple'`). When `estimand='both'`, returns a frozen,
  non-iterable `BothComparisons` exposing `.total` / `.matched`
  (and backwards-compatible `['total']` / `['matched']` lookup) while
  raising `TypeError` on accidental tuple unpacking. Key output columns
  (triples prepend `sender`, `receiver`; matched tables append
  `n_strata`):

  - `interaction_name`, `ligand`, `receptor`, `comparison`,
    `estimand`: identifiers and estimand label (`'total'` /
    `'matched'`).
  - `log2fc`, `log2fc_shrunk`, `log_diff`: unshrunk MLE log2 fold
    change (`+-inf` on all-zero separated arms), prior-count-shrunk
    log2 fold change, and natural-log shrunk difference.
  - `ave_eff_count`, `trend_covariate`, `min_eff_exposure`,
    `mean_d`: label-blind filtering abundance, EB trend covariate
    `A_g`, minimum adjusted effective exposure across subjects, and
    mean quadratic variance-to-mean divisor `d_{g,s}`.
  - `nb_dispersion`, `ql_s2`, `ql_prior`, `ql_post`: shared
    Cox-Reid NB dispersion `alpha`, per-row raw QL dispersion, prior
    trend scale, and posterior QL dispersion (in `'mixture'` mode,
    posterior mean precision inverse `1 / E[sigma^{-2} | s2]`).
  - `df_resid`, `df_prior`, `df_total`: residual df (with zero-fit
    adjustment), effective prior df, and total df (row-specific under
    `'mixture'` and `'limma_robust'`).
  - `deviance_diff`, `F_stat`, `signed_z`: NB GLM deviance
    difference, F statistic (in `'mixture'` mode, equivalent F quantile
    matching `pvalue` on `df_total`, not `deviance_diff / ql_post`),
    and two-sided signed normal score
    `sign(log2fc_shrunk) * Phi^{-1}(1 - pvalue / 2)` (strictly monotone
    with `pvalue` on a common scale across all modes; `NaN` for
    multi-df contrasts).
  - `below_poisson_bound`, `separated`, `passed_filter`,
    `norm_fallback`: boolean diagnostic flags (`norm_fallback=True`
    marks any row whose subject/type/stratum normalisation factor was
    borrowed from a median/post-stratified fallback or set to `1.0`).
  - `pvalue`, `pvalue_unmoderated`, `pvalue_fdr`, `fdr_scope`:
    moderated two-sided P-value, unmoderated QL F P-value (respecting
    `poissonBound`; rows with `ql_s2 <= 1e-9` and positive contrast
    deviance are marked untestable `NaN` in `pvalue_unmoderated`, and
    also in `pvalue` when `df_prior == 0` such as `S - p = 1`),
    adjusted FDR, and multiplicity scope.

  Provenance (`subjects`, `design_columns`, `norm_factors`,
  `divisor_mode`, `nb_dispersion`, `n_disp_rows`,
  `variance_prior`, `robust`, `df_prior_base`,
  `df_prior_median`, `df_prior_min`, `n_robust_outliers`,
  `n_tied_shell_spots`, `knn_tie_rule`, plus `g_eff` /
  `mixture_weights` under `'mixture'` and `m_support_summary` for
  `M`) is stored in `.attrs`.

**Notes**

- **State-matched `M` boundary & estimated-strata semantics:**
  `strataGraph='restricted'` (default) restricts transcripts strictly
  *inside* matched spatial niches while preserving the exact full-section
  bandwidth `sigma` (and omitting `diag(G)` under default
  `includeSelfPairs=False` to avoid diagonal-share Simpson's paradox on
  narrowing or fragmented domains). Cross-stratum boundary borders are
  excluded; opt-in `strataGraph='full_section'` retains cross-border
  weights at the cost of boundary-width sensitivity and is not strictly
  moment-matched when strata interleave (variance ratio up to `~1.5`).
  Common-support pruning is evaluated across **all** subjects in the cohort
  simultaneously (in 3+ condition cohorts, a stratum absent in one
  condition is pruned from all pairwise contrasts; a warning is emitted if
  `> 20%` of strata or cells are dropped). Under compartment-proportion
  shifts with *estimated* strata, `nStrata >= 6` (default `10`)
  isolates boundaries when niches differ sharply in cell-type mix (e.g.
  90/10 vs 10/90); weakly separated niches (e.g. 65/35 vs 35/65) still
  leave residual LR-level shift under estimated strata unless true niche
  labels are passed via `strataKey`. Estimated `M` strata remain
  sensitive both to `random_seed` (`n_init=100`) and to small k-NN
  boundary perturbations (on Visium heart tissue, changing a single
  neighbour on ~0.8% of spots can move `M` triple `P` values by up to
  `0.74`); report calls that hold across seeds or supply fixed domains in
  `strataKey`.
- **Spatially confined genes & adaptive divisor (`divisorMode='adaptive'`):**
  Under default `divisorMode='adaptive'`, exact unbiased pairwise
  concentration factors `(kappa_1, kappa_2)` are accumulated in the same
  memory-bounded `G = W^T W` streaming pass via exact `V_i^2 - U_i`
  and normalised by the exact per-subject Poisson factorial baseline,
  restoring unit variance-to-mean scaling even on confined 5-10% stripes,
  sharp boundaries, and 4x between-arm depth disparities. With opt-in
  `divisorMode='uniform'`, genes confined to a fraction `f` of tissue
  carry `1.5-10x` larger `Var(N) / (d * E[N])` which can inflate null
  calls under extreme between-arm depth differences.
- **One residual df (`S - p = 1`) & `G_eff_resid`:**
  When `S - p = 1` (e.g. 2 vs 1), cross-row residual correlation cannot
  be estimated, so `variancePrior='mixture'` sets `G_eff_resid = 1.0`,
  disables empirical-Bayes moderation with a warning, and marks rows with
  near-zero residual dispersion (`ql_s2 <= 1e-9`, `deviance_diff > 1e-12`)
  as untestable `NaN` in both `pvalue` and `pvalue_unmoderated`
  (excluded from BH). A 1-df design has almost no power and isolated calls
  there are not reliable. For `S - p >= 2`, `_compute_geff_resid`
  estimates cross-row residual correlation via the orthogonal Frobenius
  norm of normalised NB deviance residuals (`O(G d1^2)`): it protects
  against group-confined correlated factors, at the cost of lower power
  when a single subject is markedly noisier (which lowers `G_eff_resid`)
  and a mild `~7.2-7.8%` `P < 0.05` tail on strongly correlated
  `2 vs 2` designs.
- **Invariance & precision boundaries:** spatial graphs use the vectorised
  distance-pure whole-shell k-NN rule (`tie_rtol = 1e-7`, order-free
  midpoint centring), making neighbour sets strictly invariant under all
  rigid motions `E(d)` (shifts, axis swaps, reflections, arbitrary
  rotations, positive scaling, and row/name permutations) on both
  continuous tissues and exact square/hexagonal lattices (pairwise
  distances agree to `~3e-13` at coordinates near 3,000). `M`'s
  weighted k-means input is constructed strictly from deduplicated feature
  vectors in canonical six-level exact-integer column order for
  `groupby != None` (or order-free sorted neighbour means for continuous
  `use_rep`). Downstream `U` and `M` `P` values are invariant up to
  floating-point accumulation and Brent dispersion tolerances (typically
  `<= 1e-7`; bitwise reproduction requires the same thread count).
- **Dispersion subset departure from `edgeR::dispCoxReid`:** all filtered
  rows with `sum_s N_tilde_{g,s} >= minDispRowSum` are kept (no 10,000-row
  systematic subset above 20,000 rows), so `nb_dispersion` is strictly
  invariant to row ordering.
- **Bilinear composition sensitivity:** because
  `E_{A,B,s} = f_{s,A} f_{s,B} E^{raw}`, any residual bias `delta` in
  `log2(f)` appears as `-2 * delta` on `A = B` pairs. Default
  `normFactors='rTMM'` removes most asymmetric composition bias from
  one-sided non-LR shifts up to `~20%` of reference genes shifted 2-fold
  (and 30% shifted 3-fold), whereas classic `normFactors='TMM'` retains
  symmetric rank-trimming bias under large asymmetric shifts. Inspect
  `norm_fallback=True` rows when rare cell types fail the minimum
  cell/count/gene thresholds.
- **Homotypic pairs (`L = R`):** the `2x` technical Poisson variance
  factor in `d_{g,s}` applies to same-type `L = R, A = B` pairs, but
  correlated biological fluctuation of a single gene entering both sides
  (`b_L^2`) doubles the biological log-variance for *all* `L = R` rows
  (LR level, same-type `A = B`, and cross-type `A != B`). Under
  non-robust EB shrinkage toward predominantly heterotypic pairs, `L = R`
  rows inflate to `~11-15%` at `P < 0.05` already at `sigma_b = 0.3`
  (shipped CellChat mouse and human databases contain zero `L = R` rows;
  a `UserWarning` is emitted whenever `lr_df` includes `L = R` rows).

**Examples**

```python
>>> import laris as la
>>> lr_df = la.datasets.lrDatabase(species='mouse')
>>> # Single concatenated AnnData with raw counts in .X and obsm['X_spatial']
>>> res = la.tl.compareLARISCounts(
...     adata,
...     lr_df,
...     conditionKey='condition',
...     referenceCondition='Healthy',
...     sampleKey='section_id',
...     subjectKey='mouse_id',
...     groupby='cell_type',
...     estimand='both',
... )
>>> lr_u, tr_u = res.total
>>> lr_m, tr_m = res.matched
>>> lr_sig = lr_u[lr_u['pvalue_fdr'] < 0.05]
>>> # Combine U and M LR-level evidence via dependent Bonferroni
>>> lr_comb = la.tl.combineComparisons(lr_u, lr_m)
>>> # Untyped Visium lesions with slide blocking covariate
>>> lr_lesion, _ = la.tl.compareLARISCounts(
...     slides_dict,
...     lr_df,
...     conditionKey='genotype',
...     referenceCondition='WT',
...     subjectKey='lesion_id',
...     regionKey='lesion_id',
...     covariates=['slide'],
...     estimand='total',
... )
```

---

<a id="bothcomparisons"></a>

### `la.tl.BothComparisons`

Result container returned by `compareLARISCounts` for `estimand='both'`.

Supports attribute access (`res.total`, `res.matched`) and backwards-
compatible key lookup (`res['total']`, `res['matched']`), while
explicitly raising `TypeError` on iteration so accidental unpacking
(`lr, tr = compareLARISCounts(..., estimand='both')`) fails loudly
instead of silently binding the strings `'total'` and `'matched'`.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `total` | tuple of (pd.DataFrame, pd.DataFrame) | `(lr_results, triple_results)` for the total-rate estimand `U`. |
| `matched` | tuple of (pd.DataFrame, pd.DataFrame) | `(lr_results, triple_results)` for the state-matched estimand `M`. |

**Attributes**

| Parameter | Type | Description |
|---|---|---|
| `total` | tuple of (pd.DataFrame, pd.DataFrame) | `(lr_results, triple_results)` for the total-rate estimand `U`. |
| `matched` | tuple of (pd.DataFrame, pd.DataFrame) | `(lr_results, triple_results)` for the state-matched estimand `M`. |

---

<a id="combinecomparisons"></a>

### `la.tl.combineComparisons`

```python
la.tl.combineComparisons(
    comparison_a,
    comparison_b,
    on='interaction_name',
    method='bonferroni',
    fdrMethod='fdr_bh',
    suffixes=('_a', '_b'),
)
```

Combine two comparison tables into one p-value per interaction.

Intended for the two `compareLARIS` estimators run on the same
cohort. They use the same data, so their p-values are dependent, and
the combination must stay valid under that dependence. The combined
null is "no change under either estimand" (both nulls true); a
rejection means the interaction changed in at least one of the two
senses (in profile including composition, or at matched states), and
the per-estimator columns retained in the output say which.

Methods (`method=`):

- `'bonferroni'` (default since S1a): `min(1, 2 * min(pa, pb))`.
  Valid under any dependence between the two p-values. A p of 1 in
  one estimator costs the other a factor of 2, never more.
- `'simes'`: `min(2 * min(pa, pb), max(pa, pb))`. At most the
  Bonferroni value, and smaller when both estimators agree (two
  p-values of 0.01 give 0.01). Valid when the two p-values are
  positively dependent (PRDS), which is expected for two estimators of
  related quantities on the same subjects, but not guaranteed under
  arbitrary dependence.
- `'cauchy'`: the Cauchy combination (ACAT; Liu & Xie 2020), the
  0.15.0 default, kept to reproduce earlier results. Each p is
  transformed to `tan((0.5 - p) * pi)`, the transforms are averaged
  and mapped back. It is close to the smaller p when the other is
  moderate, but the transform of a p near 1 is a large negative
  number: a p of exactly 1 (clipped to 1 - 1e-15) outweighs any p above
  about 1e-15 in the other estimator, and p = 0.999 outweighs any p
  above about 0.001. Since S1a routes rows not detected in every
  subject to Fisher's exact test, whose p is often exactly 1, this
  veto removed real matched-estimator calls (7 in the colitis
  example); use it only to reproduce 0.15.0.

Fisher's and Stouffer's methods are not offered: they assume
independent p-values, which two estimators on the same data are not.

The merge is an inner join, so the combined table defines a single
shared universe and the FDR is computed over exactly that set -
resolving the different effective multiplicities of the two
estimators for the combined call. Rows untested in either estimator
(NaN p) get a NaN combined p and stay out of the FDR.

**Depth.** The combination inherits the depth sensitivity of both
inputs: in the colitis depth test described under
`compareLARIS`, the default `method='bonferroni'` made FDR
calls in 45 of the 60 comparisons, every call lower in the thinned
group.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `comparison_a`, `comparison_b` | pd.DataFrame | Tables with `on` and `pvalue` columns (any first element returned by `compareLARIS`). |
| `on` | str or list of str, default='interaction_name' | Merge key(s). Use `['interaction_name', 'comparison']` for multi-condition tables. |
| `method` | {'bonferroni', 'simes', 'cauchy'}, default='bonferroni' | Combination rule; see above. |
| `fdrMethod` | str, default='fdr_bh' | Correction applied to the combined p-values. |
| `suffixes` | tuple, default=('_a', '_b') | Suffixes for the per-estimator columns. |

**Returns**

- **pd.DataFrame**

  One row per shared interaction: the merge keys, per-estimator
  `pvalue`/`log_diff` columns, `concordant` (same effect
  sign), `pvalue_combined`, `pvalue_fdr` and `combine_method`.

---

<a id="buildjointembedding"></a>

### `la.tl.buildJointEmbedding`

```python
la.tl.buildJointEmbedding(
    data,
    batch_key=None,
    method='harmony',
    groupby=None,
    layer=None,
    normalize=True,
    n_top_genes=2000,
    n_comps=30,
    key_added='X_joint',
    random_seed=0,
    verbosity=1,
    **method_kwargs,
)
```

Build a joint expression embedding across samples, in `obsm[key_added]`.

A convenience for `compareLARIS`'s matched estimator, which
needs one embedding computed over all samples together. Three
methods, all optional dependencies except the last:

- `'harmony'` (default): HVG -> scale -> PCA -> Harmony over
  `batch_key`. Needs `harmonypy`.
- `'gdr'`: PIASO's marker-gene-guided reduction
  (`piaso.tl.runGDR`), integration-free. Needs `piaso` and a
  `groupby` cluster column. On the Satb2 validation, harmony and GDR
  gave near-identical comparison results (Jaccard 0.66 on the hit
  set, same leaders), so this is preference, not correctness.
- `'pca'`: HVG -> scale -> PCA, no integration. The uncorrected
  baseline; on Satb2 it too matched the harmony hit set, but prefer a
  corrected method when batch may separate the *conditions* in
  expression space, which is the one situation the matching is
  sensitive to.

None of these packages is a hard dependency: an informative
ImportError tells you what to install only when you ask for a method
that needs it.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `data` | AnnData | Expression object with all samples concatenated (cells x genes). Counts or normalised - see `normalize`. |
| `batch_key` | str | `.obs` column identifying the sample/batch. Required. |
| `method` | {'harmony', 'gdr', 'pca'}, default='harmony' |  |
| `groupby` | str, optional | `'gdr'` only: `.obs` cluster/cell-type column that guides the reduction. |
| `layer` | str, optional | Expression layer to use; default `adata.X`. |
| `normalize` | bool, default=True | Apply `normalize_total` + `log1p` to a working copy first. Set False when the matrix is already normalised. Ignored by `'gdr'`, which applies PIASO's INFOG normalisation itself and expects raw counts. |
| `n_top_genes` | int, default=2000 | Highly-variable genes (batch-aware), for 'harmony' and 'pca'. |
| `n_comps` | int, default=30 | Embedding dimensionality, for 'harmony' and 'pca'. |
| `key_added` | str, default='X_joint' | `.obsm` key written on `data` (modified in place; also returned). |
| `random_seed` | int, default=0 | Seed of the PCA solver (`method='pca'` and the PCA that harmony corrects). Pass harmony's or GDR's own seeds through `method_kwargs`. |
| `verbosity` | int, default=1 | 1 prints progress; 0 is silent. |
| `adata` | deprecated | Former name of `data`. |
| `**method_kwargs` |  | Passed to `harmonypy.run_harmony` or `piaso.tl.runGDR`. |

**Returns**

- **AnnData**

  `data`, with `obsm[key_added]` added.

**Notes**

`method='gdr'` runs PIASO's parallel workers in a *spawn*
multiprocessing context: a driver **script** calling this must guard
its top level with `if __name__ == "__main__":` or the workers
re-execute the whole script. Notebooks are unaffected.
