# `laris.tl`: Analysis

<!-- Generated from the docstrings by tools/make_api_docs.py; do not edit by hand. -->

LR scores, the cell type-specific table and its significance test, the matched-gene background of the earlier test, cross-condition comparison, rewired-database measurements.

| Function | Summary |
|---|---|
| [`prepareLRInteraction`](#preparelrinteraction) | Calculate ligand-receptor interaction scores using spatial neighborhood information. |
| [`spatialAssociation`](#spatialassociation) | Label-free spatial association of each ligand with its receptor. |
| [`prepareLRBackground`](#preparelrbackground) | Build the matched-gene background for factorized null p-values. |
| [`permuteLRPairs`](#permutelrpairs) | Build a rewired LR database: a measurement of what the pairing adds. |
| [`decoyFDR`](#decoyfdr) | Target-decoy ratio for each target row: what a rewired database reproduces. |
| [`computeDecoyFDR`](#computedecoyfdr) | One call: rewire the database, run it with the target's test, return q_decoy. |
| [`decoyReport`](#decoyreport) | Dataset-level summary of what the database contributes over chance. |
| [`LRBackground`](#lrbackground) | Product of `prepareLRBackground`; consumed by `runLARIS`. |
| [`runLARIS`](#runlaris) | Identify spatially-specific ligand-receptor interactions using LARIS algorithm. |
| [`traceLARIS`](#tracelaris) | Trace rows of the cell type-specific table back to the cells that supply their spatial evidence. |
| [`compareLARIS`](#comparelaris) | Compare LARIS cell-cell communication results across conditions. |
| [`compareLARISMatched`](#comparelarismatched) | Compare conditions on cell-level LR scores at matched cell states. |
| [`compareLARISCounts`](#comparelariscounts) | Differential ligand-receptor testing on raw spatial counts via QL-NB GLM. |
| [`rateAccounting`](#rateaccounting) | Tabulate why the total and the matched rate of each row differ, subject by subject. |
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

<a id="spatialassociation"></a>

### `la.tl.spatialAssociation`

```python
la.tl.spatialAssociation(
    data,
    lr_df,
    use_rep_spatial='X_spatial',
    number_nearest_neighbors=20,
    sigma='adaptive',
    section_key=None,
    counts_layer=None,
    library_size=None,
    x_is_log1p=None,
    block_size=None,
)
```

Label-free spatial association of each ligand with its receptor.

For every LR pair, without cell type labels: are the cells around a
ligand-carrying cell richer in the receptor than the tissue average,
and the other way round? The statistic is

```text
L = (l' K r - sum_i K_ii l_i r_i) / (|l| |r|),   K = W' W,
```

where `l` and `r` are the two genes' values over the cells minus
their means and `W` holds the diffusion weights of
`prepareLRInteraction`, each row divided by its sum. It belongs to
the family of Lee's L and the bivariate Moran statistic. Three choices
make it usable for ranking LR pairs:

- It is centred, so a pair expressed evenly over the tissue scores 0,
  and so does a pair whose two genes are scattered independently,
  whatever share of the cells carries them. A pair confined to one
  place scores the same whether the place is small or large.
- It leaves out the product of ligand and receptor in the same cell
  (the `K_ii` term), so co-expression in the same cells is not read
  as a spatial association.
- It is computed on values per unit of sequencing depth **without the
  log**. With log values, or with raw counts, a pair of genes with no
  biology at all scores above zero wherever depth differs between
  regions or cell types, more so the higher the expression.

What it measures is whether the two genes share a territory. A ligand
and a receptor expressed in two adjacent compartments that do not
overlap score low or negative; the cell-type analysis of
`runLARIS` is the tool for signalling across a border.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `data` | AnnData | Expression with spatial coordinates in `.obsm[use_rep_spatial]`. |
| `lr_df` | pd.DataFrame | Ligand-receptor pairs, with columns 'ligand' and 'receptor'. Pairs with a gene that is not in `data` are left out. |
| `use_rep_spatial` | str, default='X_spatial' | Key in `.obsm` with the coordinates. |
| `number_nearest_neighbors` | int, default=20 | Number of nearest cells in a neighbourhood (the cell itself is added). |
| `sigma` | float or 'adaptive', default='adaptive' | Bandwidth of the exponential kernel, as in `prepareLRInteraction`. |
| `section_key` | str, optional | Column in `.obs` naming the tissue section of each cell; neighbourhoods are then built within sections. |
| `counts_layer` | str, optional | Layer with raw counts. When given, the values are these counts divided by each cell's depth. When None, the values come from `.X`, and what `.X` holds is read from its values: raw counts are divided by depth; log1p-transformed values have the log undone; depth-normalised values without a log are used as they are (see `x_is_log1p`). What `.X` holds is read over all its genes, not only the LR genes. Values that are not counts-based are used as they are; negative values (scaled or residual data) never have a log undone and raise a warning. The input that was used is recorded in the result. |
| `library_size` | str or array, optional | Sequencing depth of each cell: a column of `.obs` (for example 'total_counts' from scanpy's quality-control metrics) or one value per cell. With counts it replaces each cell's total over the genes of `data`, which is not the depth when `data` holds only part of the genes. With normalised values in `.X` the depth cannot be read from the data, and this argument is what makes the depth-adjusted column possible. |
| `x_is_log1p` | bool, optional | Whether `.X` is log1p-transformed. None (the default) decides from the values: counts multiplied by one factor per cell are recognised by every value of a cell being a whole multiple of one unit (the smallest value), as they are or, when they are not, after undoing a log1p (base e, 2 or 10); where neither is recognisable the record of `scanpy.pp.log1p` in `data.uns['log1p']` decides. Pass True or False to override. Ignored with `counts_layer`. |
| `block_size` | int, optional | Cells per block when the smoothed values are formed. Changes peak memory, not the result. |

**Returns**

- **pd.DataFrame**

  One row per LR pair, indexed by "ligand::receptor", sorted by
  `spatial_association` (descending), with columns:

  - 'ligand', 'receptor'
  - 'spatial_association': the statistic on values per depth without
    the log.
  - 'spatial_association_z': the statistic divided by its noise level,
    the standard deviation it has when the two genes are placed over
    the cells at random, independently of each other. That level is
    one number of the graph, `||P (K - diag K) P||_F / (n - 1)`
    with `P` the centring matrix: exact for any two genes, however
    widely they are expressed, and it needs no random draws. For
    genes placed at random, values above about 3 are rare when both
    are detected in a hundred cells or more; a pair resting on a
    handful of cells has the same spread but a heavier tail and can
    reach far higher values by chance.

    **It is not a test of association between two real genes.** Real
    genes follow cell types and tissue regions, so two genes that
    have nothing to do with each other usually differ from zero by
    several noise levels, in either direction: of random gene pairs
    outside the LR database, 5% exceeded 3 in a Slide-tags tonsil and
    10% in a Visium HD section. Use the column to set aside pairs
    that cannot be told from noise, not to call a pair significant.
    (When the coordinates of the cells are shuffled instead, a pair
    whose two genes are correlated within cells by `r` spreads
    `sqrt(1 + r^2)` times as widely.)
  - 'spatial_association_depth_adjusted': the same statistic on the
    log values with log depth regressed out of both genes: a second,
    independent way to remove depth, for comparison. The log is
    taken of the values as given (counts: at the median depth), so
    unlike the statistic itself this column changes a little with the
    normalisation target. NaN when the depth is not known.
  - 'n_cells_ligand', 'n_cells_receptor': cells in which each gene is
    detected. Filter on these: see the note on rare genes above.

  `.attrs['laris_spatial_association']` records the input that was
  used, the graph settings and the noise level (`noise_sd`).

**See also:** `runLARIS`

**Examples**

```python
>>> import laris as la
>>> sa = la.tl.spatialAssociation(adata, lr_df, counts_layer='counts')
>>> sa[(sa.n_cells_ligand >= 100) & (sa.n_cells_receptor >= 100)].head()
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

This is the background of the matched-gene test of v0.15 and v0.16
(`runLARIS(..., background=bg)` or `test='matched-gene'`). The
default test of v0.17.0, the weaker-partner test, does not use one.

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

Build a rewired LR database: a measurement of what the pairing adds.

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

This function builds a database of the same size in which the
pairings are random. A run over it measures how much of a result
depends on the curated pairing.

**It is not a null for this test, and its calls are not false
positives.** A call says that a pair is specific to a sender-receiver
pair beyond expression-matched gene pairs. Two genes that mark
neighbouring cell types meet that definition whether or not they
bind each other, so a run over a rewired database is expected to
yield calls. Read their number beside the number of calls of the
real database. Do not read it as an error rate, and do not choose a
threshold or a setting by it. (Up to v0.16.2 this docstring said
that such a run should give essentially no calls. That was wrong.)

Data without signal are a different matter. The Benjamini-Hochberg
step is run within each sender-receiver pair, so on fully permuted
data about 5% of the tested sender-receiver pairs can carry a call
at FDR < 0.05, and not more on average. Random pairs of genes from
outside the database, in whole-transcriptome data, are drawn from
the same pool as the matched genes and should stay near that level
as well.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `lr_df` | pandas.DataFrame | The real database, with 'ligand' and 'receptor' columns. Its size sets the size of the decoy database so that the multiple-testing burden matches. A pair listed twice counts once (v0.17.1), as in `prepareLRInteraction`. |
| `data` | AnnData or cytome, optional | If given, decoy genes are drawn from its gene names (a cytome path or open dataset is read for them, v0.17.1). Without it they are drawn from the genes appearing in `lr_df`. |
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
>>> n_rewired = (res_d.p_value_fdr < 0.05).sum()
>>> # A measurement to read beside the real database's number of
>>> # calls. It is not expected to be zero and is not an error rate.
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

Target-decoy ratio for each target row: what a rewired database reproduces.

A call says that a pair's expression is specific to its two cell
types beyond expression-matched chance. Whether this ligand binds
this receptor comes from the database, not from the data. A
degree-preserving rewiring of the database (`permuteLRPairs`
with `method='degree'`: the same genes, each with its number of
partners), run through the same pipeline and the same test, shows how
much of the result scrambled pairings reproduce on these data
(tutorial 07). This function puts that comparison on each target
row's raw p-value: at each threshold t,

```text
ratio(t) = (decoy rows with p <= t, +pseudocount) / n_decoy
           -------------------------------------------------
           (target rows with p <= t)               / n_target
```

made monotone (the minimum over all looser thresholds) and clipped to
1; the pseudocount keeps the ratio above 0 when decoy counts are
small. The construction is that of target-decoy search in proteomics
(Elias & Gygi 2007), but here it is a measurement of the database on
these data, not an error rate of the calls: two genes that mark
neighbouring cell types meet the test whether or not they bind, so a
rewired pair can be called too, and the rewired table is smaller, so
the whole difference cannot be put down to the pairing. It does not
estimate the probability that a pairing is false, it does not validate
a call, and no threshold should be chosen from it.

**Rows compared (v0.17.1).** When both tables carry `in_family`
(the weaker-partner test), only the tested rows, the rows calls come
from; the others get NaN. Rows outside the family keep a raw P value
for display (`low_support`) or P = 1, but are never adjusted or
called. Matched-gene and legacy tables have no such column, and every
row with a p-value is compared, as before.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `target_res`, `decoy_res` | pandas.DataFrame | Results from `runLARIS` on the real and decoy databases, run with the same settings and the same test (for the matched-gene test, ideally the same background). When both tables record the test (`attrs['laris_null']`), a mismatch raises (v0.17.1). Rows of `decoy_res` whose pair coincides with a real database pair should be excluded first (`computeDecoyFDR` does this). |
| `p_col` | str, default='p_value' | Column holding the raw p-values. Raw, not BH-adjusted: the two runs have different multiplicity structures, and the raw p is the comparable scale. |
| `pseudocount` | float, default=1.0 | Added to the decoy count at every threshold. |

**Returns**

- **pandas.Series**

  `q_decoy`, aligned to `target_res.index`; NaN where the
  target p is NaN or the row is not compared (outside the tested
  family).

---

<a id="computedecoyfdr"></a>

### `la.tl.computeDecoyFDR`

```python
la.tl.computeDecoyFDR(
    data,
    lr_df,
    target_res,
    background=None,
    random_seed=0,
    prepare_kwargs=None,
    run_kwargs=None,
    verbosity=1,
    test=None,
)
```

One call: rewire the database, run it with the target's test, return q_decoy.

Builds a degree-preserving decoy database, runs it through
`prepareLRInteraction` + `runLARIS` with the *same test* as the
target run, drops decoy rows whose pair coincides with a real one, and
returns `(q_decoy, decoy_res)`. `q_decoy` is `decoyFDR`'s
ratio: a measurement of the database on these data, not an error rate
of the calls (tutorial 07).

The test is the one recorded in `target_res.attrs['laris_null']`
(v0.17.1): the weaker-partner test (the default of `runLARIS`),
the matched-gene test (then `background` must be the target run's
background; the rewiring keeps the exact gene multiset, so every
per-gene matched set is the same), or the legacy test. If the record
was lost (a table saved as CSV, for example; a pickle keeps it), pass
`test=`. Up to v0.17.0 the decoy always ran the matched-gene test,
whatever test produced `target_res`.

`prepare_kwargs` and `run_kwargs` must repeat the settings of the
target run (`use_rep_spatial`, `groupby`, ...); they are passed
through verbatim, except `test` and `background`, which this
function sets.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `data` | AnnData, str or cytome dataset | The expression data of the target run. |
| `lr_df` | pandas.DataFrame | The real LR database of the target run ('ligand'/'receptor' columns); it is rewired into the decoy. |
| `target_res` | pandas.DataFrame | The target run's results (`runLARIS`'s cell-type table), whose raw `p_value` the q-values are computed for. |
| `background` | LRBackground, optional | The target run's background, for a target tested with the matched-gene test (required then, and refused for the other tests). The decoy keeps every gene and degree, so the same matched sets and tables apply. |
| `random_seed` | int, default=0 | Seed of the rewiring. |
| `prepare_kwargs` | dict, optional | Keyword arguments for `prepareLRInteraction` on the decoy database; repeat the target run's settings, with one exception (v0.17.1): when the LR scores are written as a cytome (a cytome `data`, or `return_type='cytome'`), the decoy never writes over a file. Without `output` its LR scores go to a private temporary file, removed after the run; an explicit `output` must be a new path (an existing one is refused before rewiring), and `overwrite` is set to False. The target's LR file is never replaced. |
| `run_kwargs` | dict, optional | Keyword arguments for `runLARIS` on the decoy database; repeat the target run's settings. |
| `verbosity` | int, default=1 | 1 prints the decoy's size; 0 is silent. |
| `test` | {'weaker-partner', 'matched-gene', 'legacy'}, optional | The test that produced `target_res`. Read from `target_res.attrs['laris_null']` when absent; given together with that record, it must agree with it, and with the table's columns (only the weaker-partner test writes `in_family`). (Added in v0.17.1.) |

**Returns**

- **`q_decoy` : pandas.Series**

  The target-decoy q-value of every target row
  (`decoyFDR`), aligned to `target_res.index`.

- **`decoy_res` : pandas.DataFrame**

  The decoy run's results, without rows whose pair coincides with a
  real database pair. Its `attrs['laris_test']` (the report of
  `runLARIS`) describes the whole decoy run, those rows
  included.

**Examples**

```python
>>> _, res = la.tl.runLARIS(lr_data, adata, use_rep="X_spatial",
...                         use_rep_spatial="X_spatial",
...                         groupby="cell_type")      # the default test
>>> q, dec = la.tl.computeDecoyFDR(
...     adata, lr_df, res,
...     prepare_kwargs={"use_rep_spatial": "X_spatial"},
...     run_kwargs={"use_rep": "X_spatial",
...                 "use_rep_spatial": "X_spatial",
...                 "groupby": "cell_type"})
>>> res["q_decoy"] = q
```

A target tested with the matched-gene test passes its background:

```python
>>> q, dec = la.tl.computeDecoyFDR(adata, lr_df, res_mg, background=bg,
...                                prepare_kwargs=..., run_kwargs=...)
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

`p_value` answers: *is this pair's expression specific to these two
cell types, beyond expression-matched chance?* It does not answer
*does this ligand bind this receptor here?*: the pairing comes from
the database, not from the data. A degree-preserving rewiring of the
database, run the same way, shows how much of the result scrambled
pairings reproduce on these data.

This returns (and by default prints) that comparison for the whole
table: at each threshold, the calls of each run and the ratio of their
shares, ((decoy calls + 1) / decoy rows) / (target calls / target
rows), clipped to 1, and the smallest `decoyFDR` value. Both
are measurements of the database on these data, not error rates of
the calls (tutorial 07): neither validates a call, and no threshold
should be chosen from them. When both tables carry `in_family` (the
weaker-partner test), the rows are the tested ones (v0.17.1).

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `target_res`, `decoy_res` | pandas.DataFrame | `runLARIS` results for the real and decoy databases, with the same settings and the same test (for the matched-gene test, ideally the same background). See `computeDecoyFDR`, which produces `decoy_res`. When both tables record the test (`attrs['laris_null']`), a mismatch raises (v0.17.1). |
| `thresholds` | tuple of float, default=(0.05, 0.01) | FDR thresholds to report. |
| `p_col` | str, default='p_value' | Column holding the raw p-values (for the q-values). |
| `fdr_col` | str, default='p_value_fdr' | Column holding each run's own FDR (for the call counts). |
| `verbosity` | int, default=1 | 1 prints the report; 0 returns it silently. |

**Returns**

- **dict**

  `per_threshold` (target calls, decoy calls, and their ratio at
  each threshold, under the key `pairing_fdr` kept from v0.15),
  `q_min` (the smallest `decoyFDR` value), and `n_rows`
  (the rows compared).

**Examples**

```python
>>> q, dec = la.tl.computeDecoyFDR(adata, lr_df, res,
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
    spatial_weight=0.0,
    use_conditional_pvalue=None,
    rescale=True,
    cosg_backend='auto',
    specificity_reference='lr',
    section_key=None,
    background='auto',
    min_null_support='auto',
    sort_by='interaction_score',
    min_cells_celltype=3,
    abundance_weight=0.0,
    min_contact_cells=3,
    counts_layer=None,
    library_size=None,
    spatial_association=False,
    test='auto',
)
```

Identify spatially-specific ligand-receptor interactions using LARIS algorithm.

LARIS (Ligand And Receptor Interaction in Spatial transcriptomics) identifies LR pairs
that show spatial specificity by comparing observed spatial correlation patterns
with randomized null distributions. When `by_celltype=True`, the function also
computes cell type-specific interaction scores with optional statistical testing.

This is the main analytical function of the LARIS package, providing:

1. **Label-free analysis** (no cell types): one row per LR pair,
   ranked by `score`, the spatial specificity of the pair's map: the
   cosine between the map and its neighbourhood aggregate, minus `mu`
   times an analytic approximation of that cosine on a shuffled graph.
   It is descriptive, not a test: it rises with the share of cells that
   carry the pair and with the smoothing that built the map, so a
   broadly expressed pair can score high. Pairs carried by at least
   `n_cells_expressed_threshold` cells come first. With
   `spatial_association=True` the table also carries the label-free
   association of `spatialAssociation` (descriptive columns; they
   never rank the table).

2. **Cell type-specific Scores**: for every LR pair and every ordered
   pair of cell types, `interaction_score` is the product of two terms
   (v0.17.0): how specific the ligand is to the sender and the receptor
   to the receiver (COSG), and how specifically the pair's cell-level
   map sits where the two cell types are neighbours (co-localization).
   A pair of cell types with fewer than `min_contact_cells` cells in
   direct contact scores 0. Up to v0.16.2 the score also multiplied by
   the cubed spatial specificity of the LR pair and by the share of each
   cell type's cells with a non-zero LR score; pass
   `spatial_weight=3, abundance_weight=1, min_contact_cells=0` to get
   that score back.

3. **Statistical Testing**: P values, adjusted by Benjamini-Hochberg,
   for the cell type-specific table. The default (v0.17.0) is the
   weaker-partner test: the ligand is ranked by its specificity to the
   sender and the receptor by its specificity to the receiver, each
   among genes of the same detection, mean and variance in the same
   data, and a row is called when even its weaker partner ranks higher
   than expected for a random pair of such genes. It needs nothing
   prepared. `test` says what a call means and what it does not
   mean. The tests of earlier versions stay available through
   `test`.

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
| `sigma` | float or 'adaptive', default='adaptive' | Bandwidth of the exponential kernel converting spatial k-NN distances to edge weights in the spatial specificity step (`exp(-d / sigma)`). 'adaptive' uses half the mean k-NN edge distance, which makes results independent of coordinate units (chip pixels, image pixels, or micrometres) and platform spot spacing, and matches the kernel used by prepareLRInteraction and the cell-type co-localization step. It is one bandwidth for the whole tissue (a tissue-wide mean), not one per cell: where cells are packed more densely than average the nearest cells are weighted almost equally, and where they are sparser the closest ones dominate. A numeric value is an absolute distance in coordinate units. (Changed from a fixed 100 to 'adaptive' in v0.10.0; pass sigma=100 to reproduce pre-0.10 results, which assumed roughly-micrometre coordinates.) |
| `remove_lowly_expressed` | bool, optional | Deprecated; has no effect, and never had in any release: runLARIS ranks every LR pair it is given. Passing it, with any value, raises a FutureWarning; it will be removed in a future version. The expression filter that acts is the per-cell-type detection gate, `remove_lowly_expressed_celltype` / `expressed_pct_celltype` / `min_cells_celltype`. |
| `expressed_pct` | float, optional | Deprecated; has no effect, see `remove_lowly_expressed`. To change the per-cell-type detection threshold, use `expressed_pct_celltype`. |
| `n_cells_expressed_threshold` | int or float, default=100 | Minimum number of cells expressing an LR pair for it to be ranked. Pairs below this threshold receive a penalty in ranking. A value >= 1 is an absolute cell count; a float in (0, 1) is interpreted as a fraction of the total number of cells (e.g. 0.001 = 0.1% of cells), which scales better across platforms with very different cell/bin counts (e.g. 8 um Visium HD bins). The cutoff is then the smallest number of cells c with c / n_cells >= the fraction, compared in double precision (v0.17.0), and is recorded in `.attrs['laris_label_free_order']`. The penalty affects the ranking only. The cell-type interaction score always uses the pair's actual spatial specificity (v0.15.0; earlier versions also fed the penalised ranking value into the score, which zeroed every pair below the threshold). |
| `n_top_lr` | int, default=4000 | Number of top-ranked LR pairs of the first table to return (ranked by `score`; see Returns). An integer of at least 1; other values raise `ValueError` (v0.17.0). With `calculate_pvalues=True` (the default test and `test='matched-gene'`) every LR pair is still *tested*: the cell-type analysis and the FDR run over all pairs, and only the returned tables are restricted to the top `n_top_lr`. Selecting pairs by their own spatial specificity before testing would bias the p-values (the selection would be on the outcome), so `n_top_lr` only limits what is reported. With `calculate_pvalues=False` only the returned pairs are scored by cell type, and the score's normalisations use those pairs (the score is relative to the pair set); pass an `n_top_lr` of at least the number of pairs to score them all. |
| `by_celltype` | bool, default=True | Whether to compute cell type-specific interaction scores. If False, only returns spatial specificity results (much faster). If True, `data` must be provided. The Other Parameters configure this cell-type analysis and its P values; they are used only when `by_celltype=True`. |

**Other Parameters**

| Parameter | Type | Description |
|---|---|---|
| `groupby` | str, default='CellTypes' | Column in `adata.obs` defining cell type groups. |
| `use_rep_spatial` | str, default='X_spatial' | Key in `adata.obsm` for spatial coordinates (for cell type analysis). |
| `number_nearest_neighbors` | int, default=20 | Number of spatial neighbors for cell type co-localization analysis. (Changed from 10 to 20 in v0.10.0 for consistency with n_nearest_neighbors; pass number_nearest_neighbors=10 to reproduce pre-0.10 results.) |
| `mu_celltype` | float, default=100 | Regularization parameter for COSG cell type specificity calculation. Higher values more strongly penalize broadly expressed genes. This is COSG's lambda-style regularizer and is unrelated to `mu` (the null-subtraction strength in the spatial specificity step). |
| `sigma_celltype` | float or 'adaptive', default='adaptive' | Kernel bandwidth for the cell-type co-localization spatial graph, with the same semantics as `sigma`. 'adaptive' reproduces the pre-0.10 behaviour of this step. |
| `expressed_pct_celltype` | float, default=0.1 | Detection gate of the cell type analysis: a gene's specificity in a cell type is set to 0 when fewer than `max(ceil(expressed_pct_celltype * n), min_cells_celltype)` of the type's n cells express it, so every interaction that needs it there scores 0. Must be in [0, 1].<br><br>The gate is part of what LARIS calls an interaction: a cell type counts as a sender (receiver) of a pair only when at least this share of its cells carries the ligand (receptor). It is a definition, not a filter for noise, and results should be reported with it. The share of cells in which a gene is detected falls with sequencing depth, so the same threshold removes more interactions on shallower data; when datasets of different depth are compared, lower it or compare at matched depth. Every row reports `sender_fraction` and `receiver_fraction`, so which interactions another threshold would keep can be read from one run with `remove_lowly_expressed_celltype=False` (their scores are the same up to the run-wide `rescale` factor; P values need a run of their own). |
| `remove_lowly_expressed_celltype` | bool, default=True | Whether to apply the detection gate. The gate acts after cell type specificity is normalised (since v0.16.2), so it only removes interactions: changing `expressed_pct_celltype` or `min_cells_celltype` never rescales an interaction that passes both settings (up to the run-wide `rescale` factor). Up to v0.16.1 the gate was applied inside COSG before normalisation, so the threshold also changed the scale of every gene that passed it. False scores every gene in every cell type; results are then identical to v0.16.1. |
| `mask_threshold` | float, optional | Deprecated; has no effect, and never had in any release. Passing it raises a FutureWarning; it will be removed in a future version. |
| `calculate_pvalues` | bool, default=True | Whether to compute P values for the cell type-specific table (see `test`). Set to False for scores only, which is faster. |
| `layer_celltype` | None, optional | Must be None. Up to v0.16.1 a layer name was accepted but ignored: cell type specificity always used the expression in `.X`. A layer name now raises a ValueError instead of being ignored silently; put the expression you want in `.X`. |
| `n_neighbors_permutation` | int, default=30 | Number of similar interactions to use as background controls for permutation testing. These are selected based on similarity of diffused score profiles. |
| `n_permutations` | int, default=1000 | **Legacy path only, and ignored when `background=` is given.**<br><br>Without a background, p-values come from sampling `n_permutations` draws from a resampled-pair null, and the floor is `1/(n_permutations+1)`.<br><br>With a background the null is *enumerated exactly* - every one of the `n_matched_genes ** 2` pseudo-pairs is scored and the p-value is the exact tail `(exceed + 1) / (support + 1)`. There is no sampling, no seed and nothing for this parameter to do: the floor is `1/(n_matched_genes ** 2 + 1)` and `n_matched_genes` is the only knob that moves it. Passing this parameter together with `background=` raises a `FutureWarning`. |
| `chunk_size` | int, default=50000 | Number of interactions to process simultaneously during permutation. Larger values are faster but use more memory. |
| `prefilter_fdr` | bool, default=True | **Legacy (no-background) path only.** With `background=` the interactions that Benjamini-Hochberg covers are fixed by the null (see `min_null_support`) and this parameter is ignored.<br><br>In the legacy path, True restricts BH to rows whose score exceeds `prefilter_threshold`. Restricting the tested rows by the observed score is only valid with a p-value that conditions on the same event, so the legacy path then uses the conditional p-value (`use_conditional_pvalue`). |
| `prefilter_threshold` | float, default=0.0 | Minimum interaction score for FDR testing in the legacy path (if prefilter_fdr=True). Ignored with `background=`. |
| `score_threshold` | float, default=1e-6 | Scores below this are set to exactly 0.0. With `background=` the same rule is applied to every pseudo-pair, so a pseudo-pair counts as non-zero (`null_support`) under exactly the condition an observed score does. |
| `spatial_weight` | float, default=0.0 | Exponent of the LR pair's label-free spatial specificity (`score` of the first table) in the cell-type interaction score: `interaction_score *= max(delta, 0) ** spatial_weight`. It is a power, not a multiplicative weight.<br>• 0 (the default since v0.17.0): the term is not part of the score. It has one value per LR pair, the same for every pair of cell types, so within a sender-receiver pair it only re-orders LR pairs by a property that is not about those two cell types; it is high for any compact group of cells whatever its size, it is non-zero for a pair expressed in every cell, and it changes when cells are added anywhere in the tissue. The co-localization term already measures whether the pair sits where the two cell types meet.<br>• 3: the score of v0.10 to v0.16.2 (together with `abundance_weight=1` and `min_contact_cells=0`).<br>• other values: 1 is a linear influence, larger values put more weight on the term. Negative spatial specificity scores are clamped to 0 before powering (v0.10.0): a pair whose spatial pattern is indistinguishable from or weaker than the random background contributes no interaction score, instead of producing NaN (fractional weights) or a sign flip (even weights). (Changed from 1.0 to 3.0 in v0.10.0 and from 3.0 to 0.0 in v0.17.0; pass spatial_weight=1.0 to reproduce pre-0.10 results.) |
| `use_conditional_pvalue` | bool or None, default=None | **Legacy (no-background) path only.** When True:<br>• Interactions with score=0 get p-value=1.0<br>• Non-zero scores are compared only to non-zero background scores None (default) uses the conditional p-value exactly when `prefilter_fdr=True`, which is the combination that keeps the FDR valid: a test restricted to non-zero scores needs a p-value that conditions on the score being non-zero. Passing False together with `prefilter_fdr=True` warns and uses the conditional p-value. |
| `rescale` | bool, default=True | Rescale the product of the ligand and receptor specificities so that the mean of its 100 largest values (all values when there are fewer) is 0.1, before the co-localization factor multiplies it; the final `interaction_score` therefore does not have a top-100 mean of 0.1 in general (0.120 on the tonsil of the paper's Figure 3). Values below `score_threshold` are then set to 0. The applied factor is dataset-dependent and is recorded in `lr_adata.uns['laris_scale_factor']` and `celltype_results.attrs['laris_scale_factor']` (1.0 when rescale=False), so separate runs can be put back on a common scale by dividing scores by their respective factors. Because the factor varies between runs (and with subsampling), never compare or subtract rescaled `interaction_score` values across runs directly.<br><br>More generally, `interaction_score` is relative to the set of LR pairs in a run. Three steps use that set: the co-localization factor of each sender-receiver pair is normalised over the run's LR pairs; with `specificity_reference='lr'` cell type specificity is normalised over the run's ligand and receptor genes; and the rescaling uses the run's top scores. Adding or removing pairs therefore changes the scores of the pairs that stay, whatever `rescale` and `specificity_reference` are set to. Compare scores within one run; across runs or conditions use `compareLARIS`. |
| `cosg_backend` | {'auto', 'memory', 'stream'}, default='auto' | How to compute cell type specificity. 'stream' reads the expression in chunks from a cytome via `cosg.run_cosg_cytome`, so no cells x LR-genes AnnData is built; 'memory' materialises the ligand/receptor gene subset. 'auto' streams for cytome sources and uses memory otherwise, so AnnData workflows are unaffected. The two agree to float32 precision. |
| `specificity_reference` | {'lr', 'all'}, default='lr' | Which genes set the scale when cell type specificity is normalised. `cosg.iqrLogNormalize` divides each cell type's scores by that cell type's `q0.95 - q0.75` spread over the genes it is given, so the reference set matters. 'lr' uses the ligand/receptor genes, which makes results independent of whatever *other* genes are in the object - subsetting to highly variable genes changes nothing. 'all' uses every gene, which instead makes this term independent of which LR database you look up (the co-localization factor and the rescaling still depend on the pairs in the run; see `rescale`). Gene rankings within a cell type are identical either way (the transform is monotone); what changes is the relative scale between cell types, and therefore the ranking of sender-receiver pairs. 'lr' is the default and matches the published results; prefer 'all' when very few database genes are present, as on targeted panels, where the spread over a handful of LR genes is unstable (a warning fires below 100). |
| `section_key` | str, optional | Column in `.obs` identifying which tissue section each cell belongs to. Several sections tiled into one coordinate system otherwise share a spatial k-NN, so cells near a tile edge acquire neighbours from the adjacent section. With `section_key` every neighbour graph in the pipeline - the spatial specificity step, its randomised background, and the cell-type co-localization step - is built independently within each section (GitHub issue #8). Pass the same column to `prepareLRInteraction`. |
| `background` | LRBackground, 'auto', 'legacy' or None, default='auto' | The background of the matched-gene test of v0.15 and v0.16. The default test (see `test`) does not use one.<br><br>• An `LRBackground` from `prepareLRBackground`, built on the same cells and graph settings: runLARIS then runs the matched-gene test (`test='auto'` reads a background object as a request for it), so a script written for v0.15 or v0.16 keeps its test. Every LR pair gets an exact P value against its expression-matched pseudo-pairs: `p_value`, `p_value_fdr` and the diagnostic columns described under Returns. Its diffusion and spatial-specificity graphs must be the ones the LR scores and this call use; a mismatch raises before any work.<br>• `'auto'` (the default): nothing is built for the default test. With `test='matched-gene'` runLARIS builds the background itself on every call, which costs far more time and memory than the rest of runLARIS.<br>• `'legacy'` or `None`: with `test='auto'`, the sampled test of v0.14 and earlier. `None` warns that this is not the documented test; `'legacy'` chooses it without the warning. (Up to v0.16.2 `None` was the default.) |
| `min_null_support` | int or 'auto', default='auto' | With `test='matched-gene'` only: within each sender-receiver pair, Benjamini-Hochberg covers every LR pair whose matched-gene null has at least `max(1, min_null_support)` non-zero pseudo-pairs (`null_support`). Rows below that get p-value 1.0 and are not tested. 'auto' (v0.15.0) is 2 x `n_matched_genes` of the background (400 at k = 200): below that, the non-zero part of the null can come from a single matched gene's row or column of the k x k cross, and a tiny score beats an otherwise all-zero null - the test would measure whether the pair clears the 10% detection gate, not its strength. Pass 0 to test every row with a non-zero null.<br><br>The p-value is the exact tail `(exceed + 1) / (n_valid + 1)` over all valid pseudo-pairs, zeros included. That is a valid p-value only if the set of tested rows is not chosen by the observed score, so that set is defined by the null alone: a row whose null is identically zero cannot reach significance and is left out, every other row is in, whatever its own score (v0.15.0; earlier versions tested only the rows with a positive score, which inflated the FDR). `min_null_support` is a property of the null, fixed in advance, so any value keeps the FDR valid. |
| `sort_by` | {'interaction_score', 'p_value'}, default='interaction_score' | Order of the cell-type results. 'interaction_score' ranks by the score, descending, as in earlier versions. 'p_value' ranks by the p-value, ascending, ties by the score, so the head of the table is the strongest evidence; it needs `calculate_pvalues=True`. The order changes no value. |
| `min_cells_celltype` | int, default=3 | Minimum number of expressing cells of the detection gate, whatever `expressed_pct_celltype` is (COSG's `expressed_min_num_cells_in_target_group`; up to v0.16.1 fixed at 3). 0 leaves only the percentage. (Added in v0.16.2 after every earlier argument, so no positional argument moved.) |
| `abundance_weight` | float, default=0.0 | Exponent of the abundance term in the cell-type interaction score: the share of the sender's cells with a non-zero LR score times the same share of the receiver's cells, to this power.<br>• 0 (the default since v0.17.0): the term is not part of the score. The share counts a cell that carries either gene, so it is not specific to the sender or the receiver; it grows as the partner gene becomes more widespread; and how often a gene is detected already enters cell type specificity and the detection gate. The shares of expressing cells are reported instead, as `sender_fraction` and `receiver_fraction`.<br>• 1: the score of v0.16.2 and earlier (with `spatial_weight=3` and `min_contact_cells=0`). Must be >= 0. The matched-gene test scores its pseudo-pairs with the same exponents as the observed pair. (Added in v0.17.0.) |
| `min_contact_cells` | int, default=3 | Direct-contact rule. A pair of cell types with fewer than this many cells in direct contact on the co-localization graph (`number_nearest_neighbors` nearest cells, the cell itself left out) gets no co-localization field: every interaction between the two cell types scores 0 and, with P values, gets `p_value` 1. The count, reported as `n_contact_cells`, is for two different cell types the cells of the first with a neighbour of the second plus the cells of the second with a neighbour of the first, and for a cell type with itself the cells that have a neighbour of their own type.<br><br>Why: the co-localization field of two cell types is the product of their neighbourhood compositions over all cells, so cells of a third type lying between two cell types that never touch give that pair a small field of its own, which the per-pair normalisation then scales up. Without the rule such pairs supplied most of the highly ranked interactions between cell types that are not neighbours.<br><br>A cell type whose cells are too scattered for three of them to have a neighbour of their own type gets no interactions with itself. The rule is separate from `min_cells_celltype`: raising the expression minimum on shallow data does not remove pairs of cell types. 0 switches the rule off (the behaviour up to v0.16.2). (Added in v0.17.0.) |
| `counts_layer` | str, optional | Layer of `data` with raw counts, for the label-free association columns only (`spatial_association=True`; see `spatialAssociation`). When None the association is computed from `data.X`, whose content is read from its values (counts, or log1p of depth-normalised counts). Needs an AnnData. (Added in v0.17.0.) |
| `library_size` | str or array, optional | Sequencing depth of each cell for the label-free association columns (`spatial_association=True`): a column of the cell metadata (for example 'total_counts') or one value per cell. With normalised values and no counts, the depth cannot be read from the data; this argument then gives the depth-adjusted column. (Added in v0.17.0.) |
| `spatial_association` | bool, default=False | Add the label-free association of `spatialAssociation` to the first table as descriptive columns (needs the expression data as an AnnData; not computed with the streaming COSG backend). It never changes the order of the table or anything in the cell-type analysis. Off by default; the function itself is available as `laris.tl.spatialAssociation`. (Added in v0.17.0.) |
| `test` | {'auto', 'weaker-partner', 'matched-gene', 'legacy'}, default='auto' | Which test the P values of the cell type-specific table come from. (Added in v0.17.0.)<br><br>• `'weaker-partner'`: for a row (ligand L from sender A, receptor R on receiver B), L is ranked by its specificity to A and R by its specificity to B, each among the genes of the same data that match it in detection, mean and variance (2% of the genes detected in at least 3 cells, at least 20). The statistic is the larger of the two ranks, the weaker partner's, and the P value is its square: an upper bound on the chance that two matched genes drawn independently both rank at least that high (the bound is not tight when ranks are tied or a matched set is short, which makes the test more cautious). Benjamini-Hochberg runs within each sender-receiver pair over the rows whose matched genes are detected often enough (`support` at least 0.01); only pairs of cell types with at least 3 cells in direct contact are tested; a row with score 0 gets P value 1.<br><br>How to read a call (adjusted P value below 0.05): the pair is more specific to its two cell types than random pairs of expression-matched genes. In a called row of two different genes both ranks are small: with r calls among the m rows of the family (`family_calls` and `family_size`), each is below sqrt(0.05 r / m). A call does not say:<br><br>• that each partner on its own is more specific than its matched genes. The P value is valid when neither partner is special. Beside a strongly specific partner, an ordinary gene only needs a rank below the square root of the cut-off, so it is called more easily. `ligand_rank` and `receptor_rank` show the weaker partner. Keeping the rows in which both are below a level of your choice describes those rows; it is not a second test and gives no error rate;<br>• that the two proteins bind: the pairing comes from the database;<br>• that the two genes lie closer in space than their cell types explain. Positions enter only through the contact rule and through the score, which must be above 0; a signal that sits within one cell type is not seen;<br>• anything about the tissue as a whole. The adjustment is within one sender-receiver pair. In data without signal a few percent of the tested sender-receiver pairs still hold a call (1.7% to 4.1% on average in the test's checks, up to 11% in one tissue), so a tissue with many pairs usually has some. One adjustment over all tested rows of a tissue is another, much stricter analysis: on a tonsil with 328 calls it leaves none, because no P value can be smaller than 1 / (k + 1) squared.<br><br>For a pair of one gene with itself the P value is not squared: within one cell type it is the gene's rank; between two cell types it is the share of its matched genes, itself included, whose weaker side ranks at least as high as the gene's own weaker side. Such a row can be called with two middling ranks when no matched gene is high in both cell types, so the statement about both ranks above does not apply to it.<br><br>These settings are fixed: they are the ones the test was confirmed with on tissues it had not seen, and no argument of runLARIS changes them. When the score is computed with other settings (`number_nearest_neighbors`, `sigma_celltype`, `min_contact_cells`, `mu_celltype` or the detection gate), the test still uses its own and a warning says so. It reads the whole expression matrix: a cytome is read into memory for it, and `cosg_backend='stream'` raises an error. Non-finite values raise an error.<br>• `'matched-gene'`: the test of v0.15 and v0.16 (every LR pair against pairs of expression-matched genes scored in the same way). Uses `background`.<br>• `'legacy'`: the sampled test of v0.14 and earlier. Its random draws are assigned to rows by their position after a sort by score, so its P values can change when tied rows are reordered, for example by another `n_cells_expressed_threshold`. The other tests do not sample.<br>• `'auto'`: `'weaker-partner'`, unless the call asks for an earlier test through `background` (an `LRBackground` object gives `'matched-gene'`; `'legacy'` or `None` gives `'legacy'`).<br><br>The test that ran is recorded in `celltype_results.attrs['laris_null']`: 'weaker-partner', 'matched-gene', 'legacy', or 'none' when no P values were computed. With the default test, `celltype_results.attrs['laris_test']` holds its report (number of reference genes, matched genes per gene, rows in a family, calls, warnings, the score's settings and those that differ from the test's, and how many tested sender-receiver pairs are too large for one row to be called alone). `attrs` are not written by `to_csv`: keep the test's name with a saved table. The columns `test_status` and `in_family` exist only for the weaker-partner test. |
| `lr_adata`, `adata` | deprecated | Former names of `lr_data` and `data`. |

**Returns**

- **pd.DataFrame or Tuple[pd.DataFrame, pd.DataFrame]**

  If `by_celltype=False`:
      Single DataFrame with the label-free results:

  ```text
  Columns:
  - 'ligand': Ligand gene name
  - 'receptor': Receptor gene name
  - 'score': spatial specificity of the pair's map (the label-free
    score of v0.16.2 and earlier)
  - 'n_cells_expressed': cells with a non-zero LR score, the extent
    of the pair's map
  - 'spatial_association', 'spatial_association_z',
    'spatial_association_depth_adjusted', 'n_cells_ligand',
    'n_cells_receptor': only with ``spatial_association=True``.
    The label-free association of the ligand with the receptor,
    as returned by :func:`spatialAssociation` (v0.17.0). It
    detects a ligand and a receptor that share a territory; a
    pair expressed in two adjacent compartments that do not
    overlap scores low or negative, and the cell-type analysis is
    the tool for those. NaN, with a warning, when the expression
    data of all genes are not in memory here: ``data`` not given,
    a cytome file that this run does not load, or a cytome read
    for the LR genes only, even with ``library_size`` (pass the
    expression data as an AnnData with all genes). These columns
    never rank the table.
  - 'Rank': Rank (0 = first)

  Index: LR pair names ("ligand::receptor")
  Sorted stably with pairs meeting ``n_cells_expressed_threshold``
  first, then by ``score`` (descending) within each tier, breaking
  exact ties by LR pair name (ascending), as up to v0.16.2,
  whether or not the expression data are given.
  The order is deterministic for a fixed input and fixed
  floating-point arithmetic; scores that differ only in their last
  digits (float32 against float64 input, or sections given in
  another order) can swap places.
  ``.attrs['laris_label_free_order']`` records the sort key,
  ``mu`` and the cell cutoff of the first tier;
  ``.attrs['laris_spatial_association']`` records the input used
  for the association and its noise level (None when it was not
  computed).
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
    - 'interaction_score': the LARIS score: cell type
      specificity of the ligand in the sender and of the receptor
      in the receiver, times the co-localization of the pair's
      map with the two cell types' neighbourhoods (see
      ``spatial_weight`` and ``abundance_weight`` for the two
      further terms of v0.16.2 and earlier). It is relative to
      the LR pairs of the run (see ``rescale``): compare scores
      within one run only.
    - 'n_sender_expressing', 'n_receiver_expressing': cells of
      the sender type in which the ligand is detected, and cells
      of the receiver type in which the receptor is detected.
      'sender_fraction', 'receiver_fraction': the same as shares
      of the cell type. They are what the detection gate counts,
      and they do not enter the score: sort or filter by them to
      weigh how widely a cell type expresses a gene. (v0.17.0)
    - 'n_contact_cells': cells of the two cell types in direct
      contact (see ``min_contact_cells``). (v0.17.0)
    - 'same_cell_type': True for an interaction of a cell type
      with itself. A cell type is always its own neighbour, so
      the co-localization term says less for these rows; in a
      tissue where cell types sit in their own territories they
      take a large share of the top of the table.
      'rank_in_class': the row's rank by ``interaction_score``
      among the returned rows of its own kind (between two cell
      types, or within one), 1 = highest. Use
      ``res[~res.same_cell_type]`` to list interactions between
      cell types only. (v0.17.0)
    - 'p_value': P value (if calculate_pvalues=True). With the
      default test: the square of the larger of the two
      partners' ranks (``ligand_rank``, ``receptor_rank``),
      an upper bound on the chance that two matched genes drawn
      independently both rank at least as high as the weaker
      partner (a pair of one gene with itself: see ``test``).
      It is 1 when the row's score is 0, and for a row the test
      does not cover (the two cell types are not in direct
      contact, or a gene is not among the reference genes). A
      row outside the family (``in_family`` False) is not part
      of the test, even when the P value it shows is small:
      read ``test_status``.
    - 'p_value_fdr': the P value adjusted by Benjamini-Hochberg
      within each sender-receiver pair, over the rows of the
      pair's family (``in_family``); NaN for a row outside it.
      The calls are
      ``res[res.in_family & (res.p_value_fdr < 0.05)]``. A call
      says that the pair is more specific to its two cell types
      than random pairs of expression-matched genes. It does
      not say that each partner on its own is, that the two
      proteins bind, or that the two genes lie closer in space
      than their cell types explain; and the adjustment is
      within one sender-receiver pair, not across the tissue.
      ``test`` explains each of these limits.
    - 'nlog10_p_value_fdr': -log10 of 'p_value_fdr', for
      visualization
    - 'ligand_rank', 'receptor_rank': the share of the gene's
      matched genes, itself included, that are at least as
      specific to the cell type as the gene is; small means
      more specific than its matches. The larger of the two
      belongs to the weaker partner, which decides the P value.
      (default test; v0.17.0)
    - 'support': the share of the ligand's matched genes that
      pass the detection gate in the sender, times the share of
      the receptor's matched genes that pass it in the receiver
      (for a pair of one gene with itself: the share that pass
      it in both). 'in_family': True when the row is tested,
      that is when ``support`` is at least 0.01. (default test;
      v0.17.0)
    - 'test_status': why the row has the P value it has
      (default test; v0.17.0). 'tested': in the family, score
      above 0. 'score_zero': in the family, but the score is 0,
      so the P value is 1; the row still counts in the family.
      'low_support': the cell types are in contact, but
      ``support`` is below 0.01; not tested, the P value is
      shown without an adjusted one. 'no_contact': the two cell
      types have fewer than 3 cells in direct contact; not
      tested, P value 1. 'no_reference': a gene is not among
      the reference genes (detected in fewer than 3 cells, or a
      control feature); not tested, P value 1.
    - 'family_size', 'family_calls': for a tested row, the
      number of rows in its family (the tested rows of its
      sender-receiver pair) and the number of calls among them;
      empty for a row outside the family. The adjustment is
      made within this family and nowhere else, so every count
      of calls is a count within sender-receiver pairs. Both
      are computed on all LR pairs, before the table is cut to
      ``n_top_lr``. (default test; v0.17.0)
    - 'pair_breadth' (default test): the share of the
      sender-receiver pairs in direct contact in which this LR
      pair is called. Every such pair counts in the
      denominator, also those in which this LR pair was not in
      the family.

    With ``test='matched-gene'``, ``p_value`` is the exact tail
    of the row's score among its expression-matched pseudo-pairs
    in the same sender-receiver pair, a row outside the test has
    ``p_value_fdr`` 1, and these diagnostic columns are added:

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
    - 'pair_breadth': the fraction of the sender-receiver
      combinations of the table in which this pair is called at
      FDR < 0.05.
      Genuine cell-type-specific results are narrow (medians of
      1-2% measured across four datasets); a pair called across
      more than ~25% of the grid carries no cell-type
      information, however real its expression - typically a
      tissue-ubiquitous pair.

    Sorted by ``interaction_score`` (descending) by default; with
    ``sort_by='p_value'``, by ``p_value`` (ascending), ties by
    ``interaction_score`` (descending). With the default test
    the tested rows (``in_family``) then come first, so that a
    row outside the test never leads the table.
  ```

**Raises**

- **ValueError**

  If by_celltype=True but adata is not provided, or if required data
  is missing from adata or lr_adata. When the LR scores and the
  expression data do not describe the same cells in the same order,
  or differ in the cell type column, the coordinates or the sections
  (they are combined row by row; the message says what differs and
  how to mend it). When the LR scores were prepared with another
  `section_key` than the one passed here. Also when the expression matrix
  stores an entry more than once (a sparse matrix that is not in
  canonical form: detections would be counted twice; call
  `adata.X.sum_duplicates()`), and, with the default test, when it
  has NaN or infinite values.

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
>>> # Full LARIS analysis with cell types and P values (the
>>> # weaker-partner test; nothing has to be prepared for it).
>>> laris_lr, celltype_results = la.tl.runLARIS(
...     lr_adata,
...     adata,
...     by_celltype=True,
...     groupby='cell_type'
... )
>>> 
>>> # The calls: tested rows with an adjusted P value below 0.05
>>> calls = celltype_results[
...     celltype_results['in_family']
...     & (celltype_results['p_value_fdr'] < 0.05)
... ]
>>> 
>>> print(f"{len(calls)} calls")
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

**Example 5: The interaction score of v0.16.2 and earlier**

```python
>>> laris_lr, celltype_results = la.tl.runLARIS(
...     lr_adata,
...     adata,
...     by_celltype=True,
...     spatial_weight=3.0,      # cubed spatial specificity of the LR pair
...     abundance_weight=1.0,    # share of cells with a non-zero LR score
...     min_contact_cells=0      # no direct-contact rule
... )
```

---

<a id="tracelaris"></a>

### `la.tl.traceLARIS`

```python
la.tl.traceLARIS(
    lr_data,
    data,
    rows,
    groupby='CellTypes',
    use_rep_spatial='X_spatial',
    number_nearest_neighbors=20,
    sigma_celltype='adaptive',
    section_key=None,
    neighbours=False,
)
```

Trace rows of the cell type-specific table back to the cells that supply their spatial evidence.

For a row (ligand L from sender A, receptor R on receiver B), the spatial
part of the LARIS score rests on the overlap between the LR map of
`prepareLRInteraction` and the map of A-B neighbourhoods. That overlap
is a sum over pairs of source cells, one supplying L and one supplying R.
This function sorts the sum by who the two source cells are.

It is a diagnostic for inspecting candidates and for figures. It changes
neither the score nor the test, and its shares are not error rates: a
rare cell type supplies a small share even when its expression is
specific. Do not use a share as a weight, a filter with a fixed cut-off,
or a second P value.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `lr_data` | AnnData | The LR scores of `prepareLRInteraction` for the same cells. |
| `data` | AnnData | The expression data the LR scores were computed from (same cells, same order, same labels and coordinates; checked). |
| `rows` | pandas.DataFrame | The rows to trace: columns 'sender', 'receiver', 'ligand' and 'receptor' (for example the calls of `runLARIS`). |
| `groupby` | str, default='CellTypes' | Column of the cell metadata with the cell types. |
| `use_rep_spatial` | str, default='X_spatial' | Key of `.obsm` with the coordinates, as passed to `runLARIS`. |
| `number_nearest_neighbors` | int, default=20 | Neighbours of the cell type step, as passed to `runLARIS`. |
| `sigma_celltype` | float or 'adaptive', default='adaptive' | Kernel of the cell type step, as passed to `runLARIS`. |
| `section_key` | str, optional | Column naming each cell's section, as passed to both steps. |
| `neighbours` | bool, default=False | Also report how much of the named share runs through pairs of directly neighbouring cells, and how many such expressing pairs exist. Slower on large data. |

**Returns**

- **pandas.DataFrame**

  One line per requested row, in the order given, with the four key
  columns and:

  - 'overlap': the overlap D of the LR map with the A-B profile (the
    numerator of the score's spatial cosine). 0 means that the two
    maps do not meet; the shares are then empty.
  - 'named_share': the share of D supplied by L in a cell of the
    sender type together with R in another cell of the receiver type.
  - 'reverse_share': L in a receiver cell together with R in a sender
    cell. Empty when sender and receiver are the same type.
  - 'same_cell_share': L and R in one and the same cell, of any type
    (for spots: in the same spot, which can hold several cells).
  - 'other_share': everything else, that is at least one of the two
    source cells belongs to a third cell type, or both belong to the
    same one of the two named types.
    The four shares add up to 1.
  - 'n_effective_senders', 'n_effective_receivers': how many cells
    of the sender type, and how many of the receiver type, carry the
    named share, as (sum of weights) squared over the sum of squared
    weights: k equal cells give k, one dominant cell gives a value
    near 1. A measure of concentration, not a sample size.
  - 'ligand_from_sender', 'receptor_from_receiver': the share of D in
    which L comes from the sender type, and the share in which R comes
    from the receiver type. Secondary columns: they include what one
    and the same cell supplies, and a row can have two large values
    here and a 'named_share' of 0 when the two never meet.
  - 'top_ligand_source', 'top_receptor_source': the cell type that
    supplies most of L, and of R, in D.
  - 'remarks': structural remarks, separated by commas: 'no_overlap',
    'no_named_support' (named share 0), 'reverse_larger',
    'same_cell_larger', 'few_senders' / 'few_receivers' (fewer than 2
    effective cells), 'same_gene' (ligand = receptor: the two
    directions are equal by symmetry and are reported together as the
    named share; the effective numbers remain those of the sender
    type and of the receiver type).
  - with `neighbours=True`: 'named_share_neighbours' (the part of
    the named share that runs through pairs of directly neighbouring
    cells) and 'n_expressing_neighbour_pairs', the number of pairs of
    directly neighbouring cells made of a sender-type cell with L and
    a receiver-type cell with R. Pairs are ordered (sender cell,
    receiver cell): with one cell type on both sides, two cells that
    each hold both genes count twice.

**Notes**

The spatial part of the LARIS score does not use cell types on the
expression side: it asks whether L and R, from any cell, are high where
A and B are neighbours; the direction A to B comes from the two genes'
specificity. The trace shows how much of that evidence the named cells
supply themselves.

The kernels are rebuilt from the settings recorded in the LR object and
the arguments above, and the rebuilt LR map is compared with the stored
one before anything is reported.

**See also:** `runLARIS`

**Examples**

```python
>>> import laris as la
>>> lr = la.tl.prepareLRInteraction(adata, lr_df)
>>> _, res = la.tl.runLARIS(lr, adata, groupby='cell_type')
>>> calls = res[res.in_family & (res.p_value_fdr < 0.05)]
>>> trace = la.tl.traceLARIS(lr, adata, calls, groupby='cell_type')
>>> trace[['sender', 'receiver', 'ligand', 'receptor', 'named_share']].head()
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
| `returnEffectiveCounts` | bool, default=False | Attach effective-count diagnostics in `df.attrs['effective_counts']`. For `estimand='total'` (`U`), keys are `subjects`, `row_keys`, `N_raw`, `E_raw`, `E_adj`, `d`, `N_eff`, `E_eff`, and `passed_filter`. For `estimand='matched'` (`M`), keys are `subjects`, `strata`, `row_keys`, `N_eff`, `E_eff`, `M_hat`, `mu_bar`, `w_tilde`, `d_weighted`, `n_strata`, and `passed_filter`. With `estimand='both'` the matched tables also carry `rate_accounting`: per row and subject, the total rate, the rate restricted to the cell pairs the matching keeps, the matched rate and the three parts of their difference (pairs dropped, change of weights, change of normalisation); `rateAccounting` tabulates it. Descriptive: no estimate, dispersion or P value reads it. |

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

<a id="rateaccounting"></a>

### `la.tl.rateAccounting`

```python
la.tl.rateAccounting(
    matched_table,
)
```

Tabulate why the total and the matched rate of each row differ, subject by subject.

`compareLARISCounts` estimates a total rate `U` (all neighbouring
cell pairs) and a matched rate `M` (pairs within shared neighbourhood
strata, at common weights). The two can differ for three reasons, and a
change of significance between them cannot tell which one mattered. This
function returns the exact accounting of the difference for every row and
subject. It is descriptive, on the rate scale: it does not decompose a
fitted log fold change, a dispersion or a P value.

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `matched_table` | pandas.DataFrame | A matched table (LR level or triple level) of `compareLARISCounts(..., estimand='both', returnEffectiveCounts=True)`. |

**Returns**

- **pandas.DataFrame**

  One line per row of the table and subject, with the row's key
  columns, 'subject' and:

  - 'total_rate': `U`, the subject's total rate.
  - 'restricted_rate': `U*`, the rate over the cell pairs the
    matched analysis keeps, with the total analysis' normalisation.
  - 'matched_rate': `M`.
  - 'support_term': `U - U*`, the part due to the pairs that the
    matching drops (other strata, pairs across strata).
  - 'weights_term': the part due to replacing the subject's own
    exposure shares by the common weights.
  - 'normalisation_term': the part due to the matched analysis'
    normalisation factors.
  - 'retained_exposure': the share of the row's raw exposure in this
    subject that the kept strata hold.

  `total_rate - matched_rate` equals the sum of the three terms.
  Values are empty where the row has no kept stratum in the matched
  analysis or no exposure in the subject.

**Raises**

- **ValueError**

  If the table carries no accounting (it needs `estimand='both'`
  and `returnEffectiveCounts=True`).

**See also:** `compareLARISCounts`

**Examples**

```python
>>> import laris as la
>>> res = la.tl.compareLARISCounts(
...     adata, lr_df, conditionKey='condition', referenceCondition='ctrl',
...     sampleKey='sample', subjectKey='subject', groupby='cell_type',
...     estimand='both', returnEffectiveCounts=True)
>>> acct = la.tl.rateAccounting(res.matched[0])
>>> acct.groupby('interaction_name')[['support_term', 'weights_term',
...                                   'normalisation_term']].mean().head()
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
