# Statistical significance: what the p-value tests, and how to read it

`runLARIS` ranks interactions by score whether or not you ask for
p-values. From v0.17.0 the cell type analysis also tests the eligible
rows by default, with the **weaker-partner test**, and nothing has to be
prepared for it. This tutorial is about that test: what question it
answers, how to read the result, what it returns on altered data and on
random gene pairs, and how to run the earlier tests. All outputs come
from LARIS v0.17.0 on the Slide-tags tonsil (Zenodo
[10.5281/zenodo.19981287](https://doi.org/10.5281/zenodo.19981287)); the
code blocks show the analysis steps, without the plotting.

## 1. The one-line version

```python
laris_lr, res = la.tl.runLARIS(lr_data, adata,
                               use_rep="X_spatial",
                               use_rep_spatial="X_spatial",
                               groupby="cell_type")      # p-values included
calls = res[res.in_family & (res.p_value_fdr < 0.05)]
```

The test needs no background, no seed and no `n_permutations`: it ranks
genes rather than sampling them, so the same input always gives the same
p-values. Its settings are fixed ([§6](#6-the-settings-are-fixed-and-the-floor)).

## 2. What the p-value tests

For each (sender A, receiver B, ligand L::receptor R) row the question
is:

> Is this pair more specific to A and B than random pairs of genes with
> the same detection, mean and variance in the same data?

It is answered in five steps:

1. **Reference genes.** Every gene detected in at least 3 cells, minus
   control features (negative-control probes, blank codewords): 25,282 of
   the 25,583 genes here.
2. **Matched genes.** Each ligand and receptor gets its `k` nearest
   reference genes in detection rate, log mean and log variance
   (standardised), half on each side of it, so that the set straddles the
   gene (fewer when one side has too few genes, [§4](#4-reading-the-results)).
   `k` is 2% of the reference genes, at least 20: 506 here.
3. **Ranks.** `ligand_rank` is the share of L's matched set, L included,
   whose cell type specificity to A (COSG, as in the score) is at least
   L's: 1/507 means that L is the most specific gene of
   its set. `receptor_rank` is the same for R in B.
4. **The p-value**, for an eligible row of two different genes with a
   positive score, is the square of the larger rank: the weaker partner
   decides. It is an upper bound on the chance that a gene drawn at
   random from L's matched set and one drawn independently from R's both
   rank at least that high. The smallest possible p-value, for genes
   with full matched sets, is 1/(k+1)² = 1/507² ≈ 3.9 × 10⁻⁶.
5. **What is tested.** The eligible rows: pairs of cell types with at
   least 3 cells in direct contact, and matched genes detected often
   enough (`support` at least 0.01, [§4](#4-reading-the-results)).
   Within each sender-receiver pair, Benjamini-Hochberg adjusts the
   p-values of its tested interactions. A row whose score is 0 gets
   p = 1.

**How to read a call** (`p_value_fdr < 0.05`): the pair is more specific
to its two cell types than random pairs of expression-matched genes. In
a called row of two different genes both ranks are small: with r calls
among the m tested interactions of its sender-receiver pair (columns
`family_calls` and `family_size`), each rank is below √(0.05 r / m).

**What a call does not say:**

- that each partner on its own is more specific than its matched genes.
  The reference of the p-value is a pair in which each partner ranks
  like a gene drawn at random from its own matched set, independently of
  the other; beside a strongly specific partner an ordinary gene only
  needs a rank below the square root of the cut-off. `ligand_rank` and `receptor_rank` show the
  weaker partner; keeping the rows in which both are below a level of
  your choice describes those rows, it is not a second test;
- that the two proteins bind: the pairing comes from the database
  ([§7](#7-what-the-database-contributes-measured));
- that the two genes lie closer in space than their cell types explain.
  Positions enter only through the contact rule and through the score,
  which must be above 0, and the test does not compare subregions within
  a cell type (a row whose sender and receiver are the same cell type
  can still be called);
- anything about the tissue as a whole: the adjustment is within one
  sender-receiver pair ([§4](#4-reading-the-results)).

A pair of one gene with itself (L = R) is compared with one matched set.
Within one cell type its p-value is the gene's rank; between two cell
types it is the share of the matched genes, the gene included, whose
weaker side ranks at least as high as the gene's own weaker side, so
such a row can be called with two middling ranks when no matched gene is
high in both cell types. As for any row, a score of 0 gives p = 1. The
tonsil table has no such pair.

Because the matching is on detection, mean and variance, an abundant or
widely detected gene is compared with other abundant, widely detected
genes: abundance earns nothing by itself.

## 3. Running it, with real output

```python
import laris as la
import scanpy as sc

adata = sc.read_h5ad("adata_tonsil.h5ad")
lr_df = la.datasets.lrDatabase(species="human")
lr_df = lr_df[lr_df.ligand.isin(adata.var_names)
              & lr_df.receptor.isin(adata.var_names)]

lr_data = la.tl.prepareLRInteraction(adata, lr_df,
                                     use_rep_spatial="X_spatial")
laris_lr, res = la.tl.runLARIS(lr_data, adata,
                               use_rep="X_spatial",
                               use_rep_spatial="X_spatial",
                               groupby="cell_type", sort_by="p_value")
```

```text
--- Step 5: the weaker-partner test ---
  - Reference genes: 25,282; matched genes per gene: 506
  - Calls (adjusted P < 0.05 within a sender-receiver pair): 249 in 35 of 194 tested pairs
```

(The printed report is abridged here; `res.attrs['laris_test']` holds
all of it, [§4](#4-reading-the-results).)

The whole run took 15 seconds on 4 threads, against 10 seconds with
`calculate_pvalues=False`.

![matched genes](images/tut07_matched_genes.png)

This is what "expression-matched" means, for the row at the top of the
table: CD23 (`FCER2`) from naive B cells to CD21 (`CR2`) on follicular
dendritic cells. **Left**: each gene (star) gets 506 matched genes at the
same place in detection and mean (the variance, the third matching
variable, is not drawn). **Right**: the specificity of each set to the
row's cell type. `FCER2` is the most specific gene of its set to naive B
cells and `CR2` of its set to follicular dendritic cells, so both rank
1/507 and p = (1/507)² ≈ 3.9 × 10⁻⁶, the smallest p-value the test can
give. Most of `FCER2`'s matched genes have specificity 0 in naive B cells
(463 of 506): COSG gives 0 to genes below the detection gate or not
specific to the cell type.

```python
res.head(8)[["sender", "receiver", "interaction_name", "interaction_score",
             "p_value", "p_value_fdr", "ligand_rank", "receptor_rank"]]
```

```text
  sender     receiver interaction_name  interaction_score  p_value  p_value_fdr  ligand_rank  receptor_rank
 B_naive     FDC_LZDZ       FCER2::CR2           0.016418 0.000004     0.000778     0.001972       0.001972
FDC_LZDZ          pDC     EFNB2::EPHB1           0.038166 0.000035     0.020132     0.001972       0.005917
 B_naive          MRC     FCER2::ITGAV           0.002272 0.000035     0.007353     0.001972       0.005917
B_memory          MRC    COL4A3::ITGAV           0.002260 0.000035     0.003478     0.005917       0.005917
  plasma T_double_neg      BMP6::ACVR1           0.002178 0.000035     0.011484     0.003945       0.005917
     MRC          MRC    COL1A1::ITGAV           0.001226 0.000035     0.019257     0.001972       0.005917
B_memory          MRC       TNR::ITGAV           0.001097 0.000035     0.003478     0.003945       0.005917
B_memory          MRC    COL4A4::ITGAV           0.000809 0.000035     0.003478     0.005917       0.005917
```

With `sort_by="p_value"` the tested rows come first, ordered by p-value,
ties by score; the default, `sort_by="interaction_score"`, ranks by
score. The rows after the first tie at (3/507)² ≈ 3.5 × 10⁻⁵: their
weaker partner ranks third in its set. The same p-value gives different
adjusted p-values in different sender-receiver pairs (below).

249 interactions pass FDR < 0.05 (176 distinct LR pairs), in 35 of the
194 sender-receiver pairs in contact; 811 pass the second tier, FDR <
0.10, and 11 pass 0.01.

**The ranks of the calls.** In 77 of the 249 calls both ranks are at most
0.02. The weaker partner's rank has a median of 0.028 and a largest
value of 0.071, where the bound of [§2](#2-what-the-p-value-tests) puts
it: `LAMA5::CD44` from marginal reticular cells to memory B cells
(adjusted p 0.049) has ranks 0.071 and 0.069 in a sender-receiver pair
with 41 calls among 399 tested interactions, and √(0.05 × 41/399) =
0.072. In 53 of the 249 calls the weaker partner ranks outside the top
5% of its matched set (rank above 0.05): a call is a statement about the
pair, not about each partner.

![p-values](images/tut07_pvalues.png)

**Left**: the p-values of the 63,116 tested interactions. 54,763 of them
score 0 and get p = 1, the spike on the right; of the 8,353 with a
positive score, 3,307 have p ≤ 0.05. **Right**: the same p-value maps to
different adjusted p-values, because Benjamini-Hochberg runs within each
sender-receiver pair: a row clears the cut more easily in a pair with
fewer tested interactions or with more small p-values.

## 4. Reading the results

The columns of the test:

| column | meaning |
|---|---|
| `ligand_rank`, `receptor_rank` | each gene's specificity rank among its matched genes (1/507 is first) |
| `support` | the share of matched gene pairs with positive specificity in the two cell types |
| `in_family` | the row is tested: it enters its sender-receiver pair's adjustment |
| `p_value_fdr` | Benjamini-Hochberg within the sender-receiver pair; NaN for a row that is not tested |
| `family_size`, `family_calls` | the tested interactions and the calls of the row's sender-receiver pair |
| `test_status` | what happened to the row (below) |
| `pair_breadth` | the share of the sender-receiver pairs in contact in which the LR pair is called |

`test_status` on this tonsil:

| `test_status` | rows | `p_value` | `p_value_fdr` |
|---|---|---|---|
| `tested` | 8,353 | the test's | adjusted |
| `score_zero` | 54,763 | 1 | adjusted (counts in m, cannot be called) |
| `low_support` | 317,318 | the test's, for reading | NaN |
| `no_contact` | 3,970 | 1 | NaN |
| `no_reference` | 4,656 | 1 | NaN |

**Which rows are tested does not depend on their scores.** A row enters
its sender-receiver pair's adjustment when the two cell types have at
least 3 cells in direct contact and its `support` is at least 0.01:
below that, a comparison with matched genes would rest on too few
informative pairs, since fewer than 1% of the matched gene pairs have a
positive specificity in the two cell types. A row that scores 0 stays
among the tested interactions with p = 1, so it counts in m but cannot
be called. Of the 317,318 `low_support` rows, 363 have a positive score;
their p-values are shown for reading, but they are not adjusted and
cannot be calls.

**The adjustment is within one sender-receiver pair**, because that is
the unit a result is reported in ("A → B is called for L::R"); there is
no tissue-wide column. Every count of calls is therefore a count within
sender-receiver pairs, and `family_size` and `family_calls` give each
row's denominator and its pair's number of calls. On the shuffled and
relocated tonsils of
[§5](#5-runs-on-altered-data-and-on-random-gene-pairs), 1.5% to 6.7% of
the sender-receiver pairs still held a call, so a tissue with many pairs
can have some. One adjustment over all tested interactions of a tissue
is a different analysis: one pooled Benjamini-Hochberg adjustment over
the 63,116 tested interactions of this tonsil gave no calls (smallest
adjusted p-value 0.183).

**The floor and the size of a sender-receiver pair.** One interaction
alone at the floor is called in a pair of m tested interactions when
m / 507² < 0.05, that is, in a pair of up to 12,852 tested interactions
(for two different genes with full matched sets, no other small p-value
in the pair, and adjusted p strictly below 0.05). Here they test 58 to
1,100 (median 268), so every pair can call a single row; `res.attrs['laris_test']['single_row_floor']` reports
this, and LARIS warns when a pair is too large.

**Genes outside the test.** Eight LR genes are detected in fewer than 3
cells (`CYP19A1` and `HDC` in one, `EREG`, `FGF6`, `SLC6A5`, `IFNE`,
`NECTIN4` and `GABRA2` in two), so they are not reference genes. They
take part in 24 of the 1,985 LR pairs, whose rows are `no_reference`
with p = 1 (or `no_contact`, which is checked first). Fourteen LR genes
have a shorter matched set, because fewer than 253 reference genes lie
on one side of them in the order of detection and mean; both sides are
then cut to the smaller count, so the set still straddles the gene, and
the floor of their rows is higher. `k` is also capped at the number of
reference genes minus one, which matters only on very small panels.

**`pair_breadth`** is the share of the 194 sender-receiver pairs in
contact in which an LR pair is called. It is descriptive: here the
broadest called LR pair, `F11R::ITGAL`, is called in 6 of the 194
sender-receiver pairs (0.031), and at least half of the called LR pairs
in only one (0.005). No value of `pair_breadth` has an established
meaning as a cut-off.

**The full report** of the test is in `res.attrs['laris_test']`: the
number of reference genes and of matched genes per gene, the LR genes
not tested, the truncated sets, the tested interactions, the calls, the
floor check, the warnings, and the score's settings that differ from the
test's.

## 5. Runs on altered data and on random gene pairs

Each run below is a full default run, either on the tonsil changed so
that it holds no signal of the kind the test looks for (labels shuffled,
expression relocated), or on random pairs of genes that are not in the
database, which keep each gene's own specificity:

```python
import numpy as np
import pandas as pd
import scipy.sparse as sp

KW = dict(use_rep="X_spatial", use_rep_spatial="X_spatial",
          groupby="cell_type")

# labels shuffled: both objects carry the shuffled labels
rng = np.random.default_rng(0)
shuf = adata.copy()
shuf.obs["cell_type"] = pd.Categorical(
    shuf.obs["cell_type"].to_numpy()[rng.permutation(shuf.n_obs)])
lr_shuf = lr_data.copy()
lr_shuf.obs["cell_type"] = shuf.obs["cell_type"].to_numpy()
_, res_shuf = la.tl.runLARIS(lr_shuf, shuf, **KW)

# 2,000 random pairs of genes that are not in the LR table
nnz = np.asarray((adata.X != 0).sum(0)).ravel()
lr_genes = set(lr_df.ligand) | set(lr_df.receptor)
cand = np.array([g for g, n in zip(adata.var_names, nnz)
                 if g not in lr_genes and n >= 20])
rng = np.random.default_rng(0)
pick = rng.choice(cand, 2000, replace=False)
pairs = pd.DataFrame({
    "ligand": np.repeat(pick[:1000], 2),
    "receptor": np.concatenate([rng.permutation(pick[1000:]),
                                rng.permutation(pick[1000:])]),
}).drop_duplicates()
lr_rand = la.tl.prepareLRInteraction(adata, pairs, use_rep_spatial="X_spatial")
_, res_rand = la.tl.runLARIS(lr_rand, adata, **KW)

# every gene's detections moved to random cells (values permuted too, unless
# permute_values=False), coordinates drawn uniformly over the tissue,
# labels shuffled
def relocate(data, seed=0, permute_values=True):
    rng = np.random.default_rng(seed)
    vrng = np.random.default_rng([seed, 1])
    out = data.copy()
    X = sp.csc_matrix(out.X).copy()
    for j in range(X.shape[1]):
        s, e = X.indptr[j], X.indptr[j + 1]
        if e > s:
            X.indices[s:e] = np.sort(rng.choice(out.n_obs, e - s, replace=False,
                                                shuffle=False))
            if permute_values:
                X.data[s:e] = X.data[s:e][vrng.permutation(e - s)]
    out.X = X.tocsr()
    xy = np.asarray(data.obsm["X_spatial"])
    out.obsm["X_spatial"] = rng.uniform(xy.min(0), xy.max(0), size=xy.shape)
    out.obs["cell_type"] = pd.Categorical(
        out.obs["cell_type"].to_numpy()[rng.permutation(out.n_obs)])
    return out

kept = relocate(adata, 0, permute_values=False)     # values kept in place
lr_kept = la.tl.prepareLRInteraction(kept, lr_df, use_rep_spatial="X_spatial")
_, res_kept = la.tl.runLARIS(lr_kept, kept, **KW)
for seed in (0, 1, 2):                               # values permuted too
    perm = relocate(adata, seed)
    lr_perm = la.tl.prepareLRInteraction(perm, lr_df, use_rep_spatial="X_spatial")
    _, res_perm = la.tl.runLARIS(lr_perm, perm, **KW)
```

| data | FDR < 0.01 | FDR < 0.05 | FDR < 0.10 | sender-receiver pairs with a call |
|---|---|---|---|---|
| **the tonsil as it is** | **11** | **249** | **811** | **35 of 194 (18.0%)** |
| labels shuffled | 0 | 3 | 21 | 3 of 196 (1.5%) |
| 2,000 random gene pairs | 1 | 9 | 23 | 7 of 194 (3.6%) |
| relocated, `permute_values=False` | 0 | 10 | 28 | 6 of 196 (3.1%) |
| relocated and permuted, seed 0 | 1 | 15 | 24 | 13 of 196 (6.6%) |
| relocated and permuted, seed 1 | 2 | 8 | 20 | 7 of 196 (3.6%) |
| relocated and permuted, seed 2 | 2 | 13 | 28 | 13 of 195 (6.7%) |

These are measurements, not pass/fail checks. The last column is the
share of sender-receiver pairs with at least one call. When every
interaction of a sender-receiver pair is null, its false discovery rate
is its chance of at least one call, and 5% is the reference level of
Benjamini-Hochberg under that procedure's assumptions; the shares
observed across the pairs of one tissue do not establish that the level
holds. On this tonsil the share is 1.5% to 6.7% across the six runs, and
it moves by a few points between seeds of the same construction (3.6% to
6.7% for the three permutations). Random gene pairs, like the rewired
database pairs of [§7](#7-what-the-database-contributes-measured), can
keep cell type specificity, so they are descriptive comparisons rather
than data without signal. On 21 tissues that were not used to
design the test, a tissue's share averaged over five seeds was 2.6% with
the counts permuted (3.9% in the highest tissue), 1.7% with the labels
shuffled (3.1%), 3.0% for random gene pairs on the 16
whole-transcriptome tissues (4.5%), and 4.1% with labels clustered from
permuted counts (10.9%). Single runs spread wider: with the counts
permuted, the median run had 2.2% of its pairs with a call, the 95th
percentile 6.2% and the largest 9.1%. Those checks ran without the rule
that a called row needs a score above 0, which can only remove calls.
The tonsil as it is has a call in 18.0% of its pairs.

**Shuffling labels.** The test ranks each gene's specificity to a cell
type; with shuffled labels no gene is specific to a cell type beyond
chance, so this is one more altered dataset for it. Shuffle the labels
of both objects, or before `prepareLRInteraction`: v0.17.0 refuses an LR object
and an expression object whose labels disagree. (Up to v0.16.2 this page
reported 8 calls with shuffled labels; that control shuffled the
expression object only, and with the score of v0.16.2, which read the LR
object's labels for one of its terms, it gave other numbers than a
consistent shuffle.)

**Random gene pairs** keep each gene's own specificity and pair it with
another gene at random. The database's pairs are called far more often:
249 calls in 35 sender-receiver pairs from the 1,985 LR pairs (1,961
with both genes in the reference, 1,153 entering at least one
adjustment, 176 with a call), against 9 calls in 7 sender-receiver pairs
from the 2,000 random pairs (1,875 entering at least one
adjustment). The difference reflects both the genes and their pairing;
[§7](#7-what-the-database-contributes-measured) rewires the pairing and
measures how the result changes. It is a measurement of the database on
these data, and it does not certify any single call.

## 6. The settings are fixed, and the floor

The test has no parameter to tune: `k` is 2% of the reference genes (at
least 20), the support floor 0.01, the contact rule 3 cells in direct
contact on the 20-nearest-neighbour graph, and for the specificity a
gene must be detected in at least three cells and at least 10% of the
cells of that type. They are the settings the test
was checked with on the 21 tissues above, and no argument of `runLARIS`
changes them: when the score is computed with other neighbourhood,
contact or detection settings, the test still uses its own and a
warning says so. The score's settings still decide which rows score 0,
and those rows get p = 1.

`k` follows the number of reference genes, and with it the smallest
p-value and the largest sender-receiver pair in which one interaction
alone can be called:

| reference genes | `k` | floor 1/(k+1)² | one row alone is called in a pair of up to |
|---|---|---|---|
| 300 | 20 | 2.3 × 10⁻³ | 22 tested interactions |
| 1,000 | 20 | 2.3 × 10⁻³ | 22 |
| 5,000 | 100 | 9.8 × 10⁻⁵ | 510 |
| 18,000 | 360 | 7.7 × 10⁻⁶ | 6,516 |
| 25,282 (this tonsil) | 506 | 3.9 × 10⁻⁶ | 12,852 |

The last column assumes two different genes with full matched sets, no
other small p-value in the pair, and adjusted p strictly below 0.05.

On a targeted panel the floor is coarse: with up to about 1,000
reference genes, one interaction alone can be called only in a
sender-receiver pair of at most 22 tested interactions, and larger pairs
need several small p-values together. Read `single_row_floor` in the
report on such data.

## 7. What the database contributes, measured

Everything above is about *arrangement*: whether a pair's expression is
laid out specifically between two cell types. None of it tests the
**pairing**, whether this ligand binds this receptor. That comes from the
database, and a rewired database measures how the result changes when
the pairing changes. `permuteLRPairs` rewires the database by repeated
double-edge swaps, so every gene keeps its number of partners; dropping
the rewired pairs that exist in the database then changes some genes'
numbers of partners again:

```python
for seed in (0, 1, 2):
    decoy = la.tl.permuteLRPairs(lr_df, adata, random_seed=seed)
    decoy = decoy[~decoy.is_real]      # drop rewired pairs that exist in the database
    lr_decoy = la.tl.prepareLRInteraction(adata, decoy[["ligand", "receptor"]],
                                          use_rep_spatial="X_spatial")
    _, res_decoy = la.tl.runLARIS(lr_decoy, adata, **KW)
```

| database | LR pairs | FDR < 0.01 | FDR < 0.05 | FDR < 0.10 | sender-receiver pairs with a call |
|---|---|---|---|---|---|
| **real** | **1,985** | **11** | **249** | **811** | **35** |
| rewired, seed 0 | 1,855 (130 dropped) | 11 | 109 | 335 | 38 |
| rewired, seed 1 | 1,876 (109 dropped) | 3 | 69 | 300 | 34 |
| rewired, seed 2 | 1,865 (120 dropped) | 12 | 73 | 241 | 38 |

A rewired database gets fewer calls than the real one, but far from
none, in about as many sender-receiver pairs. That is expected from the
question the test asks: two genes that mark two neighbouring cell types
meet it whether or not they bind each other, so a rewired pair of two
such genes can be called too. The rewired runs describe how sensitive
the result is to this rewiring; they are not a null and not a check of a
run, and the whole difference from the real database cannot be put down
to the pairing, since the rewired tables are smaller and their
sender-receiver pairs test other numbers of interactions. The limit is
shared by expression-based cell-cell communication methods in general:
use the p-value to rank interactions *from your database* and assign
them to pairs of cell types, and cite the database for the interaction
itself.

`la.tl.computeDecoyFDR` runs a rewired database in one call, with the
test that produced the target table (recorded in
`res.attrs['laris_null']`): the default test needs nothing more, and a
target of the matched-gene test ([§8](#8-the-earlier-tests)) passes its
background. Up to v0.17.0 it always ran the matched-gene test, whatever
the target's test, so use v0.17.1 or later with the default test. It
drops the rewired pairs that exist in the database after the run, so
they still enter the decoy's adjustments, where the code above drops
them before. `la.tl.decoyReport` summarises a target and a decoy result
that you supply, and refuses two tables that record different tests.
On this tonsil, with its default seed (0), the rewired database of
`computeDecoyFDR` gets 110 calls at FDR < 0.05 with the default test
(109 in the table above, which drops those pairs before the run), and
17 with the matched-gene test, which calls 27 interactions with the
real database.

## 8. The earlier tests

`test=` (or `background=`) selects the test:

| call | test | tonsil calls at FDR < 0.01 / 0.05 / 0.10 |
|---|---|---|
| default (`test='weaker-partner'`) | the weaker-partner test | 11 / 249 / 811 |
| `background=bg`, or `test='matched-gene'` | the matched-gene test of v0.15 and v0.16, on the score of v0.17.0 | 3 / 27 / 138 |
| `test='legacy'`, or `background='legacy'` | the sampled test of v0.14 and earlier | 0 / 48 / 817 |

The tests ask different questions, so the counts are not a measure of
power. The matched-gene test compares each interaction with pairs of
expression-matched genes scored through the whole pipeline; it needs a
background, built once with `prepareLRBackground` and reusable across
`groupby` values and parameter sweeps on the same object (with
`test='matched-gene'` and no background, `runLARIS` builds one on every
call, which costs far more than the rest of the run). `background=None`
runs the sampled test with a warning; `'legacy'` runs it without one.
`res.attrs['laris_null']` records the test that produced a table:
`'weaker-partner'`, `'matched-gene'`, `'legacy'`, or `'none'` without
p-values.

**Reproducing v0.16.2.** The score of v0.16.2 and its test together:

```python
bg = la.tl.prepareLRBackground(adata, lr_df, use_rep_spatial="X_spatial")
_, res_v0162 = la.tl.runLARIS(lr_data, adata, background=bg,
                              spatial_weight=3, abundance_weight=1,
                              min_contact_cells=0, **KW)
```

On the same input and labels, this gives the 8 / 48 / 131 calls of
v0.16.2. The matched-gene test's
own columns (`null_size`, `null_support`, `edge_limited`,
`null_matchability`) and its parameters (`n_matched_genes`, `n_pool`,
`min_null_support`) are described in the docstrings of
`prepareLRBackground` and `runLARIS`.

If you only need a ranking, `calculate_pvalues=False` skips the test.

## Notes

- **Cytome**: the weaker-partner test reads the whole expression matrix,
  so a cytome source is read into memory for it, and
  `cosg_backend='stream'` raises an error. `calculate_pvalues=False`, or
  the matched-gene test, keeps the data on disk
  ([tutorial 04](04_cytome_guide.md)).
- **Sections**: with `section_key`, the contact graph is built within
  each section.
- **Input checks**: non-finite expression values, and a sparse matrix
  that stores an entry twice, raise an error at the start of the run.
- **Reproducibility across machines**: on one platform the results are
  identical from run to run. Across platforms the per-gene statistics can differ
  in the last bits, which can swap two nearly tied genes in a matched set
  and move a borderline call.
