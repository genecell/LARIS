# LARIS tutorials

Markdown tutorials with executed code and embedded output figures — no
website build needed, readable on GitHub, in an editor, or by a coding
agent. Every output shown was produced by the code above it, on the named
public dataset, with the LARIS version stated in each file.

Tutorials 01, 04, 07 and 08 were regenerated with **LARIS v0.15.0** (on the
tonsil dataset, v0.16.0 and v0.16.1 produce the same FDR calls and top-20
order); Tutorial 09 was generated with **LARIS v0.16.1**; 02, 03, 05 and 06
show the output of the version stated in each file. If you are reporting
single-sample p-values, read
[tutorial 07](07_significance_and_background.md): v0.15.0+ computes them
exactly against expression-matched gene pairs, chooses the interactions
it tests by the null alone, and calls far fewer interactions than earlier
versions (54 instead of 1,312 at FDR < 0.05 on the tonsil). The p-value
counts in tutorial 05 come from the legacy path without a background.

**Comparing conditions across samples?** If you have raw integer UMI or
transcript counts, start with
[tutorial 09 (`compareLARISCounts`)](09_comparelaris_counts.md): it tests
spatial co-expression counts directly with exact depth and non-LR
composition normalization, supports paired designs and covariates, and
separates total (`U`) from niche-matched (`M`) changes on one `log2fc`
scale. Use [tutorial 02](02_comparelaris_visium_mi.md) or
[tutorial 03](03_comparelaris_matched_merfish_gut.md) (`compareLARIS`) when
only pre-computed `runLARIS` tables or normalized expression matrices are
available.

| Tutorial | Dataset | Covers |
|---|---|---|
| [01 — Core pipeline](01_laris_slidetags_tonsil.md) | Slide-tags human tonsil (Zenodo [10.5281/zenodo.19981287](https://doi.org/10.5281/zenodo.19981287)) | `prepareLRInteraction`, `prepareLRBackground`, `runLARIS`, spatial / dot / network plots, defaults & reference values |
| [02 — Compare conditions (aggregate)](02_comparelaris_visium_mi.md) | Kuppe MI Visium (cellxgene) | score-level `compareLARIS` from per-sample results tables, subjects vs slices, Fisher detection route, volcano |
| [03 — Compare at matched cell states](03_comparelaris_matched_merfish_gut.md) | MERFISH gut atlas (Dryad [10.5061/dryad.p5hqbzm0z](https://doi.org/10.5061/dryad.p5hqbzm0z)) | score-level matched estimator, `buildJointEmbedding` (harmony / PIASO GDR / PCA), per-subject profiles, `combineComparisons` |
| [04 — Cytome guide](04_cytome_guide.md) | tonsil | the on-disk workflow end to end: LR cytome, streaming COSG, bit-identical guarantee |
| [05 — Tissue image overlay](05_tissue_image_overlay.md) | Xenium Prime 5K human skin (10x) | H&E overlay at single-cell resolution, registering a post-hoc image, 5K-panel LR analysis |
| [06 — Two-variable analysis](06_two_variable_crossed_labels.md) | MERFISH gut atlas | crossed cell-type x region labels (PIASO `getCrossCategories`), region-resolved comparison |
| [07 — Statistical significance](07_significance_and_background.md) | Slide-tags human tonsil | `prepareLRBackground`, what a call is, partner ranks, the tested interactions and their support floor, choosing `n_matched_genes`, the controls that do and do not apply |
| [08 — Across modalities](08_modalities.md) | Visium HD 16 µm mouse brain (10x), Stereo-seq mouse embryo (MOSTA), tonsil | one pipeline on three technologies, reading results from binned data, `pair_breadth` and `null_matchability`, cost at scale |
| [09 — Count-based differential testing](09_comparelaris_counts.md) | Mouse DSS colitis MERFISH (Dryad [10.5061/dryad.rjdfn2zh3](https://doi.org/10.5061/dryad.rjdfn2zh3)) | `compareLARISCounts` (QL-NB GLM on raw spatial counts), separating total (`U`) vs niche-matched (`M`), paired patients & covariates, annotation-free & `regionKey` designs |

For the steps upstream of LARIS on spatial data, QC, clustering,
annotation, RNA regulon analysis and visualization, see PIASO's
[spatial tutorials](https://piaso.org/tutorials/spatial-xenium/).

LARIS is part of the [PIASO](https://github.com/genecell/PIASO)
ecosystem — the tutorials use PIASO's figure styling and mention its
INFOG/GDR options where they fit — but **PIASO is not a required
dependency**: every LARIS step runs without it, and optional packages
raise an informative install pointer only when a feature that needs them
is requested.
