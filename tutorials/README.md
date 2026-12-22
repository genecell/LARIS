# LARIS tutorials

Markdown tutorials with executed code and embedded output figures: no
website build needed, readable on GitHub, in an editor, or by a coding
agent. Every number, table, and figure across all 11 tutorials was
executed end to end with **LARIS v0.17.0** on the named public datasets.
The memory and time scaling of `prepareLRInteraction` in tutorial 04
dates from v0.16.1; v0.17.0 computes the same LR scores.

From v0.17.0, by default, `runLARIS` uses the **weaker-partner test**
for eligible cell type interactions, and it needs nothing prepared
([tutorial 07](07_significance_and_background.md)). On the same inputs
and labels, the outputs of v0.16.2 are reproduced by passing
`spatial_weight=3, abundance_weight=1, min_contact_cells=0` together with
`background=bg` (a matched-gene background from `prepareLRBackground`) to
`runLARIS`, or by installing `laris==0.16.2`.

The tutorials are organized into three progressive tracks. File names
keep their original numeric prefixes (`01` through `09`) so existing
links remain stable.

## Track 1: Single-sample spatial LR analysis (start here)

Start with `01` for the full pipeline, then `07` to understand what the
p-value tests and `10` to read what an individual call rests on,
followed by `08` and `05` for binned modalities, targeted panels, and
registered histology overlays, and `11` for analyses without labels.

| Tutorial | Dataset | Covers |
|---|---|---|
| [01: Core pipeline](01_laris_slidetags_tonsil.md) | Slide-tags human tonsil (Zenodo [10.5281/zenodo.19981287](https://doi.org/10.5281/zenodo.19981287)) | `prepareLRInteraction`, `runLARIS` and its default test, what a call is, spatial / dot / heatmap / network plots, Scanpy & COSG interoperability |
| [07: Statistical significance](07_significance_and_background.md) | Slide-tags human tonsil | The weaker-partner test: what a call is and is not, partner ranks (`ligand_rank`, `receptor_rank`), `support` and `test_status`, adjustment within sender-receiver pairs, the p-value floor, runs on altered data and on random gene pairs, a rewired database as a measurement, the earlier tests and reproducing v0.16.2 |
| [10: Reading a call](10_reading_a_call.md) | Slide-tags human tonsil | `traceLARIS`: which cells supply a call's spatial evidence (named, same-cell and other shares, effective cells, remarks); `spatialAssociation`: label-free shared territory, read against randomly paired genes; four calls read together |
| [11: Without annotations](11_without_annotations.md) | Visium HD 16 µm mouse brain (10x); Xenium Prime 5K human skin (10x) | `runLARIS(by_celltype=False)`: the first table without labels; `spatialAssociation` for every pair, read against randomly paired genes; modules of LR maps (Emergene `identifyGeneModule`, as in Figure S1); labels compared afterwards; modules over a registered H&E |
| [08: Across modalities](08_modalities.md) | Slide-tags tonsil, Visium HD 16 µm mouse brain (10x), Stereo-seq mouse embryo (MOSTA) | One pipeline across single-cell and binned technologies, genes suspected of collecting ribosomal RNA reads, `pair_breadth`, runtime cost at scale |
| [05: Tissue image overlay](05_tissue_image_overlay.md) | Xenium Prime 5K human skin (10x) | Registering a post-hoc H&E affine transform, `specificity_reference='all'` on a 5K targeted panel, `plotCCCSpatial` histology overlays |

## Track 2: Multi-sample and cross-condition differential analysis

When raw integer UMI or transcript counts are available, start with
**[tutorial 09 (`compareLARISCounts`)](09_comparelaris_counts.md)**. Use
score-level `compareLARIS` ([tutorial 02](02_comparelaris_visium_mi.md),
[tutorial 03](03_comparelaris_matched_merfish_gut.md),
[tutorial 06](06_two_variable_crossed_labels.md)) when only pre-computed
`runLARIS` tables or normalized expression matrices are available.

| Tutorial | Dataset | Covers |
|---|---|---|
| [09: Count-based differential testing (**recommended**)](09_comparelaris_counts.md) | Mouse DSS colitis MERFISH (Dryad [10.5061/dryad.rjdfn2zh3](https://doi.org/10.5061/dryad.rjdfn2zh3)) | `compareLARISCounts` (QL-NB GLM on raw spatial counts), count-level depth & non-LR composition normalization, comparing total (`U`) and spatial-niche matched (`M`) effects on one `log2fc` scale, paired patients & covariates, annotation-free & `regionKey` designs |
| [02: Score-level aggregate comparison](02_comparelaris_visium_mi.md) | Kuppe MI Visium (cellxgene `8191c283`) | Score-level `compareLARIS` from per-sample `runLARIS` tables, subject pooling (`sampleToSubject`), `sizefactor` normalization, `all_subjects` routing to Fisher's exact test, volcano & spatial split plots |
| [03: Score-level matched cell states](03_comparelaris_matched_merfish_gut.md) | MERFISH gut atlas ileum (Dryad [10.5061/dryad.p5hqbzm0z](https://doi.org/10.5061/dryad.p5hqbzm0z)) | Score-level matched estimator on cell-level LR matrices, a joint Harmony embedding (or `buildJointEmbedding`: Harmony / PIASO GDR / PCA), per-subject profiles, `alignSpatialCoordinates`, `combineComparisons` (Bonferroni combination of the two estimators) |
| [06: Two-variable crossed labels](06_two_variable_crossed_labels.md) | MERFISH gut atlas ileum | Crossed `cell_type x region` labels (PIASO `getCrossCategories`), layer-resolved differential triples, anatomical concentration heatmaps, reading the sign of a specificity-weighted change |

## Track 3: Scaling to atlas-size cohorts

| Tutorial | Dataset | Covers |
|---|---|---|
| [04: Cytome on-disk guide](04_cytome_guide.md) | Slide-tags tonsil & 5k to 500k Xenium scaling | End-to-end on-disk `.cytome` workflow (`prepareLRInteraction`, `runLARIS`), what the default test reads into memory and how to stay on disk, streaming COSG, bit-identical parity guarantee, isolated-process memory and wall-time scaling |

## Ecosystem notes

- For upstream spatial preprocessing (QC, normalization, clustering,
  annotation, RNA regulon analysis, and visualization), see PIASO's
  [spatial tutorials](https://piaso.org/tutorials/spatial-xenium/).
- LARIS is part of the [PIASO](https://github.com/genecell/PIASO)
  ecosystem: the tutorials use PIASO's figure styling and highlight
  optional INFOG/GDR, `alignSpatialCoordinates`, and `getCrossCategories`
  helpers where they fit, but **PIASO is not a required dependency**.
  Every core LARIS workflow runs with LARIS alone, and optional packages
  raise an informative install pointer only when explicitly requested.
