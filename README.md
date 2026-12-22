[![Stars](https://img.shields.io/github/stars/genecell/LARIS?logo=GitHub&color=yellow)](https://github.com/genecell/LARIS/stargazers)
[![PyPI](https://img.shields.io/pypi/v/laris?logo=PyPI)](https://pypi.org/project/laris)
[![Total downloads](https://static.pepy.tech/personalized-badge/laris?period=total&units=international_system&left_color=black&right_color=orange&left_text=downloads)](https://pepy.tech/project/laris)
[![Monthly downloads](https://static.pepy.tech/personalized-badge/laris?period=month&units=international_system&left_color=black&right_color=orange&left_text=downloads/month)](https://pepy.tech/project/laris)


# LARIS

##### Ligand And Receptor Interaction in Spatial transcriptomics data

LARIS is a Python package for analyzing ligand-receptor interactions in spatial transcriptomics data. It identifies spatially-specific cell-cell communication patterns by integrating gene expression, spatial information, and cell type annotations.

### Feature

- **Spatial LR interaction strength**: Calculate ligand-receptor interaction scores for each individual cell
- **Spatial specificity**: Rank LR pairs by the spatial specificity of their cell-level maps
- **Inference at cell type level**: Compute sender-receiver cell type interaction scores
- **Spatial neighborhoods**: Analyze interactions in the context of spatial cell type neighborhoods
- **Significance test**: the ligand is ranked by its specificity to the
  sender and the receptor by its specificity to the receiver, each against
  genes of matched detection, mean and variance in the same data; a pair is
  called when even its weaker partner ranks higher than expected for a
  random pair of such genes. No permutation sampling and nothing to
  prepare; Benjamini-Hochberg within each sender-receiver pair. A call says
  that the pair is cell type-specific; it is not a test of each partner on
  its own, of binding, or of spatial arrangement within a cell type
- **Cross-condition analysis**: Compare interactions across conditions with subject-level statistics: score-level `la.tl.compareLARIS` and count-based quasi-likelihood NB testing via `la.tl.compareLARISCounts` (total rate `U` and spatial-niche state-matched `M` estimands, all-pairs robust non-LR normalization `rTMM` [with exact `edgeR` `TMM` opt-in], exact adaptive Poisson divisor, and mixture empirical-Bayes variance moderation)

### Documentation

[API reference](api/README.md)

[LARIS tutorials](tutorials/README.md)

[Datasets for LARIS tutorial](https://zenodo.org/records/19981287)


### Installation

You could simply install LARIS via `pip` in your conda environment:
```bash
pip install laris
```

For the development version in GitHub, you could install via:
```bash
pip install git+https://github.com/genecell/LARIS.git
```

Since v0.12.0 LARIS ships compiled Rust kernels inside the wheel, so
`pip install laris` needs nothing extra. Building from source (a GitHub
install, or a platform without a wheel) additionally requires a Rust
toolchain: `curl https://sh.rustup.rs -sSf | sh`.

### Citation

If LARIS is useful for your research, please consider citing [M. Dai, T. Török, D. Sun, et al., LARIS enables accurate and efficient ligand and receptor interaction analysis in spatial transcriptomics, bioRxiv (2025)](https://www.biorxiv.org/content/10.1101/2025.11.26.690796v1). 


