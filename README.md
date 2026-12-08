# Recovering the missing γ Doradus stars in Gaia Data Release 4

This repository holds the catalogue, code, and intermediate results of
[Huijse et al. (2026)](https://arxiv.org/abs/2612.11414).

## Catalogue

**`results/gdor_scores.parquet`**: one row per source of the initial selection
(141 121 sources). Members of the main catalogue and of the high-purity subsample
are marked by `gdor_candidate` and `gdor_high_purity`; the columns are described
in Appendix B of the paper. `notebooks/gdor_catalogue_quickstart.ipynb` shows how
to load it, apply the flags, and plot light curves.

## Installation

The light curves are stored with Git LFS:

    git lfs install
    git clone https://github.com/IvS-KULeuven/gdor_catalogue_gaia_dr4
    cd gdor_catalogue_gaia_dr4
    uv sync

Run the notebooks with `uv run jupyter notebook`.

## Contents

- `results/`: the catalogue and intermediate results
- `data/`: TESS (TGLC) and Gaia DR4 epoch photometry
- `src/`: shared code for the TESS analysis
- `notebooks/`: catalogue construction, TESS validation, vetting, and quick start

## Citation

If you use the catalogue, please cite the paper above.