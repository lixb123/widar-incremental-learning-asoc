# Selective updates for cross-room Wi-Fi gesture recognition

This repository contains the reproducibility code and derived evaluation data for the Applied Soft Computing incremental-learning study.

## Contents

- `pipeline/` contains source preparation, incremental learners, prediction gates, scoring and aggregation scripts.
- `results/` contains derived metrics, per-seed summaries, flow counts and audit tables.
- `reference/` contains experiment locks, runtime information and SHA-256 signatures.
- `supplement/` contains scripts for reconstructing supplementary result tables.
- `build.py`, `INPUTS.md` and `REPRODUCE.md` describe reconstruction from authorized Widar3.0 recordings.

## Reproduction

The repository does not contain the original Widar3.0 recordings, participant-level raw CSI, source-model checkpoints or the manuscript. Obtain the original recordings under their applicable access terms, then follow `REPRODUCE.md`. The recorded result arrays can be checked with the signatures in `reference/`.

The primary second evaluation uses 48 resamplings, three source folds, four target rotations, two room orders and four query conditions. The full method is reported as `All`, the unconstrained residual control as `Transport`, the static calibrated reference as `Static`, and the full-view recalculation control as `UpdatedViews`.

## Data and licensing

The CSV and NPZ files in `results/` are derived evaluation outputs. They do not replace or redistribute the Widar3.0 source recordings. Users must follow the source dataset terms before reconstructing features or publishing further derivatives. Code in this repository is released under the MIT License. Derived data remain subject to the applicable source-data and institutional terms.

## Citation

This repository is version `v1.0.0`, dated 2026-12-30. Cite the release as software and derived evaluation data. The machine-readable citation is in `CITATION.cff`.

Release URL: https://github.com/lixb123/widar-incremental-learning-asoc/releases/tag/v1.0.0

The repository intentionally excludes the manuscript and its PDF.
