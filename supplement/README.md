# Supplementary material

Compile `Supplementary.tex` directly with pdfLaTeX. This file is self-contained.
The 11 pages contain 13 nonfloating tables. The text block is 170 mm wide.
The quantitative tables use nine-point type. No external figures are required.

For regeneration, install NumPy and pandas. Supply a results directory
containing both scored experiments and the corresponding aggregate CSVs.
The generator uses the original cohort order and checks endpoint accuracy,
macro-F1, average forgetting, backward transfer, arrival losses, upper-tail
losses, harm and repair counts against the recorded person-level arrays.
It also checks the main-experiment fold, mode, order and participant slices.
The three metric archives must be named `metrics.npz`, `extra.npz` and
`second_metrics.npz`. The CSV inputs are `summary`, `additional`,
`b_summary`, `b_fold`, `b_mode`, `b_room_user`, `b_all_room_user`,
`b_order` and `b_budget`, each with extension `.csv`.
If using a freshly reproduced run, copy the three metric archives to the
directory containing those CSVs. The source composition table uses
`source_counts.json`, which is bundled.

Run from the directory containing this document. The last command uses
PyMuPDF and Pillow to check every page and create an optional contact sheet.

```bash
python -B build_supp.py --results ../../results
pdflatex -interaction=nonstopmode -halt-on-error Supplementary.tex
python -B verify_supp.py --contact
```

To regenerate the source count file from an authorized reconstruction,
supply the index and model directory produced by the reconstruction bundle.

```bash
python -B source_counts.py "$WORK/il_validation/index.npz" "$WORK/csi-tgcn/results"
```

The two experiments use different seed lists and the same participants.
The first set covers the 16 original configurations and 13 diagnostic
controls, including a repeated ABC control. The main set covers 36
configurations. The 24-item summaries use all 48 draws of their own set.
Table S12 separately compares three capacities using the first eight
draws of the main set.

