Two-stage Wi-Fi gesture study. Start with Supplementary.pdf for column definitions.
The b_ prefix denotes the second locked evaluation. The first run uses no prefix.
additional* contains the follow-up controls on the first run. The two seed sets use the
same participants, and participant identifiers are coded as in Widar3.0.
The model names for Full, Residual and Refresh in the tables are All, Transport and UpdatedViews.
The three components S, G and T are Smooth, Guard and Trust. Use b_summary.csv for Table 2.
Use b_seed.csv for paired comparisons. Mode 0 is balanced, mode 1 balanced in blocks,
mode 2 skewed and mode 3 skewed in blocks. Room orders are 23 and 32, after Room 1.
F1 and Acc are in percent. BWT, AF, loss and tail use percentage points.
The metrics arrays have column names in columns and method order in methods.
Run python pipeline/tables.py, python pipeline/analyze_extra.py, python pipeline/tables2.py
to regenerate the tables from the accompanying scored outcomes. Python, NumPy and pandas
are needed for regeneration. To reproduce the predictor from authorized CSI files, see
REPRODUCE.md and use the option to train the source networks from scratch.
The package contains no raw recording and no source network weights.
