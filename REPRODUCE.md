**Code-only edition.** No pretrained weights or original archives accompany this copy. Use the retraining command. The exact stored outcomes can be checked separately in results. Re-estimation can change the numerical results and signatures.

# Reproducing the three-room incremental experiments

This code-only bundle contains project code,
reference settings and numerical fingerprints. It contains no Widar
recording, trial spectrum, participant-level checkpoint feature bank,
raw prediction dump or training account detail. Obtain the eight raw CSI
archives listed in [INPUTS.md](INPUTS.md) from the Widar3.0 data custodians
under their applicable access terms. The study used the release documented
by Zheng et al., *Zero-Effort Cross-Domain Gesture Recognition With Wi-Fi*,
MobiSys 2019, pp. 313–325. Packages containing only body-coordinate
velocity profiles or Doppler products do not supply the CSI required here.

Use only the recordings for which you hold the appropriate access rights.

## Environment

Use a clean Python environment with NumPy, PyTorch and pandas. The original
incremental run used Python 3.12.3, NumPy 2.5.5 and PyTorch 2.14.1+cu126
on an NVIDIA GeForce RTX 3080 Ti with CUDA 12.6. See
[the recorded runtime](reference/versions.txt). The CPU reconstruction
check ran separately under Python 3.14.6, NumPy 2.5.1 and PyTorch
2.13.0+cu130. The tabulation code was prepared with pandas 3.0.3.
The graph projection and incremental scripts target CUDA. Invoke each
script in a separate Python process. Leave assertions enabled.
Choose a writable volume with ample space for all predictions and trial
features. Use a new directory for a new experiment.

## Build the trial bank

Run the commands below in a POSIX shell from this directory. Change the two
paths to the directory of authorized ZIP files and a new work directory.
The latter must not already exist. The builder checks cache counts,
participant IDs, finite input values, recording uniqueness and the
ten historical input hashes. The eight archives remain compressed.


```bash
set -eu
PKG="$PWD"
CSI="$HOME/data/Widar3.0ReleaseData/CSI"
WORK="$HOME/experiments/three-room-run"
python -B build.py --csi "$CSI" --out "$WORK" --workers 2 --retrain
cat "$WORK/rebuild.json"
```

The command trains the source networks on Room 1. Numerical values may differ from the supplied score tables.

## Run both locked experiments

```bash
cd "$WORK/pipeline"
python -B prep.py
python -B lock.py
python -B protocol.py
python -B score.py
cp metrics.npz ../results/
python -B tables.py

python -B extra.py
cp extra.npz ../results/
python -B analyze_extra.py

python -B confirm.py
python -B score2.py
cp second_metrics.npz ../results/
python -B tables2.py
python -B timing.py
python -B worked.py
python -B flow.py
```

The first set uses 48 seeds starting at 51001 with increment 101, 16
methods and the ABC versus DER++ comparison. The additional controls in
`extra.py` reuse the first set's fitted heads. They were introduced after
the first lock. The second set uses 48 seeds starting at 61001 with the
same increment and 36 methods. It compares All with Static, Transport and
Direct, with the individual and combined Smooth, Guard and Trust switches.
These are two sets of permutations from the same recordings. Do not pool
them as independent participants or treat the second hypotheses as part of
the first lock. The two recorded specifications are
[lock.json](reference/lock.json) and [second.json](reference/second.json).
The scripts write fresh run-specific locks. Never copy a reference lock
over a new experiment's lock.

The two prediction generators support resumption from signed-off NPZ
files using their adjacent SHA-256 markers. After an interruption,
return to the same work directory and rerun the corresponding generator
with unchanged code, inputs and locks. Start each matching scorer only
after the generator exits successfully. Each scorer waits for complete
prediction files. At each lock there are 192 raw files, three folds times
48 full-budget runs plus eight runs each at two other buffer sizes per
fold. The scorers recompute confusion matrices, stagewise metrics,
wrong-to-right and right-to-wrong counts. They check participant
exclusion, class composition, pairing of the two arrival orders and
indexed prediction integrity.

Tabulated CSV files appear in `$WORK/results`. The main summaries are
`summary.csv`, `additional.csv` and `b_summary.csv`. The timing and flow
scripts leave `benchmark.csv`, `trial.npz, worked.npz`, `raw_flow.npz` and
`confirm_flow.npz` in `$WORK/pipeline`. Timing starts at embedded inputs.
The illustrative trial is selected with labels after prediction. It does
not participate in fitting or selection of a decision rule.

## Compare with the recorded arrays

```bash
cd "$WORK/pipeline"
for f in metrics extra second_metrics raw_flow confirm_flow; do
    if test -f "$PKG/reference/${f}_signature.json"; then
        python -B "$PKG/check_metrics.py" "$f.npz"
    fi
done
```

The check compares shapes, dtypes and SHA-256 digests of contiguous
array bytes for every available reference signature. It omits elapsed
times. The first metric array has 491,520 rows and 19 columns. The
second contains 1,105,920 rows and 19 columns. These counts include
all three replay capacities. Each stage records measurements for five
room-specific query participants per stream. Numbers of trials, streams,
rows and distinct people answer different questions.

Use fingerprints to identify any mismatch before comparing aggregate
scores. Byte differences can arise from numerical libraries, file
serialization or source retraining. Check the ten input hashes first,
then the method list, seed grid, participant rotations and classifier
predictions. Preserve a mismatched rerun as a separate result. The
recorded controls can be checked directly by passing the corresponding
archived metric file to `check_metrics.py`.

## Evidence for the rebuild

The builder reproduced all 19 initial six-link trials from raw archive
members, covering 114 receiver traces. Using the original full set of
cached spectra, it regenerated the common index and all three embedding
files exactly. Their hashes and those of the three graph checkpoints
and three split files matched all ten entries in
[the original input record](reference/input_sha.json). The local
CPU audit also reproduced the source test indices. The new builder
was checked against these stored inputs and raw spot checks. The original
GPU experiments ran from the full stored feature bank. A second complete
extraction of all raw trials was not performed for this packaging check.

