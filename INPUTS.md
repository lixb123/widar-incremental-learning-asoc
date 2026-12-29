# Input schema and provenance

## Authorized raw archives

Each member name has the form
`userU-G-L-O-T-rK.dat`. U, G, L, O, T and K denote participant,
release-local gesture, location, orientation, repetition and receiver.
A trial requires all six receivers. The release-local gesture mapping
depends on the collection date. Keep the ZIP member names and the eight
archive names unchanged.

| ZIP archive | Room | Users | Gesture handling |
|---|---:|---|---|
| 20181130_user5_10_11.zip | 1 | 5, 10, 11 | Train on 1–9, transfer 1–6 |
| 20181130_user12_13_14.zip | 1 | 12, 13, 14 | Train on 1–9, transfer 1–6 |
| 20181130_user15_16_17.zip | 1 | 15, 16, 17 | Train on 1–9, transfer 1–6 |
| 20181204.zip | 2 | 1 | 1–6 unchanged |
| 20181205.zip | 2 | 2, 3 | U2 raw 1–2 become 5–6, U3 raw 1–3 become 4–6 |
| 20181208.zip | 2 | 2, 3 | U2 raw 1–4 unchanged, U3 raw 1–3 unchanged |
| 20181209.zip | 2 | 6 | 1–6 unchanged |
| 20181211.zip | 3 | 3, 7, 8, 9 | 1–6 unchanged |

Canonical labels in ascending order are push and pull, sweep, clap, slide,
horizontal draw-O and horizontal draw-zigzag. The learner converts them
to zero-based labels. The source partitions use 10,115 valid nine-class
trials before filtering to six classes. The final six-class bank has
6,743 trials in Room 1, 2,996 in Room 2 and 2,991 in Room 3. Of the
12,750 nominal trials, the quality screen excludes 20. The builder
records quality failures by block in `exclusions.json`.

To preserve seed-to-trial indexing, the source order is lexical
U10, U11, U12, U13, U14, U15, U16, U17, U5. Room 2 follows
U1, U6, U2 Dec 5, U2 Dec 8, U3 Dec 5, U3 Dec 8.
Room 3 follows U3, U7, U8, U9. Within each block sort by the full
canonical trial key. Changing row order changes the sampled trials.

## Reconstructed inputs

Paths below are relative to the new run root. Each fold f is 1, 2 or 3.
N equals 12,730, and L is the number of trials in one input block.

| File and field | Type and shape | Use |
|---|---|---|
| csi-tgcn/features/*.npz · ids | int64 [L,5] | User, canonical gesture, location, orientation, repetition |
| Same · x | float16 [L,6,32,38] | Six links, 32 frames, 38 Doppler bins |
| Same · q | float32 [L,6] | Per-recording link quality |
| csi-tgcn/results/fold{f}_encoder.pt | Torch state dictionary, 20 tensors | Shared link encoder with its nine-class source head |
| csi-tgcn/results/fold{f}_graph.pt | Torch state dictionary, 10 tensors | Receiver identities, adjacency, fusion and source classifier |
| csi-tgcn/results/fold{f}.json | Numeric split and validation record | Source train, validation, test and original fit settings |
| il_validation/index.npz · ids | int64 [N,6] | Room prefix followed by five trial fields |
| Same · q | float32 [N,6] | Same link order as the spectra |
| Same · masks | float32 [22,6] | All links, six single deletions, 15 paired deletions. Only the first seven are used |
| Same · cal | int64 [120] | Legacy index retained solely for matching the archived file. Unused in the new methods |
| il_validation/partition{f}_1_0.npz · te1 | int64 [2247], [2249] or [2247] | Guard for Room 1 test identities. Other historical partition fields are unused |
| il_adaptive/z{f}.npy | float32 [N,6,64] | Frozen CPU link embeddings, batches of 96, two Torch threads |
| pipeline/features{f}.npz · x | float32 [N,7,65] | Seven graph views, 64 normalized values plus one constant |
| Same · w | float32 [65,6] | First six output columns of the source classifier including bias |
| Same · ids, train, validation, test | int64 [N,6], [4], [2], [3] | Split construction and scoring |
| pipeline/raw or confirm · p_{mode} | uint8 [8,5,M,3,B] | Four rotations × two orders, five room-specific query participants, M methods, three stages, B trials |

M is 16 for the first set and 36 for the second. B is 720 for balanced
queries and 420 for their skewed subsets. Small-batch evaluation splits
these same arrays into groups of 60 for inference and restores their
original indexing. It does not generate additional recordings. U3 occurs
in both target rooms and is excluded from both demonstration pools when
held out in either room. Eight person–room combinations represent seven
distinct target participants. Calibration uses source validation people.
Source folds have separate models and split assignments.

## Source code attribution and checks

The two files in `upstream/` originate from this research project's CSI
feature and source-encoder study. The original `csi-tgcn/prepare.py`
has SHA-256 `97a6b4cac02b3fa4599d820902992356b467049716a2a8f705940d686aa80d10`.
The copy requires the caller to provide a data directory. Its signal
processing code is unchanged. The unchanged `csi-tgcn/experiment.py`
has SHA-256 `4cad73c0c9d74153fc8cbd337da58e8a7109115b957c1c717e86ebab5285be3c`.
The project's `il_validation/extra.py`, `il_validation/encode.py`,
`selector_study/common.py` and `il_adaptive/prepare.py` supplied
the date mapping, index construction, legacy field and embedding order
reimplemented in `build.py`. The scripts in `pipeline/` are copies of
the incremental experiment, scoring and analysis sources.

Checkpoint inspection used CPU loading restricted to tensor weights.
The six files held finite tensors with standard model keys.
The three JSON files contained the expected field names and numeric
lists or values. The serialization metadata and configuration files
were checked for local path and account strings. Source identifiers in
the split files are release-assigned numeric participant IDs. The
integrity checks describe the supplied files. Any sharing decision
must follow the original data and model permissions.

