# Do assay-specific networks retrieve more actives?

Across nine retrospective LIT-PCBA AVE assays, the neural model found four
more actives than the previous linear and tree ensemble in the first 1%
of each ranking. ALDH1 gained seven hits. Across the remaining assays the
network lost three, and protein-mean average precision fell. We retained
the earlier model as the baseline.

| Method in [assay results](screen.csv) | Hits at 1% | Hits at 0.1% | Protein-mean AP |
|---|---:|---:|---:|
| Previous ensemble (new) | 162 | 25 | 0.0604 |
| Neural (net) | 166 | 29 | 0.0447 |
| Combined ligand ranks (blend) | 163 | 26 | 0.0564 |
| Add archived poses (joint) | 164 | 27 | 0.0567 |
| Random training pair reversals (permutation) | 163 | 25 | 0.0555 |

The 180,041 validation entries included 1,795 actives and 1,806 top-1%
slots. The paired 95% bootstrap interval for extra neural hits ran from
−10 to +22. Adding poses to the blend gained one hit (−5 to +9).
Run `python -m benchmarks.gpu.screen_stats` to resample eight proteins
10,000 times with seed 711. Both ESR1 assays travel together. Hits sum
across assays and AP averages within protein before averaging proteins.
Eight groups give limited precision.

## What was tested

Training used 542,059 rows across assays. Each network saw one assay's
training labels only. We froze orders before joining validation labels,
although earlier studies had already examined these assays. The validation
partitions can share related chemotypes with training. The matched subset
in the CSV has different coverage and includes external docking scores
without the same assay training. It cannot establish engine superiority.

For each count fingerprint (Morgan radius 3, feature Morgan radius 2,
RDKit paths and atom pairs), select_columns chose 256 columns from training
rows. We appended 18 molecular descriptors. Three models per assay used
scaffold-balanced positive sampling and hard-negative weighting. We
averaged inverse-normal ranks across seeds. An independent rerun on Apple
MPS reproduced all 27 score arrays exactly.

The blend weights the earlier ensemble twice as heavily as the network
after inverse-normal rank transformation. Within available slots from an
older ligand shortlist (first 5%), joint adds 0.35 times the standardized
pose score clipped at ±2.5 to negative log one-based rank. The archived
score contrasts nine selected with nine displaced native-engine poses.
ESR1 agonist lacked a fitted pose model and kept its blend order.
No GPU search ran in this experiment. The permutation arm randomly
reverses training pairs. A separate exploratory control shuffled joint
scores within eligible assay slots 1,000 times (seed 378). It reached at
least 164 hits in 395 trials.

## Run the neural arm on prepared features

Run `python -m benchmarks.gpu.assay input.npz output.npz --device mps`
with NumPy, SciPy and PyTorch. CPU and CUDA are also supported. Provide
two matrices, features (nonnegative counts) and phys (descriptors), with
training rows followed by library rows. Include training vectors y
(binary) and groups (scaffold IDs), and library vectors sid (unique IDs)
and valid (boolean). Use plain numeric arrays. The output contains
per-seed scores (pred) and a zero-based order into sid. Invalid entries
keep their original slots. The archived matrices, forecasts and raw assay
data are separate from this code. The CSV supports statistical replay
without those inputs.

The [pose control experiment](ACTIVITY.md) tests whether rescoring the earlier shortlist helps.

The [shortlist comparison](RETRIEVAL.md) checks how many active compounds never reached docking.
