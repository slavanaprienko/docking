# Learning from poses omitted by the first search ranking

Additional poses helped the wide network recover historical redocks,
but neither model improved first-pose cross-docking. The primary
comparison gained 44 cases and lost 47 (−0.3 percentage points, paired
95% interval −2.7 to +1.2). The existing ranker remains the default.

| First / nine | Historical cross, 993 | Historical redock, 1,196 | Extension cross, 157 | Extension redock, 69 |
|---|---:|---:|---:|---:|
| Original | 435 / 642 | 792 / 1,075 | 65 / 102 | 48 / 63 |
| Original with more poses | 432 / 640 | 807 / 1,080 | 63 / 102 | 47 / 63 |
| Wide control | 415 / 628 | 755 / 1,069 | 64 / 103 | 48 / 64 |
| Wide with more poses | 418 / 637 | 796 / 1,077 | 65 / 103 | 48 / 64 |

The wide model gained 41 historical first-pose redocks over its matched
control (+3.4 points, +0.3 to +5.8). Compared with the original model
the gain was only four cases (+0.3 points, −1.7 to +2.3).
These secondary intervals are unadjusted for multiple comparisons.

## Where are the misses?

Of 558 historical cross-docks missed at rank one by the original model,
299 had no geometry hit in the 24 poses. A ranker alone cannot fix those.
Of the other 259 misses, 224 came from lists with just one to four hits.
On the 101 lists with exactly one hit the original found 30, the retrained
small network 26 and the retrained wide network 25. Future experiments
should measure how often search generates a hit and how often scoring
recognizes a lone correct pose among plausible alternatives.

## How much supervision was left in the archive?

The original model saw 24 poses per training case. We recovered 135,806
additional search candidates from the same 7,217 pre-2023 cases, bringing
the pool to 309,014. The wider pool contains a near-native pose in 551
cross-docking cases and 144 redocking cases where the first 24 missed.

| Training cases | Cases | Additional poses | Hits among additions | Cases with a hit in first 24 | Cases with a hit in full pool |
|---|---:|---:|---:|---:|---:|
| Cross-docking | 3,111 | 56,694 | 16,979 | 2,147 | 2,698 |
| Redocking | 4,106 | 79,112 | 27,363 | 3,844 | 3,988 |

The archive retained some candidates based on their distance to the
experimental pose. These counts measure available training supervision.
They cannot estimate how often a deployed search finds the right pose.
We excluded the experimental coordinates themselves and all rigid probes.
Before adding a case, we verified the source archive and ligand hashes,
recomputed symmetry-aware errors, and required exact agreement with the
stored features, coordinates and labels of the 24th pose.

## Matched test

We alternated six epochs of uniform sampling without replacement from
each expanded pool with six epochs on the original list. Every list
contained 24 poses. Sampling used a separate random generator to keep
model initialization and minibatch ordering aligned with the original
training procedure. Validation retained the original candidates in
their original order. No training case changed protein or ligand.

The primary comparison uses the original width of 64, starting at
0.002. The wider model uses 512 channels and starts at 0.0007, matching
the [lower-rate width experiment](WIDTH.md). Both average the final
logits from seeds 41, 113 and 997. The primary endpoint is geometric
rank-one recovery on 993 historical cross-docks without a rank prior.
The extension uses the same 27-pose lists, mixed ranker and joint
physical and geometric checks as the width study. These are development
panels. The winter panel remains reserved.

## Replay

Run `python -m benchmarks.gpu.check_width --extra` to check the
[historical results](extra_history.csv) and [extension](extra_extension.csv).
Intervals use 10,000 paired resamples by accession or extension cluster.
The training command `python -m benchmarks.gpu.train_extra ROOT` requires
the private original arrays in ROOT/bank and matching bucket files
in ROOT/extra. The latter contain counts and padded scalar, pos, err
and rms tensors in the same case order, with zero counts outside the
training split. To build those files, place per-case arrays for the training
set under ROOT/rows with the 24th pose first, followed by the additional
candidates. Run `python -m benchmarks.gpu.pack_extra ROOT` before training.
The packer checks and removes the shared pose. To regenerate the tables append
`--history ORIGINAL ROOT --extension ROOT POSES FEATURES` to the check
command using the original width study inputs.
