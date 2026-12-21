# Which search found the pose?

On 157 retrospective [extension](EXTENSION.md) cross-docks, **118**
had a physically valid near-native pose somewhere among the 27 candidates.
The [mixed ranker](CONTRAST.md) put 102 in its first nine and 65 first.
So 39 cases lacked a usable candidate in these lists, 16 lost one during
shortlist selection and 37 kept one below first place. Only one of the
39 had a geometric hit that failed the physical checks.

The two lists from a single H100 search reached 90 cases together.
The unassisted CPU 0.9 list reached 99. Their overlap explains why
dropping either search costs coverage.

| Where a valid pose occurred | Cases | Retained first | Retained in nine |
|---|---:|---:|---:|
| GPU lists only | 19 | 4 | 10 |
| CPU list only | 28 | 13 | 23 |
| Both | 71 | 48 | 69 |

These are upper bounds for the repaired lists available to the ranker.
The much larger collection of initial search trajectories was outside
this test. The evaluation uses symmetry-aware RMSD below 2 Å and all 26
conditioned physical checks on the same pose in the supplied frame.
It cannot be compared directly to published scores after local alignment.

## Does agreement on a ligand fragment help?

A flexible tail can make two poses look different even when their cores
match. We assigned half of each similarity score to the original Gaussian
of whole-pose RMSD and half to the average Gaussian similarity of the
corresponding atoms. Both kernels use a 1 Å width and the shared input
atom order. The rank prior, neural network, trees, contact scores and
greedy selection were unchanged.

| Valid first / nine | Cross, 157 | Redock, 69 |
|---|---:|---:|
| Original mixed ranker | 65 / 102 | 48 / 63 |
| Half atom agreement | 61 / 102 | 50 / 63 |
| Three slots per source | 65 / 99 | 48 / 63 |
| Best possible from all lists | 118 | 66 |

Partial agreement lost four cross-docks and gained none at rank one.
The 95% paired bootstrap interval for the difference was −3.4 to −0.9
percentage points across seven dependency groups. Redocking gained two
(0.0 to +7.4 points across 56 groups). Both intervals use 10,000 draws.
We kept the original behavior. One failed redock remains in the denominator.

After seeing the cross-dock totals we tried taking the first three
representatives of each source in the original greedy order. This rule
gained one cross-dock and lost four. The GPU-only count stayed at ten.
This exploratory comparison gives little support to fixed quotas.

## Verify

Run `python -m benchmarks.gpu.partial` to check the [per-case results](partial.csv)
against the archived mixed baseline. The three nine-pose lists appear in
early neural, energy-filtered and CPU order. Flags denote joint hits
(`1`), geometric hits failing physical checks (`0`) and geometric misses
(`-`). Selection indices start at zero. To regenerate the table from the
private arrays and physical audits, add `--archive DIRECTORY`. The original
top-nine coordinates matched exactly for all 225 prepared cases.

A [pilot-trained correction](SELECTOR.md) also reduced first-pose recovery.

[Multi-receptor voting](RECEPTORS.md) tests whether aligned predictions help select a local pose.
