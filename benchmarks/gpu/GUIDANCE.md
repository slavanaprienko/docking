# Can learned contacts guide the search?

The experimental search can subtract the [contact table](HYBRID.md)
from the physical grid energy before optimization. For each of ten
ligand atom roles, the host precomputes an entire pocket field including
distance, angle and local protein density. The optimizer receives the
sum of both fields. It uses the same interpolation as the original
search, with no neural network call inside an optimizer step. The grid
is exact at its knots to numerical precision. Interpolation between
knots approximates direct scoring. A PocketGrid instance can retain the
ten extra channels when the receptor, geometry and weights are unchanged.

## Paired protocol

We ran the shared PyTorch implementation locally on CPU. Each prepared
pilot case got the same ligand input plus up to 16 extra conformers,
256 starts, 60 steps, seed 17 and 33 grid points across each 20 Å axis.
The only change was an optional unit-weight learned field. We retained
all 256 minima. Contest ranked up to 24 distinct candidates selected
by energy, then the first nine underwent restrained repair. This is a
smaller test than the 2,048-start H100 hybrid and excludes the CPU 0.9
candidate list. Failures count as misses. This test measures accuracy
and gives no estimate of CUDA throughput.

The primary outcome is a cross-dock with first-pose symmetry-aware RMSD
below 2 Å and all 26 conditioned physical checks passing in the supplied
frame. Pool and shortlist counts use geometry only before repair.
Intervals resample dependency clusters in pairs 10,000 times with seed 711.

| Outcome | Cross baseline | Cross guided | Redock baseline | Redock guided |
|---|---:|---:|---:|---:|
| Cases attempted | 86 | 86 | 32 | 32 |
| Any near pose among 256 | 63 | 64 | 28 | 28 |
| Any near pose among 24 | 56 | 57 | 25 | 27 |
| Valid first hit | 33 | 36 | 14 | 15 |
| Valid hit in first nine | 53 | 52 | 23 | 25 |

Guidance gained six valid first hits and lost three on cross-docks.
The paired difference of +3.5 points has a 95% interval of −3.5 to
+10.5. The number of near-native trajectories rose from 406 to 427
across cross-docks, while the number of cases with any near-native pose
rose by one. Replicate trajectories within a case are dependent.
The result is insufficient to make guidance the default.

An exploratory check after an interim read combined both repaired
lists using Contest, the contact table and coverage. It recovered
36 / 53 cross-docks and 14 / 25 redocks at first / nine. Feeding
the baseline list twice through the same stage gave 34 / 53 and
12 / 23. This comparison uses extra search work for the combined arm.
See the [training overlap audit](HYBRID.md#which-proteins-had-training-examples)
for limitations of this panel.

Run `python -m benchmarks.gpu.check_guidance` for the paired analysis
of [per-case records](guidance.csv). The recorded timings cover
grid construction and search under concurrent CPU load. To generate
fresh paired poses with the [prepared inputs](PANEL.md), run
`python -m benchmarks.gpu.guidance INPUTS NEW_OUTPUTS`. The optional
`--device cuda` path has not been timed or validated for this change.
For a single guided run, the live demo accepts
`--shell-weights benchmarks/weights/shells.npy`. In Python, pass the loaded
array as `shell_weights` to search or dock. Omit it for the original energy.
