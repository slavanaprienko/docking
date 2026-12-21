# Can a learned correction pick the right pose?

The [mixed ranker](CONTRAST.md) kept its lead. A 22-parameter correction
trained on separate pilot cases gained one cross-dock and lost four.
Its first-pose difference was −1.9 percentage points (paired 95% interval
−4.4 to 0.0). In redocking it gained one and lost three (−8.8 to +2.8
points for the interval). We left the original ranking unchanged.

| Physically valid first poses | Cross / 157 | Redock / 69 |
|---|---:|---:|
| Mixed ranker | 65 | 48 |
| Fitted correction | 62 | 46 |
| Same fit with shuffled labels | 41 | 22 |

All three methods recovered the same 102 cross-docks and 63 redocks
in nine. The endpoint requires both symmetry-aware RMSD below 2 Å and
the 26 conditioned checks in the supplied receptor frame. One missing
redock counts as a miss. The paired bootstrap resampled seven cross-dock
and 56 redock dependency groups separately, with 10,000 draws each.

## Where were the missed poses?

Among the 53 cross-docks where the mixed ranker missed an available hit,
only 16 had a valid winner from any source. In the other 37, choosing
among source winners could never recover the pose. Looking deeper in
the lists increases the upper bound.

| Poses considered per source | Cross with a hit | Redock with a hit |
|---|---:|---:|
| 1 | 78 | 56 |
| 2 | 86 | 61 |
| 3 | 95 | 65 |
| 5 | 108 | 66 |
| 9 | 118 | 66 |

These retrospective bounds use the answers. The 27 candidates came from
[two H100 lists and one CPU list](PARTIAL.md).

## Fit and checks

We excluded 24 of 115 prepared pilot cases sharing an accession,
dependency group, ligand component, exact ligand graph or PDB entry
with any extension case. That left 64 cross-docks and 27 redocks.
Of those, 83 supplied both valid hits and misses. The filtering applies
to this correction. Earlier pipeline development used the benchmark.
This split does not rule out homologs or similar scaffolds.

The model starts with the log of each pose's first-step coverage gain.
It adds a weighted sum of source, rank, standardized score, within-source
and cross-source pose agreement, and standardized support. Training
minimizes pairwise logistic loss averaged within each informative case
then summed across cases, plus the squared norm of the weights. The
winner moves to first and all other poses retain their relative order.
The control permutes labels within each training case with seed 711.

Run `python -m benchmarks.gpu.selector` to verify the split and replay
the [chosen indices](selector.csv) against [saved flags](partial.csv).
The [fit record](selector.json) contains coefficients and pilot labels.
To refit with the private pilot and extension arrays, append
`--archives PILOT_DIRECTORY EXTENSION_DIRECTORY`. Fitting requires SciPy.
