# Does the hybrid transfer beyond the pilot?

The first-pose gain on the pilot did not carry over. On the additional
157 cross-docks the unassisted hybrid and unassisted 0.9 differed by
−1.9 percentage points (95% paired interval −7.0 to +4.2). We keep
0.9 as the release baseline.

| Aligned, physically valid first poses | Cross / 157 | Redock / 69 |
|---|---:|---:|
| Fixed Dock 0.9 unassisted | 58 | 39 |
| Fixed Dock 0.9 assisted | 64 | 40 |
| Hybrid unassisted | 55 | 42 |
| Hybrid assisted | 63 | 42 |
| GNINA relaxed | 53 | 49 |
| SurfDock relaxed | 95 | 47 |
| AlphaFold 3 relaxed | 91 | 38 |

Against relaxed GNINA the unassisted cross-dock difference was +1.3
points (−10.0 to +14.7). Weighting groups equally changed that estimate
to −10.4 points. Dropping one group at a time gave case-weighted differences
from −4.7 to +4.9. Against relaxed SurfDock the difference was −25.5
points (−38.5 to −4.5), with every leave-one-group-out estimate negative.

## Where did we lose correct poses?

The separate fixed-frame test requires symmetry-aware RMSD below 2 Å
and all 26 conditioned physical checks on the same pose. Each entry
gives first / best of nine.

| Method | Cross / 157 | Redock / 69 |
|---|---:|---:|
| 0.9 unassisted | 62 / 99 | 42 / 59 |
| 0.9 assisted | 68 / 109 | 44 / 59 |
| Hybrid unassisted | 60 / 100 | 45 / 63 |
| Hybrid assisted | 67 / 106 | 45 / 63 |

In 40 cross-docks a valid answer survived in the unassisted hybrid's nine
but missed first place. The hybrid gained 12 top-nine cases over 0.9 and
lost 11. Those 11 necessarily had a usable pose among the CPU inputs
that disappeared during compression of the combined list. These counts
isolate a selection problem even before considering broader search.

## Selection and limits

Before predicting, we froze all 226 eligible human cases outside the
[118-case pilot](HYBRID.md). Of the 742 remaining cases, 516 had at least
one matching receptor accession, PDB entry, ligand component or exact
ligand graph in the training partitions of Contest or the directional
contact model. The [overlap audit](extension_overlap.csv) gives all eight
flags. The original models, search settings and adjusted 0.9 inputs were
unchanged. One unavailable redock counts as a miss.

The cases were held out from the GPU pilot. Earlier Fixed Dock versions
used the benchmark. The exclusions do not cover sequence relatives,
similar scaffolds, the 0.9 input pipeline or external models. The 157
cross-docks represent only seven dependency groups, with 54, 40 and 28
cases in the largest three. Treat the results as retrospective. The
69 redocks cover 56 groups.

The primary comparison uses unassisted joint first-pose recovery on
aligned cross-docks, against unassisted 0.9 and published relaxed GNINA
and SurfDock predictions. It follows the [legacy PoseX alignment and
physical checks](../results/precision09/aligned/README.md). Published
predictions differ in inputs, preparation and compute. Historical
assistance, redocking and fixed-frame results are secondary. Uncertainty
uses 10,000 paired bootstrap draws of whole dependency groups with seed
711. Individual intervals do not adjust for multiple comparisons. With
only seven groups, equal weighting and leave-one-group-out sensitivity
are particularly important.

## Reproduce

Run `python -m benchmarks.gpu.check_extension` from the research checkout.
The analysis reconstructs the eligible list, verifies its digest, and
reports counts, wins and losses, intervals, equal-group differences and
the range after dropping one group. The [fixed-frame data](extension_paired.csv)
include RMSDs, validation flags and stage times. An x marks an untested
pose already outside the geometric cutoff. See the separate
[aligned results](extension_aligned.csv) for cross-engine comparisons.

To replay from prepared inputs and previously saved 0.9 candidates use

```sh
python -m benchmarks.gpu.panel INPUTS GPU_OUTPUTS
python -m benchmarks.gpu.hybrid_replay INPUTS GPU_OUTPUTS CPU_OUTPUTS MERGED
```

The [panel input schema](PANEL.md) uses hashed receptor and ligand files.
CPU_OUTPUTS contains one NPZ per case, with ccd_names and cold_adjusted
and optionally assisted_adjusted arrays of nine poses in the same atom
order and receptor frame. No candidate reference pose is required.
The replay checks atom order, repairs the two H100 lists and runs
Contest plus the original contact table on CPU. Index order refers to
the concatenation of broad, grid and adjusted CPU candidates. The input
and candidate archives remain outside the repository.

## Runtime boundary

Four worker processes shared one Runpod Secure Cloud H100 SXM (80 GB).
The GPU generation stage completed 225 prepared cases in 190.0 seconds
of wall time, or 1.18 cases/s. It includes worker startup, receptor
reading, attempted generation of 64 additional conformers, 2,048 starts
with 60 optimization steps, both selection paths and saving results.
The stage excludes initial input conversion, installation, the previously
computed 0.9 search, transfer back to the Mac, CPU repair and consensus,
and evaluation. Summed per-case times include contention between workers.
This is not a matched end-to-end speed comparison. All 35 tests passed on
the H100 before generation. The local copy matched the remote SHA-256
digest of every output.
