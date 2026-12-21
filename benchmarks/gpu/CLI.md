# How well does the released CUDA command dock?

Adding starting conformers improved the observed first-pose count from 31
to 35 in 86 human cross-docks. The change was uncertain. The default CUDA
command recovered fewer valid shortlists than the CPU precision workflow,
with a paired difference of −19.8 percentage points (95% interval −30.7
to −9.3). Use CPU precision when shortlist accuracy is the priority.

| Method | Cross first / nine of 86 | Redock first / nine of 32 |
|---|---:|---:|
| CPU precision without history | 40 / 63 | 15 / 25 |
| CUDA default | 31 / 46 | 12 / 20 |
| CUDA with diverse conformers | 35 / 52 | 16 / 26 |
| Combine both CUDA lists by coverage | 33 / 57 | 15 / 26 |
| Combine with equivalent atom labels | 32 / 58 | 15 / 26 |
| Any hit in either CUDA list, up to 18 poses | 60 | 26 |

## What changed?

The primary comparison varied only `--diverse-conformers`. This option
adds up to 16 shapes to the input ligand while keeping 256 starts. On
cross-docks it gained 12 valid first poses and lost eight (+4.7 points,
−6.0 to +15.1). On redocks it gained five and lost one (+12.5 points,
0.0 to +28.1). Redock top-nine recovery gained six and lost none
(+18.8 points, +6.2 to +34.4). These are 95% paired percentile intervals
from 10,000 bootstrap samples of 42 cross-docking or 32 redocking
dependency clusters. Secondary estimates are exploratory.

On the 77 cross-docks with matched Vina results, default CUDA recovered
27 first poses and Vina recovered 29 (−2.6 points, −16.0 to +10.8).
These are accuracy comparisons. The engines used different search budgets.

## Why did default CUDA miss 55 first poses?

- In 15 cases a later pose already met both criteria.
- In 29 cases all nine missed the geometric cutoff in the receptor frame,
  but at least one fit below 2 Å after a rigid alignment of the ligand
  alone. Seven fit below 1 Å. The internal shape allowed a closer placement.
- In nine cases even the best rigid alignment of the saved shapes missed
  the 2 Å cutoff.
- Two cases failed preparation.

The alignment diagnostic uses RDKit's symmetry-aware best rigid transform
against the reference instances. It never affects prediction or hit counts.
These categories describe the nine returned poses. A good pose could also
have been lost earlier in search or ranking.

The last two ranking experiments combine outputs from both runs. Each
list carries equal total weight, with mass halving every three ranks.
Greedy selection rewards poses close to alternatives that earlier choices
have yet to cover. One variant minimizes distance over stereochemistry-
preserving graph automorphisms with a cap of 128, reverting to the original
atom order above that cap. Neither variant moves the poses. The extra
symmetry calculation gained one cross-dock in nine and lost one at first.

## Measurement and replay

We used the [historical pilot](PANEL.md) and the released 0.10.0 command
on one H100 SXM. For each prepared case we supplied a receptor mmCIF,
an independent ligand CCD, the known center and the default 20 Å cube,
with seed 1. No earlier structures were supplied. We scored emitted SDF
coordinates in the receptor frame. A hit requires symmetry-aware RMSD
below 2 Å and all 26 physical checks on that pose. Missing cases count as
misses. This panel has informed development.

The two runs alternated order by case index. For 84 prepared cross-docks,
median default and diverse wall times were 1.71 and 1.99 seconds.
For 31 redocks they were 1.51 and 1.74 seconds. All 230 commands ran
serially in one Python process. Timings cover the CLI invocation including
input parsing, weight loading, optional conformers, docking, ranking,
repair, output and CUDA synchronization. They exclude interpreter startup,
creation of benchmark inputs and evaluation. The combined lists require
both runs plus selection.

Run `python -m benchmarks.gpu.check_cli` to verify [case results](cli_paired.csv).
An x in the checks column denotes a lower-ranked pose already outside
the geometric cutoff. The standard and symmetry columns index the
concatenated default then diverse poses from zero. For prediction on the
same prepared inputs use `python -m benchmarks.gpu.cli_panel INPUTS OUTPUT`.
The inputs directory uses the [pilot manifest](PANEL.md) and hash-named
CIF files. The prediction driver receives no reference poses.
