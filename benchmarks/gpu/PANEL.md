# Does early neural selection beat grid filtering?

On a retrospective human PoseX panel of 86 cross-docks, scoring the full
pool improved first-pose geometry from 42 to 46 hits, but **both methods
delivered 41 physically valid first poses**. Broad selection gained 11 cases
and lost 11. Twelve of its first poses failed the protein distance check,
compared with three under grid filtering. The next question is whether
repairing close contacts can preserve the extra geometric hits.

## Same receptor frame and identical input preparation

| Method | Cross first / nine, 86 | Redock first / nine, 32 |
|---|---:|---:|
| Grid filtering then Contest | 41 / 54 | 18 / 25 |
| Early Contest then Contest | 41 / 56 | 20 / 28 |

Both arms ran the same 2,048 starts with 60 optimization steps, seed 17,
a 20 Å cube around the supplied center, and the independent input plus
up to 64 additional ETKDGv3 shapes. Grid filtering uses energy order.
Early selection compares all surviving minima twice in shuffled groups.
Both take up to 24 diverse candidates into the final ensemble comparison.
No earlier co-crystals or post-search relaxation were used. Preparation
failures count as misses. A hit requires symmetry-aware RMSD below 2 Å and
all 26 conditioned physical checks on the same pose. The fixed-frame
evaluator reproduced the archived 0.9 unassisted first-pose RMSD and
validity for all 115 prepared cases.

On the 77 cross-docks with a completed Vina run, early Contest recovered
35 valid first poses versus 29 for Vina. The paired difference was +7.8
percentage points (95% interval −9.1 to +24.7). Against unassisted 0.9 on
all 86 cases it recovered 41 versus 40 (−12.8 to +15.5 points).

## Comparison with published first poses

This separate endpoint uses the [PoseX alignment procedure and historical
physical filter](../results/precision09/aligned/README.md). Each cell gives
the number passing aligned geometry alone (≤2 Å) followed by the number
also passing physical checks. The published table omits self-8UCC_WFQ.

| Method | Cross, 86 | Redock, 31 |
|---|---:|---:|
| Fixed Dock 0.9 unassisted | 34 / 33 | 14 / 14 |
| Fixed Dock 0.9 assisted | 40 / 38 | 18 / 18 |
| GPU grid filtering | 39 / 36 | 17 / 16 |
| GPU early Contest | 44 / 38 | 21 / 18 |
| GNINA | 47 / 44 | 19 / 17 |
| GNINA after relaxation | 47 / 46 | 20 / 19 |
| SurfDock | 65 / 34 | 29 / 19 |
| SurfDock after relaxation | 67 / 64 | 29 / 28 |

For joint cross-dock recovery the paired early Contest difference was
−7.0 points versus GNINA (−21.4 to +7.1) and −30.2 points versus relaxed
SurfDock (−43.0 to −17.4). The comparisons use 10,000 paired bootstrap
draws of dependency clusters. These are individual intervals. We used
archived public predictions with [different inputs](../results/posex-inputs/README.md)
and compute. Uni-Dock has no matched column. PoseX informed previous
development. These results do not estimate prospective screening accuracy.

## Cost and reproducibility

The median time for early Contest was 3.115 seconds per prepared case
(mean 3.183) on one H100 SXM. This sums reading prepared inputs, conformer
generation, typing, search, transfers, CPU features and early and final
ranking. It excludes initial format conversion, model loading, output
writing and evaluation. Up to four processes shared the GPU. Individual
case latency cannot be used as library throughput or as a matched speed
comparison to other engines.

Run `python -m benchmarks.gpu.check_panel` to reconstruct the roster
and audit counts from the [fixed-frame](pilot_paired.csv) and
[aligned](pilot_aligned.csv) records. In the fixed-frame table x marks
a skipped physical check on a geometric miss outside first place.
The roster takes the first two IDs per cross-docking reference receptor
group in SHA-256 order of `broad-v1/` plus case ID. For redocking it
takes the first ID per group and then the first 32 in the same order.
Two cross-docks and one redock failed shared preparation.

`python -m benchmarks.gpu.panel INPUTS OUTPUTS` generates predictions.
INPUTS contains cases.json mapping case ID to null for a failed preparation
or to an object with center (three coordinates in Å), ligand and receptor
(SHA-256 hex digests of the prepared CCD and mmCIF files). Each input file
is named by its digest followed by .cif. Use a fresh output directory per
experiment. No reference coordinates are required by this command.
