# Jade on seven CPU benchmarks

Jade recovered more valid first poses than GNINA default on **both redocking controls**. On PoseBusters v2 the gain was 26 cases, or 8.4 percentage points. On PoseX-SD it was 23 cases, or 6.5 points. GNINA default recovered more cases on all five cross-docking panels. The gap was largest on Astex reverse, where Jade trailed by 34 cases. The other four paired cross-docking intervals include zero.

Jade outscored AutoDock Vina on six of seven panels and QuickVina 2 on all seven. On PoseX-CD, for example, Jade recovered 191 first poses against Vina’s 134 and QuickVina’s 126. Averaging over the 38 protein groups on that panel puts Jade at 52.4% and GNINA default at 50.8%. The uncertainty is too large to conclude which generalizes better.

## Valid first poses within 2 Å

| Panel | Cases | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PoseX-CD human | 463 | 191 (41.3%) | 200 (43.2%) | 192 (41.5%) | 125 (27.0%) | 134 (28.9%) | 126 (27.2%) |
| Astex Non-native | 1112 | 322 (29.0%) | 345 (31.0%) | 299 (26.9%) | 187 (16.8%) | 172 (15.5%) | 178 (16.0%) |
| Astex reverse | 488 | 165 (33.8%) | 199 (40.8%) | 164 (33.6%) | 107 (21.9%) | 104 (21.3%) | 104 (21.3%) |
| Wierbowski | 178 | 42 (23.6%) | 44 (24.7%) | 42 (23.6%) | 33 (18.5%) | 24 (13.5%) | 24 (13.5%) |
| Tide | 33 | 11 (33.3%) | 12 (36.4%) | 12 (36.4%) | 11 (33.3%) | 12 (36.4%) | 10 (30.3%) |
| PoseBusters v2 | 308 | 225 (73.1%) | 199 (64.6%) | 199 (64.6%) | 158 (51.3%) | 159 (51.6%) | 144 (46.8%) |
| PoseX-SD | 352 | 192 (54.5%) | 169 (48.0%) | 152 (43.2%) | 134 (38.1%) | 121 (34.4%) | 123 (34.9%) |

The first five rows are cross-docks. The last two are redocks. Each case counts once within its panel, including failed preparations and missing poses. We scored the first pose before any separate relaxation. A hit must be within 2 Å by symmetry-aware heavy-atom RMSD in the receptor frame and pass all 20 PoseBusters checks.

## Which cases did the engines recover?

| Panel | Groups | Jade only | GNINA default only | Difference, points (95% CI) |
|---|---:|---:|---:|---:|
| PoseX-CD human | 38 | 49 | 58 | −1.9 (−7.4 to +5.0) |
| Astex Non-native | 65 | 118 | 141 | −2.1 (−10.4 to +6.4) |
| Astex reverse | 53 | 47 | 81 | −7.0 (−13.0 to −0.9) |
| Wierbowski | 27 | 14 | 16 | −1.1 (−7.7 to +5.5) |
| Tide | 33 | 5 | 6 | −3.0 (−21.2 to +15.2) |
| PoseBusters v2 | 293 | 54 | 28 | +8.4 (+2.6 to +14.3) |
| PoseX-SD | 313 | 62 | 39 | +6.5 (+0.9 to +12.3) |

“Jade only” counts cases that Jade recovered and GNINA default missed. Subtract the next column and divide by the panel size to get the difference in case rates. Intervals use 10,000 paired bootstrap samples of whole protein groups, seed 17. The same samples apply to both engines. Each interval describes one comparison. We made no correction for multiple comparisons.

## When each protein group counts equally

| Panel | Groups | Jade (95% CI) | GNINA default (95% CI) | Difference, points (95% CI) |
|---|---:|---:|---:|---:|
| PoseX-CD human | 38 | 52.4% (39.9% to 64.9%) | 50.8% (40.3% to 61.4%) | +1.5 (−5.5 to +8.9) |
| Astex Non-native | 65 | 41.9% (32.2% to 51.7%) | 45.7% (36.2% to 55.0%) | −3.8 (−12.7 to +4.9) |
| Astex reverse | 53 | 45.7% (36.9% to 54.6%) | 49.1% (40.6% to 57.3%) | −3.4 (−11.6 to +6.1) |
| Wierbowski | 27 | 24.0% (13.2% to 35.8%) | 30.5% (18.2% to 44.1%) | −6.5 (−17.0 to +2.2) |
| Tide | 33 | 33.3% (18.2% to 48.5%) | 36.4% (21.2% to 51.5%) | −3.0 (−21.2 to +15.2) |
| PoseBusters v2 | 293 | 72.5% (67.2% to 77.4%) | 63.9% (58.3% to 69.2%) | +8.5 (+2.6 to +14.5) |
| PoseX-SD | 313 | 53.6% (48.1% to 59.0%) | 46.8% (41.3% to 52.2%) | +6.9 (+1.2 to +12.7) |

This is the weighting used on [Headwaters](README.md#headwaters-release-test). It limits the influence of frequently studied proteins. The number of groups and their definitions vary by benchmark. We keep each panel separate.

## Seconds per command

| Panel | Timed | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PoseX-CD human | 463 | 1.79 | 47.47 | 31.27 | 35.88 | 39.91 | 19.14 |
| Astex Non-native | 1112 | 1.83 | 51.50 | 34.95 | 41.63 | 51.12 | 22.89 |
| Astex reverse | 488 | 1.88 | 62.90 | 47.60 | 55.79 | 73.37 | 20.58 |
| Wierbowski | 178 | 1.86 | 63.17 | 48.82 | 59.73 | 71.35 | 21.93 |
| Tide | 33 | 1.81 | 54.08 | 38.44 | 45.70 | 51.88 | 23.19 |
| PoseBusters v2 | 307 | 1.89 | 55.59 | 39.74 | 44.79 | 58.92 | 23.93 |
| PoseX-SD | 352 | 1.71 | 48.90 | 32.40 | 34.30 | 45.85 | 18.15 |

Each row reports mean wall time on the cases where all six commands launched. The clock includes process startup through exit, preparation internal to the engine and writing the pose. It excludes common staging, external PDBQT conversion and scoring. Failures after launch and timeouts are included. Accuracy always uses the entire panel.

Jade ran one numerical thread per command with 12 simultaneous cases on an AMD EPYC 9754. The [archived controls](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/results/TIMING.md) ran with 32 pinned logical CPUs on 16 physical cores of an EPYC 9575F. Both studies limited a command to 300 seconds. Hardware and concurrency differ, so the measurements cannot establish a controlled speedup.

## What did each program know?

We used the [corrected CPU inputs and evaluator](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/protocol.md). All six programs had the same receptor geometry, starting query conformer and box for each case. The programs used their respective file formats and preparation steps. Jade received no template or reference ligand. The judge used the experimental pose only after the submission was sealed.

- On PoseX-CD, Wierbowski, Tide, Astex reverse and 877 occupied Astex Non-native cases, a different bound ligand defined the box. Each axis extended 4 Å beyond each end of the ligand, subject to a 20 Å minimum width.
- On 235 apo Astex cases, a 24 Å cube was centered on matched residues. The native ligand identified the local residues before alignment.
- On the redocking controls, PoseBusters v2 and PoseX-SD, a 24 Å cube was centered on the experimental ligand. These cases provide extra information about the position of the query.

We reused the [published CPU runs](https://github.com/slavanaprienko/docking-benchmarks/tree/headwaters-v1.0.0/results/matched) of GNINA 1.3.3 with the default and fast models, smina 2020.12.10, AutoDock Vina 1.2.7 and QuickVina 2.1. The scorer recomputed the endpoint from the RMSD and physical flags in every row. GNINA default serves as the comparator in the paired tables. The [aggregate record](evidence/external.json) contains paired counts and confidence intervals against every method.

The [decision to evaluate these panels](RELEASE.md#external-comparisons) preceded the release test. We excluded all 678 later additions because 33 contributed to training. The remaining panels were excluded from this fit, though earlier generations of the project used these benchmarks. The [one-time test](README.md#headwaters-release-test) is the better estimate for new protein groups.

## Detailed results

“Within 2 Å” counts geometric matches before imposing physical checks. “Valid ≤1 Å” uses the same checks with a stricter distance cutoff. Failures include preparation, execution and evaluation errors. A prediction that misses a physical check counts as a miss even when the evaluator runs successfully.

Jade wrote 2,929 first poses in 2,934 calls. We checked the five failed inputs with Jade’s input reader. It rejected an unsupported receptor element in each case. Two PoseBusters cases contained molybdenum and one contained xenon. One PoseX-SD case contained gold and another contained tellurium. We kept the frozen parser and predictions unchanged and counted all five misses. The judge reported four bond-direction warnings and one force-field typing warning. Every submitted pose received a score.

### PoseX-CD human · 463 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å (95% CI) | Mean s | Median s |
|---|---:|---:|---:|---:|---:|---:|---:|
| GNINA default | 212 | 200 | 64 | 0 | 43.2% (33.1% to 54.5%) | 47.47 | 43.21 |
| GNINA fast | 201 | 192 | 63 | 0 | 41.5% (31.4% to 53.4%) | 31.27 | 27.27 |
| Jade | 191 | 191 | 61 | 0 | 41.3% (29.1% to 55.2%) | 1.79 | 1.67 |
| AutoDock Vina | 140 | 134 | 55 | 2 | 28.9% (17.9% to 42.4%) | 39.91 | 28.02 |
| QuickVina 2 | 133 | 126 | 48 | 26 | 27.2% (16.0% to 40.6%) | 19.14 | 17.05 |
| smina | 130 | 125 | 47 | 2 | 27.0% (17.0% to 39.7%) | 35.88 | 28.18 |

### Astex Non-native · 1,112 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å (95% CI) | Mean s | Median s |
|---|---:|---:|---:|---:|---:|---:|---:|
| GNINA default | 373 | 345 | 112 | 0 | 31.0% (20.3% to 43.8%) | 51.50 | 46.22 |
| Jade | 325 | 322 | 94 | 0 | 29.0% (17.5% to 43.6%) | 1.83 | 1.82 |
| GNINA fast | 325 | 299 | 111 | 0 | 26.9% (17.4% to 39.1%) | 34.95 | 29.62 |
| smina | 188 | 187 | 55 | 0 | 16.8% (9.9% to 25.4%) | 41.63 | 31.21 |
| QuickVina 2 | 184 | 178 | 55 | 7 | 16.0% (10.5% to 23.5%) | 22.89 | 19.18 |
| AutoDock Vina | 179 | 172 | 50 | 1 | 15.5% (10.0% to 23.0%) | 51.12 | 28.25 |

### Astex reverse · 488 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å (95% CI) | Mean s | Median s |
|---|---:|---:|---:|---:|---:|---:|---:|
| GNINA default | 214 | 199 | 56 | 12 | 40.8% (35.2% to 49.0%) | 62.90 | 41.90 |
| Jade | 169 | 165 | 51 | 0 | 33.8% (28.2% to 41.7%) | 1.88 | 1.77 |
| GNINA fast | 180 | 164 | 49 | 11 | 33.6% (28.5% to 41.4%) | 47.60 | 26.05 |
| smina | 112 | 107 | 39 | 17 | 21.9% (16.3% to 30.7%) | 55.79 | 27.27 |
| AutoDock Vina | 111 | 104 | 37 | 49 | 21.3% (15.8% to 28.9%) | 73.37 | 29.39 |
| QuickVina 2 | 109 | 104 | 39 | 35 | 21.3% (15.2% to 30.2%) | 20.58 | 17.30 |

### Wierbowski · 178 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å (95% CI) | Mean s | Median s |
|---|---:|---:|---:|---:|---:|---:|---:|
| GNINA default | 45 | 44 | 5 | 2 | 24.7% (12.7% to 38.1%) | 63.17 | 39.57 |
| Jade | 42 | 42 | 5 | 0 | 23.6% (12.3% to 35.0%) | 1.86 | 1.72 |
| GNINA fast | 43 | 42 | 4 | 2 | 23.6% (13.3% to 34.7%) | 48.82 | 24.74 |
| smina | 33 | 33 | 5 | 9 | 18.5% (9.0% to 28.8%) | 59.73 | 24.80 |
| AutoDock Vina | 29 | 24 | 4 | 20 | 13.5% (7.1% to 20.2%) | 71.35 | 24.47 |
| QuickVina 2 | 30 | 24 | 4 | 7 | 13.5% (7.4% to 20.6%) | 21.93 | 15.15 |

### Tide · 33 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å (95% CI) | Mean s | Median s |
|---|---:|---:|---:|---:|---:|---:|---:|
| GNINA default | 12 | 12 | 5 | 0 | 36.4% (21.2% to 51.5%) | 54.08 | 49.93 |
| GNINA fast | 12 | 12 | 5 | 0 | 36.4% (21.2% to 51.5%) | 38.44 | 33.78 |
| AutoDock Vina | 12 | 12 | 5 | 0 | 36.4% (21.2% to 51.5%) | 51.88 | 32.63 |
| Jade | 11 | 11 | 4 | 0 | 33.3% (18.2% to 48.5%) | 1.81 | 1.67 |
| smina | 11 | 11 | 4 | 0 | 33.3% (18.2% to 48.5%) | 45.70 | 36.82 |
| QuickVina 2 | 10 | 10 | 5 | 1 | 30.3% (15.2% to 45.5%) | 23.19 | 20.49 |

### PoseBusters v2 · 308 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å (95% CI) | Mean s | Median s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Jade | 226 | 225 | 113 | 3 | 73.1% (67.9% to 77.9%) | 1.89 | 1.77 |
| GNINA default | 205 | 199 | 101 | 3 | 64.6% (59.0% to 69.9%) | 55.59 | 43.26 |
| GNINA fast | 205 | 199 | 97 | 3 | 64.6% (59.1% to 69.8%) | 39.74 | 28.63 |
| AutoDock Vina | 162 | 159 | 91 | 18 | 51.6% (46.0% to 57.2%) | 58.92 | 30.38 |
| smina | 160 | 158 | 90 | 11 | 51.3% (45.5% to 57.0%) | 44.79 | 26.98 |
| QuickVina 2 | 148 | 144 | 84 | 15 | 46.8% (41.0% to 52.4%) | 23.93 | 17.51 |

### PoseX-SD · 352 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å (95% CI) | Mean s | Median s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Jade | 200 | 192 | 100 | 2 | 54.5% (49.3% to 59.8%) | 1.71 | 1.52 |
| GNINA default | 176 | 169 | 82 | 2 | 48.0% (42.5% to 53.4%) | 48.90 | 34.25 |
| GNINA fast | 161 | 152 | 77 | 2 | 43.2% (37.9% to 48.4%) | 32.40 | 17.86 |
| smina | 139 | 134 | 62 | 15 | 38.1% (32.9% to 43.2%) | 34.30 | 15.04 |
| QuickVina 2 | 129 | 123 | 60 | 18 | 34.9% (29.7% to 40.2%) | 18.15 | 11.46 |
| AutoDock Vina | 128 | 121 | 62 | 21 | 34.4% (29.2% to 39.4%) | 45.85 | 15.25 |

[Reproduction instructions](REPRODUCE.md#reproduce-the-external-comparison) · [Inference log](evidence/external-inference.txt) · [Judge log](evidence/external-scoring.txt) · [Comparison code](external/report.py)
