# Truss on seven historical CPU benchmarks

Each engine received the same receptor geometry, starting query conformer and search box for a given case. Truss used no reference ligand. We measured the first submitted pose before any common relaxation. A successful pose has symmetry-aware heavy-atom RMSD ≤2 Å in the receptor frame and passes all 20 physical checks. All failures count as misses.

## Valid first poses

| Panel | Cases | Truss | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PoseX-CD human | 463 | **226 (48.8%)** | 191 (41.3%) | 200 (43.2%) | 192 (41.5%) | 125 (27.0%) | 134 (28.9%) | 126 (27.2%) |
| Astex Non-native | 1,112 | **374 (33.6%)** | 322 (29.0%) | 345 (31.0%) | 299 (26.9%) | 187 (16.8%) | 172 (15.5%) | 178 (16.0%) |
| Astex reverse | 488 | 191 (39.1%) | 165 (33.8%) | **199 (40.8%)** | 164 (33.6%) | 107 (21.9%) | 104 (21.3%) | 104 (21.3%) |
| Wierbowski | 178 | **45 (25.3%)** | 42 (23.6%) | 44 (24.7%) | 42 (23.6%) | 33 (18.5%) | 24 (13.5%) | 24 (13.5%) |
| Tide | 33 | **15 (45.5%)** | 11 (33.3%) | 12 (36.4%) | 12 (36.4%) | 11 (33.3%) | 12 (36.4%) | 10 (30.3%) |
| PoseBusters v2 | 308 | **246 (79.9%)** | 225 (73.1%) | 199 (64.6%) | 199 (64.6%) | 158 (51.3%) | 159 (51.6%) | 144 (46.8%) |
| PoseX-SD | 352 | **231 (65.6%)** | 192 (54.5%) | 169 (48.0%) | 152 (43.2%) | 134 (38.1%) | 121 (34.4%) | 123 (34.9%) |

The first five panels test cross-docking. The last two test redocking. Bold marks the highest observed recovery in each row. A lead in the table can be smaller than the uncertainty in the comparison.

Truss led by count on six panels. GNINA default led on Astex reverse by eight poses. The clearest differences are on redocking, where Truss recovered 47 more cases on PoseBusters and 62 more on PoseX-SD. On each cross-docking panel the paired 95% interval for Truss versus GNINA default includes zero. Truss and Jade failed to return poses on the same five redocking cases. Three belonged to PoseBusters and two to PoseX-SD.

## How much did the result change?

Each difference subtracts the named control from Truss. The two counts show cases recovered by exactly one of the two methods. The case difference weights every example equally. The group difference gives each protein group equal weight within its own panel. Brackets show paired 95% bootstrap intervals from 10,000 draws of entire protein groups with seed 17. These intervals describe individual comparisons without a correction for multiple testing.

### Truss versus Jade

| Panel | Truss only | Jade only | Case difference, points | Group difference, points |
| --- | ---: | ---: | ---: | ---: |
| PoseX-CD human | 49 | 14 | +7.6 [+3.2, +12.9] | +3.5 [−2.3, +9.1] |
| Astex Non-native | 99 | 47 | +4.7 [−2.6, +13.1] | +3.8 [−3.1, +11.1] |
| Astex reverse | 47 | 21 | +5.3 [+1.8, +8.1] | +6.0 [+0.8, +11.4] |
| Wierbowski | 14 | 11 | +1.7 [−1.9, +6.0] | +7.7 [+0.03, +17.6] |
| Tide | 4 | 0 | +12.1 [+3.0, +24.2] | +12.1 [+3.0, +24.2] |
| PoseBusters v2 | 31 | 10 | +6.8 [+2.8, +10.8] | +6.4 [+2.3, +10.4] |
| PoseX-SD | 49 | 10 | +11.1 [+7.1, +15.3] | +11.7 [+7.5, +16.2] |

### Truss versus GNINA default

| Panel | Truss only | GNINA default only | Case difference, points | Group difference, points |
| --- | ---: | ---: | ---: | ---: |
| PoseX-CD human | 72 | 46 | +5.6 [−1.3, +13.9] | +5.0 [−4.6, +14.5] |
| Astex Non-native | 141 | 112 | +2.6 [−5.1, +9.8] | +0.02 [−7.6, +7.1] |
| Astex reverse | 68 | 76 | −1.6 [−8.2, +4.3] | +2.7 [−5.6, +12.0] |
| Wierbowski | 15 | 14 | +0.6 [−4.9, +6.6] | +1.2 [−11.3, +13.7] |
| Tide | 6 | 3 | +9.1 [−9.1, +27.3] | +9.1 [−9.1, +27.3] |
| PoseBusters v2 | 67 | 20 | +15.3 [+9.5, +21.0] | +14.9 [+9.0, +20.8] |
| PoseX-SD | 89 | 27 | +17.6 [+11.9, +23.7] | +18.6 [+12.7, +24.8] |

## Average across protein groups

| Panel | Groups | Truss | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PoseX-CD human | 38 | **55.9%** | 52.4% | 50.8% | 50.0% | 34.3% | 39.2% | 33.8% |
| Astex Non-native | 65 | **45.698%** | 41.912% | 45.675% | 40.550% | 27.679% | 26.688% | 27.127% |
| Astex reverse | 53 | **51.8%** | 45.7% | 49.1% | 44.1% | 34.5% | 28.1% | 32.3% |
| Wierbowski | 27 | **31.7%** | 24.0% | 30.5% | 30.5% | 22.5% | 17.1% | 19.7% |
| Tide | 33 | **45.5%** | 33.3% | 36.4% | 36.4% | 33.3% | 36.4% | 30.3% |
| PoseBusters v2 | 293 | **78.8%** | 72.5% | 63.9% | 63.9% | 50.8% | 50.8% | 46.5% |
| PoseX-SD | 313 | **65.4%** | 53.6% | 46.8% | 41.7% | 35.8% | 32.2% | 32.2% |

On Astex reverse, giving each group equal weight changes the leader. On Astex Non-native the two highest group means differ by just 0.02 percentage points. Group definitions differ across panels and some panels share sources. Pooling all 2,934 attempts into one accuracy would hide both facts.

## Mean wall seconds per invocation

| Panel | Timed | Truss | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PoseX-CD human | 463 | 4.62 | 1.79 | 47.47 | 31.27 | 35.88 | 39.91 | 19.14 |
| Astex Non-native | 1,112 | 5.02 | 1.83 | 51.50 | 34.95 | 41.63 | 51.12 | 22.89 |
| Astex reverse | 488 | 5.37 | 1.88 | 62.90 | 47.60 | 55.79 | 73.37 | 20.58 |
| Wierbowski | 178 | 5.15 | 1.86 | 63.17 | 48.82 | 59.73 | 71.35 | 21.93 |
| Tide | 33 | 4.86 | 1.81 | 54.08 | 38.44 | 45.70 | 51.88 | 23.19 |
| PoseBusters v2 | 307 | 5.25 | 1.89 | 55.59 | 39.74 | 44.79 | 58.92 | 23.93 |
| PoseX-SD | 352 | 4.54 | 1.71 | 48.90 | 32.40 | 34.30 | 45.85 | 18.15 |

Only cases with a recorded command time for every method enter this table. The accuracy tables use every registered case. Timing covers the process from startup to exit, including any preparation inside the engine and writing the result. It excludes common input staging, separate input format conversion and scoring by the judge.

Truss ran on an AMD EPYC 9655P and Jade on an EPYC 9754, both with twelve concurrent single-threaded commands. The [archived CPU runs](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/results/TIMING.md) used 32 pinned logical CPUs on 16 EPYC 9575F cores. The command timeout was 300 seconds. Different machines and concurrent loads limit speed comparisons. The [paired timing experiment](../README.md#what-it-costs) compares Jade and Truss on one machine.

## What the box tells the engine

The [corrected protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/protocol.md) defines three sources of site information.

- A different bound ligand defined the box for PoseX-CD, Wierbowski, Tide, Astex reverse and 877 Astex Non-native cases. The box extends 4 Å past each end of that ligand on each axis, with a minimum width of 20 Å.
- For the 235 apo Astex cases, the center of a 24 Å cube comes from matched residues. The native ligand helped identify these residues before alignment.
- For PoseX-SD and PoseBusters, the center of the 24 Å cube comes from the experimental query position. These redocking controls supply more information about where the query binds.

The programs applied their own input preparation. The experimental pose was unavailable to the Truss prediction process. Historical panels were excluded from this fit. Previous generations of the project used these panels, so they are comparisons on familiar benchmarks. None of the 678 later additions enters this comparison because 33 of them contributed to training.

## Detailed results

The geometric column ignores physical checks, while both valid columns require all checks. Failure counts include preparation, execution and evaluation errors. A successfully evaluated pose that fails a physical check counts as a miss, with no execution error.

### PoseX-CD human · 463 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truss | 228 | 226 | 96 | 0 | 35.9% to 63.0% | 4.62 | 4.28 |
| Jade | 191 | 191 | 61 | 0 | 29.1% to 55.2% | 1.79 | 1.67 |
| GNINA default | 212 | 200 | 64 | 0 | 33.1% to 54.5% | 47.47 | 43.21 |
| GNINA fast | 201 | 192 | 63 | 0 | 31.4% to 53.4% | 31.27 | 27.27 |
| smina | 130 | 125 | 47 | 2 | 17.0% to 39.7% | 35.88 | 28.18 |
| AutoDock Vina | 140 | 134 | 55 | 2 | 17.9% to 42.4% | 39.91 | 28.02 |
| QuickVina 2 | 133 | 126 | 48 | 26 | 16.0% to 40.6% | 19.14 | 17.05 |

### Astex Non-native · 1,112 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truss | 391 | 374 | 141 | 0 | 19.9% to 48.9% | 5.02 | 4.63 |
| Jade | 325 | 322 | 94 | 0 | 17.5% to 43.6% | 1.83 | 1.82 |
| GNINA default | 373 | 345 | 112 | 0 | 20.3% to 43.8% | 51.50 | 46.22 |
| GNINA fast | 325 | 299 | 111 | 0 | 17.4% to 39.1% | 34.95 | 29.62 |
| smina | 188 | 187 | 55 | 0 | 9.9% to 25.4% | 41.63 | 31.21 |
| AutoDock Vina | 179 | 172 | 50 | 1 | 10.0% to 23.0% | 51.12 | 28.25 |
| QuickVina 2 | 184 | 178 | 55 | 7 | 10.5% to 23.5% | 22.89 | 19.18 |

### Astex reverse · 488 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truss | 191 | 191 | 72 | 0 | 33.4% to 47.0% | 5.37 | 4.48 |
| Jade | 169 | 165 | 51 | 0 | 28.2% to 41.7% | 1.88 | 1.77 |
| GNINA default | 214 | 199 | 56 | 12 | 35.2% to 49.0% | 62.90 | 41.90 |
| GNINA fast | 180 | 164 | 49 | 11 | 28.5% to 41.4% | 47.60 | 26.05 |
| smina | 112 | 107 | 39 | 17 | 16.3% to 30.7% | 55.79 | 27.27 |
| AutoDock Vina | 111 | 104 | 37 | 49 | 15.8% to 28.9% | 73.37 | 29.39 |
| QuickVina 2 | 109 | 104 | 39 | 35 | 15.2% to 30.2% | 20.58 | 17.30 |

### Wierbowski · 178 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truss | 46 | 45 | 7 | 0 | 13.6% to 37.7% | 5.15 | 4.37 |
| Jade | 42 | 42 | 5 | 0 | 12.3% to 35.0% | 1.86 | 1.72 |
| GNINA default | 45 | 44 | 5 | 2 | 12.7% to 38.1% | 63.17 | 39.57 |
| GNINA fast | 43 | 42 | 4 | 2 | 13.3% to 34.7% | 48.82 | 24.74 |
| smina | 33 | 33 | 5 | 9 | 9.0% to 28.8% | 59.73 | 24.80 |
| AutoDock Vina | 29 | 24 | 4 | 20 | 7.1% to 20.2% | 71.35 | 24.47 |
| QuickVina 2 | 30 | 24 | 4 | 7 | 7.4% to 20.6% | 21.93 | 15.15 |

### Tide · 33 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truss | 15 | 15 | 6 | 0 | 27.3% to 63.6% | 4.86 | 4.22 |
| Jade | 11 | 11 | 4 | 0 | 18.2% to 48.5% | 1.81 | 1.67 |
| GNINA default | 12 | 12 | 5 | 0 | 21.2% to 51.5% | 54.08 | 49.93 |
| GNINA fast | 12 | 12 | 5 | 0 | 21.2% to 51.5% | 38.44 | 33.78 |
| smina | 11 | 11 | 4 | 0 | 18.2% to 48.5% | 45.70 | 36.82 |
| AutoDock Vina | 12 | 12 | 5 | 0 | 21.2% to 51.5% | 51.88 | 32.63 |
| QuickVina 2 | 10 | 10 | 5 | 1 | 15.2% to 45.5% | 23.19 | 20.49 |

### PoseBusters v2 · 308 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truss | 246 | 246 | 163 | 3 | 75.2% to 84.3% | 5.25 | 4.47 |
| Jade | 226 | 225 | 113 | 3 | 67.9% to 77.9% | 1.89 | 1.77 |
| GNINA default | 205 | 199 | 101 | 3 | 59.0% to 69.9% | 55.59 | 43.26 |
| GNINA fast | 205 | 199 | 97 | 3 | 59.1% to 69.8% | 39.74 | 28.63 |
| smina | 160 | 158 | 90 | 11 | 45.5% to 57.0% | 44.79 | 26.98 |
| AutoDock Vina | 162 | 159 | 91 | 18 | 46.0% to 57.2% | 58.92 | 30.38 |
| QuickVina 2 | 148 | 144 | 84 | 15 | 41.0% to 52.4% | 23.93 | 17.51 |

### PoseX-SD · 352 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Valid ≤2 Å, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truss | 241 | 231 | 154 | 2 | 60.6% to 70.6% | 4.54 | 3.47 |
| Jade | 200 | 192 | 100 | 2 | 49.3% to 59.8% | 1.71 | 1.52 |
| GNINA default | 176 | 169 | 82 | 2 | 42.5% to 53.4% | 48.90 | 34.25 |
| GNINA fast | 161 | 152 | 77 | 2 | 37.9% to 48.4% | 32.40 | 17.86 |
| smina | 139 | 134 | 62 | 15 | 32.9% to 43.2% | 34.30 | 15.04 |
| AutoDock Vina | 128 | 121 | 62 | 21 | 29.2% to 39.4% | 45.85 | 15.25 |
| QuickVina 2 | 129 | 123 | 60 | 18 | 29.7% to 40.2% | 18.15 | 11.46 |

[Anonymous group counts and intervals](../evidence/external.json) · [Reproduction instructions](../REPRODUCE.md#check-the-historical-comparison) · [Comparison code](report.py)
