# Saros on seven historical CPU benchmarks

We evaluated the same [frozen model](../evidence/freeze.json) used for the Headwaters validation and release test. Each program started with the same receptor geometry, a single 3D query conformer and a numerical search box. The programs applied their own input preparation. Saros had no access to a bound ligand or the experimental query pose.

[Download the interactive comparison](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-results.html) · [CSV for all eight methods](panels.csv) · [Recorded counts and settings](../evidence/external.json) · [Reproduction guide](../REPRODUCE.md#check-the-historical-comparison)

## Valid first poses

A hit requires symmetry-aware heavy-atom RMSD ≤2 Å in the receptor coordinate frame **and** all 20 PoseBusters checks on the same first pose. We scored the output before any separate relaxation. Every registered case enters the denominator, including failed preparations, missing predictions and evaluation failures.

| Panel | Cases | Saros | Truss | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PoseX-CD human | 463 | 224 (48.4%) | **226 (48.8%)** | 191 (41.3%) | 200 (43.2%) | 192 (41.5%) | 125 (27.0%) | 134 (28.9%) | 126 (27.2%) |
| Astex Non-native | 1,112 | **399 (35.9%)** | 374 (33.6%) | 322 (29.0%) | 345 (31.0%) | 299 (26.9%) | 187 (16.8%) | 172 (15.5%) | 178 (16.0%) |
| Astex reverse | 488 | **203 (41.6%)** | 191 (39.1%) | 165 (33.8%) | 199 (40.8%) | 164 (33.6%) | 107 (21.9%) | 104 (21.3%) | 104 (21.3%) |
| Wierbowski | 178 | **49 (27.5%)** | 45 (25.3%) | 42 (23.6%) | 44 (24.7%) | 42 (23.6%) | 33 (18.5%) | 24 (13.5%) | 24 (13.5%) |
| Tide | 33 | **15 (45.5%)** | **15 (45.5%)** | 11 (33.3%) | 12 (36.4%) | 12 (36.4%) | 11 (33.3%) | 12 (36.4%) | 10 (30.3%) |
| PoseBusters v2 | 308 | **262 (85.1%)** | 246 (79.9%) | 225 (73.1%) | 199 (64.6%) | 199 (64.6%) | 158 (51.3%) | 159 (51.6%) | 144 (46.8%) |
| PoseX-SD | 352 | **242 (68.8%)** | 231 (65.6%) | 192 (54.5%) | 169 (48.0%) | 152 (43.2%) | 134 (38.1%) | 121 (34.4%) | 123 (34.9%) |

The first five panels test cross-docking. The last two test redocking. Bold marks the most hits on each panel. Related panels share some structures and use different group definitions, so we report each panel separately.

Saros recovered more cases than Truss on five panels, tied on Tide and recovered two fewer on PoseX-CD human. Against GNINA default, the clearest differences were in redocking. Saros recovered 63 more poses on PoseBusters v2 and 73 more on PoseX-SD. On each cross-docking panel, the 95% interval for the difference in case rates included zero.

## Which cases changed?

Each of the first two columns counts cases recovered by just one of the two engines. For the case difference, subtract the second count from the first and divide by the number of cases on that panel. For the group difference, compute the change within each protein group and average the changes.

The brackets show paired 95% bootstrap intervals in percentage points. Each of 10,000 draws with seed 17 resamples whole protein groups, keeping both engines’ results together. Each interval describes one comparison. We made no adjustment for multiple comparisons.

### Saros versus Truss

| Panel | Saros only | Truss only | Case change in points | Group change in points |
| --- | ---: | ---: | ---: | ---: |
| PoseX-CD human | 19 | 21 | −0.4 [−4.0, +4.0] | +4.4 [−0.8, +10.5] |
| Astex Non-native | 43 | 18 | +2.2 [−0.1, +5.1] | +1.7 [−1.1, +4.6] |
| Astex reverse | 22 | 10 | +2.5 [+0.1, +5.7] | +2.2 [−0.2, +5.1] |
| Wierbowski | 5 | 1 | +2.2 [+0.0, +5.1] | +5.1 [−0.1, +13.5] |
| Tide | 2 | 2 | +0.0 [−12.1, +12.1] | +0.0 [−12.1, +12.1] |
| PoseBusters v2 | 22 | 6 | +5.2 [+2.0, +8.6] | +5.6 [+2.4, +9.2] |
| PoseX-SD | 21 | 10 | +3.1 [+0.0, +6.2] | +3.1 [−0.1, +6.4] |

### Saros versus GNINA default

| Panel | Saros only | GNINA default only | Case change in points | Group change in points |
| --- | ---: | ---: | ---: | ---: |
| PoseX-CD human | 68 | 44 | +5.2 [−0.2, +12.3] | +9.4 [+1.8, +17.2] |
| Astex Non-native | 155 | 101 | +4.9 [−3.8, +13.1] | +1.7 [−6.0, +9.0] |
| Astex reverse | 70 | 66 | +0.8 [−5.4, +6.7] | +4.9 [−3.4, +14.1] |
| Wierbowski | 17 | 12 | +2.8 [−2.2, +8.6] | +6.3 [−2.5, +16.4] |
| Tide | 7 | 4 | +9.1 [−9.1, +30.3] | +9.1 [−9.1, +30.3] |
| PoseBusters v2 | 79 | 16 | +20.5 [+14.7, +26.3] | +20.5 [+14.6, +26.6] |
| PoseX-SD | 97 | 24 | +20.7 [+15.0, +26.7] | +21.7 [+15.7, +27.7] |

## Average across protein groups

Here each protein group receives equal weight. The counts in the first table give more influence to groups with more cases.

| Panel | Groups | Saros | Truss | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PoseX-CD human | 38 | **60.3%** | 55.9% | 52.4% | 50.8% | 50.0% | 34.3% | 39.2% | 33.8% |
| Astex Non-native | 65 | **47.4%** | 45.7% | 41.9% | 45.7% | 40.5% | 27.7% | 26.7% | 27.1% |
| Astex reverse | 53 | **53.9%** | 51.8% | 45.7% | 49.1% | 44.1% | 34.5% | 28.1% | 32.3% |
| Wierbowski | 27 | **36.8%** | 31.7% | 24.0% | 30.5% | 30.5% | 22.5% | 17.1% | 19.7% |
| Tide | 33 | **45.5%** | **45.5%** | 33.3% | 36.4% | 36.4% | 33.3% | 36.4% | 30.3% |
| PoseBusters v2 | 293 | **84.5%** | 78.8% | 72.5% | 63.9% | 63.9% | 50.8% | 50.8% | 46.5% |
| PoseX-SD | 313 | **68.5%** | 65.4% | 53.6% | 46.8% | 41.7% | 35.8% | 32.2% | 32.2% |

Saros had the highest group mean on six panels and tied Truss on Tide. The weighting makes a difference on PoseX-CD human. Saros recovered two fewer cases overall than Truss, yet its mean across 38 groups was 4.4 points higher. The paired interval for that difference includes zero. Compared with GNINA default, Saros gained 9.4 points across groups (95% interval +1.8 to +17.2).

## Mean wall seconds per invocation

| Panel | Timed | Saros | Truss | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PoseX-CD human | 463 | 20.59 | 4.62 | 1.79 | 47.47 | 31.27 | 35.88 | 39.91 | 19.14 |
| Astex Non-native | 1,112 | 21.42 | 5.02 | 1.83 | 51.50 | 34.95 | 41.63 | 51.12 | 22.89 |
| Astex reverse | 488 | 22.49 | 5.37 | 1.88 | 62.90 | 47.60 | 55.79 | 73.37 | 20.58 |
| Wierbowski | 178 | 21.08 | 5.15 | 1.86 | 63.17 | 48.82 | 59.73 | 71.35 | 21.93 |
| Tide | 33 | 21.39 | 4.86 | 1.81 | 54.08 | 38.44 | 45.70 | 51.88 | 23.19 |
| PoseBusters v2 | 307 | 23.00 | 5.25 | 1.89 | 55.59 | 39.74 | 44.79 | 58.92 | 23.93 |
| PoseX-SD | 352 | 19.20 | 4.54 | 1.71 | 48.90 | 32.40 | 34.30 | 45.85 | 18.15 |

Only cases with a recorded time for every method enter this table. Timing covers startup, preparation inside the command, search, scoring and writing the output. It excludes common input staging, separate format conversion and scoring by the evaluator. Each program had a 300-second time limit per case.

Saros ran on an AMD EPYC 7702P, Truss on an AMD EPYC 9655P and Jade on an EPYC 9754, each running up to twelve single-threaded commands at once. The [other CPU runs](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/results/TIMING.md) used 32 pinned logical CPUs on 16 EPYC 9575F cores. Differences in processor and concurrent load limit comparisons of speed. See the [matched Saros and Truss timings](../README.md#how-much-extra-cpu-time-did-saros-use) for an estimate of the extra cost on the same hardware.

## Where did the box come from?

The [benchmark protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/protocol.md) distinguishes three sources of site information.

* **A different ligand.** In PoseX-CD, Wierbowski, Tide, Astex reverse and 877 Astex Non-native cases, the box extends 4 Å past that ligand on each side along each axis. Each side measures at least 20 Å.
* **Matched residues.** For 235 apo Astex cases, the center of a 24 Å cube comes from matched residues. The native ligand helped identify those residues before alignment.
* **The query position.** In PoseX-SD and PoseBusters v2, the experimental query position supplies the center of a 24 Å cube. These redocking controls give the engine more precise site information.

### Which results did we reuse?

We ran Saros on the same 2,934 inputs used for [Truss](../../keystone/external/README.md) and [Jade](../../rapids/EXTERNAL.md). We matched all three sets of predictions and the archived CPU controls by case, then checked every control count against the stored results. [Input checks and scoring](report.py) · [Bootstrap calculation](stats.py) · [Prediction builds](../evidence/hosts.json)

The fit excludes all seven historical panels. Earlier projects used these benchmarks during development. We excluded all 678 later additions because 33 entered Headwaters training.

## Detailed results

“Within 2 Å” measures geometry alone. The two “Valid” columns require all physical checks. A pose that fails a physical check counts as a miss. The failure column counts preparation, execution and evaluation errors.

Saros, Truss and Jade failed to return a pose on the same five inputs, three on PoseBusters v2 and two on PoseX-SD. All five count as misses. At the stricter 1 Å threshold on PoseX-SD, Saros recovered 165 cases, Truss 154 and GNINA default 82.

### PoseX-CD human · 463 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Case rate, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saros | 225 | 224 | 92 | 0 | 35.1% to 63.6% | 20.59 | 19.46 |
| Truss | 228 | 226 | 96 | 0 | 35.9% to 63.0% | 4.62 | 4.28 |
| Jade | 191 | 191 | 61 | 0 | 29.1% to 55.2% | 1.79 | 1.67 |
| GNINA default | 212 | 200 | 64 | 0 | 33.1% to 54.5% | 47.47 | 43.21 |
| GNINA fast | 201 | 192 | 63 | 0 | 31.4% to 53.4% | 31.27 | 27.27 |
| smina | 130 | 125 | 47 | 2 | 17.0% to 39.7% | 35.88 | 28.18 |
| AutoDock Vina | 140 | 134 | 55 | 2 | 17.9% to 42.4% | 39.91 | 28.02 |
| QuickVina 2 | 133 | 126 | 48 | 26 | 16.0% to 40.6% | 19.14 | 17.05 |

### Astex Non-native · 1,112 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Case rate, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saros | 415 | 399 | 164 | 0 | 21.2% to 52.5% | 21.42 | 20.95 |
| Truss | 391 | 374 | 141 | 0 | 19.9% to 48.9% | 5.02 | 4.63 |
| Jade | 325 | 322 | 94 | 0 | 17.5% to 43.6% | 1.83 | 1.82 |
| GNINA default | 373 | 345 | 112 | 0 | 20.3% to 43.8% | 51.50 | 46.22 |
| GNINA fast | 325 | 299 | 111 | 0 | 17.4% to 39.1% | 34.95 | 29.62 |
| smina | 188 | 187 | 55 | 0 | 9.9% to 25.4% | 41.63 | 31.21 |
| AutoDock Vina | 179 | 172 | 50 | 1 | 10.0% to 23.0% | 51.12 | 28.25 |
| QuickVina 2 | 184 | 178 | 55 | 7 | 10.5% to 23.5% | 22.89 | 19.18 |

### Astex reverse · 488 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Case rate, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saros | 204 | 203 | 77 | 0 | 35.0% to 50.7% | 22.49 | 20.28 |
| Truss | 191 | 191 | 72 | 0 | 33.4% to 47.0% | 5.37 | 4.48 |
| Jade | 169 | 165 | 51 | 0 | 28.2% to 41.7% | 1.88 | 1.77 |
| GNINA default | 214 | 199 | 56 | 12 | 35.2% to 49.0% | 62.90 | 41.90 |
| GNINA fast | 180 | 164 | 49 | 11 | 28.5% to 41.4% | 47.60 | 26.05 |
| smina | 112 | 107 | 39 | 17 | 16.3% to 30.7% | 55.79 | 27.27 |
| AutoDock Vina | 111 | 104 | 37 | 49 | 15.8% to 28.9% | 73.37 | 29.39 |
| QuickVina 2 | 109 | 104 | 39 | 35 | 15.2% to 30.2% | 20.58 | 17.30 |

### Wierbowski · 178 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Case rate, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saros | 49 | 49 | 12 | 0 | 15.0% to 41.4% | 21.08 | 18.77 |
| Truss | 46 | 45 | 7 | 0 | 13.6% to 37.7% | 5.15 | 4.37 |
| Jade | 42 | 42 | 5 | 0 | 12.3% to 35.0% | 1.86 | 1.72 |
| GNINA default | 45 | 44 | 5 | 2 | 12.7% to 38.1% | 63.17 | 39.57 |
| GNINA fast | 43 | 42 | 4 | 2 | 13.3% to 34.7% | 48.82 | 24.74 |
| smina | 33 | 33 | 5 | 9 | 9.0% to 28.8% | 59.73 | 24.80 |
| AutoDock Vina | 29 | 24 | 4 | 20 | 7.1% to 20.2% | 71.35 | 24.47 |
| QuickVina 2 | 30 | 24 | 4 | 7 | 7.4% to 20.6% | 21.93 | 15.15 |

### Tide · 33 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Case rate, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saros | 15 | 15 | 8 | 0 | 30.3% to 63.6% | 21.39 | 19.95 |
| Truss | 15 | 15 | 6 | 0 | 27.3% to 63.6% | 4.86 | 4.22 |
| Jade | 11 | 11 | 4 | 0 | 18.2% to 48.5% | 1.81 | 1.67 |
| GNINA default | 12 | 12 | 5 | 0 | 21.2% to 51.5% | 54.08 | 49.93 |
| GNINA fast | 12 | 12 | 5 | 0 | 21.2% to 51.5% | 38.44 | 33.78 |
| smina | 11 | 11 | 4 | 0 | 18.2% to 48.5% | 45.70 | 36.82 |
| AutoDock Vina | 12 | 12 | 5 | 0 | 21.2% to 51.5% | 51.88 | 32.63 |
| QuickVina 2 | 10 | 10 | 5 | 1 | 15.2% to 45.5% | 23.19 | 20.49 |

### PoseBusters v2 · 308 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Case rate, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saros | 264 | 262 | 173 | 3 | 80.9% to 88.9% | 23.00 | 20.90 |
| Truss | 246 | 246 | 163 | 3 | 75.2% to 84.3% | 5.25 | 4.47 |
| Jade | 226 | 225 | 113 | 3 | 67.9% to 77.9% | 1.89 | 1.77 |
| GNINA default | 205 | 199 | 101 | 3 | 59.0% to 69.9% | 55.59 | 43.26 |
| GNINA fast | 205 | 199 | 97 | 3 | 59.1% to 69.8% | 39.74 | 28.63 |
| smina | 160 | 158 | 90 | 11 | 45.5% to 57.0% | 44.79 | 26.98 |
| AutoDock Vina | 162 | 159 | 91 | 18 | 46.0% to 57.2% | 58.92 | 30.38 |
| QuickVina 2 | 148 | 144 | 84 | 15 | 41.0% to 52.4% | 23.93 | 17.51 |

### PoseX-SD · 352 cases

| CPU method | Within 2 Å | Valid ≤2 Å | Valid ≤1 Å | Failures | Case rate, 95% interval | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saros | 245 | 242 | 165 | 2 | 63.7% to 73.6% | 19.20 | 16.44 |
| Truss | 241 | 231 | 154 | 2 | 60.6% to 70.6% | 4.54 | 3.47 |
| Jade | 200 | 192 | 100 | 2 | 49.3% to 59.8% | 1.71 | 1.52 |
| GNINA default | 176 | 169 | 82 | 2 | 42.5% to 53.4% | 48.90 | 34.25 |
| GNINA fast | 161 | 152 | 77 | 2 | 37.9% to 48.4% | 32.40 | 17.86 |
| smina | 139 | 134 | 62 | 15 | 32.9% to 43.2% | 34.30 | 15.04 |
| AutoDock Vina | 128 | 121 | 62 | 21 | 29.2% to 39.4% | 45.85 | 15.25 |
| QuickVina 2 | 129 | 123 | 60 | 18 | 29.7% to 40.2% | 18.15 | 11.46 |
