# Trim CPU results

[Protocol and reproduction](README.md) · [CSV with all settings and subsets](comparison.csv) · [Per-case evidence](evidence/manifest.json) · [Independent CPU results](https://github.com/slavanaprienko/docking-benchmarks)

On 2,229 cross-docks with the same search boxes, **Trim Deep recovered 1,098 valid first poses (49.3%) with the reference ligand and 857 (38.4%) with the box alone**. That’s 241 additional recoveries.

Across all 2,772 cases, box-only Trim Deep recovered **39.2%** in **3.44 seconds** per case on average. GNINA default recovered 38.3% in 52.78 seconds.

## Default profiles and other engines

Every workflow starts with the same receptor, starting query conformer and pocket definition for a case. Box-only commands receive the center and edge lengths. Reference-guided commands also use the co-crystallized reference ligand where available. On the 543 cases without one, both modes use the box alone.

| CPU engine | Pocket input | Valid top-1 (2,772) | Mean s | Median s | P95 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trim Deep | Reference | **1,329 (47.9%)** | 4.67 | 3.84 | 9.70 |
| Trim Cruise | Reference | 1,237 (44.6%) | 2.10 | 2.02 | 2.86 |
| Trim Scout | Reference | 1,105 (39.9%) | 1.80 | 1.72 | 2.46 |
| Trim Deep | Box only | 1,088 (39.2%) | 3.44 | 3.38 | 4.78 |
| GNINA default | Box only | 1,063 (38.3%) | 52.78 | 45.41 | 108.94 |
| Trim Cruise | Box only | 1,060 (38.2%) | 2.10 | 2.02 | 2.89 |
| GNINA fast | Box only | 976 (35.2%) | 36.63 | 29.05 | 90.93 |
| Trim Scout | Box only | 901 (32.5%) | 1.72 | 1.65 | 2.38 |
| Trim Sprint | Reference | 774 (27.9%) | 1.24 | 1.18 | 1.69 |
| smina | Box only | 675 (24.4%) | 43.26 | 30.58 | 134.74 |
| AutoDock Vina | Box only | 665 (24.0%) | 53.18 | 29.40 | 210.01 |
| QuickVina 2 | Box only | 644 (23.2%) | 22.13 | 18.91 | 55.43 |
| Trim Sprint | Box only | 439 (15.8%) | **1.21** | 1.15 | 1.68 |

We requested up to nine poses and scored the first. A hit requires symmetry-aware heavy-atom RMSD ≤2 Å and all 20 PoseBusters checks on that same pose, before any separate relaxation. Every failure counts as a miss.

Accuracy covers 2,772 cases. Time statistics cover the same 2,766 launches per setting, including timeouts. Six inputs failed preparation for at least one program before timing began. Each command used one pinned logical CPU and included startup, in-command preparation, search, ranking and file output. External file conversion and scoring were outside the clock.

Trim ran on an AMD EPYC 9654 96-Core Processor with 16 concurrent single-threaded workers. The external timings come from a separate run on an AMD EPYC 9575F with 32 workers. These measurements describe the tested machines. Load and CPU scheduling can change absolute times.

## Valid first poses by benchmark

The best count for each benchmark among the defaults and the external engines appears in bold. PoseX-CD, Wierbowski and Tide each combine the original cases and the additions.

| CPU engine | Pocket input | Astex (1,112) | PoseX-CD (926) | PoseBusters (308) | Wierbowski (356) | Tide (70) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trim Deep | Reference | **451** | **549** | 182 | **111** | **36** |
| Trim Cruise | Reference | 399 | 500 | 193 | 110 | 35 |
| Trim Scout | Reference | 360 | 446 | 174 | 92 | 33 |
| Trim Deep | Box only | 349 | 427 | 182 | 94 | **36** |
| GNINA default | Box only | 345 | 392 | **199** | 96 | 31 |
| Trim Cruise | Box only | 346 | 402 | 193 | 89 | 30 |
| GNINA fast | Box only | 299 | 359 | **199** | 89 | 30 |
| Trim Scout | Box only | 300 | 328 | 174 | 75 | 24 |
| Trim Sprint | Reference | 248 | 326 | 104 | 68 | 28 |
| smina | Box only | 187 | 244 | 158 | 59 | 27 |
| AutoDock Vina | Box only | 172 | 258 | 159 | 52 | 24 |
| QuickVina 2 | Box only | 178 | 246 | 144 | 52 | 24 |
| Trim Sprint | Box only | 160 | 132 | 104 | 36 | 7 |

## Effect of the reference ligand

These 2,229 cross-docks each have a different ligand bound to the receptor. Both runs use identical boxes. Gained means only the guided command succeeded. Lost means only the box-only command succeeded. Changes and intervals are in percentage points (pp).

| Trim profile | Box only | Reference | Gained | Lost | Change (pp) | 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trim Deep | 857 (38.4%) | 1,098 (49.3%) | 357 | 116 | +10.8 | +6.3 to +15.4 |
| Trim Cruise | 814 (36.5%) | 991 (44.5%) | 320 | 143 | +7.9 | +4.0 to +12.2 |
| Trim Scout | 691 (31.0%) | 895 (40.2%) | 333 | 129 | +9.2 | +5.6 to +13.3 |
| Trim Sprint | 311 (14.0%) | 646 (29.0%) | 383 | 48 | +15.0 | +11.7 to +19.2 |

![Valid first-pose recovery by profile on the paired cross-docks](reference.svg)

## Paired comparisons

These differences include all 2,772 cases. Gained and lost count cases where exactly one command succeeded, from Trim’s perspective. The intervals in both tables resample whole receptor groups within each benchmark 10,000 times with seed 17, preserving the benchmark weights. An interval spanning zero is consistent with no difference. We used these panels during development, so the intervals are descriptive.

| Trim Deep input | Compared with | Gained | Lost | Change (pp) | 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | GNINA default | 530 | 264 | +9.6 | +5.4 to +13.8 |
| Reference | GNINA fast | 571 | 218 | +12.7 | +8.4 to +17.3 |
| Reference | AutoDock Vina | 794 | 130 | +24.0 | +18.9 to +29.5 |
| Reference | QuickVina 2 | 808 | 123 | +24.7 | +19.8 to +30.1 |
| Reference | smina | 785 | 131 | +23.6 | +18.9 to +28.9 |
| Box only | GNINA default | 356 | 331 | +0.9 | -2.4 to +4.3 |
| Box only | GNINA fast | 384 | 272 | +4.0 | +0.9 to +7.2 |
| Box only | AutoDock Vina | 578 | 155 | +15.3 | +11.0 to +20.3 |
| Box only | QuickVina 2 | 598 | 154 | +16.0 | +11.7 to +21.1 |
| Box only | smina | 574 | 161 | +14.9 | +11.1 to +19.4 |

## Search budgets

The fraction sets the initial native search effort. Startup, preparation and ranking have separate costs. A setting lies on the observed frontier when no other measured Trim setting in that mode is as fast and as accurate with a strict improvement in either measure. Use `./bin/docking profiles --frontier` to see those settings or `--max-mean 3` to filter by mean time.

### Box only

| Trim profile | Budget | Valid top-1 | Within 2 Å | Errors | Mean s | Median s | P95 s | Frontier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sprint | 1/32 | 439 (15.8%) | 452 | 0 | 1.212 | 1.153 | 1.676 | Yes |
| Sprint | 1/16 | 522 (18.8%) | 533 | 0 | 1.217 | 1.164 | 1.638 | Yes |
| Sprint | 1/8 | 602 (21.7%) | 615 | 0 | 1.256 | 1.205 | 1.674 | Yes |
| Sprint | 1/4 | 628 (22.7%) | 645 | 0 | 1.350 | 1.299 | 1.798 | Yes |
| Scout | 1/16 | 820 (29.6%) | 842 | 0 | 1.613 | 1.537 | 2.266 | Yes |
| Scout | 1/8 | 901 (32.5%) | 930 | 0 | 1.720 | 1.645 | 2.382 | Yes |
| Cruise | 1/16 | 902 (32.5%) | 933 | 0 | 1.771 | 1.692 | 2.481 | Yes |
| Cruise | 1/8 | 975 (35.2%) | 1,004 | 0 | 1.874 | 1.793 | 2.596 | Yes |
| Scout | 1/4 | 986 (35.6%) | 1,019 | 0 | 1.941 | 1.867 | 2.643 | Yes |
| Cruise | 1/4 | 1,060 (38.2%) | 1,090 | 0 | 2.095 | 2.023 | 2.885 | Yes |
| Deep | 1/2 | 1,074 (38.7%) | 1,105 | 0 | 2.534 | 2.454 | 3.446 | Yes |
| Deep | full | 1,088 (39.2%) | 1,120 | 0 | 3.444 | 3.381 | 4.778 | Yes |

### Reference ligand when available

| Trim profile | Budget | Valid top-1 | Within 2 Å | Errors | Mean s | Median s | P95 s | Frontier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sprint | 1/32 | 774 (27.9%) | 790 | 0 | 1.238 | 1.180 | 1.693 | Yes |
| Sprint | 1/16 | 891 (32.1%) | 911 | 0 | 1.261 | 1.210 | 1.709 | Yes |
| Sprint | 1/8 | 995 (35.9%) | 1,010 | 0 | 1.331 | 1.281 | 1.771 | Yes |
| Sprint | 1/4 | 1,029 (37.1%) | 1,056 | 0 | 1.474 | 1.421 | 1.975 | Yes |
| Sprint | 1/2 | 1,051 (37.9%) | 1,074 | 0 | 1.772 | 1.718 | 2.419 | Yes |
| Scout | 1/8 | 1,105 (39.9%) | 1,139 | 0 | 1.797 | 1.721 | 2.462 | Yes |
| Cruise | 1/8 | 1,176 (42.4%) | 1,214 | 0 | 1.896 | 1.822 | 2.604 | Yes |
| Cruise | 1/4 | 1,237 (44.6%) | 1,271 | 0 | 2.098 | 2.021 | 2.856 | Yes |
| Cruise | 1/2 | 1,233 (44.5%) | 1,272 | 0 | 2.453 | 2.366 | 3.356 | No |
| Deep | 1/4 | 1,291 (46.6%) | 1,320 | 0 | 3.539 | 2.692 | 8.042 | Yes |
| Deep | 1/2 | 1,310 (47.3%) | 1,345 | 0 | 3.900 | 3.060 | 8.592 | Yes |
| Deep | full | 1,329 (47.9%) | 1,371 | 0 | 4.670 | 3.842 | 9.703 | Yes |

### External CPU engines

| CPU engine | Valid top-1 | Within 2 Å | Errors | Mean s | Median s | P95 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNINA default | 1,063 (38.3%) | 1,131 | 5 | 52.783 | 45.409 | 108.945 |
| GNINA fast | 976 (35.2%) | 1,035 | 5 | 36.625 | 29.050 | 90.933 |
| smina | 675 (24.4%) | 690 | 24 | 43.256 | 30.575 | 134.741 |
| AutoDock Vina | 665 (24.0%) | 691 | 60 | 53.179 | 29.404 | 210.010 |
| QuickVina 2 | 644 (23.2%) | 674 | 77 | 22.128 | 18.905 | 55.432 |

## Original and added cases

All values are valid first-pose counts. Original and added cases partition the full dataset. The apo subset is part of cross-docking. The filtered subset keeps one case per current input, omitting eight retired structures and five repeated inputs. The headline includes all 13.

| CPU engine | Pocket input | Original (2,094) | Added (678) | Cross-docks (2,464) | Apo (235) | Redocks (308) | Filtered (2,759) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trim Deep | Reference | 945 | 384 | 1,147 | 49 | 182 | 1,321 |
| Trim Cruise | Reference | 891 | 346 | 1,044 | 53 | 193 | 1,231 |
| Trim Scout | Reference | 793 | 312 | 931 | 36 | 174 | 1,099 |
| Trim Deep | Box only | 818 | 270 | 906 | 49 | 182 | 1,081 |
| GNINA default | Box only | 800 | 263 | 864 | 48 | 199 | 1,056 |
| Trim Cruise | Box only | 808 | 252 | 867 | 53 | 193 | 1,053 |
| GNINA fast | Box only | 744 | 232 | 777 | 36 | 199 | 970 |
| Trim Scout | Box only | 709 | 192 | 727 | 36 | 174 | 897 |
| Trim Sprint | Reference | 550 | 224 | 670 | 24 | 104 | 768 |
| smina | Box only | 514 | 161 | 517 | 13 | 158 | 669 |
| AutoDock Vina | Box only | 501 | 164 | 506 | 13 | 159 | 661 |
| QuickVina 2 | Box only | 482 | 162 | 500 | 12 | 144 | 638 |
| Trim Sprint | Box only | 352 | 87 | 335 | 24 | 104 | 438 |

Use `./bin/docking profiles --all --panel added` to restrict both recovery and timings to the additions. The [CSV](comparison.csv) also separates the individual panels, flexible queries and the human and nonhuman PoseX-CD additions.
