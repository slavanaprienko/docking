# Truss release tables

[Truss 1.0.0](README.md) shipped in [Docking 0.21.0](https://github.com/slavanaprienko/docking/releases/tag/v0.21.0). These are the original release comparisons. A hit requires the first pose to pass all 20 physical checks and have symmetry-aware heavy-atom RMSD at most 2 Å. No separate relaxation was applied.

## Headwaters

One group contributed 424 of the 600 cross-docks. The group mean gives each protein group equal weight.

| Headwaters 1.0 test | Protein groups | Truss | Jade | Truss group mean (95% interval) | Jade group mean |
|---|---:|---:|---:|---:|---:|
| Cross-docking | 33 | **361/600** | 302/600 | **64.25%** (51.40–76.32%) | 57.26% |
| Redocking | 94 | **286/385** | 241/385 | **72.29%** (64.43–79.92%) | 63.76% |

## Seven CPU panels

The first five rows measure cross-docking. The last two measure redocking. These percentages count every case equally.

| Panel | Cases | Truss | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PoseX-CD human | 463 | **48.8%** | 41.3% | 43.2% | 41.5% | 27.0% | 28.9% | 27.2% |
| Astex Non-native | 1,112 | **33.6%** | 29.0% | 31.0% | 26.9% | 16.8% | 15.5% | 16.0% |
| Astex reverse | 488 | 39.1% | 33.8% | **40.8%** | 33.6% | 21.9% | 21.3% | 21.3% |
| Wierbowski | 178 | **25.3%** | 23.6% | 24.7% | 23.6% | 18.5% | 13.5% | 13.5% |
| Tide | 33 | **45.5%** | 33.3% | 36.4% | 36.4% | 33.3% | 36.4% | 30.3% |
| PoseBusters v2 | 308 | **79.9%** | 73.1% | 64.6% | 64.6% | 51.3% | 51.6% | 46.8% |
| PoseX-SD | 352 | **65.6%** | 54.5% | 48.0% | 43.2% | 38.1% | 34.4% | 34.9% |

[Counts, timings and paired intervals](external/README.md) · [Reproduction instructions](REPRODUCE.md) · [CSV](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-truss.csv)
