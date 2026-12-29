# Jade release tables

These tables accompany [Jade 1.0.0](README.md) in [Docking 0.20.0](https://github.com/slavanaprienko/docking/releases/tag/v0.20.0). The first table reports valid first poses on [seven historical panels](EXTERNAL.md). The second gives each protein group equal weight on Headwaters validation. All methods use one CPU thread.

| Panel | Cases | Jade | GNINA default | Vina | QuickVina 2 | Jade mean s |
|---|---:|---:|---:|---:|---:|---:|
| PoseX-CD human | 463 | 41.3% | **43.2%** | 28.9% | 27.2% | 1.79 |
| Astex Non-native | 1,112 | 29.0% | **31.0%** | 15.5% | 16.0% | 1.83 |
| Astex reverse | 488 | 33.8% | **40.8%** | 21.3% | 21.3% | 1.88 |
| Wierbowski | 178 | 23.6% | **24.7%** | 13.5% | 13.5% | 1.86 |
| Tide | 33 | 33.3% | **36.4%** | **36.4%** | 30.3% | 1.81 |
| PoseBusters v2 | 308 | **73.1%** | 64.6% | 51.6% | 46.8% | 1.89 |
| PoseX-SD | 352 | **54.5%** | 48.0% | 34.4% | 34.9% | 1.71 |

| Headwaters cross-docking · 366 cases | Mean over 22 groups | Valid ≤2 Å | Valid ≤1 Å | Mean s |
|---|---:|---:|---:|---:|
| Jade | 62.3% | 221 (60.4%) | 94 | 1.24 |
| Canopy | 55.8% | 190 (51.9%) | 77 | 0.66 |
| Flint | 50.8% | 201 (54.9%) | 81 | 0.64 |
| Rill | 39.3% | 167 (45.6%) | 64 | 0.61 |
