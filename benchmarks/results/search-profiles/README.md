# Search sensitivity to pocket location

The best top-nine result depended on the pocket center. With the crystal center, splitting 96 starts into 72 broad placements and 24 center rotations with diverse conformers recovered **80/90** versus **71/90** for the default. After moving the center 3 Å, both recovered **61/90**. Allowing each rotation to translate before selection recovered **65/90** at that offset. This last change gained hits on five complexes and lost hits on two compared with the default, counting the net change over three seeds per complex.

Each cell reports rank-one / top-nine hits out of 90 runs. The [per-run indicators](hits.csv) cover two previously studied 15-complex human PoseBusters v2 panels, each run with seeds 1, 2 and 3. These are 30 complexes, not 90 independent examples. The profiles were explored on these panels. Small differences may reflect sampling noise.

| Profile | Crystal center | 3 Å offset |
| --- | ---: | ---: |
| base | 46 / 71 | 37 / 61 |
| split | 54 / 77 | 38 / 62 |
| diverse | 57 / 77 | 40 / 61 |
| balanced | 57 / 80 | 36 / 61 |
| relax | 54 / 78 | 42 / 65 |
| weights_only | 47 / 71 | 38 / 62 |
| weighted | 59 / 79 | 44 / 60 |
| staged | 55 / 77 | 44 / 63 |

The first panel's displaced top-nine count rose from 31 to 33 with relaxation and the second panel's rose from 30 to 32. With crystal centers, the first panel fell from 40 to 39 and the second rose from 31 to 39. We kept the default unchanged.

## Protocol

The native engine redocks the CCD ideal geometry in a 20 Å cube using four threads. The crystal center is the deposited ligand heavy-atom centroid. Each offset uses a fixed random direction per entry and seed shared by all profiles. A hit requires symmetry-aware heavy-atom RMSD strictly below 2 Å in the receptor frame. We did not assess physical validity, predicted sites, cross-docking, or active enrichment in this experiment.

- `base` uses 96 ordinary starts. `split` uses 72 ordinary starts and up to 24 box restarts. `diverse` uses the base budget with diverse conformers. `balanced` combines split and diverse.
- `relax` adds `--relax-box` to balanced. Before selecting restarts, the engine tries translations of 1.4, 1.0 and 0.6 Å down the softened grid energy gradient. Each rotation retains its lowest scoring position, including the initial one. This adds grid sampling work and leaves the final scoring function unchanged.
- `weights_only` and `weighted` apply the bundled CASF two-range coefficients to base and balanced respectively. `staged` adds short probes and selective refinement to weighted. The profiles differ in compute cost.

## Reproduce

From the source root after installation, run the bundled first panel with the following command.

```sh
build/.venv/bin/python benchmarks/search_profiles.py > build/search-profiles.csv
```

To include the second panel, append `--second-data DIRECTORY` before the redirect. Populate that directory with RCSB files under `structures/ENTRY.cif` and `components/COMPONENT.cif` using the [second manifest](../../datasets/posebusters-v2-second.json). The runner checks both panels' input hashes and stops on changed deposits. Use `--profiles base balanced relax` for the shorter comparison. Compare CSV rows by panel, entry, seed, offset and profile irrespective of order.
