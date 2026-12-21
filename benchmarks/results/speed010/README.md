# CPU docking on human Astex structures

We tested how quickly three engines can redock one ligand into its own receptor on an Apple M2. Each call used one CPU thread, seed 1, a 20 Å cube centered on the known site and up to nine poses. We used the native standard binary from the Fixed Dock 0.10.0 Apple Silicon release. AutoDock Vina 1.2.7 and QuickVina 2.1 both used exhaustiveness 1.

| Apple M2 · one thread | Total time · 39 cases | Median per case | First pose <2 Å | Any of nine <2 Å |
|---|---:|---:|---:|---:|
| **Fixed Dock 0.10.0 · standard** | **2.16 s** | **0.054 s** | 16/41 | **30/41** |
| QuickVina 2.1 | 69.13 s | 1.785 s | 16/41 | 18/41 |
| AutoDock Vina 1.2.7 | 108.58 s | 2.445 s | **20/41** | 23/41 |

Times cover the 39 cases all three engines completed. Accuracy includes all 41 cases. QuickVina rejected the CG0 atom type in 1MZC and 1U4D, which count as misses. Across those 39 cases Vina took 50.31 times as long as Fixed Dock and QuickVina took 32.03 times as long. The ratios use unrounded sums.

## What the clock includes

Each measurement covers a fresh process from launch through output and exit. Fixed Dock read mmCIF and CCD files. Vina and QuickVina shared previously prepared Meeko PDBQT files. Input preparation outside the programs and RMSD scoring were excluded. Formats and initial coordinates can differ. The programs ran sequentially in randomized order within each case (Python random seed 410). The machine also handled other work during part of the run. Each combination ran once. These times describe the tested settings on this machine.

## What counts as a hit

The [Astex harness](../../astex.py) provided the structures and site centers. Of 44 human receptor cases, 41 had stored PDBQT inputs. We excluded 1S19, 1OYT and 1V4S before timing. We used RDKit CalcRMS on heavy atoms in the receptor frame with symmetry matching and conjugated terminal group equivalence. A hit requires RMSD below 2 Å. This measures geometry alone. The [PoseX comparison](../precision09/README.md#comparison-with-other-engines) uses a different search mode, different receptors and additional physical checks.

Run `python3 benchmarks/results/speed010/check.py` from the repository root to recompute both full-panel and common-case counts, total elapsed time ratios and medians. Each [CSV row](astex.csv) records one invocation, elapsed seconds and RMSDs in output rank order. Failed calls have no RMSDs.
