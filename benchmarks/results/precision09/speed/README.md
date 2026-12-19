# CPU time and pose reproducibility

The portable 0.9 precision command docked 24 molecules in **57 seconds** in eight three-ligand batches, using four threads on an Apple M2. One command per molecule took **76 seconds** on the same inputs. The final poses matched.

We ran two timing studies. The first measures how much the improved ranking costs. The second measures the speed of the implementation while holding the ranking procedure fixed. Both used the portable Apple Silicon builds on a shared machine with eight CPU cores. Other jobs ran during the measurements. Compare paired results within each study. Absolute timings can change with system load and ligand size.

## How much does precision cost?

Each cell reports total elapsed seconds and total CPU seconds for 24 molecules in one round. All 128 invocations completed without fallback. Both choices run in the 0.9 executable and Python package. `precision` is the default. `both` runs the earlier atom score followed by rigid adjustment.

| Commands for 24 molecules | Threads | Precision elapsed / CPU | Both elapsed / CPU |
| --- | ---: | ---: | ---: |
| 24 singles | 1 | 120.16 / 67.65 | 113.23 / 62.28 |
| 8 batches | 1 | 79.51 / 41.49 | 63.01 / 36.40 |
| 24 singles | 4 | 75.75 / 69.08 | 69.61 / 64.52 |
| 8 batches | 4 | 57.27 / 43.71 | 43.44 / 38.10 |

For each method, we compared the baseline, selected and adjusted poses with the single-molecule, one-thread results. The SDF files and normalized mmCIF data matched for every query in all four configurations. An untimed check verified that the prepared CCD files differed only in the block label assigned by input position. The two ranking methods can choose different poses.

[Command timings](precision-timing.csv) · [Measurement details and equivalence checks](precision-timing-summary.json)

## What changed at fixed accuracy?

We ran `--method both` in the two releases on identical inputs, in two rounds with reversed execution order. Every one of the 128 pairs matched, including the prepared molecules, output poses, scores, ranks and status records. The comparison normalized invocation paths and verified the native executable and library digests separately.

| Workload | Threads | Pairs | 0.8 elapsed (s) | 0.9 elapsed (s) | Speedup (95% interval) | CPU time ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 1 | 48 | 260.65 | 153.28 | 1.70× (1.60–1.80) | 1.69× |
| Single | 4 | 48 | 241.16 | 126.56 | 1.91× (1.74–2.06) | 1.66× |
| Three molecules | 1 | 16 | 246.32 | 93.74 | 2.63× (2.49–2.79) | 2.41× |
| Three molecules | 4 | 16 | 207.23 | 67.51 | 3.07× (2.91–3.28) | 2.28× |

Ratios divide total 0.8 time by total 0.9 time. Intervals use 10,000 paired resamples of the eight receptor groups, with seed 6206. They describe variation across pockets in this sample. They do not capture all sources of host variability.

The 0.9 implementation reuses a prepared receptor during a batch and moves repeated scoring work into native code. In a separate check on 455 archived human cross-docking candidate pools, the portable four-thread implementation reproduced the previous procedure's selection scores, full ordering, chosen indices, input energies and coordinates exactly. We also compared native search archives byte for byte on 120 planned inputs. Both the portable and host-tuned builds matched 0.8 on all 115 supported inputs. The same five CCD component types were excluded before search in every build.

[Paired commands](paired-cli.csv) · [Intervals and order effects](paired-summary.json) · [Search archive checks](archive-parity.csv) · [Native build hashes](archive-parity-summary.json)

## Scope and verification

We selected eight known pockets on different human proteins, each with three distinct ligands. Selection favored balance across heavy-atom count ranges of 2–20, 21–32 and at least 33. Both timing studies used ideal ligand geometry, a 20 Å cube, seed 1, up to nine poses, single-threaded BLAS and one fresh CLI process per invocation. No additional co-crystals were supplied. Pocket calibration time is outside these measurements.

The clocks ran from process launch through exit, including in-command input preparation, native search, ranking, rigid adjustment and output. CPU time sums user and system time for the command and completed children. The tables exclude the common external step of staging the benchmark inputs. The paired summary reports the effect of adding that time equally to both methods.

Run the following with Python 3.11 or later and NumPy to verify the tables, recompute the paired speedups and inspect the command totals.

```sh
python benchmarks/results/precision09/speed/check.py
```

An [earlier comparison against Vina](../../refinement08/timing/README.md) used different versions and a larger panel. It has no timing for the current precision method.
