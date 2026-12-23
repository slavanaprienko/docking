# Docking release notes

## Docking 0.13.0

Trim recovered 343 valid first poses on 1,112 Astex Non-native cross-docks, against 342 for GNINA default and 164 for Vina. Mean single-threaded wall time was 2.88 s per ligand, compared with 113.65 s and 88.48 s. Separate occupied and apo results, all failures, and common-success timing are included.

The release adds the full Astex Non-native, PoseBusters v2, Wierbowski generalization and Tide 2026 CPU comparisons. Both CPU GNINA runs on PoseX-CD Human 463 are complete. Trim full Rosette and GNINA default recover 200/463 valid first poses. GNINA fast recovers 192/463. [Benchmark tables](../README.md#cpu-benchmarks) · [Methods and case evidence](../benchmarks/cpu/README.md).

The benchmarked numerical workflow is Trim 0.12.0. This release also names the Python package `docking`, uses `./bin/docking cpu` and `./bin/docking gpu` for the source workflows, and supplies native binaries and agent skills under the Docking name. [Install and run](installation.md).

## Docking 0.12.0

Trim with Rosette recovered **200 of 463 valid first poses on a CPU**, matching the GNINA count on PoseX-CD Human 463 — Independent Pocket. The matched Trim control recovered 159. A different bound molecule defined each site. The query’s crystal coordinates were reserved for evaluation. We used this panel during development.

| Trim workflow | Valid first poses | Seconds per ligand |
|---|---:|---:|
| Rosette full | 200/463 (43.2%) | 0.302 |
| Rosette half | 195/463 (42.1%) | 0.231 |
| Rosette quarter | 178/463 (38.4%) | 0.213 |
| 0.11.0 local control | 159/463 (34.3%) | 0.407 |

Accuracy covers all 463 cases before separate relaxation. Timings cover 42 ligands in six libraries on an Apple M2 with two threads. The Rosette runs used pipelining. [Check the measurements and limitations](https://github.com/slavanaprienko/docking/tree/v0.12.0/benchmarks/independent/trim).

Add `--rosette` with `--site` or `--cocrystal-instance` to compare the chemical environments around reference and query atoms. For libraries, try `--search-budget half --pipeline --threads 2`. Full search remains the default. Without a positioned reference, Trim still accepts a box.

The source archive contains Python workflows, trained models and examples. The optional native package targets Apple Silicon on macOS 14 or later. [Installation instructions](https://github.com/slavanaprienko/docking/blob/v0.12.0/docs/installation.md) cover both downloads.

AI coding agents created this research artifact autonomously. The author provides no support or maintenance.

## Docking 0.11.0

Start with [the source checkout](../README.md) for both engines. Use `./bin/docking cpu` for Trim or `./bin/docking gpu` for Mooring. Both accept a receptor and a different molecule that marks the binding site. Trim also accepts an explicit search box.

- **Trim** brings the CPU precision workflow under the shared command.
- **Mooring** combines flexible CUDA search, three learned pose scores, and agreement with the shape and protein contacts of the site molecule.
- **Lodestar** adds optional shared-scaffold reranking with `./bin/docking gpu --lodestar`.
- **Independent Pocket** compares first poses as returned by each engine, before any separate relaxation. [The protocol](../benchmarks/independent/README.md) explains which inputs each engine sees and how failures count.
