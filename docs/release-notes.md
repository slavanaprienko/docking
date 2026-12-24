# Docking release notes


## Docking 0.16.0

**Trim Deep recovered 1,317 of 2,772 valid first poses (47.5%) in an average of 3.00 seconds per case.** GNINA default recovered 1,063 (38.3%) in 52.78 seconds per case. Deep returned the same first pose as Trim 0.15 in every case and cut mean runtime by 43%.

| CPU engine | Valid top-1 (2,772) | Within 2 Å | Errors | Mean s | Median s | P95 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trim Deep full | **1,317 (47.5%)** | 1,345 | 0 | 3.00 | 2.52 | 6.08 |
| Trim 0.15 | **1,317 (47.5%)** | 1,345 | 0 | 5.25 | 4.78 | 8.39 |
| Trim Cruise 1/4 | 1,211 (43.7%) | 1,250 | 0 | 1.38 | 1.37 | 1.87 |
| Trim Scout 1/8 | 1,075 (38.8%) | 1,105 | 0 | 1.20 | 1.17 | 1.67 |
| GNINA default | 1,063 (38.3%) | 1,131 | 5 | 52.78 | 45.41 | 108.94 |
| GNINA fast | 976 (35.2%) | 1,035 | 5 | 36.63 | 29.05 | 90.93 |
| Trim Sprint 1/32 | 763 (27.5%) | 777 | 0 | **0.82** | 0.82 | 1.12 |
| smina | 675 (24.4%) | 690 | 24 | 43.26 | 30.58 | 134.74 |
| AutoDock Vina | 665 (24.0%) | 691 | 60 | 53.18 | 29.40 | 210.01 |
| QuickVina 2 | 644 (23.2%) | 674 | 77 | 22.13 | 18.91 | 55.43 |

The table uses physically valid first poses across 2,772 cases. A hit requires symmetry-aware heavy-atom RMSD ≤2 Å and all 20 PoseBusters checks on that pose before any additional relaxation. Errors count as misses. We requested up to nine poses from each program. Trim used builds tuned for the host. See the [Linux download check](../benchmarks/pareto/LINUX.md) for the portable binaries. Times cover full commands for the 2,766 cases where all programs launched, using one pinned CPU thread per case on the same EPYC 9575F host.

### Four CPU profiles

- **Deep** is the default. It uses the full native search, a three-model vote and additional conformers for eligible flexible ligands when a different bound molecule marks the pocket.
- **Cruise** uses the vote with a quarter of the native search budget.
- **Scout** uses learned interaction scores and coordinate shifts with 1/8 of the search budget.
- **Sprint** uses the archive ranking, guided by a pocket marker when available, with 1/32 of the search budget.

A search budget controls native search effort. Changing it leaves preparation and the choice of ranker in place. The [profile selector](command-reference.md#compare-cpu-profiles) reads the measured results and prints runnable options. Use `./bin/docking profiles --frontier` for the tradeoffs among all 24 current settings or `./bin/docking profiles --max-mean 3` for the best recovery rate within a three-second observed mean.

Use `--panel` with any view to compare the same subset for both accuracy and speed. For example, `./bin/docking profiles --frontier --panel flexible` shows the choices for 1,500 queries with at least four rotatable bonds and a pocket marker.

### What changed

Trim reads its packaged neural weights and trees with NumPy and SciPy. The models retain the learned parameters. The CPU installation no longer requires PyTorch or LightGBM. A library command reuses receptor work across queries that share the same pocket. See [fresh commands and library runs](../benchmarks/pareto/PROFILES.md) and [component tests](../benchmarks/pareto/COMPONENTS.md).

All four default budgets lie on the measured frontier. We chose Scout’s 1/8 budget after it recovered 117 more first poses than 1/16 for an extra 0.11 seconds per case. The earlier Linux build check and library study retain their explicit 1/16 Scout budget.

The [CPU comparison](../benchmarks/pareto/COMPARISON.md) includes the 24 combinations, five box-only controls, the 0.15 command and the five independent baselines. The [case inspector](../benchmarks/pareto/README.md#inspect-an-individual-case) shows elapsed times and which checks a first pose missed. The companion studies add 488 reverse Astex cross-docks and 352 PoseX-SD redocks. The release carries forward the previous Mooring results without a new GPU study.

The [cross-platform check](../benchmarks/pareto/REPLAY.md) repeated the geometry calculation for 83,160 saved first poses on macOS. Every 2 Å decision matched Linux. Running docking from scratch with a different build can move the pose. The portable Linux binaries recovered 1,328 valid first poses with Deep, compared with 1,317 for the host-tuned build.

### Downloads

Use the [installation guide](installation.md) for the Linux x86-64 and Apple Silicon packages or to build from source. Each full archive includes the native binaries, Python source, models, examples and measurement records. The native-only packages contain the standalone C++ programs and examples. The [offline chart](https://github.com/slavanaprienko/docking/releases/download/v0.16.0/docking-0.16.0-cpu.html) and [CSV](https://github.com/slavanaprienko/docking/releases/download/v0.16.0/docking-0.16.0-cpu.csv) are separate downloads.

## Docking 0.15.0

Trim's new CPU configuration recovers 1,321 physically valid first poses across 2,772 cases (47.7%), compared with 1,185 (42.7%) for Trim 0.14 and 1,047 (37.8%) for GNINA default. The largest expanded cross-docking panel, PoseX-CD, rises from 487/926 to 546/926. All five benchmark families improve over 0.14.

- Weft conditions independent flexible ligand conformers on the earlier site molecule. Spinnaker, two Ballast checkpoints and Rigging select poses with chemical and geometric context. Fender corrects severe contacts and internal strain.
- The benchmark suite adds 463 PoseX cases, 178 Wierbowski cases and 37 Tide cases. The full comparison retains six established engine configurations and adds Trim 0.15.
- [Datasets and protocols](https://github.com/slavanaprienko/docking-benchmarks), [benchmark leaderboards](../benchmarks/leaderboard/README.md) and [model documentation](models.md) provide separate entry points. The tagged release includes the original rosters and measurements. Current development keeps shared datasets and comparator results in the benchmark repository.

Accuracy comes from fresh searches using the release configuration on the prepared benchmark inputs. Full-invocation matched timing remains available for 0.14, with separate prepared-stage receipts for 0.15. See the [complete current CPU leaderboard](../benchmarks/leaderboard/RELEASE.md) and [paired changes](../benchmarks/leaderboard/RESEARCH.md).

## Docking 0.14.0

Trim 0.14 recovers 846 physically valid first poses in five known-pocket benchmarks, 74 more than 0.13.0. The largest gains are on Astex Non-native (35 cases) and PoseX Independent Pocket (24 cases).

| Benchmark | Cases | 0.13 valid top-1 | 0.14 valid top-1 | 0.14 within 2 Å |
|---|---:|---:|---:|---:|
| Astex Non-native | 1,112 | 343 | 378 | 380 |
| PoseX-CD Human | 463 | 200 | 224 | 226 |
| PoseBusters v2 | 308 | 183 | 184 | 198 |
| Wierbowski | 178 | 35 | 48 | 48 |
| Tide 2026 | 33 | 11 | 12 | 13 |
| Total | 2,094 | 772 | 846 | 865 |

Each valid recovery requires symmetry-aware heavy-atom RMSD ≤2 Å and all 20 PoseBusters checks on the first pose. The packaged workflow ran on an AMD EPYC 7713 host. The counts use poses before separate external relaxation and include three execution failures on Astex. See [methods, timings and per-case results](../benchmarks/cpu/v014/README.md).

The 60-case paired timing study gives mean runtimes of 2.27 seconds for 0.13 and 3.28 for 0.14. Each pair ran sequentially on the same logical CPU.

On AlignDockBench, Trim recovers 292/369 first poses within 2 Å (79.1%) and 273/369 physically valid first poses (74.0%), with a mean runtime of 5.38 seconds. The published FMA-PO+ geometric result is 287/369 (77.8%) using GPU and CPU. See the [AlignDockBench comparison](../benchmarks/aligndock/README.md) for the protocol and outcomes.

Site-guided Trim combines Rosette, a second guided search, and Quay, a learned ranker trained on 2,807 external cross-docks. The site marker supplies atom positions and elements. The starting query geometry and its experimental reference are independent. Fender repairs severe ligand–protein contacts and internal strain with bounded local corrections. These refinements are part of the reported workflow. With a box alone, Trim uses its box-only workflow. The PoseBusters benchmark also uses wider candidate ranking.

- `./bin/docking cpu --site bound.sdf` uses the site-guided workflow by default. Use `--cocrystal-instance ID` to select the same workflow with a deposited ligand instance.
- Use `--box-only` with either site selector for box-only Trim. An explicit `--center X Y Z` and `--size X Y Z` also select box-only Trim.
- Add `--wide-rank` to reproduce the wider box-only ranking used on PoseBusters.

See the [Trim command reference](command-reference.md#trim-cpu-options) for flags and the [worked example](workflows.md#trim-cpu-docking).

## Docking 0.13.0

Trim recovered 343 valid first poses on 1,112 Astex Non-native cross-docks, against 342 for GNINA default and 164 for Vina. Mean single-threaded wall time was 2.88 s per ligand, compared with 113.65 s and 88.48 s. Separate occupied and apo results, all failures, and common-success timing are included.

The release adds the full Astex Non-native, PoseBusters v2, Wierbowski generalization and Tide 2026 CPU comparisons. Both CPU GNINA runs on PoseX-CD Human 463 are complete. Trim full Rosette and GNINA default recover 200/463 valid first poses. GNINA fast recovers 192/463. [0.13.0 benchmark tables](https://github.com/slavanaprienko/docking/blob/v0.13.0/README.md#cpu-benchmarks) · [Methods and case evidence](../benchmarks/cpu/README.md).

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
