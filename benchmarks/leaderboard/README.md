# Docking benchmark leaderboards

The [current CPU results](../trim/COMPARISON.md) compare Trim with five external configurations. The [reproduction guide](../trim/README.md) describes how we defined the box, used the reference ligand and timed each command.

## Archived studies

| Results | Scope |
| --- | --- |
| [Trim 0.16 CPU comparison](../pareto/COMPARISON.md) | [Profiles](../pareto/PROFILES.md), [component tests](../pareto/COMPONENTS.md) and [protocol](../pareto/README.md) |
| [Trim 0.15 release leaderboard](RELEASE.md) | Trim and external CPU configurations across all 2,772 frozen cases |
| [Original CPU leaderboard](CPU.md) | Original CPU cohorts, extension results and AlignDockBench |
| [Expanded CPU comparator campaign](EXPANDED_CPU.md) | Trim 0.14 and external configurations on the expanded roster |
| [GPU leaderboard](GPU.md) | Mooring and external GPU workflows on original PoseX |
| [Engine-only verification](ENGINE_ONLY.md) | Reproducible offline results from the retained engine receipts |
| [Frozen cohorts](COHORTS.md) | Case counts, group assignments and direct outcome sources |
| [Timing](TIMING.md) | CPU invocation measurements, paired version timings, library throughput and GPU batch throughput |
| [Research results](RESEARCH.md) | Experimental configurations, paired progress, expanded results and raw physical coverage |

The primary score is physically valid top-1. A hit requires symmetry-aware heavy-atom RMSD ≤2 Å and all 20 PoseBusters 0.4.4 physical checks on the same first pose. Unavailable inputs and preparation, docking and evaluator failures count as misses. Missing receipts are tracked separately. Geometric recovery, group macro and paired cluster-bootstrap intervals are also reported. AlignDockBench has its own template-guided protocol and geometric endpoint. GPU rates and throughput retain the original compute and measurement scope.

## Data sources

These release comparisons use the original input and reader versions. The benchmark project publishes a [separate correction history](https://github.com/slavanaprienko/docking-benchmarks/blob/main/results/CORRECTIONS.md). This repository keeps the Trim, Mooring and AlignDockBench measurements. The [independent benchmark repository](https://github.com/slavanaprienko/docking-benchmarks) supplies the external CPU and GPU outcomes and authoritative shared case/group rosters. The combined documentation here joins those sources on registered cohort, engine and case identity.

- [Trim 0.14 measurements and paired timing](../cpu/v014/README.md) and [local original CPU receipts](../cpu/outcomes.csv).
- [Local PoseX and GPU records](../independent/outcomes.csv) and [historical Trim PoseX experiments](../independent/trim/README.md).
- [Comparator results used at release](https://github.com/slavanaprienko/docking-benchmarks/blob/main/results/ARCHIVE.md) and [shared frozen rosters](https://github.com/slavanaprienko/docking-benchmarks/blob/main/datasets/README.md). [Original rosters](https://github.com/slavanaprienko/docking-benchmarks/blob/main/datasets/original/README.md) · [Added rosters](https://github.com/slavanaprienko/docking-benchmarks/blob/main/datasets/added/README.md) · [Independent protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/main/docs/protocol.md).
- [Trim 0.15 model configuration](../../docs/models.md), [fresh original research receipts](../cpu/frontier/rigging-weft-fresh-results.csv) and [expanded research manifest](../cpu/extension/research-manifest.json).
- [AlignDock 0.14 outcomes](evidence/aligndock-v014.csv), [AlignDock 0.13 outcomes](evidence/aligndock-v013.csv) and [published geometric comparison](https://arxiv.org/html/2506.06305v2#S4).

Matched workflows start from the same permitted receptor, independently generated or supplied query conformer and pocket source. For occupied cross-docks, Trim can use the donor ligand’s heavy-atom coordinates and elements. Box-based workflows receive bounds derived from that donor. PoseBusters uses a crystal-centered redocking box and Astex apo uses a protein-defined pocket. Experimental query coordinates are withheld during prediction and used by the verifier.

## Reproduce both views

Use Python 3.10 or later from the engine checkout root. To regenerate the combined tables, run these commands from the engine repository. The pinned checkout preserves the exact measurements used for this release. Use the current benchmark repository for the latest independent results.

```sh
git clone https://github.com/slavanaprienko/docking-benchmarks.git ../docking-benchmarks
git -C ../docking-benchmarks checkout --detach a3f9ba8cd00b34c751c6d1c3587e021543041245
python3 -m benchmarks.leaderboard --baselines ../docking-benchmarks
python3 -m benchmarks.leaderboard --baselines ../docking-benchmarks --check
DOCKING_BASELINES=../docking-benchmarks python3 -m unittest benchmarks.leaderboard.test_leaderboard
```

The [registry](registry.json) defines the external path inventory, expected cohorts, case counts, engine names and 16,638 external outcome rows for this evidence set. Paths tagged `storage=baselines` resolve within `baseline_repository.data_directory` in the independent checkout. The loader checks that both checkout types are correct, that external roster cases and their available metadata agree with retained engine receipts, and that each expected external engine has exactly one row per frozen case. Duplicate, extraneous, missing or inconsistent records invalidate the combined generation. Shared group identifiers are merged within their benchmark family. PoseBusters has no complete group assignment, so pooled group intervals are unavailable.

From the engine checkout alone, generate or verify the independent offline artifact and run local tests. The offline roster uses retained case/site records and available local group assignments. The canonical combined files remain untouched by this mode.

```sh
python3 -m benchmarks.leaderboard
python3 -m benchmarks.leaderboard --check
python3 -m unittest benchmarks.leaderboard.test_leaderboard
```

Python's standard library is sufficient. Tests requiring both checkouts are skipped when `DOCKING_BASELINES` is unset. Repeating docking or computing physical measurements from structures requires the benchmark-specific preparation and pinned evaluator described by the source protocols.
