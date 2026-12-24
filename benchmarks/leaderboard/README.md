# Docking benchmark leaderboards

| Results | Scope |
| --- | --- |
| [Trim 0.15 leaderboard](RELEASE.md) | Latest release configuration across all 2,772 cases and CPU comparators |
| [Original CPU leaderboard](CPU.md) | Historical results on the original cohorts and comparisons with AlignDockBench literature |
| [Expanded comparator campaign](EXPANDED_CPU.md) | Trim 0.14 and comparator measurements on the expanded roster |
| [GPU leaderboard](GPU.md) | Mooring, GNINA and other accelerator-backed comparators |
| [Frozen cohorts](COHORTS.md) | Case rosters, pocket information, group assignments and outcome sources |
| [Timing](TIMING.md) | Invocation time by study and hardware, paired version timings, library throughput and GPU batch throughput |
| [Research results](RESEARCH.md) | Experimental configurations on original and expanded cohorts, paired gain/loss, group-level changes and raw physical coverage |

The primary score is physically valid top-1. A hit requires the first predicted pose to have symmetry-aware heavy-atom RMSD at most 2 Å and pass all 20 PoseBusters 0.4.4 checks. All frozen cases contribute to the denominator. Preparation failures, engine failures, evaluation errors and missing measurements count as misses. We also report geometric top-1, group-macro accuracy where group assignments are complete, and paired cluster-bootstrap uncertainty. The pooled published CPU result combines the same five known-pocket joint endpoints. AlignDockBench has its own geometric and joint definitions and literature protocol. Its results remain separate. GPU results and timing retain their original compute and measurement methods.

## Input comparability

The known-pocket comparisons share the prepared receptor, independent query starting conformer and source of pocket information for each case. For occupied cross-docking cases, the marker is an independently determined donor ligand already bound to the receptor. Trim can use the marker's heavy-atom positions and elements. Box-based workflows such as Vina, QuickVina 2, GNINA and smina receive search bounds derived from that marker. Engine-specific format conversions follow the registered protocols. Experimental query crystal coordinates are withheld from prediction and ranking and used for evaluation. PoseBusters v2 redocking supplies a crystal-centered box, and Astex apo supplies a protein-residue-defined box. These comparisons measure each engine's docking workflow under the available pocket information.

## Published evidence

The current release table uses the fresh Weft–Rigging searches on the original and expanded rosters. See [the model inventory and configuration](../../docs/models.md). The previous CPU measurements use evidence published with [v0.14.0](https://github.com/slavanaprienko/docking/tree/v0.14.0) at revision `b813095` for the main benchmark report.

- [Trim 0.14 outcomes, paired CPU timings and training manifest](../cpu/v014/README.md) for all 2,094 published known-pocket cases.
- [Original CPU comparator outcomes](../cpu/outcomes.csv) and [protocol](../cpu/README.md). The published Trim 0.13 label refers to the original v0.12 computation released in 0.13. PoseX uses the corresponding full Rosette results from the [historical Trim study](../independent/trim/README.md). Apple M2 library timing is a separate measurement.
- [Independent-pocket outcomes](../independent/outcomes.csv) and [protocol](../independent/README.md) for PoseX CPU and GPU comparators. Historical Linux and M2 Trim variants remain individually identifiable.
- [AlignDock 0.14 outcomes](evidence/aligndock-v014.csv), copied verbatim from the published revision, along with the [0.14 protocol](https://github.com/slavanaprienko/docking/blob/b813095/benchmarks/aligndock/README.md), and the archived [0.13 outcomes](evidence/aligndock-v013.csv) from revision `5fb404f`. Geometric scores and mean times for literature methods come from [Bergues et al., Table 1](https://arxiv.org/html/2506.06305v2#S4) as reported in the [release README](https://github.com/slavanaprienko/docking/blob/b813095/README.md#aligndockbench). Full-panel per-case joint outcomes are unavailable for these literature methods.
- [Fresh CPU research receipts](../cpu/frontier/rigging-weft-fresh-results.csv) from `b1de9b3` support the paired comparison in the research table. [Raw archive physical coverage](../cpu/frontier/README.md#geometric-coverage-before-candidate-pruning) reports lower bounds before correction.

The per-case sources are registered in [registry.json](registry.json). The compact literature [accuracy](evidence/aligndock-reported-comparators.csv) and published GPU [batch timing](evidence/posex-gpu-batch-timing.csv) CSVs retain their source and measurement definition. Recompute metrics from these receipts using ordinary Python. Reproducing pose prediction, molecular alignment and physical checks also requires the original structures, executable versions and pinned verifier described in the source protocols.

The [expanded research evaluation](RESEARCH.md#expanded-research-evaluation) records the fresh research configuration on the 2,772-case frozen roster alongside released reference comparators. Research-stage timing remains separate from full released-engine invocation timing.

The expanded comparison retains the 2,094 original cases and adds 678 independently registered cases (162 human PoseX, 301 nonhuman PoseX, 178 Wierbowski and 37 Tide). The [expanded CPU leaderboard](EXPANDED_CPU.md) displays original, added and combined accuracy for the six unchanged engine identities. A combined cell remains pending until its entire frozen case roster has recorded outcomes. Group names are shared across the corresponding original and added cohorts.

The original five cohorts are retrospective development benchmarks. Some panels informed model or workflow choices. The additional rosters are tracked separately so that eligibility and evaluation can be audited without changing published denominators. The aggregate describes recovery on these existing panels.

## Regenerate and verify

Run these commands from the repository root with Python 3.10 or later.

```sh
python3 -m benchmarks.leaderboard
python3 -m benchmarks.leaderboard --check
python3 -m unittest benchmarks.leaderboard.test_leaderboard
```

Normalization and Markdown generation use the standard library. Duplicate outcomes, results outside their frozen roster, conflicting group assignments, inconsistent joint flags and incompatible pooled metrics are rejected. Group macro means the mean of within-group joint success proportions. The paired interval samples registered groups with replacement, holds both methods and all cases in each group together, and estimates the difference in case-weighted success. Intervals are descriptive, with 10,000 draws and seed 17. An incomplete group assignment or missing records in either arm suppresses the interval. No unregistered family assignments are inferred.

## Add extension outcomes

Place the frozen roster and standardized outcome receipts in these paths, or register different paths in `registry.json`. Keep the original five benchmark source files intact.

| Extension | Roster path | Outcome path | Roster group |
| --- | --- | --- | --- |
| Wierbowski | `../cpu/extension/wierbowski/roster.csv` | `../cpu/extension/wierbowski/outcomes.csv` | `pocket` |
| PoseX human and nonhuman | `../cpu/extension/posex/roster.csv` | `../cpu/extension/posex/outcomes.csv` | `group` |
| Tide | `../cpu/extension/tide/roster.csv` | `../cpu/extension/tide/outcomes.csv` | `group` |

Rosters have a unique `target` case ID, the grouping column above and `status`. PoseX uses an additional `cohort` column with `human` or `nonhuman`. Include all frozen cases, including any preparation failures retained after roster freeze. Preserve any pre-freeze eligibility rejections and reserve decisions in the preparation ledger. The roster may exist before any outcomes have been collected. A planned engine's absent rows are counted as misses and marked missing once its outcome source is registered and present.

CPU outcomes follow the original [CPU outcomes schema](../cpu/outcomes.csv), using `case` equal to the roster's `target` and `panel` equal to `Wierbowski-extension`, `PoseX-extension-human`, `PoseX-extension-nonhuman` or `Tide-extension`. The `cpu` field records the actual processor, `seconds` records elapsed invocation time, and `evaluation_error` identifies the failure stage (`preparation_failure`, `engine_failure` or `evaluation_failure`). A preparation failure has no invocation time. The extension registry maps `trim` to the verified `v0.14.0` release and the established comparator codes to their published names. Register an explicit different engine identifier for a subsequent version or research configuration. An optional `group` column in CPU outcomes must match the frozen roster when present.

For a GPU extension, place `gpu-outcomes.csv` alongside the corresponding CPU outcome file, with the original [independent-pocket outcome columns](../independent/outcomes.csv) plus `panel`. Use the same frozen case IDs and group assignments. Optional `hardware` and `seconds` fields record measured invocation time. Batch throughput uses a separately registered source. The extension outcomes populate their own tables and the expanded CPU rollup. The published pooled comparison retains its original denominator. The registry's protocol and metric fields must match for any future pooled leaderboard.
