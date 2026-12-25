# Trim evaluation

The [current CPU comparison](../trim/COMPARISON.md) covers 2,772 cases, four Trim profiles and both pocket inputs. See [how to verify the results](../trim/README.md) for the input rules, timing protocol and measured commands.

## Archived studies

| Study | Local evidence |
| --- | --- |
| Trim 0.16 | [Verified calls and scoring procedure](../pareto/README.md) · [Search budgets](../pareto/PROFILES.md) · [Component tests](../pareto/COMPONENTS.md) |
| CPU control used in 0.13 | [Four original panels](outcomes.csv) and [human PoseX](../independent/outcomes.csv) |
| Trim 0.14 | [Rosette evaluation and paired timing](v014/README.md) |
| Trim 0.15 | [New searches on the original cases](frontier/rigging-weft-fresh-results.csv) and [measurements on added cases](extension/README.md) |
| Development | [Candidate coverage, scoring and ablations](frontier/README.md) |

The [independent project](https://github.com/slavanaprienko/docking-benchmarks) contains the shared rosters, input generation and comparator records. The CPU engines start from the same query conformer and source pocket for each case. In occupied sites, Trim can use the marker's heavy-atom positions and elements. Box-based programs receive bounds derived from that molecule. See the [pocket definitions](https://github.com/slavanaprienko/docking-benchmarks/blob/main/docs/protocol.md).

## What the comparison measures

A **workflow comparison** starts with the evidence a user has. In an occupied pocket, the deposited molecule defines the same bounds for every CPU search. Trim can also use the arrangement of its atoms. This is a feature of the workflow. A **box-only comparison** instead passes every program just the pocket center and dimensions alongside the prepared receptor and query. Use the latter to isolate performance when no reference molecule is available.

The [model record](../../docs/models.md) lists the training corpora and links to the structure exclusions. The scorer uses the experimental query poses after docking. We used benchmark results to compare designs, so these panels have served as development benchmarks.

For the 0.15 model, timing covers the measured stages on prepared inputs. The 0.14 timing study measured full engine invocations. See the [timing table](../leaderboard/TIMING.md) before comparing speeds.

Run `python3 -m benchmarks.leaderboard --check` to verify the engine results in this checkout. To regenerate comparisons with other programs, follow the [two-repository instructions](../leaderboard/README.md#reproduce-both-views).
