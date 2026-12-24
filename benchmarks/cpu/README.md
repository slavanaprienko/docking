# Trim evaluation

Trim 0.15 recovered 931/2,094 valid first poses on the original panels and 390/678 on the additional cross-docks. The [release tables](../leaderboard/RELEASE.md) give the case counts for each dataset. The [model guide](../../docs/models.md) explains the search, ranking and correction stages.

| Study | Local evidence |
| --- | --- |
| CPU control used in 0.13 | [Four original panels](outcomes.csv) and [human PoseX](../independent/outcomes.csv) |
| Trim 0.14 | [Rosette evaluation and paired timing](v014/README.md) |
| Trim 0.15 | [New searches on the original cases](frontier/rigging-weft-fresh-results.csv) and [measurements on added cases](extension/README.md) |
| Development | [Candidate coverage, scoring and ablations](frontier/README.md) |

The [independent project](https://github.com/slavanaprienko/docking-benchmarks) contains the shared rosters, input generation and comparator records. The CPU engines start from the same query conformer and source pocket for each case. In occupied sites, Trim can use the marker's heavy-atom positions and elements. Box-based programs receive bounds derived from that molecule. See the [pocket definitions](https://github.com/slavanaprienko/docking-benchmarks/blob/main/docs/protocol.md).

For the 0.15 model, timing covers the measured stages on prepared inputs. The 0.14 timing study measured full engine invocations. See the [timing table](../leaderboard/TIMING.md) before comparing speeds.

Run `python3 -m benchmarks.leaderboard --check` to verify the engine results in this checkout. To regenerate comparisons with other programs, follow the [two-repository instructions](../leaderboard/README.md#reproduce-both-views).
