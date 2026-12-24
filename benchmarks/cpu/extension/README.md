# Trim on the added cross-docks

The 678 additional cases comprise 463 PoseX, 178 Wierbowski and 37 Tide pairs. All three use receptors bound to a different molecule. The [independent dataset guide](https://github.com/slavanaprienko/docking-benchmarks/blob/main/datasets/added/README.md) describes selection, exclusions and preparation. The [original comparator records](https://github.com/slavanaprienko/docking-benchmarks/blob/main/results/ARCHIVE.md) supply the comparison used for the release.

| Panel | Cases | Trim 0.14 calls | Trim 0.15 results | Trim 0.15 stage timing |
| --- | ---: | --- | --- | --- |
| PoseX-CD | 463 | [Calls](posex/outcomes.csv) | [Scores](posex/research-outcomes.csv) | [Timing](posex/research-timing.json) |
| Wierbowski | 178 | [Calls](wierbowski/outcomes.csv) | [Scores](wierbowski/research-outcomes.csv) | [Timing](wierbowski/research-timing.json) |
| Tide | 37 | [Calls](tide/outcomes.csv) | [Scores](tide/research-outcomes.csv) | [Timing](tide/research-timing.json) |

The [configuration manifest](research-manifest.json) records the settings and model identities for the fresh 0.15 searches. That configuration recovered 390/678 valid first poses, compared with 339/678 for 0.14. The [release analysis](../../leaderboard/RELEASE.md) keeps the human and nonhuman PoseX cohorts separate. The [timing analysis](../../leaderboard/TIMING.md) separates whole calls from stages that start with prepared inputs.
