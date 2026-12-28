# When would we use the release test?

This is a proposed decision rule for the **next** small CPU model. We wrote it after sealing all three baseline submissions and before reading their validation scores. The [original study plan](STUDY.md) still governs the comparison of Rill, Flint, and Canopy.

The target is **55% valid first poses within 2 Å, averaged equally over protein groups on cross-docks**, with fewer than 1,000 fitted coefficients, no neural network, and mean command time below one second per ligand on a single CPU thread. The thresholds describe what we would like to build. They say nothing about the performance of other products.

## Data use

| Stage | Cross-docks | Redocks | Decision |
|---|---:|---:|---|
| Training | 3,521 | 948 | Develop search and scoring, estimate all coefficients, choose settings in five folds |
| Validation | 366 | 241 | Compare the complete, frozen candidates on 22 cross-docking groups and 41 redocking groups |
| Release test | 600 | 385 | Estimate performance of the committed release, once, after development |
| External benchmarks | | | Compare products under matched input and scoring rules at release |

**Daily work stays inside training.** Generate candidates from the three inputs. Estimate all transforms and weights on each fold’s allowed fitting examples. Omit the purged rows. Calculate the first-pose endpoint on the check rows with the registered atom matching and 20 physical checks. Use faster diagnostics to explain changes, then verify the effect on the joint endpoint. Check physically plausible predictions across all cases as well as hits at 2 Å and 1 Å.

The small-model training baseline to beat is Flint’s 628-coefficient ranking alone, at 47.18% over 92 cross-docking groups. For the next round, look for at least a five-point increase on those folds and report the paired group interval. Examine any loss of physical validity or redocking accuracy. A ranker that improves while clashing more often needs particular scrutiny. Record each attempted design, including unsuccessful ones. Repeated decisions can overfit a training fold even if no case supplies a target for its own fit.

**Validate a substantial change.** Choose a candidate on the folds, refit on training only and freeze it. Compare its validation predictions with the already sealed baseline on the same cases. A small point advantage with a broad interval is weak evidence. We would like the gain to carry over across groups without trading away redocking or physical validity. Keep track of every validation attempt. With only 22 cross-docking groups, even a genuine improvement can have an imprecise estimate.

**Use the release test sparingly.** Reserve it for a major scientific result. Agree on a release before obtaining inputs. Pick one exact artifact, weights, seed, invocation, timing procedure and reporting rule. Have a separate custodian review the prior-exposure inventory, record the commitment and retain all keys. Seal the complete submission, count failures as misses and report the aggregate result even if it falls short. Routine software updates need no new test run. Once a score has influenced subsequent development, another measurement on that same test is a repeat comparison. Reserve a fresh, independent split for a future confirmatory claim.

For external comparisons, fix the products, versions, input preparation, case list and execution budgets in advance. Compare paired outcomes and disclose differences in hardware or information. The Headwaters [overlap audit](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/datasets/headwaters/AUDIT.md) assigned 33 older **additions** to training, comprising 19 PoseX-CD, eight Tide and six Wierbowski cases. Exclude the combined and expanded historical panels. The original and companion cases are separate. Prior development on those panels can still have influenced design choices, so their main use is to compare products.
