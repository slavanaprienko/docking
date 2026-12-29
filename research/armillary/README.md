# Saros and the Armillary study

**Saros** docks a ligand in a known pocket on one CPU thread. It starts from several low-energy conformations, pools the poses from up to 18 searches and asks three scoring functions to choose among five possible orientations. It needs the receptor, one 3D query conformer and a numerical search box. All 3,989 fitted coefficients belong to non-neural scoring functions.

[Run Saros](../../docs/workflows.md#saros-cpu-docking) · [How it works](METHODS.md) · [Reproduce the study](REPRODUCE.md) · [Selection criteria](RELEASE.md) · [Training CSV](evidence/study.csv) · [Explore training results offline](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-armillary.html)

## Headwaters release test

Saros recovered **387 of 600 cross-docks** compared with 361 for Truss. At the stricter 1 Å threshold, it recovered 191 compared with 176. The cross-docking gain averaged **0.37 percentage points across 33 protein groups**, much smaller than the gain on validation. One group supplied 424 of the 600 cases. The aggregate results cannot tell us which groups accounted for the 26 additional hits.

On 385 redocks in 94 groups, Saros recovered **297** compared with 286 for Truss. The group mean rose by **6.05 points**. The largest group supplied 155 cases. At 1 Å, Saros recovered 182 poses compared with 165.

| Engine | Task | Valid ≤2 Å | Valid ≤1 Å | Case rate [95%] | Group mean [95%] | Mean s | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saros | Cross-docking | 387 | 191 | 64.50% [59.20%, 79.72%] | 64.62% [51.74%, 76.62%] | 30.07 | 28.25 |
| Saros | Redocking | 297 | 182 | 77.14% [72.07%, 82.91%] | 78.34% [70.76%, 85.40%] | 26.11 | 23.55 |
| Truss | Cross-docking | 361 | 176 | 60.17% [55.23%, 76.36%] | 64.25% [51.40%, 76.32%] | 11.05 | 10.09 |
| Truss | Redocking | 286 | 165 | 74.29% [66.67%, 78.53%] | 72.29% [64.43%, 79.92%] | 9.70 | 8.34 |
| Jade | Cross-docking | 302 | 145 | 50.33% [45.20%, 74.51%] | 57.26% [44.31%, 69.75%] | 2.10 | 2.02 |
| Jade | Redocking | 241 | 136 | 62.60% [56.77%, 71.11%] | 63.76% [54.97%, 72.17%] | 1.90 | 1.82 |

A hit requires a first pose within the stated distance by symmetry-aware heavy-atom RMSD and all 20 physical checks on that pose. Case rates count every case equally. The primary measure averages recovery within each protein group, then gives each group equal weight. The brackets give 95% intervals from 10,000 bootstrap samples of whole groups. The custodian publishes only aggregate test results. These intervals apply to each engine separately. They cannot establish a paired difference between two engines.

All 985 Saros commands returned a pose and the evaluator scored every case. Saros ran on an AMD EPYC 7702P, Truss on an EPYC 7713 and Jade on an EPYC 9754. Each host ran up to 12 concurrent single-threaded commands. See the [matched timing study](#how-much-extra-cpu-time-did-saros-use) for a comparison on the same machine.

We registered one test submission after Saros passed validation. Predictions used the [archive frozen before validation](evidence/freeze.json). The evaluator ran on a separate host after we sealed the predictions. Truss and Jade previously ran on this test. We trained Saros on Headwaters training data alone.

[Registered test](evidence/release/issue.json) · [Official aggregates](evidence/release/report.json) · [Verify the submission](REPRODUCE.md#verify-the-registered-test) · [Seven historical panels](external/README.md) · [Explore CPU results offline](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-results.html)

## Validation on 607 cases

We froze Saros after choosing a single configuration on the training folds. It passed the [validation rule](RELEASE.md#validation-then-test). The group mean gives each protein group the same weight. The interval describes the change in that mean from Truss. We resampled the groups in pairs, keeping both predictions for each case together.

| Headwaters validation | Groups | Saros hits | Truss hits | Saros mean | Truss mean | Change in points (paired 95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross-docking | 22 | 268/366 | 256/366 | 75.55% | 70.82% | +4.73 [+0.58, +10.88] |
| Redocking | 41 | 200/241 | 195/241 | 77.06% | 73.58% | +3.48 [−2.14, +10.14] |

**Cross-docking.** Saros recovered 18 poses that Truss missed and lost six that Truss recovered. That changed the result in eight groups, with gains in six and losses in two. The other 14 had the same hit count. Removing one group at a time left a gain between 2.24 and 5.10 points. The gain was 5.48 points with the three single-case groups removed. At 1 Å, Saros recovered 120 valid poses and Truss recovered 114.

**Redocking.** Saros gained 12 cases and lost seven. At 1 Å, it recovered 134 valid poses, up from 115. The interval for the change in the 2 Å group mean includes zero.

All 607 commands returned a pose. Of those, 603 passed all 20 physical checks. Every one of the 468 first poses within 2 Å passed. A procedure that only repaired physically invalid near-native poses would have recovered no additional validation cases.

The cross-docking calls averaged 24.11 seconds and the redocking calls averaged 25.13. We ran up to 12 commands at a time on an AMD EPYC 7713. Use the [same-machine comparison](#how-much-extra-cpu-time-did-saros-use) for relative cost.

[Model freeze](evidence/freeze.json) · [Anonymous group counts, timing and decision](evidence/validation.json) · [Check the arithmetic](REPRODUCE.md#check-the-published-results)

## What made the biggest difference?

On the five purged **Headwaters training folds**, Saros recovered **109 more valid first poses** than [Truss](../keystone/README.md) in 3,521 cross-docks. Changing how we score and adjust the poses from the original six searches accounted for 80 of those additional hits. Starting more searches from different ligand conformations and random seeds added another 29. When every protein group counted equally, the extra searches added 2.74 percentage points to the group mean after the scoring changes added 2.22 points. At the stricter 1 Å threshold, the extra searches contributed 52 of the 95 additional hits.

| Same 3,521 cross-docks | Valid ≤2 Å | Valid ≤1 Å | Mean across 92 protein groups | Change from Truss in points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Truss, six searches | 2,134 | 972 | 63.25% | Baseline |
| [Three-way vote](ALMAGEST.md), same six searches | 2,214 | 1,015 | 65.47% | +2.22 [+0.003, +5.03] |
| [Saros](GEMINI.md), up to 18 searches | **2,243** | **1,067** | **68.21%** | **+4.96 [+1.87, +8.55]** |

To count as a hit, the first pose must pass all 20 physical checks and lie within the stated distance of the experimental pose by symmetry-aware heavy-atom RMSD. We count failures as misses and score the command's output before any external relaxation. Each protein group contributes equally to the group mean, regardless of how many ligands it contains.

**Which starts mattered?** We held the search seeds fixed and changed only the starting conformers for six of twelve searches. That gave 20 to 36 more first poses within 2 Å across eight scoring rules, before the physical checks. Another [3.87 million placements](AURIGA.md) from a second set of conformers left all five scoring rules in that comparison with fewer geometric hits at 2 Å.

## Which candidates met the criteria?

Four distinct recipes met the [criteria set before the study](PLAN.md). The primary measure was the cross-docking group mean. Saros added 196 successes and lost 87 compared with Truss. It improved the mean in all five folds. Across groups, it gained in 33, lost in five and tied in 54. Excluding all 18 single-case groups left a gain of 4.81 points.

| Method | Fitted coefficients | Cross-docking mean | Valid / 3,521 | Redocking mean | Valid / 948 |
|---|---:|---:|---:|---:|---:|
| [Saros, three-way vote](GEMINI.md) | 3,989 | **68.21%** | 2,243 | 70.90% | 719 |
| [Joint score, up to 24 searches](AURIGA.md) | 3,968 | 67.73% | 2,266 | **74.88%** | **751** |
| [Joint score, up to 18 searches](MOONBOW.md) | 3,968 | 67.66% | **2,268** | 74.07% | 743 |
| [Two-list vote, up to 24 searches](AURIGA.md) | 4,094 | 67.61% | 2,243 | 73.04% | 746 |
| Truss, control | 999 | 63.25% | 2,134 | 70.28% | 706 |

Two controls repeated earlier methods exactly. The [selection record](evidence/selection.json) therefore lists six qualifying rows, including the same Saros predictions under `hairspring-gemini / majority.orc` and `hairspring-auriga / majority`. The higher-scoring `smooth.orc` reached 68.91% but missed the minimum of 2,240 valid cross-docks by six.

We compared 2,553 sets of first-pose predictions, including repeat controls. The intervals above describe individual comparisons. We used these folds to design and choose models, so the estimates can be optimistic. In a [sensitivity analysis](REPRODUCE.md#check-how-much-the-results-depend-on-the-protein-groups), applying a common margin across the comparisons widened the range for Saros's gain to −4.11 to +14.03 points. We took only the selected model to validation.

## How much extra CPU time did Saros use?

We launched a new process for all **4,469 Saros predictions** and 250 matched Truss predictions. Every output matched the expected first-pose SDF byte for byte. The timings include program startup, input, conformer generation, search, scoring, coordinate adjustment and writing the pose. They exclude preparing the input files and checking the output.

| Command | Mean, 160 cases | Median | 90th percentile | Mean, one case per group |
| --- | ---: | ---: | ---: | ---: |
| Saros | 28.57 s | 26.15 s | 46.22 s | 26.34 s |
| Truss | 11.03 s | 9.94 s | 18.81 s | 10.08 s |

Both methods ran in a shuffled order on the same AMD EPYC 7713P worker. Each invocation used one numerical thread, with up to 31 invocations running concurrently. A training data transfer overlapped the first two minutes. The 160 cross-docks were sampled by case ID. A second sample used one cross-dock from each of the 92 groups. Two cases appear in both samples.

On 160 cases the ratio of the means was **2.59×** (paired 95% interval 2.53–2.65×). The sample with one case per group gave 2.61× (2.54–2.69×). Across all 4,469 training cases, including redocks, Saros averaged 28.12 seconds, with a median of 26.21 and a 90th percentile of 43.76. [Timing record](evidence/replay.json) · [Replay procedure](REPRODUCE.md#run-fresh-predictions)

## How the scoring rules evolved

Two ways to rank the same six searches got almost the same number of cases right. [Halley](HALLEY.md) recovered 2,206 valid first poses and [Cassini](CASSINI.md) recovered 2,204. Yet **362 of the 3,521 cross-docks succeeded with only one of the two**. We tested whether a second opinion could help identify a better first pose.

### What changed on the same six searches?

| Choice and final movement | Coefficients | Valid ≤2 Å / 3,521 | Valid ≤1 Å | Group mean | Change and 95% interval | Redocks / 948 |
|---|---:|---:|---:|---:|---:|---:|
| Truss | 999 | 2,134 | 972 | 63.25% | Control | 706 |
| [Ring contacts](SUNDOG.md) | 1,267 | 2,155 | 977 | 64.27% | +1.02 [−1.12, +3.72] | 714 |
| [Adjust the Truss decision](LIBRATION.md) | 2,943 | 2,145 | 1,011 | 63.72% | +0.47 [−0.10, +1.35] | 704 |
| [Ring contacts and adjustment](ESCAPEMENT.md) | 3,211 | 2,167 | 1,019 | 64.75% | +1.50 [−0.76, +4.28] | 712 |
| [Ring contacts and rigid adjustment](PERIHELION.md) | 3,211 | 2,168 | 983 | 64.90% | +1.65 [−0.60, +4.42] | 713 |
| [Balance](ESCAPEMENT.md) | 3,273 | 2,176 | 1,022 | 64.66% | +1.41 [−0.80, +4.23] | 714 |
| [Kepler, learned weights](KEPLER.md) | 3,301 | 2,182 | 1,023 | 63.77% | +0.52 [−1.00, +1.89] | 715 |
| [Kepler, neighborhood averages](KEPLER.md) | 3,301 | 2,162 | 1,013 | 64.04% | +0.79 [+0.07, +1.75] | 713 |

Balance uses the response to a small displacement to compare five competing orientations. Kepler compares those five with learned weights or nine using average contributions. The last row improved every fold. The rigid adjustment had the highest group mean among these comparisons. It allows rotation and translation during the additional fitted step. The final steric correction still runs. Choosing the highest count, highest group average and highest 1 Å count separately would combine results from different models.

The estimates are sensitive to the smallest groups. Eighteen groups have only one example each. Removing them changes Balance's gain from 1.41 to 0.40 points. For the Kepler average it changes from 0.79 to 0.99. We use 10,000 paired bootstrap draws of protein groups with seed 17. The intervals describe each comparison separately. We examined many variants on these folds and the intervals do not correct for that selection.

## When should the ligand move?

Halley ranks the orientations first. A second selector can veto a change to Truss's choice. The ligand can then rotate, translate and change its torsions to move closer to other plausible poses. Cassini also moves the leading placements **before** ranking. Their new positions change which orientations are supported by the search. Rhea uses both steps and fits a smaller second selector to stay within 4,096 coefficients.

| Method on the same six searches | Coefficients | Valid ≤2 Å / 3,521 | Valid ≤1 Å | Group mean | Change and 95% interval | Redocks / 948 |
|---|---:|---:|---:|---:|---:|---:|
| Truss | 999 | 2,134 | 972 | 63.25% | Control | 706 |
| [Aphelion, two selectors](ALMAGEST.md) | 3,631 | 2,204 | 1,013 | 65.83% | +2.58 [+0.89, +5.17] | 719 |
| [Halley, two selectors](HALLEY.md) | 3,631 | 2,206 | 999 | 65.85% | +2.60 [+0.90, +5.20] | 719 |
| Halley, majority vote | 3,989 | 2,215 | 1,005 | 65.50% | +2.25 [+0.02, +5.07] | 723 |
| Halley, smooth score | 3,301 | 2,220 | 977 | 64.27% | +1.02 [−2.16, +4.33] | 712 |
| [Galileo, fitted movement](COPERNICUS.md) | 3,659 | 2,220 | 1,007 | 64.32% | +1.07 [−2.12, +4.37] | 712 |
| [Cassini](CASSINI.md) | 3,883 | 2,204 | 1,051 | 65.08% | +1.83 [−2.07, +5.70] | 709 |
| [Rhea, two selectors](RHEA.md) | 4,096 | 2,211 | 1,025 | 66.17% | +2.92 [−0.38, +6.59] | 718 |
| Rhea, smooth score | 3,911 | 2,217 | 1,002 | 65.22% | +1.97 [−1.82, +5.96] | 720 |

The two-selector Halley recovered 98 cases Truss missed and lost 26. The corresponding Rhea recovered 223 and lost 146. Both improved all five fold averages. Rhea gained 2.28 points when we excluded single-example groups, but its paired interval on the full panel includes zero. The smooth Halley score had more successes overall and a smaller group gain. The choice of weighting changes which method appears strongest.

For [Twilight](TWILIGHT.md) we asked what the disagreement could buy. Of the [362 disagreements](evidence/dissent.json), Halley alone recovered 182 and Cassini alone recovered 180. Always choosing the correct pose when either succeeded would give 2,386 hits and a 70.45% group mean. That calculation uses the answer. The two original methods together would also exceed the coefficient budget. The joint experiment shares a selector across both lists and measures the actual first pose it returns.

## What did the second ranking add?

Twilight makes two lists of orientations from the **same six searches**. One list uses the original score. The other allows the ligand to move before scoring it again. A vote gives each list half the influence. The joint score instead considers all the orientations together and measures how strongly a position on one list is supported by the other.

| Decision | Coefficients | Valid ≤2 Å / 3,521 | Valid ≤1 Å | Group mean | Change and 95% interval | Redocks / 948 |
|---|---:|---:|---:|---:|---:|---:|
| Truss | 999 | 2,134 | 972 | 63.25% | Control | 706 |
| Original list, nine orientations | 3,301 | 2,219 | 1,003 | 64.43% | +1.18 [−1.55, +4.28] | 730 |
| Second list, nine orientations | 3,911 | 2,224 | 1,021 | 65.81% | +2.56 [−2.22, +7.34] | 730 |
| Vote across lists | 4,094 | 2,254 | 1,055 | 66.50% | +3.25 [−0.97, +7.50] | 725 |
| Joint score | 3,968 | 2,261 | 1,008 | 65.61% | +2.36 [−1.44, +6.19] | 743 |

The joint score recovered 207 cross-docks that Truss missed and lost 80. It also gained 50 redocks and lost 13. Its redocking group average rose from 70.28% to 73.76%, a gain of 3.48 points (paired 95% interval +0.42 to +6.68). The cross-docking gain was less certain. Both two-list methods improved the group average in all five folds, yet neither reached the required 67.25%. Removing the 18 groups with a single cross-dock reduced the vote's gain to 1.34 points.

The two single-list rows use identical weighting and the same final correction. For the full comparison, filter [the table](evidence/study.csv) by `hairspring-bluehour`. We checked the physical validity of all promising poses from the six variants that advanced, with 15,751 distinct evaluations. The [geometric results](evidence/motion.csv) also include every variant screened out before physical checks.

## Timing the earlier six-search variants

All 1,000 invocations produced the expected SDF byte for byte. We ran four commands on the same 250 training cross-docks. [The timing panels](REPRODUCE.md#audit-the-remaining-errors-and-measure-latency) overlap by two cases. Each invocation used one numerical thread. Seven ran concurrently on an AMD EPYC 7713. Times include starting Python, loading the model, reading the three prepared inputs, searching, refining and writing the first pose.

| Command | Mean on 160 sampled cases | Median | 90th percentile | Mean on one case per group |
|---|---:|---:|---:|---:|
| Truss | 7.06 s | 6.31 s | 11.76 s | 6.36 s |
| Balance | 7.52 s | 6.78 s | 12.16 s | 6.81 s |
| Kepler, learned weights | 7.53 s | 6.84 s | 12.14 s | 6.88 s |
| Kepler, neighborhood averages | 7.55 s | 6.78 s | 12.14 s | 6.87 s |

The learned Kepler variant took 6.6% longer than Truss on the 160 cases (95% paired interval 5.4% to 7.9%). The machine was also receiving archived inputs for later studies. No other training or scoring jobs ran during this measurement. [Timing summary](evidence/timing.json)

## Why the first five matter

The six searches produced 4,124,255 placements across the two tasks. On 3,333 of 3,521 cross-docks at least one raw placement lay within 2 Å. That figure ignores physical validity. The table below uses the complete joint criterion after the extra coordinate correction. It asks a different question. **How many queries had a valid answer somewhere in the list?**

| Choices inspected with knowledge of the answer | Cross-docks with a hit | Group mean | Hits within 1 Å |
|---|---:|---:|---:|
| First spatial mode | 2,128 | 62.65% | 1,003 |
| First three | 2,640 | 74.37% | 1,170 |
| First five | 2,760 | 76.31% | 1,202 |
| First nine | 2,817 | 77.83% | 1,213 |

Only the first row is a decision a docking program could make without the answer. Of the 2,760 cases with an answer in the first five, 2,230 had exactly one valid orientation and 530 had several. The learned Kepler score missed 578 of those cases. In 214 of them the selected pose was more than 4 Å away. A small correction alone has limited scope to rescue those errors.

The other four alternatives added only 57 cases. In 704 cases none of the nine passed. In 211 of those, the closest orientation was between 2 and 2.5 Å away. That leaves two opportunities for improvement, selecting the correct orientation when we have it and moving the ligand earlier when we do not. [Error counts](evidence/lunation.json)

## How the folds stay separate

For a prediction in fold A, all fitted quantities exclude fold A and the cases removed by its chemical purge. When an example from fold B trains a second decision for A, its upstream calculations use the intersection of the permitted training sets for A and B. This gives five fits for held decisions and ten fits for training downstream models. The historical Truss selector can retain a pose at inference. Its in-sample decisions cannot serve as training inputs.

The initial orientation study assessed 100,501 corrected alternatives across 22,265 lists. The fitting stream contained 80,654 entries and the held stream 19,847. The evaluator checked 22,306 distinct serialized candidates near the threshold or closer. More distant candidates necessarily failed the joint criterion. Seven earlier decisions had to reproduce on each case. We kept the reference coordinates and held verdicts out of every scoring function.

[Development criteria](PLAN.md) · [Reproduction commands](REPRODUCE.md) · [All first-pose comparisons](evidence/study.csv) · [Before refinement](evidence/geometry.csv) · [Coordinate changes](evidence/motion.csv)
