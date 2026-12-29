# Armillary · choosing one pose from competing predictions

A different docking search can find a good pose when [Truss](../keystone/README.md) misses. The harder question is whether we can tell when to switch. This directory records comparisons on the **five purged training folds of Headwaters 1.0.0**. Every run receives a receptor, a starting conformer of the query and a numerical box. There is no reference ligand at inference.

Two ways to rank the same six searches got almost the same number of cases right. [Halley](HALLEY.md) recovered 2,206 valid first poses and [Cassini](CASSINI.md) recovered 2,204. But **362 of the 3,521 cross-docks succeeded with only one of the two**. The difference matters because the two methods can give an orientation very different support even when they start from precisely the same coordinates.

## What changed on the same six searches?

We count a success if the **same first pose** passes all 20 physical checks and has symmetry-aware heavy-atom RMSD ≤2 Å. The 1 Å column uses the same checks. Both include failures in the denominator. The group mean gives each of the 92 cross-docking protein groups one vote. The interval measures the change in that mean relative to Truss, in percentage points.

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

## End-to-end CPU cost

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
