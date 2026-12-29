# Moonbow · does a decision survive changing the search?

The first [Twilight](TWILIGHT.md) comparison showed why the two scoring paths are worth combining. A vote across them put 2,263 first poses within 2 Å on 3,521 training cross-docks. Its protein-group mean was 66.65%. The learned joint score reached 2,268 at 65.74%. Those are geometric upper bounds. Neither can reach the 67.25% criterion even if every close pose is physically valid.

We will complete the comparison by applying the same scores to [Gemini](GEMINI.md)'s independent samples. This plan precedes measurement of the extra samples. It requires no new search or fit. No validation or benchmark information enters the comparison.

## Four fixed scores

Compare Balance, Balance with the compact residual selector, Balance with the ring-plane selector, and the nine-orientation joint selector with spatial support and density-adjusted targets. These use respectively 3,883, 4,094, 4,096 and 3,968 fitted values. Never combine the four scores with one another. All placements, motion coefficients and decisions use exactly the same exclusions as in the original study.

For each of the first three, give each orientation list one vote. Put half its mass on the chosen pose and distribute the rest by that list's probabilities. For the joint selector, use its full probability distribution across both lists. Reproduce the corresponding single-block Twilight decision exactly before accepting results for the larger samples.

## Test stability under removal of one search block

Compare the original six searches alone against adding the repeat, the alternative conformers or both. For each combination compare the following rules.

* **Pool** all searches before ranking.
* **Separate** the blocks, rank each alone and give each equal probability mass.
* **Leave one out** and rank the remaining searches. Give each distinct subset equal mass. With two blocks this reduces to the previous comparison, so only use it for three.
* **Combine** half the mass from the pooled result with half from the leave-one-out subsets.

When no new conformers exist, collapse the identical repeat and conformer blocks and recalculate these rules on the two distinct blocks. Use symmetry-aware distances. Pick the position with the largest local probability mass at Gaussian width 1.4 Å. For a single joint list keep the original choice within 0.15 log mass of the peak, as in Twilight. For the merged distributions also compare the position supported by the geometric mean across subsets, with a 5% background in each subset to limit the cost of missing one search. In every case apply the same shell correction in translation, rotation and torsions before the last steric adjustment.

Check the physical validity of the case-count and protein-group leaders improving both geometric measures relative to each control, plus every variant that can meet all numerical minima. Keep the original [decision criteria](RELEASE.md) and include the full results of both earlier experiments in the same selection.

## What held up across protein groups?

Pooling the searches before the joint decision gave 2,268 valid first poses and improved all five fold averages. Combining decisions from different subsets gave the largest number of successes, 2,283, concentrated in larger groups. We kept the [original selection rule](RELEASE.md). Each protein group has the same influence, whether it contributed one example or a hundred.

| Decision | Coefficients | Valid ≤2 Å / 3,521 | Valid ≤1 Å | Group mean | Change from Truss and 95% interval, points | Redocks / 948 |
|---|---:|---:|---:|---:|---:|---:|
| Truss | 999 | 2,134 | 972 | 63.25% | Control | 706 |
| Twilight joint score, six searches | 3,968 | 2,261 | 1,008 | 65.61% | +2.36 [−1.44, +6.19] | 743 |
| Moonbow joint score, pooled, up to 18 searches | 3,968 | 2,268 | 1,054 | 67.66% | +4.41 [+1.18, +8.09] | 743 |
| Moonbow joint score, combined, up to 12 searches | 3,968 | 2,283 | 1,004 | 66.31% | +3.06 [−1.50, +7.54] | 757 |

The pooled score recovered 249 cross-docks Truss missed and lost 115. It gained in 34 groups and lost in nine, with a 4.13-point improvement after excluding single-case groups. Its redocking group mean rose 3.79 points to 74.07% (95% interval +0.65 to +7.12). The combined score reached 75.88% on redocking (+5.60 points, +1.56 to +9.82). Its cross-docking group mean fell short of 67.25%.

The pooled score qualified alongside [Gemini's three-way vote](GEMINI.md). Gemini had 25 fewer cross-docking successes but a 0.55-point higher group mean. All intervals are paired bootstrap estimates across groups on the five purged training folds. They do not account for selecting among several models.

The [geometric results](evidence/motion.csv) cover the whole comparison. We made 17,550 distinct physical checks across the seven variants that advanced. In the [joint results](evidence/study.csv), filter for `hairspring-moonbow`. The two Moonbow rows above are `joint.orc` and `joint.combine.log.oc`.
