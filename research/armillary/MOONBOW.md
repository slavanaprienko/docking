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
