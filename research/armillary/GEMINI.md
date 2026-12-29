# Gemini · test whether more independent searches can improve the ensemble

The first Aphelion comparisons gave 2,204 to 2,218 valid first poses out of 3,521. Perfectly choosing among the three leading versions would bring the group mean barely above our development criterion. The goal here is to supply new evidence for the same decisions while keeping the parameter cap. No new energy, training data or fitted weight may enter.

## Separate extra searches from new conformers

* **Original.** Reconstruct the released six-search pool from the receptor, query conformer and box. Check search counts, the two highest-scoring lists and the Truss result against the archived run before comparing any new searches.
* **Repeat.** Keep the same starting shapes and change the six independent search seeds. Hold the budget per search fixed. This estimates how much the outcome can change under sampling alone.
* **Complement.** Use those same new seeds but select additional low-energy conformers generated from the isolated query. Reward differences in distances between atoms in the same rigid part, then overall shape differences after accounting for symmetry. The protein and the positions of other molecules cannot participate in choosing starting shapes. Use only conformers that retain stereochemistry. If none are available, reuse the original shape. Record fallback counts.

Each run uses one CPU thread per molecule, with no change to the original five training folds or chemical purges. Repeated searches must use the same models trained outside their fold. Report the actual cost of each block separately. When blocks share exactly the same search, verify equality and count the shared work only once in an implementation.

## Combine at two stages

All six roles occur in each pool. Test each pool alone, pairs with the original and the union of all three. Initially select the top 48 under each of the two empirical scores from the combined set. Preserve raw score moments and stable order. A placement outside the first 48 in its own list cannot be among the first 48 of a union. Keep the exact coordinates, features and search origins of every retained placement to verify this reduction.

Compare fusion before orientation selection with independent orientation proposals combined afterward. Use the same [Cassini](CASSINI.md) and [Aphelion](ALMAGEST.md) controls and the combined [Rhea](RHEA.md) decisions. Preserve the score and coordinate controls from the original pool. Report the full geometric comparison, including first poses within 1 Å. For each active scoring family, run physical checks on the case and group leaders improving the matched original on both geometric measurements. Also check any additional candidate meeting all numerical development minima on geometry. Keep only measured, physically valid outcomes for a release decision. Eligibility remains [unchanged](RELEASE.md).

## Decisions fixed before scoring the new blocks

The three original-score selectors are agreement, smooth nine-way scoring and a majority of Balance, Pleiades and Kepler. Compare them with Cassini's original flow decision, the smooth nine-way flow decision and the three two-selector Rhea variants. Only those five paths consult the second empirical potential. Each model shares its fitted parameters across all searches. When both extra blocks are identical, a combined model counts them once.

For each selector, compare the original, each alternative, both pairs with the original and the three-block union. In the union each search retains one of the six roles it had at training time. Read the same probability vectors and use the same shell correction as the corresponding control. The unmodified Cassini control omits the shell correction.

For the two pairs and the triple, also compare three rules after the independent decisions. Normalize each search block to one vote. Put half of its vote on the selected pose and distribute the rest over its alternatives according to the selector probabilities. Smooth the resulting mass over symmetry-aware pose distances with a Gaussian of width 1.4 Å. Compare picking the best-supported individual decision, allowing any proposed orientation to win and then adjusting it using the combined votes, and keeping the original unless a different decision has support from at least two blocks within 2 Å and exceeds the original's support by 10%. These are fixed rules. There are no fitted router parameters.

Run the case and group leaders of each selector through the physical checks if both geometric count and group average improve over its original. Also check every row clearing the numerical thresholds on group average, total hits, hits within 1 Å and redocking group average. Recheck the actual release rule on the physical outcomes. The geometric screen cannot turn a miss into a hit.

## What changed when we gave the ligand a different starting shape?

In the twelve-search comparison, the second six searches used the same random seeds and search budgets in both runs. One run repeated the original conformers. The other used new conformers chosen from the isolated query. The original six searches were identical throughout.

These counts measure **first-pose RMSD ≤2 Å only** on the 3,521 training cross-docks. A pose must also pass the physical checks to count toward a release. “Both” pools the original, repeat and complementary searches before selecting one pose.

| Selector | Original six | Add repeats | Add new conformers | New vs repeats | Both |
|---|---:|---:|---:|---:|---:|
| Agreement | 2,211 | 2,194 | 2,226 | +32 | 2,236 |
| Flow | 2,212 | 2,208 | 2,244 | +36 | 2,221 |
| Flow, nine orientations | 2,226 | 2,222 | 2,257 | +35 | 2,248 |
| Majority | 2,221 | 2,210 | 2,234 | +24 | 2,251 |
| Physical terms | 2,216 | 2,209 | 2,231 | +22 | 2,230 |
| Planes | 2,219 | 2,211 | 2,240 | +29 | 2,234 |
| Residual | 2,225 | 2,217 | 2,245 | +28 | 2,239 |
| Smooth | 2,224 | 2,212 | 2,232 | +20 | 2,243 |

For all eight selectors, repeating the original conformers cost 4 to 17 hits. Changing the starting conformers recovered 20 to 36 more poses than the repeats. These comparisons share the same searches. Only Flow's paired 95% interval for the change across protein groups excluded zero (+2.01 points, +0.23 to +3.95). It gained 118 cases and lost 82.

Across all 4,469 training cases, 252 had no additional starting shape. We verified that both runs returned identical results in those cases and counted the shared work once. The three sets of searches produced 12,132,818 placement records, including 8,008,563 from the extra searches. [Counts, timings and paired estimates](evidence/sampling.json)

## Which first poses passed the physical checks?

The three-way vote with up to 18 searches was the first Gemini configuration to meet every [development criterion](PLAN.md). It improved the group mean in all five purged folds. The smooth selector had a higher mean, but its 2,234 hits fell six short of the minimum. We applied the original thresholds to both.

| Scoring and search | Fitted coefficients | Valid ≤2 Å / 3,521 | Valid ≤1 Å | Cross-docking group mean | Redocks / 948 |
|---|---:|---:|---:|---:|---:|
| Truss, six searches | 999 | 2,134 | 972 | 63.25% | 706 |
| Three-way vote, six searches | 3,989 | 2,214 | 1,015 | 65.47% | 723 |
| Three-way vote, up to 18 searches | 3,989 | 2,243 | 1,067 | 68.21% | 719 |
| Smooth selector, up to 18 searches | 3,301 | 2,234 | 1,055 | 68.91% | 711 |

**Scoring and refinement accounted for 80 of the 109 extra recoveries.** The first two rows start from the same ligand placements. The three-way vote compares five orientations. One score emphasizes contact geometry and the predicted response to small displacements. Two others also measure how strongly nearby poses support each orientation. If all three disagree, the original selector decides. We then adjust the chosen pose using the other orientations.

The extra searches added 29 hits and raised the group mean another 2.74 points (paired 95% interval −0.88 to +6.38). This isolates their effect under the new scoring method. At 1 Å, the two steps added 43 and 52 hits respectively.

Compared with Truss, the expanded vote gained 196 cross-docks and lost 87. Its group average rose 4.96 points (paired 95% interval +1.87 to +8.55). The gains spanned 33 groups, with losses in five and ties in 54. Omitting the 18 groups represented by a single case left a 4.81-point gain. For redocking, the gain was 0.62 points (−2.43 to +3.64).

These are development comparisons. The intervals reuse the same 10,000 draws of protein groups and do not account for choosing among models. The physical evaluation used 24,511 distinct pose checks for the ten configurations that passed the distance screen or led a matched comparison. See `hairspring-gemini` and `hairspring-aphelion` in the [complete results](evidence/study.csv).
