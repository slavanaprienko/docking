# How Quartz compares CPU docking methods

The [study plan](PLAN.md) sets the decision criteria. The [driver](study.sh) runs each experiment on the same Headwaters 1.0 training handoff. All 4,469 examples have a prediction from a fit that excludes their protein group and the other examples purged by Headwaters. The five fits are for evaluation. A single prediction uses one fit.

## Where the candidates come from

We changed the search budget while keeping the fitted score and force field fixed. Each search begins with twice its breadth in random placements. Each round adds another batch equal to its breadth. The [native search](../../docking/tributary/native/search.hpp) minimizes on soft and hard grids, removes similar poses and finishes with a direct energy minimization. The number of attempts includes restarts and mutations. The output limit counts retained poses.

| Search | Seed | Grid spacing, Å | Breadth | Rounds | Attempts | Output limit |
|---|---:|---:|---:|---:|---:|---:|
| Shoal | 37 | 0.68 | 64 | 2 | 256 | 48 |
| First | 17 | 0.58 | 128 | 4 | 768 | 96 |
| Inlet | 71 | 0.49 | 128 | 4 | 768 | 96 |
| Reach | 71 | 0.45 | 256 | 8 | 2,560 | 192 |

**Jade** combines First and Reach. **Duet** combines First and Inlet. **Tide** and **Relay** start with First. They stop if no alternative at least 2.25 Å away has a third of the winner’s support. Otherwise Tide adds Reach and Relay adds Inlet. [Search settings and stopping rule](budgets.py)

The score has 373 coefficients fitted on Reach. The force field has 306 fitted on First. All 679 coefficients are shared across searches and poses. We count fitted coefficients used to make one prediction, including any second-stage selector. We report other choices such as seeds, distance cutoffs and penalties separately. None of these methods uses a neural network or a decision tree.

## How neighboring poses influence the prediction

[Jade](../../docking/rapids/ford.py) keeps the 48 highest individual scores, or all poses if fewer survive. It measures heavy-atom RMSD between poses in the receptor frame, allowing symmetry-equivalent atom assignments. It never rotates or translates one pose onto another to measure support.

1. Subtract the highest score and divide by the larger of 0.05 and the standard deviation of the scores across all candidates. Multiply by 2.5, clip below at −80, exponentiate and normalize across the retained poses.
2. For each potential winner, sum those weights times a Gaussian kernel on RMSD with width 1.05 Å. This sum is the support for its orientation.
3. For each selected orientation, compute a local average displacement with a multiplier of 2.0 and width 1.25 Å. Project the displacement onto translation, rotation and the ligand’s rotatable bonds. Limit the step to preserve local geometry.
4. Apply the fitted force correction. Retract from clashes and check clearance around ligand hydrogens. Apply the same corrections to each selection in the matched comparison.

[Fan](fan.py) selects in decreasing support order and skips any pose closer than 2.25 Å to a previous choice. Its alternatives use no extra coefficients. The individual-score and support-only controls refine up to nine poses without that exclusion. [Witness](witness.py) evaluates the resulting lists, including the raw versions before step 3. Each hit needs one pose that satisfies both checks. An RMSD hit and a physically valid pose at different ranks cannot count together.

## What extra searches bought

We repeated Reach with seeds 157, 313, 479, 659 and 839. Including the two original searches gives seven searches and 16,128 attempted placements. [Chorus](chorus.py) compares four ways to combine them.

- **Stack** merges all candidates, then applies Jade to the highest 48.
- **Chorus** gives each search equal weight. It computes support from up to 48 poses per search and chooses the highest mean. **Trio** uses this rule on First, Reach and the first additional search.
- **Accord** averages the logarithm of 0.03 plus each search’s support. This penalizes orientations with little support in some searches.
- **Soloists** gives each search a single vote at its preferred orientation. It uses the same 1.05 Å kernel to combine the votes.

Stack recovered 791 valid poses within 1 Å against Jade’s 760. Its group mean at 2 Å fell to 55.33%. Accord and Chorus reached 1,862 hits at 2 Å, 16 above Jade. None established a group-level gain over Jade.

## Learning to choose among refined poses

The inputs to the [selector](selector.py) depend on a fitted model. Generating the selector’s training examples with that same model fitted on those examples would contaminate the comparison. For each outer fold A and inner fold B, we refit the score and force terms on the intersection of their permitted training sets. We use that fit to predict examples from B allowed in A’s training set. The ten distinct [intersections](nested.py) share no held-out examples with either fold. Only the outer fit supplies the final check poses.

The first six selectors fit a linear score normalized across alternatives from the same query. Their training target favors small RMSD with a bonus at 2 Å. A steric clearance ratio below 0.75 moves the fitting target outside the cutoff. This is an inexpensive proxy. The reported recoveries use the full physical checks.

| Selector | Measurements added to the row above | Fitted coefficients in total |
|---|---|---:|
| Support | Relative support for each orientation | 744 |
| Parts | Agreement on positions of individual atoms | 776 |
| Movement | Displacement and clearance during refinement | 806 |
| After | Contacts after movement | 914 |
| Jasper | Changes in contacts | 956 |
| Shrink | Same as Jasper, ridge penalty 0.15 instead of 0.03 | 956 |

Three [pairwise selectors](duel.py) use 277 differences from the leading pose and one intercept, for 957 fitted coefficients in total. Tack fits the expected change in recovery with squared error. Duel fits logistic regression on pairs where exactly one alternative meets the training target. Second restricts that comparison to the first two distinct orientations. A challenger must have a positive predicted advantage to replace the leader.

## Which designs we stopped early

We screened alternative energies using geometry alone. The table gives the best group mean for each family under this screen. Each is an upper bound on the corresponding physically valid rate for those same outputs. Even the upper bounds fell short of the target. The [distance results](evidence/distances.json) include all variants.

| Energy | Change from Jade | Group mean within 2 Å | Cases within 2 Å |
|---|---|---:|---:|
| Jade | Control | 57.48% | 1,856 |
| [Lode](lode.py) | Fit probabilities within each query, including a loss that rewards any close pose | 52.87% | 1,793 |
| [Mica](mica.py) | Fit 300 local terms to individual atom placements and combine them with the original score | 55.62% | 1,854 |
| [Prism](prism.py) | Allow contact weights to depend on the pocket and query | 56.63% | 1,847 |
| [Gimbal](gimbal.py) | Fit against decoys with similar shape, placement or contacts | 56.22% | 1,848 |

## Interpreting failures and uncertainty

The [alignment diagnostic](bearing.py) first tests a translation and then the best proper rigid transformation under each allowed correspondence. A failure after both indicates that the predicted internal conformation cannot meet 2 Å under those mappings. Success after alignment says nothing about whether that placement would pass the physical checks. We only perform this analysis after prediction.

The [paired counts](evidence/paired.json) give the number of hits for each shortlist in each anonymous protein group. A column named `A_to_B` counts cases successful in both lists. Subtract that count from B for gains and from A for losses. The [verifier](verify.py) reconstructs the rates, pairwise differences and 95% intervals. See the [reproduction guide](REPRODUCE.md) for the timing protocol and selection caveats.

Columns such as `rotation_5` count misses of a given kind with at least one valid answer among the first five orientations. To measure a category’s contribution to potential recovery, divide that column by all cases in the group and average those fractions over the groups, including zeros. The categories partition the additional hits at each list length.
