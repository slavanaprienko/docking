# Copernicus · fitting an energy to the movement its scores predict

A promising alternative to selecting one of nine existing positions is to let several positions contribute to the final coordinates. On the training folds, the full Aphelion step from the two-expert agreement decision added 29 first poses within 2 Å. At 1 Å it lost 11. Both observations concern geometry only. This experiment asks whether we can learn a more accurate step without paying that price at tighter distances.

## The quantity to predict

Use the final, corrected coordinates of the first nine distinct orientations. Consider one of them the starting pose. For each competitor, permute symmetry-equivalent atoms to give the smallest displacement from this start and project that displacement onto the translation, rotation and torsion axes of the ligand. Describe the competitors using the same 358 inputs as Pleiades, including its intercept. Estimate one score per competitor, then multiply each competitor's vote by its distance weight. Use the Aphelion shell for this comparison. A second comparison uses the Gaussian local average to see whether the distance rule still matters once it is included in the fitting objective.

For each eligible start in a fitting example we know the actual displacement to the measured pose. Match symmetry-equivalent atoms separately for this target. Verify the distance against the pinned scorer. Store only inner products of the possible predicted displacements with each other and the measured one. This eliminates atom counts from the fit and makes the expected squared residual a quadratic function of the votes. An output remains one proposed motion, capped in the original coordinates, followed by the usual steric check.

## Training comparisons

Use the [same exclusions](PLAN.md) as the preceding selectors. A training pose for fold A coming from B must have upstream fits that exclude both A and B. Never use the decision of a selector trained on its own prediction. Use every fitting start up to 3.5 Å, dividing each example's weight over its starts and favoring the earlier ones. Compare equal example weights with square-root weights. Verify derivatives on synthetic examples.

* Fit the mean squared residual. Then emphasize the region around 2 Å with a smooth threshold loss on the squared residual. Keep a component at 1 Å as a check on the direction of the step. Limit the influence of cases that start far from either boundary.
* Compare using these weights for displacement only with using them to help decide which pose to start from. Include the direct smooth orientation likelihood in a joint fit. Use the original selector and the two-expert agreement choice only as frozen inference controls. Count every shared or additional coefficient against the 4,096 limit.
* Compare each coordinate result with the unmodified Aphelion step for that starting decision. Advance geometry leaders under the [paired rule](ALMAGEST.md) to physical scoring. Include controls for the new selector and report the geometry at 1 Å for every variant. No validation or additional data sources enter this experiment.

The objective uses a first-order approximation to the corrected coordinates. Steric checks, caps, finite rotations and changes in symmetry matching can all break it. Only a measured change after applying the true coordinate step qualifies as an improvement.

