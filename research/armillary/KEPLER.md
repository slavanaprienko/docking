# Kepler · train the vote on the pose we return

The most promising selector in the current development run uses both ring contacts and resistance to local motion. We trained it against correctness **before** the last step of the empirical potential. At inference we actually take that step. In addition, the score that supplies the votes for each orientation sees isolated placements during fitting. The final decision depends on a neighborhood of related placements.

## One consistent endpoint

Apply one step of the combined Libration potential to every available first-through-ninth orientation. Use the five single and ten double exclusions for this step. A training label can only come from a double exclusion. Keep the single-exclusion block separate until scoring frozen choices. Score the output through the same serializer, symmetry-aware RMSD and 20 physical checks as for Truss. Verify the original and ring-based decisions after correction and measure how often the last step changes the set of valid alternatives.

Fit the existing linear selectors first, using those corrected training labels in place of the earlier ones. Reuse the existing descriptors. Next compare adding the contact measurements **after** the correction and their changes from the starting point. Distinguish improvements due to the labels from those due to the representation. Preserve the full training protocol, including the original denominators.

## Teach a neighborhood to vote

Keep the 48 highest-scoring raw proposals under the original score for each nested case. Record which of them support each of the five or nine alternatives. A voter contributes according to the symmetry-aware distance to the orientation and its empirical energy. Estimate a correction to each voter's energy from contributions already present in the fitted score and in the shared motion potential. Apply the loss to the resulting vote for a physically valid orientation. This lets a group of slightly different poses earn credit together. A direct comparison uses the same evidence from only one placement. Test a fixed spatial vote, the learned vote and the control with no new vote. No extra coordinates are proposed in this experiment.

Keep [the same gate](PLAN.md) and include every comparison. Use the score after correction for both training and reporting here. Keep the original Truss selector available only at inference. A rule that decides whether to change its choice must count its weights too. No use of validation, release-test or external labels.
