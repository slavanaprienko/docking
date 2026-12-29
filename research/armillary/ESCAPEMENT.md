# Escapement · do orientation and precision gains add up?

Two results stood out for different reasons. The nine-orientation ring selector improved the number of valid first poses at 2 Å by 24. The one-step correction trained on both measured and sampled displacements improved the 1 Å count by 39. One selects a different pose. The other makes a small movement. Their errors could be correlated.

## Fixed combinations

Reproduce the original Truss coordinates, then the two conservative ring selectors on either five or nine orientations. Keep the same threshold of 1.25. For each chosen pose, apply a single step of the combined Libration correction. Compare a step fitted to search proposals alone. Verify the correction for every unchanged Truss choice against the original [Libration](LIBRATION.md) run. Report both combinations at both cutoffs with full physical checks. Cost is 1,267 + 1,944 = 3,211 coefficients. No fitted choice among these outcomes is permitted.

## Can a good pose resist a small push?

A separate comparison will test using the *response* to local movement as evidence before selecting a pose. Predict the energy, allowed motion, steric correction and improvement in energy locally. Use the same single empirical potential throughout a run. Retain the scores both for the pose overall and for individual parts of the ligand. Use the 15 purged fits for all inputs to a new selector. Test the energy alone, mobility alone and both on the same unmodified candidates. Include a comparison with aromatic contacts. The output in this second experiment is still the original pose chosen by the rule. Only then consider combining the choice with movement.

See the [development criteria](PLAN.md). These follow-ups use already inspected training results. A result on a one-case group counts as an entire group, so also report sensitivity to their exclusion for leading comparisons.

## Follow-up with shared weights

The full response score with ring contacts recovered 2,164 first poses on the five-orientation comparison and 2,168 in the nine-orientation pair comparison. The five-orientation model had the higher group mean of the two. Reuse that identical potential to move the chosen pose. Freeze both previous five- and nine-way conservative settings (first, margin 1.25) and their paired settings (pair, margin 0.5). Compare the corrected outputs with the original correction on Truss. Repeat the physical checks wherever a case has a position we have not already evaluated.

The score has 609 coefficients for raw placement, 306 for the initial adjustment, 84 for the original choice, 330 for the new selector and 1,944 for the contact potential. The potential used to measure response and to move the selected pose must have the same coefficients. That costs 3,273 values in total.
