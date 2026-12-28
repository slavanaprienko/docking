# Rapids

## What counts as success?

The goal for the next box-only CPU method is 55% physically valid first poses within 2 Å, giving every protein group equal weight on Headwaters cross-docking. Use fewer than 1,000 fitted coefficients for the entire production path. No neural networks, decision trees, imported docking weights, other training data or reference ligand. We may reuse the fresh Rill search and the ideas from Flint. Report end-to-end time on one CPU thread. Following a change in the project brief, speed is secondary to accuracy. The one-second goal in the [earlier proposal](../tributary/PROGRESSION.md) is now descriptive.

The current small-model training baseline is 47.18% for linear ranking alone. Compare against this exact control on the same five Headwaters folds. Seek at least a five percentage point gain and examine whether it extends to many proteins. Use first-pose success, misses, stricter 1 Å hits, redocking and the fraction passing physical checks. Keep all candidates and failures in each comparison. Report paired 95% intervals resampling whole groups. These are development estimates. Avoid using the validation and test sets to choose individual terms.

## Which ideas will we test first?

1. **Measure the missed opportunities.** Match the registered RMSD calculation on training pools. Track losses from search, ranking, ligand strain and protein clashes separately. Estimate the value of extra search on the cases that need it.
2. **Constrain movements.** Let the fitted displacement field suggest a movement, then enforce excluded volume in the ligand’s rigid and torsion coordinates. Check whether the extra close hits survive the physical checks.
3. **Learn which contacts matter.** Test more detailed directional chemistry, the fit between a ligand and the cavity, torsional strain, and local agreement between independently generated poses. Fit small, traceable scores on the allowed training examples. Disclose any nonlinearity, hyperparameters and fit size.
4. **Spend time on accuracy.** Explore more trajectories, alternative conformers, interaction strengths and pose refinement. Compare ranking on a fixed pool separately from changes to sampling.

Generate candidates from the input triple. Fit on each supplied fitting subset and omit its purge rows. An optimization that uses fitted parameters must regenerate its outputs with the correct fit for each check fold. Keep the standard controls. Never use an all-data fit to estimate training-fold performance. Fast geometry and steric screens help choose what to try, but only the full registered checks count toward the target.

## When to go further

Freeze a qualified design on training before running validation. Compare its held-out validation result with the existing frozen small model. Report setbacks as well as gains. The 985-case release test and the original external benchmarks stay closed until we have a candidate that warrants release. At that stage record the exact binary or source bundle, weights, command, data and handling of failures, follow the Headwaters release protocol and report the outcome even if disappointing. Exclude expanded panels containing training additions.
