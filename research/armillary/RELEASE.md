# Criteria for advancing one candidate to release evaluation

The [development criteria](PLAN.md) precede the Armillary measurements. Use a single frozen candidate for a release evaluation. A release request does not change any threshold. The development comparisons use the five purged training folds of Headwaters 1.0.0. Public results from the previous release establish the control. They cannot select a new model.

## Choose and freeze

1. Run all promised comparisons in each active investigation. Count each model on all 3,521 cross-docks and all 948 redocks. Require the physical verdict on the same first pose as the distance. A geometric screen can save evaluation time. It cannot qualify a model.
2. Apply [the eligibility function](verify.py) to every frozen prediction with physical verdicts. Require at least 67.25% across 92 cross-docking groups, at least 2,240 successful cross-docks, at least 972 valid poses within 1 Å, improvement in the group mean in at least four of five folds and a strictly positive lower paired 95% bound over Truss. Require a redocking group mean no more than two percentage points below Truss. The parameter budget including all deployed scoring functions and selectors is 4,096 fitted coefficients. In case several models pass, order by cross-docking group mean, then valid count, count at 1 Å, fewer coefficients and model name.
3. Verify the chosen implementation from a fresh receptor, query and box. The standalone model may see neither cached placements nor any other query. Reproduce the frozen pose hashes and measure end-to-end latency. A discrepancy requires investigation before the freeze. Preserve a separate Truss comparison.
4. Fit the chosen recipe on the training data. Every training example used for a downstream fit comes from one out-of-fold prediction. Archive a reproducible runtime, the fitted coefficients, a hash of the training evidence, the command, the dependency versions and the validation decision rule. Preserve the source commit and archive digest.

## Validation, then test

The custodian supplies validation inputs without labels to the isolated prediction worker. Return one first pose per case, preserving all failures. Seal the output. Compare with the frozen Truss validation predictions on exactly the same 366 cross-docks and 241 redocks. The Headwaters validation decision requires a higher cross-docking protein-group average than Truss, an average above 55% and no more than two percentage points lost on redocking. Use the same scoring stack and 10,000 paired bootstrap draws of protein groups with seed 17. Publish both outcomes. If the candidate misses, record the failed decision and stop this release evaluation.

Only a passing validation and authorization to publish permit the custodian to issue a release test. Use the unchanged inference archive. Report the outcome and uncertainty even when the test gain is smaller than the validation gain or reverses. Keep the custodian's aggregate-only rule. Run eligible original benchmarks on the same frozen model afterward. Historical comparisons and the Headwaters development folds are distinct evidence. Neither serves as an untouched release test.
