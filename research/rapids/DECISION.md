# How we will choose Jade

This decision follows exploratory work on the five training folds. We have seen the shorter searches, including approximate results for pose agreement. We have also seen the effect of hydrogen contacts on a single-search model. We have **not** seen the joint scores for the two-search model, the rankings from the deepest search, or any Jade validation results.

## Primary candidate

Fit the linear energy on the search with seed 71 and the displacement field on the search with seed 17. Use the two searches together at inference. Retain their 48 highest-scoring poses, select a neighborhood and project the average pose onto rigid and torsional movements. Follow this with the fitted force and the steric correction. The two-search method ranked first in both of the simple pooling comparisons. Treat the second seed, 157, as a check on stability. Do not switch to it on the strength of one comparison.

The model has 373 energy coefficients and 306 displacement coefficients. Include the terminal hydrogen envelope if the full checks support the change across both tasks. Discard the earlier hydrogen placement that depended on the orientation of the input. Check whether the same pose correction gives the same coordinates after a rigid change of frame. The full search runs on an axis-aligned grid, so this test applies specifically to the correction.

## Remaining comparisons

A more expensive alternative searches 6,272 starting configurations. Try this alone, with the smaller search, and as part of a larger pool. We would consider changing the design for a gain of about a percentage point or more in the preliminary cross-docking screen, with a higher hit count and no clear loss on redocking. Verify any proposed replacement with the full checks. The comparison across seeds matters more than a small advantage for one configuration.

The [original plan](PLAN.md) sets the threshold for validation. Require at least five percentage points over the original 47.18% group average on the training folds. Look at gains and losses across groups, check the stricter 1 Å endpoint and redocking, and verify that the deployed calculation reproduces the selected predictions. Refit the chosen design from the training inputs. Freeze one program and its coefficients before measuring validation.

We aim for **55% valid first poses within 2 Å averaged over the validation cross-docking groups**. If this is reached, make a release decision based on that primary endpoint, the other validation outcomes and the data audit. Issue the test inputs only for a frozen release. A wide interval or a small paired difference limits what the result establishes about future proteins.
