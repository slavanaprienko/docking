# Rhea · use the same evidence before and after selecting an orientation

In the [Cassini](CASSINI.md) comparison, allowing the most promising placements to move before voting and then rescoring with a shared contact potential improved both geometric endpoints. The first pose was within 2 Å for 2,212 cross-docks, up from 2,181. At 1 Å the count rose from 1,023 to 1,051. All five folds improved at 2 Å. A separate experiment, [Aphelion](ALMAGEST.md), gained 27 valid cross-docks by moving the selected pose toward nearby rivals. Do the two improvements add?

## Preserve the controls

Reconstruct the moved proposals with their original exclusions. Use up to nine orientations after the alternative energy votes. The original five must be a prefix. Verify Cassini's choice within 10⁻⁹ Å at every atom and require an identical serialized first pose. Compare the original Balance decision, the smooth probability over nine alternatives and an agreement decision over the original five. Use the held pose lists only for inference. This is a test of transferring a score learned on the original lists.

## Share the available parameters

The two placement scores cost 609 and 610 fitted values. Both use the same 1,944-parameter correction. The first motion and original fallback add 306 and 84. That leaves 543 coefficients under the 4,096 ceiling. Either Balance (330) or Pleiades (358) fits individually.

For agreement, leave Balance intact. Fit a second selector with the original Pleiades target but fewer inputs. Compare the 184 ring measurements plus the 28 neighborhood measurements with the 83 original observations plus 62 displacement responses and the same 28 neighborhood measurements. Each gets one intercept. Also test a sparse approximation to the full smooth score. Reuse the Balance coefficients with a single fitted multiplier. Identify at most 105 additional contributions by their residual variation on the permitted fitting lists and fit their values. Count **both** the selected index and its weight. Verify that the sum of fitted values stays within budget for every path.

## Compare motion and orientation

Use the same lists with and without the shell adjustment. Include the smooth and the original five-way decisions as individual alternatives. Test the concentrated vote after the decision with the original crest of the shell at 2 Å. Test an equal average of votes from the agreeing experts. Retain the original probability comparison as a control before changing how a motion is accepted. A case leader and a group leader that both exceed the frozen Cassini control on both geometric measures can advance. Verify the [release criteria](RELEASE.md) only after scoring the same returned pose on physical checks.
