# Estuary · which lessons from redocking transfer to cross-docking?

An early Caliper measurement exposed a large disagreement. Adding the midpoint measurements with penalty 0.05 increased geometric recovery on redocking from 681 to 728. On cross-docking it fell from 2,051 to 1,709. Position within the supplied box is informative in both settings, but a different molecule can determine the site in cross-docking. A model fitted jointly can take the wrong lesson from redocking.

The 948 redocking cases account for 38.78% of the sum of square-root case weights before the quality discount. The 3,521 cross-docks supply the rest. The current energy has 609 coefficients shared by both tasks.

## Change the training objective, keep the prediction interface

Compare these alternatives using only the permitted training partitions.

* Reproduce the current energy, then give redocking zero, one tenth or one third of its original fitting weight. Keep each task's relative weight across cases intact.
* Fit one common potential plus a correction that can contribute only to redocking **during training**. Test a correction limited to seven box-position terms, an expanded correction that can absorb the new box features as well, and a full 609-term correction. The last variation lets any physical contribution transfer only to the extent favored by regularization. Try equal and fivefold weaker regularization of the correction. At prediction time remove the correction. Use the common potential for both tasks, even on held redocking examples. A caller never supplies the task.
* Test whether the midpoint and all box observations remain harmful when fitted only to cross-docks. Use the Caliper penalty of 0.05 on the extra terms. This comparison distinguishes conflict between tasks from a general loss of predictive value.

Accumulate equations separately on each side of the task split. Verify all single and double exclusions. Preserve the Truss normalizations and discount on poor candidate sets. Count dimensions during fitting and at inference separately. The shared potential always needs at most 644 fitted terms. Report controls on both tasks, including 1 Å recovery.

Use the [Horizon rule](HORIZON.md) for selecting the best by cases and by groups among geometric votes that improve both. Apply the original motion and selector to both surviving energies, then check those first poses under the full [joint criterion](PLAN.md). If there is an improvement on the same inputs, test its use for ranking while preserving the original candidates.
