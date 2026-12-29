# Which evidence should an ensemble combine?

The best possible choice between the first poses from Truss and Jade rescues 137 of 1,387 missed cross-docks. To pass the development gate on pooled cases alone, a router would have to preserve at least 106 of those 137 gains after subtracting its losses. The best possible choice from the first three proposals from each shorter run plus Truss rescues 602. These upper limits use outcomes, so they describe the candidates and cannot serve as predicted results.

The pilot that used two shorter lists to learn a rule for Truss has yet to improve group recovery and case count together by a meaningful amount. We will now work from all six searches. The [development criteria](PLAN.md) remain unchanged.

## Controls

* Regenerate the six unfitted searches from a receptor, one query and a box. Require identical bytes for the original Reach search archive and the Truss first SDF in each case. A Mac run that cannot reproduce the Linux archives cannot inherit their labels.
* Attach distance labels only to each completed, hashed search. Check the Reach subset against the original scoring calculation. Repeat the five outer fits and compare their coefficients to Truss. Apply the exact fitting procedure in each of the ten double exclusions to construct training examples for a new selector.
* For any orientation suggested by a learned model, withhold the case's check fold, the outer check fold and every relevant purged case. Never use the original 84-weight selector as a training feature. An outer selector can have seen a fitting example's answer.
* A raw-pool distance is a geometric diagnostic. We must also perform the local coordinate adjustment, write the proposed pose, and evaluate that pose with the pinned scorer before comparing recovery with Truss.

## Experiments

1. **Equinox.** Compare the original score fitted on Reach with fits on all six lists, holding search effort and descriptors constant. Test a loss that puts more weight on competing orientations near the top, where small differences in score matter most.
2. **Asterism.** Ask whether the searches agree about the same rigid ligand fragments. Preserve graph symmetry. Measure support separately for rings, mobile substituents, polar atoms and the whole ligand. A search gets one vote per placement. Also compare by starting shape because the six lists have only four sources of internal geometry. Compare this evidence against score and whole-pose agreement on identical lists.
3. **Armillary.** Measure whether a pose satisfies favorable chemical sites derived from the receptor. Include buried unsatisfied sites and compare with a simpler count of matching contacts. Test whether a second search places the same ligand group at the same chemically suitable site.
4. **Joint selection.** Compare a rule using only properties of the pocket and ligand with one that can see the actual alternatives. If a model spends extra computation to rescue a few difficult cases, report every previously correct choice it loses. Keep any downstream fit independent of the cases used to propose its training examples.

We will keep predictions and distance labels separate, describe transfer approximations, and preserve negative findings in the experiment ledger. Limit parameter counts to the full inference path, including all independent scoring and selection models it uses. No validation, test or public benchmark labels enter this work.
