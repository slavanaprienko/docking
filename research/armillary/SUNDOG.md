# When two planes face each other

Among the 609 cross-docks that Truss missed despite having a valid answer in its first five orientations, 358 had a rival of nearly the same shape. [Silhouette](silhouette.py) measured that difference with the cheapest one-to-one pairing of atom positions. It kept the receptor coordinate frame fixed and allowed the pairing to ignore element identity. In 225 of those 358 cases the shapes still matched within 2 Å when the pairing had to preserve elements. Distinguishing the identities of isolated atoms leaves much of this question open.

## Hypothesis

The distance to one aromatic carbon cannot tell us whether one ring faces the edge of a second ring or lies above it. [A survey of aromatic contacts in crystal structures](https://pubmed.ncbi.nlm.nih.gov/26370211/) distinguishes several geometries. We will test whether those distinctions help choose between competing ligand orientations. All distances and widths in this experiment define empirical features. The sign and magnitude of a contact's contribution are learned on training cases.

* Build the planes of aromatic rings and carbonyl groups using the geometry of the individual proposed pose and receptor. Measure face, edge, axial offset and tilt separately. Include interactions between rings and ions, polar groups and nonpolar atoms. Measure the direction of carbonyl pairs. Ignore unavailable or degenerate planes. Preserve invariance to the direction chosen for a ring normal.
* Compare a distance-only model, plane contacts alone, ring and atom interactions and their combination. Fit them on the same candidate sets as the Truss selector, with a matched control using its original measurements. Count gains and regressions over the actual Truss decision. Fixed proposals isolate ranking from changes to sampling.
* Retain the masked atom comparison as a separate experiment. If atom and group measurements improve different decisions, test their combination with the same exclusions. A combined fit must count all its coefficients.

Only the five purged Headwaters training folds may supply data. Every assessment uses the [original criterion](PLAN.md), with failures in the denominator. Keep all trials in the record.

## Follow-up after observing both experts

The nine-orientation ring comparison rescued 48 cases and lost 29 against Truss. The Oriel comparison with occupancy rescued 24 and lost 14. Both used a margin of 1.25. Only five rescues and three losses coincided. If we had the answer in advance, we could recover 2,201 cases by picking among these two winners and Truss. That is still short of the 2,240 cases required for validation. We will let both sets of measurements influence **every orientation** instead.

Coronet tests two rules on the same five or nine poses. Average the logits from the two previously trained models, or refit one linear comparison on the union of their observations. The average can be folded into one coefficient vector at deployment. Count every fitted value in the two separate models here, sharing only the initial score, motion and fallback. Use the same first-versus-other and all-pairs objectives and the same three margins as the separate experiments. Check the archived picks of both separate models, down to every case, before evaluating a combination. Use only the training partitions and compare the stronger two pieces to the combination under the original verifier.
