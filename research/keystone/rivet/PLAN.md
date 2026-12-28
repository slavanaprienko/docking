# Rivet · can one protein atom explain several ligand contacts?

This is a new diagnostic on the **Headwaters training folds only**. It follows the Truss freeze. Its hypotheses come from the [literature review](../LITERATURE.md) and the pattern of errors in purged training predictions. The frozen Truss coefficients, predictions, validation and release records stay fixed. There will be no new validation, test or benchmark evaluation for this diagnostic.

## Primary comparison

Use the previously saved three-search Optic lists. The original upstream fit has 609 energy coefficients and 306 for coordinate correction. The selector has 83 measurements plus a switch intercept. Compare the same fitting procedure on the same candidate lists, with one change. Replace 14 atom-type surface terms facing the receptor and two compressed-surface totals (all and nonpolar) with 16 summaries of the best assignment between ligand groups and protein sites. Both paths use 999 coefficients.

Use the original five purged folds. For every outer fold, obtain selector training data from the fits that exclude both that fold and the fold containing the example. Reproduce the original choice indices from the feature archive. Keep the existing regularized logistic fit, case weights, within-fit scaling, physical proxy and five-choice limit. Save all choices and model commitments before attaching physical evaluations. Count every example.

The primary outcome is the difference in valid first-pose recovery within 2 Å, averaged across the 92 cross-docking protein groups. Report the paired 95% bootstrap interval and all five fold changes. Also show case counts, hits within 1 Å, redocking and both gains and losses. Check at most 17 heavy atoms, positive formal charge, flexible ligands and large rings as diagnostics. Check how many Truss errors the separate Optic lists could possibly resolve. That ceiling uses the answer and cannot be reported as a prediction.

## Site and assignment controls

Identify typed protein sites from the receptor alone. Use directional compatibility, proximity, charge and nonpolar packing. Interest centers on four chemical roles, four measures of buried demand, directional cost, competition, separation and ambiguity of matches, and four responses to small rotations. Each endpoint can participate at most once in the constrained assignment. This is a deliberately simple occupancy model. Multivalent groups are an obvious limitation. Compare it with independent choices allowing several ligand atoms to claim the same protein atom.

Keep controls for the original selector, dropping the 16 terms, replacing them with independent matches, and retaining all the original terms alongside the new constrained block (1,015 fitted coefficients). Compare each on the same lists. No tuning on the verification labels, no change to the search and no claim about a six-search refit from this experiment.
