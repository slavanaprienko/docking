# Frostline · does the receptor carry a trace of the missing ligand?

A bound molecule can contact a side chain that otherwise has little support in the protein. Our hypothesis is that the crystallographic displacement of such an atom may be smaller than expected from its visible neighbors. Can that discrepancy predict where a query belongs?

The test uses the B-factors of protein atoms present in the supplied PDB. It cannot inspect the reference ligand, its displacement parameters, the query position, a PDB identifier, the name of a protein group or another structure. A [guide to structural bioinformatics](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1013094) describes the effects of disorder, resolution and refinement on these observations. The interpretation of an individual value is ambiguous. The numbers in a predicted structure may represent confidence instead. This study concerns crystal structures and cannot establish generality to models with other kinds of annotations.

## A prediction local to one protein

* Match selected protein atoms by coordinate. Ignore nonprotein records. Mask absent, nonpositive, ambiguous and constant measurements. Do not use occupancy, residue identifiers, global raw magnitudes or atom serials as scores.
* Normalize the log of the displacement parameter within the supplied receptor. Estimate how much each atom differs from neighbors outside the same residue and from the rest of its own residue.
* Fit a small ridge regression separately inside each receptor. Predict the normalized value from the atom class, backbone membership and surrounding protein density. Exclude the entire residue from its own fit. This calculation sees neither ligand nor training case outcomes. Count its fitted dimension explicitly. A prediction for a proposed pose asks whether the apparent discrepancy decreases if ligand atoms complete the local packing. This is an empirical test of one hypothesis. It is not a measurement of binding free energy.
* Compare with two controls. A packing-only model has no experimental displacement input. A permutation within similar receptor atoms breaks the link between displacement and position. Keep this diagnostic out of the main results.

## Comparison

Begin with the same five or nine orientations as the other selectors. Test the packing control, normalized B-factors alone, local and fitted residuals, and their combination with ring contacts. Repeat any promising result on every sampled position with a refitted empirical potential. Use the same eligibility rule as [Horizon](HORIZON.md) for the physical follow-up. Log the number of proteins with usable variation, the additional cost and all results on the training folds. Preserve the [original objective](PLAN.md) and separate redocking from cross-docking.
