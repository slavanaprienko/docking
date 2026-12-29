# Vernier · which measurements distinguish two poses in the same place?

This is an explanatory audit of saved predictions after the Truss freeze. We already know the overall Optic, Rivet and Dewpoint outcomes, including the number of Truss regressions their candidate lists could recover. We have not yet counted the pairwise comparisons below. There is no fitting or change to inference.

## Pairs

Use the original Optic list of up to five refined placements from the excluded fold of each Headwaters training example. Compare every physically valid pose within 2 Å with every pose over 3 Å from the experimental position. The gap avoids classifying a barely missed cutoff as a clear error. Archive all such pairs as one comparison. For the main comparison additionally require these conditions.

- The centroids of the two predicted ligands must lie within 1 Å of each other.
- The two predicted conformations must agree within 1 Å RMSD after a proper rigid alignment without reflection.
- The two predictions must differ by at least 2 Å RMSD in the receptor frame.

All three filters use the original heavy-atom order, with no relabelling. The original success and distance labels use the official symmetry treatment. These pairs emphasize changes of orientation. They need not be exact end-for-end flips. Retain all cross-docking cases with qualifying pairs. Report redocking separately. Include the small and positively charged ligand subsets, actual Truss errors and the subset of those errors where Jade succeeded. Conditioning on outcomes is only for diagnosis.

## Measurements

Record which member scores higher for each measurement. Use the original search support and fitted candidate score as controls. Compare the following pairs in the stated direction.

1. Directional hydrogen bonding minus a compatible radial contact.
2. Apolar surface contact minus total surface contact.
3. A one-to-one assignment minus the best site for each ligand atom with reuse allowed.
4. Replacing a predicted water with a compatible polar atom minus forming an explicit bridge.

Also count nonpolar packing, buried unsatisfied ligand or protein groups, polar surface satisfaction, direct bonds under the competing bridge model and water displacement without a direct replacement. Reverse the sign for unsatisfied sites and uncompensated displacement. No measurement uses the experimental position to determine its value.

Each case receives one vote split equally over its pairs. Give half credit for ties within 0.000001 in the original units. Average cases within a protein group, then groups equally. For each measurement and paired difference, report 95% intervals by resampling protein groups 10,000 times with seed 17. Show denominators. Report tie frequency. Use the original physical evaluations and both archived matrices without recomputing contacts. Preserve only anonymous counts and provenance.

The result is the probability that a measurement favors the good member under this sampling rule. It measures separation within deliberately selected pairs. This audit cannot estimate overall pose recovery, the gain from adding a coefficient or causation. Intervals are descriptive. Pay particular attention to the number of represented protein groups.
