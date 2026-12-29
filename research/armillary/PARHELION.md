# Does recognizing a well-placed atom help select a whole ligand?

Two selectors that estimated the value of switching to another orientation failed to improve both first-pose measures. Every placement of a query receives one outcome, even when one end fits and the other points in the wrong direction. We can ask a more precise question on training cases. For this particular ligand atom, which of the proposed local environments most closely resembles the environment of its measured position?

## Parhelion

Keep the six-search and Jade shortlists fixed. Describe the neighborhood of each query heavy atom by its contact distances, protein partner types, solvent exposure, angular complementarity, competition for polar contacts and local packing. Compute these measurements on each submitted pose with no access to the target. They must be invariant to a simultaneous rigid movement of the ligand and receptor.

Construct continuous targets on the fitting side only. A query atom can be equivalent to other atoms of the same molecule. Find a single graph-preserving permutation for the whole pose using the receptor frame. Never superimpose or fit the pose onto the answer. Use the resulting per-atom errors as a training signal, separate from the official pose verdict. The published comparison always requires the same heavy-atom RMSD and 20 physical checks on one actual pose.

Test a small set of fitted potentials. Compare fitting the shared observations to a whole-pose outcome, to per-atom proximity, and to both. Include a control in which the atom types share the same local terms. Evaluate when to give an orientation credit for many well-placed atoms and when a badly placed polar or buried atom should outweigh them. Test whether the atom score can stand alone and whether adding the original score helps. Count the parameters used to generate both shortlists.

Each primary comparison uses all five purged training folds. For an outer group A and training group B, generate the fitting lists with both exclusions. Fit local and whole-pose losses in the same solve to avoid feeding in-sample scores into a downstream fit. Keep test structures, external benchmarks and validation shut. Apply the unchanged [release criteria](PLAN.md).

## Why check the atom correspondence separately?

A single distance can hide an ambiguity about which atom occupies a site. The first auxiliary task used stereochemistry-preserving automorphisms of the sanitized query. The benchmark measures the geometry of serialized molecules. [RDKit's implementation](https://github.com/rdkit/rdkit/blob/Release_2024_09_1/Code/GraphMol/MolAlign/AlignMolecules.cpp#L24-L81) allows either bond order for certain terminal groups and matches the resulting probe without a chirality constraint. The benchmark tests stereochemistry separately. Its graph representation and the initial auxiliary representation do not always admit the same correspondences.

Among 201,152 fitting poses, the first auxiliary assignment changed the implied RMSD by more than 0.001 Å in 54,047 instances. It moved 1,121 poses inside 2 Å and 444 outside. These were differences in an auxiliary training task. The published results, routing labels and outer physical checks always used the benchmark convention.

[Ambit](ambit.py) reconstructs the per-atom errors from a whole-graph correspondence in that same receptor frame. Direct matching worked for 2,342 queries. Another 2,127 needed the scoring library's charge normalization. The maximum deviation from the pinned RMSD was less than 10⁻¹³ Å across all 201,152 placements. No case crossed the 2 Å boundary. This check uses scalar distances to reject any mismatch. It never chooses a mapping by fitting a distance. Both versions of the training task remain in the results.
