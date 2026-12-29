# What does the ligand cover on the receptor?

The released [surface score](../../docking/keystone/skin.cpp) starts from ligand atoms. A protruding ligand group may make good contacts even when a nearby pocket remains empty. Starting on the receptor changes the area that contributes to the score. It also exposes competition between ligand groups for the same contact patch.

## Penumbra

Construct the receptor quadrature from its heavy atoms before evaluating a single pose. Use local molecular axes, measure which directions are open to a water-sized probe and distinguish solvent exposure from close contact. For each proposed pose, identify the nearest ligand surface at each exposed point. Measure the covered area by distance, opposed surface normals, chemical compatibility and whether the patch was accessible to solvent. Test the cost of covering a polar site without making a complementary contact. Test a separate description of places where a modeled water could remain between two polar partners. These are empirical geometric terms. A probe position is not evidence of an observed water molecule.

The strongest previous change involved refitting the physical score on identical placements. Repeat that test before altering the sampler. First verify the original 609-term fit and geometric baseline. Add the receptor surface measurements and refit on the same training rows with the same loss. Compare to a score using the same surface without atom identities, and then add local polarity, packing and water terms. Measure whether the new score changes the orientation that leads after the spatial vote and which geometries survive the cut. Keep the energy additive and small enough to use directly in the CPU engine.

Use only the five Headwaters training folds with their chemical purges. Preserve all original controls, report attempted variants and keep the physical [decision criteria](PLAN.md). No release can be triggered by geometric coverage or by a synthetic test. The goal is a reproducible gain over Truss on both first-pose measures.
