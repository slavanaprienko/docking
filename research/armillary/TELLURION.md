# Can the query and pocket adjust the score?

The original router committed to a whole procedure before docking. Its best pocket and ligand comparisons did little to improve Truss. A different question is whether a single **interaction** should have the same weight everywhere. For example, many similar placements from a long flexible molecule need not mean the same thing as agreement on a rigid ligand.

## Tellurion

Use the same five and nine corrected alternatives as [Kepler](KEPLER.md). Allow the weight of a physical term to vary linearly with global properties of the molecule, the empty pocket, or both. Use the projections of the original empirical terms on the 48 supporting placements, the margin of the spatial vote and the expected contact and response scores. Compare each with a score with the same inputs and constant slopes. Include a variant conditioned on the disagreement between the placement scores within this one query. Hold the original pairwise training loss fixed. Include the full parameter budget of the correction, original selector when retained, intercepts and products.

Obtain global centering and scaling from the permitted fitting partition only. Absorb both into an equivalent model on unscaled inputs, and require numerical agreement when applying it to the check partition. Report both raw count and the average across all protein groups.

## Latitude

The other use for a conditional weight is to decide which placements even reach the selector. Change the original score before the first 48 are selected. Interact the energy terms with input descriptors computed before any search or with the dispersion of each term across the candidate list. Estimate those contributions on the same cases, placements and targets as the original score. The intercept score must reproduce the registered energy without interactions. Carry these comparisons through the same geometry check as [Horizon](HORIZON.md). The case leader and protein-group leader among models that improve both will be eligible for a physical evaluation.

Use the same five purged training folds throughout. Any changing coefficient must be calculable solely from the single query, protein and numerical box. Receptor identity, membership of a particular group, task and past outcomes on that receptor cannot change the score.

