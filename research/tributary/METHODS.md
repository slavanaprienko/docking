# How the three engines choose a pose

Headwaters asks for a single ligand pose in the coordinate frame of a supplied receptor. The model gets a receptor PDB, a query conformer in SDF, and the center and full side lengths of a box. The input omits the reference ligand and the experimental query pose. Prediction uses no protein identifier, task, or fold number. A successful first pose must satisfy the Headwaters geometry and physical checks together.

We wrote a new search kernel and fit two rankers on its own mistakes. The three engines share the **same search**. This makes it possible to measure the effect of ranking independently of the number of candidate poses.

## Rill

Rill uses an empirical potential with hand-set constants. It has no fitted weights. We reset the random stream to seed 17 at the start of every call.

1. [Prepare the molecules](../../docking/tributary/chemistry.py). Keep the first protein model, omit water and hydrogen atoms, and accept blank, A, or 1 alternate locations. Keep the first accepted occurrence of each atom. Include recognized cofactors and metals within a margin of 13 Å around the box. Use residue and atom names to assign chemical types. Read the query as one connected 3D conformer, remove hydrogen atoms, subtract its centroid, and find rotatable bonds. Keep rings and amide bonds fixed.
2. [Build the field](../../docking/tributary/native/field.hpp). Tabulate repulsion, attraction, hydrophobic and polar contacts, screened ionic interactions, and metal contacts. Charge classes approximate the local chemistry. The search uses a 0.58 Å grid and a 7.5 Å interaction cutoff.
3. [Generate and refine poses](../../docking/tributary/native/search.hpp). Try random orientations and place one or two compatible ligand atoms at minima in the receptor field. Vary acyclic torsions. Alternate changes in translation, rotation, and torsion with [local minimization](../../docking/tributary/native/minimize.hpp). Retain distinct low-energy poses through four rounds of perturbation and restart. The standard search attempts 768 placements and refinements in total. These attempts include descendants of earlier poses.
4. Minimize the surviving poses against individual receptor atoms. Remove geometrically redundant solutions and retain up to 96. Rill returns the lowest-energy pose first. Its units are internal ranking units. We did not calibrate them to binding affinity.

The receptor stays fixed. Hydrogen bonding in the search uses atom types and distance. The rankers can also use angular measurements. The code does not estimate pKa, run molecular dynamics, or try alternative protein conformations.

## Flint

Flint scores differences between poses of **one ligand**. A molecule with 96 poses contributes a single weighted training example with 96 alternatives. No affinity or activity labels enter the fit.

The [measurement code](../../docking/tributary/native/contacts.hpp) produces 775 values. Flint excludes 147 residue-specific values. It still uses residue chemistry to assign atom types and distinguish backbone from side-chain contacts.

| Scoring terms | Count | Examples |
|---|---:|---|
| Energy | 2 | Total and external Rill scores |
| Position in the box | 7 | Centroid offset and distances to the center |
| Internal geometry | 35 | Strain, torsion, internal contacts, and extent |
| Contact geometry | 56 | Angular hydrogen bonds, clashes, and electrostatic contacts |
| Depth and packing | 33 | Burial, exposure, and unsatisfied polar groups |
| Atom pairs | 363 | 11 ligand classes × 11 receptor classes × 3 radial functions |
| Ligand atom environments | 132 | 11 classes × 12 local measurements |
| **Linear score** | **628** | One coefficient per retained quantity |

The [training loss](flint.py) uses a target of `0.6 exp(−0.5 (d / 1.5)²) + 0.4 𝟙[d ≤ 2]`, where `d` is symmetry-aware RMSD in Å. The first part distinguishes close poses. The second rewards reaching the evaluation threshold. We center the measurements and target within each pool. This gives the same least-squares ordering problem as fitting all within-pool pairwise differences with the corresponding case weights.

We scale the target by its within-pool standard deviation with a floor of 0.075, discount pools where all poses are far from the label, and use the square root of each supplied case weight. A diagonal ridge penalty of 0.03 stabilizes sparse measurements. The fit uses no per-target intercept, saved feature scaling, or query library. Inference takes a dot product and selects the highest score.

## Canopy

[Canopy](canopy.py) adds a LambdaRank model with 256 trees of up to 15 leaves each. Each pose has the full 775 measurements, their 775 within-pool contrasts, and 11 measurements of energy and agreement with other poses. All contrasts use only the current pool. A training case defines one ranking group.

For fitting, we retain up to 40 alternatives sampled across the Rill ordering, plus every sampled training pose within 2.5 Å. This extra selection uses labels **only on the fitting side**. The check and validation runs rank every retained pose. The tree targets use distance thresholds at 1, 2, 3, and 4 Å. The fit uses a learning rate of 0.07, 47 histogram bins, feature fraction 0.32, and seed 17.

We standardize each model's scores within the query and average Flint and the tree score with equal weight. The [inference code](../../docking/tributary/forest.py) reads numerical tree nodes. The full fit has 7,424 nodes. Canopy also uses Flint and Eddy, so the 934-coefficient limit applies to Flint alone.

## Eddy

For Flint and Canopy, [Eddy](../../docking/tributary/eddy.py) adjusts the selected pose once. The model represents displacement as the sum of 300 radial vector fields and six terms for the box center, compactness, and crowding. Projection through a damped Jacobian converts the field to translation, rotation, and changes in free torsion angles. The update limits the largest first-order atomic displacement to 0.65 Å and each angular increment to 0.32 radians. It preserves covalent lengths and angles by construction.

We [fit the displacement](eddy.py) to actual Rill poses near a training label. For each candidate we choose the closest allowed atom correspondence before computing the residual. We combine up to five low-energy poses within 3.5 Å with up to three of the closest sampled poses, omitting distant matches. Each fitting round accumulates statistics only for its permitted cases. In the final fit 4,240 of 4,469 cases supplied usable displacement examples. The other cases still contributed to ranking.

Flint has **934 fitted coefficients** in total, 628 for ranking and 306 for movement. There are also hand-chosen constants, search settings, and hyperparameters selected during development. A low parameter count alone cannot establish generalization.

## Scope

* Search and ranking operate on a single input conformer with fixed ring geometry. The search compares poses using up to 256 stereochemistry-preserving automorphisms. The training RMSD calculation permits up to 100,000 matches and symmetrizes conjugated terminal groups. The official judge scores the written SDF independently.
* The box is informative. It enters candidate generation, several ranking terms, and the displacement field. We assess docking at a known site. The study does not measure blind pocket finding, binding affinity, or enrichment in a virtual screen.
* A predicted pose can be plausible and still differ from the one deposited structure used as the label. The endpoint measures recovery of that structure.
* The models only saw the training part of the Headwaters 1.0.0 distribution. The development protocol, trial results, and validation results describe the evidence for generalization. A separate release evaluation remains reserved.

## Did search distort the ligand?

We compared all 420,213 retained training poses with their starting conformers before SDF rounding. Across 12,905,501 bond lengths and 18,375,224 distances spanning two bonds, the largest absolute change was below 3 × 10⁻¹² Å. None of 3,997,280 signed volume checks inverted. The volume check uses the first three neighbors of each nonplanar center with at least three neighbors. These checks measure preservation of the input geometry. They cannot establish that the input itself had the correct stereochemistry, bond lengths, or strain.

We also checked 49,779 rigid and torsional derivatives on a fixed, perturbed pose for each training input. For the grid diagnostic at 0.60 Å spacing, the largest difference between the analytic derivative and the two-sided difference at a step of 10⁻⁶ was 3.11 × 10⁻⁶.

The direct potential interpolates linearly between samples in squared distance. Its derivative jumps at each boundary. In 1,811 components the finite difference disagreed with the local derivative by more than 10⁻⁴. Every one crossed at least one interpolation boundary. The [probe](derivatives/probe.cpp) computes the contribution of changing segments by extrapolating the active segment to each endpoint. After subtracting that contribution, the largest residual was 2.33 × 10⁻⁶. This explains the discrepancy. An optimizer can still encounter those changes of slope.

[Geometry and derivative measurements](evidence/numerics.json)
