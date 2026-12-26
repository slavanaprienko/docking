# How Plumbline chooses a pose

Plumbline uses a physics-based search and a small supervised model to choose a pose. We specify the measurements in code. Training sets their weights by comparing poses of the same molecule with its experimental coordinates. At prediction time the model sees a receptor, a query conformer and a numerical search box. There are no neural networks or decision trees.

Both choices matter. On [11,965 validation cases](VALIDATION.md), giving 16 physical terms equal weight after scaling selected a pose within 2 Å in 14.9% of cases. Fitting their weights raised that to 21.3%. A richer set of 367 fitted terms reached 30.2% on the same candidates. These figures measure pose selection before any voting, coordinate adjustment or physical validity checks.

The search and the scoring equation have different jobs. The search tries many orientations, locations and conformations. The equation decides which merit a closer look. Nearby candidates then vote for a binding mode, and a second set of coefficients can make small adjustments to the ligand.

## Inspect one decision

Pass `--explain` to a [docking command](README.md#run-one-example) and save its JSON output. The [report](../../docking/plumbline/logbook.py) compares the chosen pose with the highest-scoring *other* candidate before voting. That candidate may be a near-duplicate of the winner. The alternatives in the SDF go through an additional diversity filter.

Each term lists the measurement and weighted contribution for both candidates, in that order. A positive difference favors the winner. The differences sum to the linear score gap. Add the cofactor and voting effects to recover the final gap. These are relative ranking units. They do not measure binding affinity or the probability that a prediction is correct.

For example, on the bundled 3PTB complex the largest contribution to Dory's winning margin came from the availability of a buried polar partner (+0.743). Occlusion of an unsatisfied polar site (−0.432) and the native search energy (−0.402) favored the rival. Summing all 16 differences gave the winner a margin of just 0.0325. This example uses the full search at seed 17. Small numerical differences can affect which close candidates win on another machine.

## A Caravel prediction

**1. Search the pocket.** The [native search](../../src/search.cpp) uses [interaction grids](../../src/native_interaction.hpp) to evaluate steric overlap, favorable contacts, hydrogen bonds, charged groups and metal contacts. The search also accounts for internal clashes and torsions. The first pass starts with the supplied query conformer. The second adds [independent conformers](../../docking/refine/kestrel.py), placements based on compatible groups in the pocket and fragment-based starts. They use the same receptor and box. The [pooling code](../../docking/plumbline/engine.py) removes exact duplicates. The median Caravel pool in the timed comparison held 2,282 candidates.

**2. Score each candidate.** For candidate $i$, the calculation is $s_i=\sum_j w_j x_{ij}$. Larger scores rank earlier. [Caravel's weights](weights/caravel.json) have 917 entries.

| Measurements | Coefficients | Examples |
|---|---:|---|
| [Contact distances](../../docking/plumbline/basis.py) | 180 | Smooth distance functions by ligand and protein atom type |
| [Polar interactions, burial and direction](../../src/refinement/physics/basis.cpp) | 77 | Donor alignment, crowding from different residues |
| [Local geometry and packing](../../docking/plumbline/basis.py) | 98 | Satisfied hydrogen bonds, unsatisfied buried charge, internal clashes |
| Search, shape and box | 12 | Search energy, ligand extent and displacement from box center |
| [Wake](../../docking/plumbline/wake.py) | 46 | Agreement with low-energy placements of the whole molecule and individual atoms |
| [Caravel](../../docking/plumbline/caravel.py) | 504 | Type-specific radial shells around ligand atoms and measures of local chemical satisfaction |

The equation is linear in the fitted weights. The measurements can be nonlinear functions of the coordinates. For example, the burial penalty for an unsatisfied polar site increases with the square of its enclosure and decreases if a complementary partner is available. The weights reflect how useful each measurement was for pose selection. They have no direct interpretation as binding energies in kcal/mol.

**3. Let the strongest poses vote.** The [voting rule](../../docking/plumbline/basins.py) measures symmetry-aware distances between the 128 highest scores in the receptor frame. A plausible orientation with several nearby candidates can outrank an isolated maximum. Nearly identical poses receive less weight so that repeated copies have limited influence. The rule uses six settings.

| Setting | Caravel | Meaning |
|---|---:|---|
| Number of voters | 128 | Maximum number of candidates compared |
| Neighborhood width | 1.4 Å | Range over which poses support each other |
| Duplicate radius | 0.6 Å | Distance scale for discounting similar poses |
| Attenuation | 0.5 | Strength of the duplicate discount |
| Temperature | 1.0 | Conversion from score differences to relative weight |
| Vote fraction | 0.85 | Balance between neighborhood support and a candidate's own score |

**4. Move the ligand.** [Leeway](../../docking/plumbline/leeway.py) forms a vector at each atom. It uses 11 kinds of interaction at six separations plus two terms for displacement from the box center. These [68 coefficients](weights/force.json) were fitted to displacements on external training examples. [Halyard](../../docking/plumbline/halyard.py) projects the vector field onto translation, rotation and flexible bonds. Caravel takes two bounded steps. A [rigid adjustment](../../docking/refine/fender.py) can resolve remaining severe protein clashes. The receptor stays fixed. The output contains up to nine poses in the chosen order.

## What counts toward the limit?

| Model | Score weights | Force weights | Voting settings | Total |
|---|---:|---:|---:|---:|
| Dory | 16 | 0 | 0 | 16 |
| Plumbline 89 | 89 | 0 | 0 | 89 |
| Skiff | 94 | 0 | 6 | 100 |
| Plumbline 367 | 367 | 0 | 0 | 367 |
| Wake with force correction | 413 | 68 | 6 | 487 |
| Caravel with force correction | 917 | 68 | 6 | 991 |

[Nacre](../../docking/plumbline/nacre.py) replaces 108 of Caravel's long-range distance terms with 96 measurements of how much surface each partner exposes to solvent and how much of it the other partner covers. We sample 64 points per atom on spheres expanded by a 1.4 Å solvent probe. The calculation also distinguishes neighboring surfaces within a 0.5 Å margin. Nacre has 905 score coefficients. With the 68 force coefficients, six voting settings, two solvent settings and five settings for averaging nearby poses it uses 986 parameters. A third grid adds three more. Excluding clashes with structural cofactors costs two settings and protecting against high ligand strain costs one.

The [counting function](../../docking/plumbline/rank.py) includes zero weights. Optional features draw from the same budget. For example, adding the local average of nearby poses costs five more settings. A command that needs 1,000 or more is rejected. These are counts of the fitted pose model and the reported decision settings. The code also contains fixed physical constants and algorithm choices such as atom radii, the grid resolution, the number of search starts, step limits and molecular mechanics parameters in RDKit. Those are outside this count.

## Where the coefficients come from

The [score fit](fit.py) compares alternative poses of the same ligand. A smooth target favors smaller aligned RMSD, especially near 2 Å. Regularization discourages large coefficients. Sign constraints keep obvious clashes unfavorable. The [force fit](forces.py) learns how far and in which direction the ligand should move. It uses least squares, independently of the pose score.

The 89- and 367-term scores used 1,391 external training cases each. Skiff and Wake used 7,063, Caravel used 3,384 and the force field used 3,280. These sets overlap. Differences between the public rows can therefore reflect the training set, the search and the equation. The [controlled study](VALIDATION.md) holds the candidates fixed and changes one factor at a time. [Reproduction commands](PROTOCOL.md) give the exact training and inference settings.
