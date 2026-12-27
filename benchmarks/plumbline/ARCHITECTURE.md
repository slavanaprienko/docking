# How Plumbline chooses a pose

Plumbline uses a physics-based search and a small supervised model to choose a pose. We specify the measurements in code. Training sets their weights by comparing poses of the same molecule with its experimental coordinates. At prediction time the model sees a receptor, a query conformer and a numerical search box. There are no neural networks or decision trees.

Both choices matter. On [11,965 validation cases](VALIDATION.md), giving 16 physical terms equal weight after scaling selected a pose within 2 Å in 14.9% of cases. Fitting their weights raised that to 21.3%. A richer set of 367 fitted terms reached 30.2% on the same candidates. These figures measure pose selection before any voting, coordinate adjustment or physical validity checks.

The search and the scoring equation have different jobs. The search tries many orientations, locations and conformations. The equation decides which merit a closer look. Nearby candidates then vote for a binding mode, and a second set of coefficients can make small adjustments to the ligand.

## How Leyden ranks a shortlist

[Leyden](galvani/README.md) uses the three-grid search described below. The 410-coefficient Lugsail equation selects up to 128 candidates after applying the cofactor penalty. The second equation changes the contact weights on those candidates and adds 10 electrostatic and 13 polar contact terms. The vote uses the new scores on the original coordinates. Leyden applies two bounded force updates using the [Astrolabe coefficients](weights/astrolabe-force.json) and averages the local motion of related poses before writing each selected mode.

For a pose with contact measurements $x$, electrostatic and hydrogen measurements $z$ and cofactor penalty $c$, the shortlist score is $s = w^T x - c$. The score before voting is $s + d^T x + b^T z$. The first stage still needs $w$ on its own. The [parameter count](../../docking/plumbline/leyden.py) therefore includes both $w$ and $d$, even though they multiply the same measurements. The explanation reports these contributions separately.

## Inside the 969-parameter model

Lanyard asks how well a ligand fits **both the pocket and its own chemical structure**. A pose can make excellent contacts with the protein by folding the ligand into a strained conformation. [Catenary](../../docking/plumbline/catenary.py) measures that cost while each candidate is still competing for first place. The later strain check can adjust the selected pose but cannot change which candidate won.

The [scoring equation](weights/lanyard.json) has 881 coefficients. Its 847 measures of contacts, packing, surface fit and search geometry also appear in Cove. Lanyard replaces Cove’s 46 measures of agreement among poses with 34 intramolecular terms. It refits all the weights on 7,063 training examples. The [controlled comparison](VALIDATION.md#what-do-the-two-surfaces-have-in-common) also tested the common 847 terms on their own.

* **16 torsional terms** measure four periodic components of the dihedral angle in four bond environments. We average over the heavy substituents on both sides of a bond so that atom numbering does not decide which angle counts.
* **18 internal contact terms** distinguish atom pairs three, four or more than four bonds apart. They measure clashes, attractive contacts and, for the two more distant groups, polar contacts, charge and crowding.

The three searches, voting rule, 68 motion coefficients and 20 settings are the same as in Lugwall. The two models use different ranking equations.

## Inside the 498-parameter model

Lugwall uses the [Lugsail equation](weights/lugsail.json) to score each pose. It adds a penalty for collisions with structural cofactors and checks the ligand for severe internal strain after placement. The `lugsail` and `lugwall` commands let you measure the effect of these two changes while holding the search, fitted weights and voting rule fixed.

1. **Search the box three times.** The first search uses the starting conformer and a 0.375 Å grid. The next two use additional conformers, placements based on contacts in the pocket and different random seeds. Their grids have spacings of 0.60 and 0.45 Å. Merge the candidates and remove exact duplicates.
2. **Rank every pose with 410 coefficients.** Each coefficient multiplies one measurement. The score is their sum. Large favorable contacts count more when the two surfaces face each other. A buried polar atom has a different effect depending on whether it can form a hydrogen bond.
3. **Select a binding mode.** The top 128 candidates vote. A cluster of similar high-scoring orientations can outweigh one isolated candidate. The calculation accounts for molecular symmetry and discounts near-duplicates.
4. **Adjust the ligand.** A separate [68-coefficient field](weights/force.json) supplies two small changes in position, orientation and rotatable bonds. The ligand then moves toward nearby poses to the extent its internal geometry permits. The final checks can repair clashes and relieve internal strain. The receptor stays fixed.

| What the score measures | Weights |
|---|---:|
| Solvent exposure lost when the ligand and protein meet | 96 |
| Direct contact area, surface alignment and overlap | 96 |
| Ligand and protein atom types at a contact distance centered on 3.75 Å | 108 |
| Local contacts around nonpolar carbons and other ligand atoms | 16 |
| Pair distances, local packing, polar interactions, burial, angles and site geometry | 86 |
| Search energy and relative position in the search box | 8 |
| **Total** | **410** |

The other 20 parameters are settings. Six govern voting, five govern averaging of nearby poses, three define the third search, three specify how to measure the surfaces, two control the cofactor penalty and one enables strain correction. **478 coefficients were fitted.** The [accounting rules](#what-counts-toward-the-limit) explain which fixed constants lie outside this count.

For an example, run `lugwall` on [3PTB](README.md#run-one-example) with `--explain`. In one run it scored 1,728 candidates and wrote nine poses. The eventual winner ranked third before voting. Its linear score trailed the leader by 0.1002, and the votes of neighboring poses added 0.1103 to its margin. Neither candidate clashed with a cofactor. The final margin was 0.0101.

## How do we choose the remaining eight poses?

After the first choice, a second almost identical pose gives the user little additional information. [Compass Rose](../../docking/plumbline/weir.py) preserves Lanyard’s winner. For each remaining slot it asks how much of the vote another pose would cover for the first time. Each voter contributes its strongest overlap with any selected pose. Selecting a second pose near the same voters gives credit only for the improvement in overlap. We use the ligand’s chemical symmetries when measuring distances.

**Weir** also changes which candidates enter the vote. It rotates substituents on the query and transfers alternative branch conformations between poses of the same query. These local searches can produce hundreds of nearly identical poses. Weir visits candidates in score order, defers poses within 0.6 Å of an earlier choice and fills any remaining places from the deferred list. Up to 128 poses vote, exactly as in Lanyard. **Trident** combines three independent rounds of Weir.

These profiles use Lanyard’s existing coefficients. In their SDF files, use the `rank` field to read the shortlist. The `plumbline_score` describes the individual pose before coordinate correction. A lower-scoring pose can precede a higher-scoring one when it covers a different binding mode. Changing the number of requested poses preserves the first choice.

## When should we run another search?

A single Lanyard run sometimes finds many copies of one binding mode. An independent set of starting conformers can lead to another mode. [Archipelago](../../docking/plumbline/archipelago.py) tests whether a pose attracts support across searches. One round runs all three grids. It keeps the best 128 candidates and normalizes their voting weights to sum to one. Each additional round contributes the same total weight, even if one search has a much higher maximum score.

Convoy runs three rounds with the Lanyard equation. Flotilla uses the smaller Lugsail equation. Regulus changes the field that moves each pose after selection. Fleet uses Lanyard and can stop after one or two rounds. It stops when at least half the vote supports the winning neighborhood or when the best poses of two successive rounds agree within 1.4 Å. The reported support is a fraction of the voting mass. It is not a calibrated probability of being correct.

All four profiles reuse a single set of coefficients. The parameter count adds four settings for the maximum number of rounds, the support threshold, the agreement distance and the choice to stop early. The [validation study](VALIDATION.md#independent-rounds-of-docking) measures the effect of more searches on the same examples.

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

## What changes in Reach and Shoal?

Reach uses the **same 985 fitted coefficients** as Caravel and the same search. The winning candidate maximizes neighborhood support, with a voting temperature of 0.7. After the force updates, [Spindrift](../../docking/plumbline/spindrift.py) aligns symmetry-equivalent atoms in nearby poses and estimates their weighted average displacement. It applies only the part of that displacement achievable through translation, rotation and rotatable bonds. This step uses five settings. Reach therefore counts 996 parameters.

Shoal runs one search at a grid spacing of 0.60 Å. It uses the search, box, shape and pair terms to shortlist 384 candidates. Only these candidates need the more expensive packing and chemical measurements. The final equation reuses the same coefficients. The shortlist size costs one setting. Twin uses the same approach with two half searches, both at 0.375 Å, and a shortlist of 128.

## What made the difference on the public panels?

Tack uses the same 917 terms as Caravel. It fits the weights on 7,063 cases and uses its first fit to select difficult alternatives for a second pass. In the [two-grid comparison](RESULTS.md), the original equation recovered 1,053 valid first poses. Changing the weights raised this to 1,088. The same force field and neighborhood rules apply to both.

Two changes brought Tack to 1,102. Each is a separate configuration.

* **Safeguard** uses [Shroud](../../docking/plumbline/shroud.py) after ranking. When the ligand is severely strained, a restrained UFF minimization adjusts its internal geometry. We check stereochemistry and can translate or rotate the ligand to resolve clashes. This step leaves the receptor fixed. The [paired audit](protection.py) found no rank changes in 2,772 cases. It takes one decision setting, bringing the count to 997.
* **Steered** adds a search at 0.45 Å spacing with a different seed. [Undertow](../../docking/plumbline/undertow.py) uses the radial part of the 68-coefficient force field to bias the search grid. It adds three settings for seed offset, spacing and force strength. The total is 999. No ligand strain minimization runs in this configuration.

## Surface fit and mechanical constraints

[Cove](../../docking/plumbline/cove.py) asks whether the exposed patches on the ligand and protein fit together. We sample each atom's van der Waals surface at 64 points. For each point exposed to the opposite binding partner, we measure the gap, how well the two surfaces face each other and how much they overlap. The contact weight falls to zero at a gap of 1.6 Å. The full Cove equation includes Nacre's separate measurements of solvent exposure. The two sets of surface terms replace the two outermost bands of distance measurements.

[Jib](weights/jib.json) asks a different question. If a pose moves a little, which contacts resist the motion? We treat each contact as a spring along the line between two atoms. A contact far from the center of the ligand can have a large effect on rotation. [Capstan](../../docking/plumbline/capstan.py) combines all these effects in a six-by-six matrix for three translations and three rotations. Its eigenvalues describe how tightly the pocket constrains each direction. The calculation distinguishes polar, hydrophobic, backbone and side-chain contacts, as well as packing and overlap. These are geometric measures of local stiffness.

Jib uses 809 of its 905 score weights to select 128 candidates. It applies two force corrections and evaluates the 96 mechanical terms on the corrected coordinates. For the best [validation setting](VALIDATION.md#which-contacts-should-the-score-use), the original contacts retain their scores. The same coefficient vector now ranks the candidates with all 905 terms. The voting and averaging rules produce the final coordinates.

The [Pennant objective](regatta.py) compares the strongest good pose against the strongest miss after voting. The fit downweights nearly duplicate poses. We selected the contact settings on the validation split. Inference never requires a reference pose.

### How strongly does the pocket constrain each rotatable bond?

[Vang](../../docking/plumbline/vang.py) asks whether the ligand can turn around one or more bonds without disturbing its contacts. For each rotatable bond we calculate the motion of every heavy atom caused by a small turn. We subtract the best rigid translation and rotation, then normalize the remaining displacement. This gives the same result regardless of which end of the bond we hold fixed.

Projecting these motions onto the contact normals gives a matrix $D$. Each row describes one atom pair. For a diagonal matrix of contact strengths $W$, the eigenvalues of $D^T W D$ describe how much the contacts resist different combinations of rotations. We also measure the torque imbalance and the response to that imbalance with a unit restoring stiffness. These are geometric descriptors of a pose. The procedure leaves the actual coordinates unchanged.

Vang computes seven quantities for each of six contact types, including hydrophobic contacts, polar contacts and clashes. Its 42 coefficients replace the 46 that measure agreement with low-energy poses. Its control drops the same 46 weights and fits the remaining terms independently. Both use the same training candidates, force corrections and fitting objective.

### Can several partners use the same polar site?

[Clasp](../../docking/plumbline/clasp.py) gives a polar heavy atom at most one unit of hydrogen bond strength. If the raw contact strength between two atoms is $p$, and the competing contact strengths at each endpoint sum to $a$ and $b$, the assigned share is $p / \max(1,a,b)$. Each bond gets the same credit at both endpoints. Crowding at either end reduces that credit.

For each of eight chemical environments, six coefficients describe raw strength, shared strength, competition with internal bonds, concentration of the shared strength, and the blocked solvent site with or without internal protection. We compute all 48 quantities on the original poses. This approximation treats even a multi-hydrogen donor as one site. It leaves protonation and the receptor coordinates fixed.

The Latch control also fits 48 coefficients. It calculates occupancy independently at each end of the bond. If a ligand donor faces two equally strong acceptors, it can split its credit evenly while each acceptor still counts a full bond. Clasp assigns half a bond to each acceptor in that example. Comparing the two tests whether both ends must agree on how much of the bond is available.

On the bundled 3PTB example, Clasp considered 1,728 candidates and evaluated competition on 128. The winning pose ranked second before voting. Relative to the strongest rival, the fitted terms gave it a deficit of 0.0351, and support from neighboring poses added 0.0693. The resulting margin was +0.0342. The program wrote five distinct poses. Asking for nine sets a maximum.

The [Cinch study](cinch.py) tests whether the same interaction can help a score that already measures ligand strain. Sling starts from Lanyard, adds 15 mechanical terms and refits the equation. Cinch adds 12 polar terms to that design. It uses one coefficient per measurement for neutral sites and another for charged sites. Each end contributes half the measured strength, so a bond between a charged and a neutral site divides its contribution between the two groups. Both fits use the same training candidates and start from the same score.

### Which chemical groups face one another?

Two poses can bury the same amount of polar surface and still make different contacts. A buried donor can face an acceptor in one pose and a nonpolar group in the other. [Meniscus](../../docking/plumbline/cove.py) assigns each exposed patch of the ligand to the nearest opposing atom, then repeats the calculation from the protein side. A patch counts most when the two surfaces are close and face one another. Each direction contributes half the area, weighted by the distance taper and the squared cosine of the facing angle.

The eight types are aliphatic carbon, aromatic carbon, donor, acceptor, dual donor and acceptor, cation, anion and other. The score has **64 coefficients**, one for each ordered pair of types. The two directions share the same ligand-first indexing. The sum of all 64 areas must be half the sum of the facing areas measured on the two partners. A [test](../../docking/plumbline/test_plumbline.py) checks this identity against the native calculation.

The 847-term starting score measures radial contacts, solvent exposure and direct surface fit. It omits Wake's 46 measures of agreement between poses. Adding the 64 paired areas gives 911 terms. A full three-grid run uses 68 more coefficients for the two contact-force steps and 20 settings, bringing the total to 999.

## What counts toward the limit?

| Model | Score weights | Force weights | Other settings | Total |
|---|---:|---:|---:|---:|
| Dory | 16 | 0 | 0 | 16 |
| Plumbline 89 | 89 | 0 | 0 | 89 |
| Sail | 16 | 68 | 14 | 98 |
| Skiff and Launch | 94 | 0 | 6 | 100 |
| Sprit | 94 | 0 | 6 | 100 |
| Plumbline 367 | 367 | 0 | 0 | 367 |
| Wake with force correction | 413 | 68 | 6 | 487 |
| Schooner | 413 | 68 | 14 | 495 |
| Lugwall | 410 | 68 | 20 | 498 |
| Flotilla | 410 | 68 | 24 | 502 |
| Leyden | 410 + 433 | 68 | 20 | 931 |
| Lanyard | 881 | 68 | 20 | 969 |
| Compass Rose | 881 | 68 | 22 | 971 |
| Convoy, Fleet and Regulus | 881 | 68 | 24 | 973 |
| Sound | 893 | 68 | 20 | 981 |
| Weir | 881 | 68 | 37 | 986 |
| Trident | 881 | 68 | 41 | 990 |
| Caravel with force correction | 917 | 68 | 6 | 991 |
| Jibwall | 905 | 68 | 18 | 991 |
| Lagoon | 905 | 68 | 19 | 992 |
| Safeguard | 917 | 68 | 12 | 997 |
| Harbor | 917 | 68 | 14 | 999 |

For Schooner, the 14 settings comprise six for voting, five for averaging nearby poses, two for avoiding structural cofactors and one for correcting severe ligand strain. Sail uses the same settings, force coefficients and search. Only the pose equation changes. Launch retains Skiff’s score and voting settings and changes the search.

[Nacre](../../docking/plumbline/nacre.py) replaces 108 of Caravel's long-range distance terms with 96 measurements of how much surface each partner exposes to solvent and how much of it the other partner covers. We sample 64 points per atom on spheres expanded by a 1.4 Å solvent probe. The calculation also distinguishes neighboring surfaces within a 0.5 Å margin. Nacre has 905 score coefficients. With the 68 force coefficients, six voting settings, two solvent settings and five settings for averaging nearby poses it uses 986 parameters. A third grid adds three more. Excluding clashes with structural cofactors costs two settings and protecting against high ligand strain costs one.

The [counting function](../../docking/plumbline/rank.py) includes zero weights. Optional features draw from the same budget. For example, adding the local average of nearby poses costs five more settings. A command that needs 1,000 or more is rejected. These are counts of the fitted pose model and the reported decision settings. The code also contains fixed physical constants and algorithm choices such as atom radii, the grid resolution, the number of search starts, step limits and molecular mechanics parameters in RDKit. Those are outside this count.

## Where the coefficients come from

The [score fit](fit.py) compares alternative poses of the same ligand. A smooth target favors smaller aligned RMSD, especially near 2 Å. Regularization discourages large coefficients. Sign constraints keep obvious clashes unfavorable. The [force fit](forces.py) learns how far and in which direction the ligand should move. It uses least squares, independently of the pose score.

The 89- and 367-term scores used 1,391 external training cases each. Skiff, Wake, Tack, Jetty, Nacre and Cove used 7,063, Caravel used 3,384 and Dory used 31,658. Pennant and Jib refitted Tack on 6,002 cases where the shortlist included both a correct and an incorrect pose. The initial force field used 3,280. These sets overlap. Differences between the public rows can therefore reflect the training set, the search and the equation. The [controlled study](VALIDATION.md) holds the candidates fixed and changes one factor at a time. [Reproduction commands](PROTOCOL.md) give the exact training and inference settings.
