# How Saros predicts a pose

Saros docks one molecule in a known binding site. It keeps the protein fixed. The ligand can translate, rotate and turn around eligible single bonds. To sample other arrangements, including different ring conformations, the program also generates alternative starting conformers.

[Run an example](../../docs/workflows.md#saros-cpu-docking) · [Fitted values](../../docking/saros/model.json) · [Inference code](../../docking/saros/model.py) · [Training and evaluation](REPRODUCE.md)

## What the program sees

The command reads a receptor PDB, a single connected 3D query in SDF and the center and dimensions of a box in ångströms. The protein and box must use the same coordinate system. You can derive a box from an earlier ligand and discard the ligand. The command has no input for a bound template, a protein identifier or another query.

The program returns the heavy-atom coordinates of one proposed binding pose. The fitted scores compare alternative placements of the same molecule. They are unsuitable as binding affinities or probabilities that a compound is active.

## Search from more than one conformation

A single conformer can constrain the outcome even if the placement search samples many rotations and torsions. For example, turning the bonds outside a ring cannot switch the ring to a different puckering. Repeating the same search with a new random seed still starts from that ring.

Saros uses the six searches in [Truss](../keystone/README.md) as its starting point. It repeats those searches with six new seeds. The third set of searches uses the same six new seeds with up to six different starting shapes. If no extra shape is available, the program omits the duplicate searches. In the training study, 4,217 queries used 18 searches and 252 used 12.

[RDKit generates each additional set](../../docking/keystone/folio.py) using ETKDGv3 and optimizes the isolated ligand with MMFF94s or UFF when available. The [selection rule](../../docking/saros/starts.py) considers low-energy conformers that retain stereochemistry. It favors changes in distances within rigid fragments, then differences in overall shape after accounting for symmetry. This part needs no protein coordinates. The search uses the protein to place and score the selected conformers.

## What makes one orientation more plausible?

A high score can come from a single isolated placement or from many similar poses. Many poses in the same location can also come from one search repeatedly returning to that location. Saros [measures both](../../docking/saros/support.py). It records the density of nearby poses and counts support separately for each of the six search strategies. Repeating a strategy from a different start retains its original identity.

The [orientation comparison](../../docking/saros/model.py) uses the contact measurements from Truss, [ring geometry](../../docking/saros/rings.py) and the [response to small displacements](../../docking/saros/response.py). It estimates which movements would improve the score, how much steric correction they need and how stable the contacts are to small changes of position.

The 48 highest-scoring placements provide support for the candidate orientations. Three fitted scoring rules then compare the first five distinct orientations, or all available if there are fewer than five.

* **Balance** compares contacts and predicted motion. Its training pairs compare the leading orientation with an alternative when only one passes both the distance and physical checks.
* **Pleiades** adds the average contributions of nearby poses. Its training target gives partial credit to nearby orientations and allows more than one orientation to be plausible. It trains on lists of up to nine, then votes on the same five as the other two rules.
* **Kepler** learns which nearby poses should have the most influence on the comparison.

Each rule can retain the original Truss selector's choice if its preferred alternative has too small a lead. Two matching choices decide the vote. When all three disagree, the Truss selector decides. This happens after pooling searches, so the selector can consider orientations that were missing from the original six searches.

## Moving the ligand without changing its bond lengths

The [contact potential](../../docking/saros/libration.cpp) has 12 ligand atom classes, 13 receptor classes and six shared categories. Each of the 162 combinations has eight radial and four directional terms. The resulting 1,944 coefficients determine how the score changes as atoms move. The angular derivatives include displacement of the bonded neighbors that define a contact's direction.

During fitting, [the training examples](pendulum.py) include small perturbations of measured poses and placements from real searches. The target is a local correction toward the measured pose, allowing symmetry-equivalent atoms to exchange labels. At prediction time the program has only the fitted coefficients. It [projects the gradient](../../docking/saros/libration.py) onto translation, rotation and ligand torsions, limits the step and checks steric clearance.

The final [coordinate adjustment](../../docking/saros/assembly.py) gives the chosen orientation its own weight and uses nearby alternatives to suggest a small displacement. At equal selection weights, alternatives around a symmetry-aware distance of 2 Å have the most influence. The update again uses rigid motion and torsions. All these steps run inside the command. We score its output directly, without a separate relaxation program.

## What counts as a fitted value?

| Part | Fitted values |
|---|---:|
| Truss pose score | 609 |
| Truss coordinate correction | 306 |
| Truss orientation choice | 84 |
| Directional contact potential | 1,944 |
| Balance | 330 |
| Pleiades | 358 |
| Kepler | 358 |
| **Total** | **3,989** |

Each coefficient counts once even when the same score runs on many searches. The count includes the Truss decision because it can affect the output. [Ballast](ballast.py) refits all 999 shared terms from Headwaters. We use the published Truss checksum to verify the calculation. Fixed search budgets, distance thresholds, chemical rules and constants in external libraries fall outside this count. No neural network runs during docking.

## Where the training information enters

The 4,469 training cases come from Headwaters 1.0.0. Every development prediction excludes its own protein fold and the chemically similar cases removed by that fold's purge. Training a second score on predictions from the first score needs an extra exclusion. For a decision evaluated in fold A, an example from fold B is generated using the intersection of the training sets allowed for A and B. That keeps both folds out of the upstream fit.

The [selection criteria](RELEASE.md) were set before the measurements. Only the selected recipe proceeds to an independent implementation check. We compare the SDF bytes from a new invocation on each training case with the archived out-of-fold prediction. We then fit the selected recipe on the training set, freeze its source and coefficients together, and use one validation attempt.
