# From a search box to one pose

Jade predicts the position and conformation of a query ligand in a specified binding site. It takes a receptor PDB, one 3D conformer of the query in SDF, and the center and full side lengths of a box in Å. It never sees the experimental pose, a reference ligand, the protein group or the task label. Every calculation at prediction time concerns that one input.

## Search twice

The [Rill search](../tributary/METHODS.md#rill) combines random placements, chemical anchors from the receptor potential, rigid rotations, acyclic bond rotations and local minimization. The receptor, bond lengths, ring conformations and amide bonds remain fixed. A new random stream starts on each call. The two main searches use different grid spacings, numbers of perturbation rounds and seeds. Each ends by evaluating the ligand against individual protein atoms.

| Search | Seed | Grid | Breadth | Rounds | Attempts | Poses retained |
|---|---:|---:|---:|---:|---:|---:|
| First | 17 | 0.58 Å | 128 | 4 | 768 | Up to 96 |
| Reach | 71 | 0.45 Å | 256 | 8 | 2,560 | Up to 192 |
| Repeat of Reach | 157 | 0.45 Å | 256 | 8 | 2,560 | Up to 192 |
| Gorge | 277 | 0.38 Å | 448 | 12 | 6,272 | Up to 256 |

Jade uses the first two rows. We used the last two to study sensitivity to the random seed and the search budget. An attempt can start from a pose found earlier. The counts include these refinements. More attempts can add useful poses and also produce convincing wrong answers.

## What the 679 coefficients do

| Component | Fitted coefficients | What they weight |
|---|---:|---|
| [Cairn](../../docking/rapids/cairn.py) | 265 | Energy, box position, strain, torsions, burial, hydrogen-bond angles, polar interactions, packing and atom environments |
| Cairn pair contacts | 108 | Six ligand classes × six receptor classes × three radial channels |
| [Eddy](../../docking/tributary/eddy.py) | 300 | Ten ligand classes × ten receptor classes × three vector fields centered at 2.8, 3.8 and 5.0 Å |
| Eddy correction | 6 | Centering, compactness, overlap, crowding, radial displacement and backbone overlap |

The score and the force are fitted linear models. No tree, neural network or pretrained docking weights enter the prediction. The full calculation is nonlinear. The parameter count covers fitted coefficients, including zeros. We also chose the search budgets, atom classes, kernel widths, radii, regularization and movement limits. These choices can affect generalization.

**Ranking.** [Native measurements](../../docking/tributary/native/contacts.hpp) describe each pose. We omit the 147 residue-specific columns and sum related atom-pair contacts. This reduces 363 pair coefficients to 108. The [groups](../../docking/rapids/cairn.py) pool several polar nitrogen and oxygen types while preserving more detailed chemistry in the other measurements. The final linear score is a dot product. Its units are specific to choosing poses of the same query. We have no calibration to binding affinity.

The [energy fit](loom.py) uses 821,169 candidate poses from Reach. We compute a preference for each pose at symmetry-aware distance `d` from its training target, in Å.

```text
preference(d) = 0.6 exp(−0.5 (d / 1.5)²) + 0.4 I(d ≤ 2)
```

We center measurements and preferences within each case, divide the centered preferences by their standard deviation with a floor of 0.075, and fit all within-case contrasts by weighted least squares. The loss uses the square root of the supplied case weight. It discounts searches whose nearest candidate misses by more than 2.5 Å. This discount uses the original aromatic-graph distance. The preference itself uses the [distance calculation](channel.py) that approximates the registered atom mapping after SDF serialization. See the [aromatic correspondence study](../tributary/SELECTION.md#why-the-two-rmsd-counts-differ). Ridge strength is 0.03, with a diagonal penalty and a floor for sparse features.

**Motion.** The [force fit](../tributary/eddy.py) uses the smaller search. For sampled poses within 3.5 Å of the training target it estimates how to move the ligand toward the closest symmetry-equivalent placement. The force coefficients have ridge strength 0.02. The motion is projected onto translations, rotations and allowed torsions. Each ordinary update limits linearized atomic motion to 0.65 Å and rotation increments to 0.32 radians.

## Choose the neighborhood, then adjust the pose

1. [Ford](../../docking/rapids/ford.py) retains the 48 highest-scoring poses from the combined pool, or all poses if fewer are available. It compares them in the receptor frame, minimizing the squared distance over permitted ligand symmetries. A rigid alignment here would incorrectly make poses in different parts of the pocket agree.
2. For each pose, subtract the best score and divide by the standard deviation across the pool, with a floor of 0.05. Exponentiate 2.5 times this value and normalize across the retained poses. The winning neighborhood maximizes the weighted sum of Gaussian similarities at width 1.05 Å. This support is a relative score. It is not a calibrated probability of success.
3. Compute a second average around that winner with width 1.25 Å and a score multiplier of 2.0. Match equivalent atoms before taking differences. Project the displacement using a damped least-squares solve. This avoids averaging a ring into a distorted structure. Eddy then proposes one force update.
4. [Sluice](../../docking/rapids/sluice.py) identifies short protein–ligand and intraligand distances. It linearizes the constraints in the same motion coordinates and solves for a small correction by dual coordinate ascent. The targets are 0.80 of the sum of receptor and ligand radii and 0.78 for ligand pairs separated by at least four bonds. Metal contacts use a covalent-radius approximation. Incompatible constraints can leave clashes.
5. [Wick](../../docking/rapids/wick.py) checks how close idealized ligand hydrogens come to other ligand atoms. Terminal groups sweep six virtual sites around a bond axis defined by local atoms. Contacts below 0.50 of the sum of radii trigger a limited correction toward 0.62. A final clearance check protects protein contacts. The output contains heavy atoms only.

The [rotation check](evidence/rotation.json) applied a random translation and rotation to each of 4,469 input frames **after search**. The hydrogen correction moved at least one atom in 231 cases. The largest discrepancy after changing frames was below 10⁻⁶ Å. This check applies to the correction. The grid search itself depends on orientation.

## What the data can establish

The five [Headwaters](https://github.com/slavanaprienko/docking-benchmarks/tree/headwaters-v1.0.0) check folds contain each training case once. Each fit uses only the assigned fitting subset. Purged entries are omitted even when they fall outside the current check fold. No coefficient estimated using all training examples contributes to those results. Searching without fitted coefficients lets us cache the same alternatives across fits.

We explored many designs and inspected the earlier engines’ aggregate validation results before this project. The [decision record](DECISION.md) gives the order of those choices. The group bootstrap describes variation across the proteins sampled. It does not correct for selecting the best of many designs. Selected training results and validation comparisons both need that caveat.

The full endpoint requires a first pose within 2 Å and all 20 Headwaters checks on that same pose. Failures stay in the denominator. Predictions receive no shared relaxation or post hoc alignment. Redocking and cross-docking are separate. Each protein group receives equal weight in the primary measure. A protein with hundreds of cases has the same influence as a protein with a single case, which is why we also report pooled counts.
