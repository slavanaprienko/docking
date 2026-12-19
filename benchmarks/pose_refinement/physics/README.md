# Refit the 0.9 geometry score

Each pose gets a vector of 890 measurements. For example, two poses can put the same ligand oxygen near a protein donor at the same distance. One approaches along a plausible hydrogen bond direction. The other approaches from the side. Their angular features differ. The fitted score helps the ranker choose between placements of **one molecule**. Its units have no experimental interpretation.

The 0.9 model uses 275 human protein–ligand complexes from 150 proteins. There were enough observations to estimate 645 coefficients. The other 245 stay at zero.

## Reproduce the coefficients

Run from the repository root with the [Python dependencies](../../requirements.txt) installed. This calculation runs on a CPU and needs no structure downloads or compiled extensions.

```sh
python -m benchmarks.pose_refinement.physics.refit
```

The command checks the training roster and pooled statistics, solves the regularized system and compares every coefficient with the [distributed model](../../weights/refinement/physics.json). To test a different penalty, copy the model directory and write a new file in a fresh directory.

```sh
mkdir -p build/stronger-penalty
cp -R benchmarks/weights/refinement/choice benchmarks/weights/refinement/rigid build/stronger-penalty/
python -m benchmarks.pose_refinement.physics.refit --ridge 0.8 --out build/stronger-penalty/physics.json
```

Pass `--model-dir build/stronger-penalty` to `python -m fixed_dock.refine`. Changing the penalty creates an experimental model. Evaluate it on separate controls before using it.

## What entered the fit

The [roster](training.csv) lists the retained PDB entries, chemical components, protein accessions, proposal counts and checksums of the training archives. The source selection used PLINDER, human SIFTS mappings, Protein Data Bank entries and Chemical Component Dictionary records. Eligible structures predate 2023. The filters required a single human accession, X-ray resolution of 3 Å or better, R-free at most 0.35, complete heavy atoms, a single ligand conformation, mean occupancy of at least 0.95, real-space correlation of at least 0.80 and a real-space R value between zero and 0.30. The preparation checks also excluded covalent ligands and ambiguous chemistry.

Of 7,154 candidates, 5,129 failed the additional external overlap filter after earlier exclusions. This fit excluded matching protein accessions and components from the external panels, matching PoseX ligand connectivity and overlap with the earlier development panel. These exclusions concern the new coefficients. The inherited rankers have their [own training sets](../README.md), and the [0.9 evaluation](../../results/precision09/README.md) is retrospective.

The search generated 311,968 poses for the retained complexes. Sampling kept 11,649 training poses, including the top native energy and learned selections and diverse examples in three distance bands. A sampled pose below 2 Å symmetry-aware heavy-atom RMSD is a hit. One above 3 Å is a miss. Poses in between have no binary training label. The model also saw the experimental geometry, small rigid perturbations and 3,271 excised protein side chains with 4,239 admissible alternate conformations. Those examples teach the model about packing around a known position. The released docking command keeps the protein fixed.

## Loss and sufficient statistics

Scale the [feature vector](../../../fixed_dock/refine/physics/README.md) by the square root of 25 divided by the heavy-atom count for ligand examples. Fit the weighted mean squared residual of the score difference from the target margin. Average over eligible pairs within each complex. Weight a complex by the inverse square root of the number of retained complexes for its protein and normalize each loss separately.

| Training contrast | Target margin | Relative weight | Complexes |
| --- | ---: | ---: | ---: |
| Sampled hit against sampled miss | 1 | 1 | 262 |
| Experimental pose against sampled miss | 1 | 0.35 | 275 |
| Opposite small translations and rotations at the observed pose | 0 | 3 | 275 |
| Observed side chain against an eligible alternative | 1 | 0.20 | 275 |
| Opposite small side-chain rotations | 0 | 1 | 275 |

The rigid perturbations use three translation axes and three rotation axes with a target displacement of 0.20 Å per side. The side-chain probes use ±10° for the local slope and ±120° for the alternatives, with packing checks. Each fragment has the same weight even if both large rotations qualify.

[normal.npz](normal.npz) stores the indices of the active measurements, the upper triangle of the pooled Gram matrix and its right-hand side. Columns with diagonal entries at or below 10⁻¹⁰ stay zero. The solver adds 0.20 times the larger of each diagonal entry and 0.01 to that entry. The floor keeps rare features from acquiring extreme weights. The file reproduces the global linear fit and supports changing the ridge penalty. Rebuilding the pose sampling, changing the training set or reweighting the five losses requires the original examples. The release omits raw structures and per-pose training archives.
