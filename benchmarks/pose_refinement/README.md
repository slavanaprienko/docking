# Refit the pose refinement models

For the 0.9 interaction geometry score, [rebuild the 645 fitted coefficients](physics/README.md) from the included statistics. The instructions below cover the atom and motion models used in both 0.8 and 0.9.

This optional recipe trains the atom-environment choice and rigid-motion models
from the public [development manifest](../pose_ranking/development.json). It is
separate from inference. Each invocation fits one model for one of the five
registered folds. Pool generation, labeling, and fitting all use the explicit
`train_folds` membership. The recipe checks for overlap with held-out receptor
groups, CCD identifiers, and ligand graphs before opening cases. The five
fold fits form the released inference ensemble. The full reproduction does
not require evaluation labels or external test inputs.

## Inputs and environments

Run from the source archive root as `python -m benchmarks.pose_refinement`.
Use the optional pose archive and refiner build targets. Follow the public
[pose pool documentation](../pose_ranking/README.md) for source retrieval and
native build prerequisites. The 905 deposited structures and CCD files are
obtained separately. Public downloads can change after a revision. The
preparation path verifies the original structure and CCD checksums against the
development manifest and rejects changed revisions.

The recorded feature and choice environment used Python 3.12, RDKit 2023.09.5,
Gemmi 0.7.5, NumPy 1.26.4, SciPy 1.13.1, and LightGBM 4.6.0. Rigid fitting
used MLX and mlx-metal 0.33.0 on Apple Silicon. The shipped models run outside
the training environment. For archived rigid sampling labels, use a separate
Python 3.12 environment with RDKit 2026.09.3, NumPy 2.3.5, and Gemmi 0.7.5.
Keep the two RDKit versions separate.

```sh
cmake -S . -B build/replay -DCMAKE_BUILD_TYPE=Release \
  -DFIXED_DOCK_BUILD_POSE_ARCHIVE=ON -DFIXED_DOCK_BUILD_POSE_REFINER=ON
cmake --build build/replay --target fixed-dock-pose-archive fixed-dock-rigid
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

Use existing frozen native pools where available. Otherwise fetch the registered
raw inputs with the public fetcher and generate pose pools. `prepare` uses the
public prepared-input builder and the native thorough exporter with seed 1
and the registered center in a 20 Å cube. The search takes the prepared
receptor and ideal ligand CCD. The deposited reference remains separate.
This example checks one training case in fold 0. Omit `--case` to prepare
the whole fold. Repeat preparation for the other folds to build the complete
pool directory. Existing verified cases are reused.

```sh
python benchmarks/pose_ranking/fetch.py DATA_SOURCE --case 10GS_VWW
python -m benchmarks.pose_refinement prepare --fold 0 --case 10GS_VWW \
  --source DATA_SOURCE --data-root POOLS --binary build/replay/fixed-dock-pose-archive
```

A supplied pool directory contains a subdirectory per registered case ID. Each
case uses the original first-occurrence, exact-deduplicated, in-box native order.
Use its original first 24 native baseline modes, in their recorded order.

| File | Contents |
| --- | --- |
| `receptor.cif`, `ligand.cif` | Prepared receptor and ideal ligand CCD used to search |
| `poses.npz` | `poses_A` float32 (pose, heavy atom, 3), `native_energy` float32 (pose,), `baseline_indices` integer (mode,), and `ccd_names` Unicode (heavy atom,) |
| `coordinates.npz` | `references_A` floating (reference, heavy atom, 3), scalar integer `primary_reference`, and the same `ccd_names`; use the registered primary reference in the receptor frame |
| `receipt.json` | Schema `fixed-dock/pose-refinement-case/v1`, case ID, manifest SHA-256, source structure/CCD digests from the manifest, and SHA-256 of the four inputs |

All coordinates are in Å and every pose, CCD, and reference uses the same
heavy-atom order. Use ordinary NumPy archives without object arrays or pickle.
`prepare` writes a receipt containing the native archive binary and public
source digests. To make a receipt for a supplied case, call
`benchmarks.pose_refinement.inputs.case_receipt` with the prepared case
directory, its manifest row, and the digest of the manifest file. Write the
returned dictionary as `receipt.json` with `inputs.save`. Record a trusted
source for externally supplied pools and references. A checksum binds a
provided file to the recipe invocation.

## Fit and export

After supplying the full selected fold, regenerate fixed-frame RMSDs with the
pinned label Python. The label cache is derived from the corresponding frozen
pose pool and the registered primary reference using RDKit CalcRMS with
25,000 allowable matches and conjugated terminal-group symmetry. Its receipt
includes the case input digests and the label runtime version. Fits reject a
cache derived from different input bytes.

```sh
LABEL_PYTHON -m benchmarks.pose_refinement labels --fold 0 \
  --data-root POOLS --output RMSD

python -m benchmarks.pose_refinement choice --fold 0 --data-root POOLS \
  --mode true --output CHOICE_FITS

python -m benchmarks.pose_refinement rigid --fold 0 --data-root POOLS \
  --mode full --labels RMSD --output RIGID_FITS \
  --library build/replay/libfixed-dock-rigid.dylib
```

On Linux the library suffix is `.so`; the original MLX rigid training
environment is Apple Silicon. `choice --mode shuffled` refits the
chemistry-matched derangement of atom trajectories. `choice --mode
no_competition` omits the protein-competition features. `rigid --mode shape`
refits the geometric channel control. The two shipped ensembles use `true`
and `full`. Fitting reads one fold and never opens any reference from its
held-out rows. The model receipt records the manifest, sampled-array digest,
case checksums, code/runtime digests, and training configuration.

Repeat the fits for folds 0 through 4 before exporting the five-member portable
models. Direct the exporters to fresh directories.

```sh
python -m fixed_dock.refine.choice.export_models CHOICE_FITS CHOICE_PORTABLE
python -m fixed_dock.refine.rigid.export_models RIGID_FITS RIGID_PORTABLE
```

## Sampling and optimization

The choice candidate set combines the native baseline modes, 48 lowest-energy
placements, and up to 24 equally spaced ranks in the lowest energy fifth,
then follows stable native-energy order. Each atom's distance is the minimum
to a symmetry-equivalent reference atom. The rank group keeps up to four
positives at ≤1.5 Å and 12 negatives at ≥2.5 Å, with a 0.75 Å diversity rule
applied separately to each class. Groups without both classes are skipped.
Descriptors use heavy coordinates and prepared inputs with a float16
checkpoint. Each site contributes equally within its case. Repeat receptor
groups receive inverse-square-root weighting and all row weights are rescaled
to mean one. The deterministic CPU LightGBM fit uses the recorded column-wise
LambdaRank configuration, seed 1741 + fold, and 128 boosting rounds.

Rigid sampling starts with the first eight native modes and fills up to four
poses per RMSD band in stable energy order, preferring direct fixed-frame
diversity at 0.60 Å. The four bands end at 1.25, 2.0, 2.75, and 3.5 Å.
The remaining energy order fills to 24. Each target is a closest
symmetry-equivalent deposited reference displacement projected onto rigid
translation and rotation. The 4,096-mapping limit and the discrepancy against
the 25,000-match sampling RMSD are reported. The projected motion is capped at
1.20 Å RMS displacement and tapered over 3–4 Å. Far decoys have weight 0.20.
Cases receive mean-normalized inverse-square-root receptor-group weights.
Training uses the recorded 48-unit SiLU layers, AdamW schedule, clipping, 20
epochs, seed 331 + fold, and size-bucketed 16-case batches.

Native search can diverge with changed compiler, target CPU, or source revisions.
Rigid training on different Metal or MLX versions can change floating-point
reductions and weights even with the recorded seeds. The receipt and portable
export checks support verification, and a regenerated weight file should not
be assumed byte-identical. The complete fold fits require the accumulated
training arrays in memory. Keep raw pools, fitted files, and portable outputs
in separate directories.

## Verification

`python -m unittest benchmarks.pose_refinement.test_training` checks group
purges, input and label receipts, both sampling rules, symmetry ties, and
case weights. The local smoke reproduced one public native archive exactly
(1,146 poses). On three eligible development cases, raw preparation and all
3,423 rigid sampling labels matched the frozen inputs bit for bit. The choice
and rigid sampled arrays also matched. A one-epoch rigid smoke matched NumPy
inference within 6.0e-7 on those examples. No full fold was refit in the smoke.
