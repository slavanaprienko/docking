# Pose selection from the full search

The optional model ranks alternative placements of **one molecule in one pocket**. It cannot estimate a dissociation constant or the probability that a compound is active. Run [the pocket example](../../docs/preparation.md#rank-a-pose-pool) to try it without a training environment.

## What the engine does

1. Fixed Dock generates and refines poses using its native search. The archive keeps each distinct, in-box heavy-atom geometry in first-occurrence order.
2. The native model combines three small tree ensembles. A classifier scores near-native geometry, a ranking model compares placements within a search, and a third model measures support from nearby placements. The underlying features include energy, chemically typed contacts, their distribution within this search and the spatial agreement between poses.
3. The selector votes among high-scoring candidates and picks diverse representatives. Each output pose is an actual search result. Its native energy travels with it. The first output can therefore have a higher energy than another mode.

The [model file](../weights/pose-pool.fdpose) is a bounded text representation of the trees. Fixed Dock evaluates it in C++. Prediction requires neither LightGBM nor a separate docking program. Keep the regular energy order as a control when comparing new pockets.

## Training population

The [manifest](development.json) identifies 905 human complexes, 279 receptor groups and 824 distinct CCD components. It records the first coordinate model, the selected ligand copy, the center, the component graph, the permitted training folds and SHA-256 checksums of the exact sources. The search uses the ideal ligand and an observed pocket center with a 20 Å cube. Reference coordinates are used to compute labels after search. RMSD uses heavy-atom symmetry in the receptor frame without fitting the ligand onto the reference.

The distributed model uses the full development set. Evaluating that file on the same 905 structures would mix training and testing. For grouped development runs, select the model trained for the held-out fold. The explicit `train_folds` lists also remove chemical overlaps. The trainer checks for overlapping receptor groups, component IDs and ligand graphs.

## Rebuild the model

Run from the project root. Follow [installation](../../docs/installation.md) for the C++ headers and the main Python 3.12 environment. For the historical fit use NumPy 1.26.4 and RDKit 2023.09.5 for preparation. Compute labels in a separate process with RDKit 2026.09.3. LightGBM 4.6.0 is needed only to train. On macOS its OpenMP runtime may require `brew install libomp`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_BUILD_POSE_ARCHIVE=ON
cmake --build build --target fixed-dock-pose-archive --parallel
. build/.venv/bin/activate
python -m pip install lightgbm==4.6.0
python3.12 -m venv build/label-env
build/label-env/bin/python -m pip install gemmi==0.7.5 numpy==2.3.5 rdkit==2026.9.3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

### Check one case first

```sh
python benchmarks/pose_ranking/fetch.py build/pose-data --case 10GS_VWW
python benchmarks/pose_ranking/training_features.py build/pose-data build/one-case \
  --case 10GS_VWW --binary build/fixed-dock-pose-archive \
  --label-python build/label-env/bin/python
```

This case produced 1,146 distinct poses in the recorded Apple M2 build. Check the per-case count and runtime before planning a full replay. Small changes in floating-point arithmetic can change which local minima the search reaches.

### Recreate the full training table

```sh
python benchmarks/pose_ranking/fetch.py build/pose-data
python benchmarks/pose_ranking/fetch.py build/pose-data --check-only
python benchmarks/pose_ranking/training_features.py build/pose-data build/training-tables \
  --binary build/fixed-dock-pose-archive --label-python build/label-env/bin/python
python benchmarks/pose_ranking/train.py benchmarks/pose_ranking/development.json \
  build/training-tables --input-fingerprints
python benchmarks/pose_ranking/train.py benchmarks/pose_ranking/development.json \
  build/training-tables build/retrained.fdpose
shasum -a 256 benchmarks/weights/pose-pool.fdpose build/retrained.fdpose
```

The fetcher uses the RCSB [structure and component downloads](https://www.rcsb.org/docs/programmatic-access/file-download-services). You can also supply a directory containing `structures/PDB.cif.gz` and `components/CCD.cif`. Files at the public service can change after a PDB revision. A changed structure or dictionary fails verification. Use the archived revision matching the manifest to reproduce the fit. The repository does not redistribute this training corpus.

Use a fresh output directory for training tables. To resume an interrupted run, specify the missing cases with repeated `--case` flags. The historical feature path reconstructs the NumPy reductions and the original half-precision round trip. `dataset.py` also supports a direct native feature export for experiments. Use `training_features.py` for the recorded fit.

The fit samples the 72 best energy-ranked placements, up to 40 random placements, and the original modes from each search. Duplicates are removed. RMSD is never used to choose the sample. Cases are weighted by the inverse square root of the size of their receptor group. The full fit uses seed 167. For an individual fold use, for example,

```sh
python benchmarks/pose_ranking/train.py benchmarks/pose_ranking/development.json \
  build/training-tables build/held-out-0.fdpose --fold 0
```

The [replay receipt](training-receipt.json) includes the four training-array digests. All 905 local searches matched the archived energy, label and feature tables. There were 1,023,813 distinct placements and 106,033 sampled rows with 195 features. The refit reproduced the shipped tree file byte for byte on the recorded environment. This checks the implementation and data path. Independent benchmark results require separate tests.

## Inspect a candidate archive

Use the compact native exporter through the Python API. The result contains `poses_A` with shape (poses, heavy atoms, 3), heavy-atom `ccd_names`, `native_energy`, `baseline_indices`, and, when a ranker is provided, `ranked_indices`, `evidence` and `preference`. Indices are zero-based. `training=True` requests the native feature matrix without a learned ranker.

```python
from pathlib import Path
from benchmarks.pose_ranking.archive import predict

pool = predict(
    Path("build/fixed-dock-pose-archive"),
    Path("benchmarks/structures/3MXF.cif"),
    Path("benchmarks/components/JQ1.cif"),
    (28.751, 15.826, -2.335), (20, 20, 20), chain="A",
    ranker=Path("benchmarks/weights/pose-pool.fdpose"),
)
best = pool["ranked_indices"][0]
print(pool["poses_A"].shape, float(pool["native_energy"][best]))
```

The archive reader validates version, counts, coordinate bounds, atom names, indices and checksums. The optional historical sidecar binds its guided placements to the base archive. For ordinary screening, retain the small pose lists and score tables. Save full archives only if a downstream analysis uses them.
