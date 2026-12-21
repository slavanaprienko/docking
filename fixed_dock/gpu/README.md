# Dock on an NVIDIA GPU

The command line uses the native CPU engine by default. Choose `--device cuda` to run flexible pose search, the Contest neural ranker and coordinate repair with PyTorch. Input preparation, receptor typing and some ranking features still run on the CPU.

Follow the [installation guide](../../docs/installation.md), including the native refiner build with `-DFIXED_DOCK_BUILD_POSE_REFINER=ON`. Install CUDA-enabled PyTorch in the Python environment. Run from the source root with a new output directory.

```sh
python -m fixed_dock --device cuda \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --out-dir cuda-example
```

Each ligand gets 256 starts by default. The engine ranks up to 24 distinct candidates and writes up to nine repaired poses to a multi-record SDF, best first. Use `--starts` to change the search budget or `--diverse-conformers` for additional starting shapes. Ligands run sequentially with parallel starts. The separate [batched screening experiment](../../benchmarks/gpu/FLEX_SCREEN.md) measures a different workload.

- Read `scores.tsv` for status, pose count, file path and the first pose’s search energy. Lower energy is preferred during search.
- Inspect each SDF record’s `rank`, `search_energy` and `pose_score`. Higher Contest scores are preferred within a ligand. Both scores precede repair. Neither estimates binding affinity.
- Check `run.json` for device, PyTorch version and settings. Use `--scores-only` to omit structures.

CUDA requires a cubic search box and inferred protonation. The default box is 20 Å wide with a soft boundary. Use the native engine for supplied protonation states, custom weights, grid files and native search presets. If CUDA is unavailable the command exits with an error. For a small diagnostic run, use `--device torch-cpu --starts 16` to exercise the same algorithm on CPU.

For accuracy-sensitive runs, use CPU precision. The [released CLI comparison](../../benchmarks/gpu/CLI.md) found valid shortlists in 63 of 86 cross-docks with CPU precision, 46 with CUDA defaults and 52 with extra CUDA conformers. The [hybrid benchmark](../../benchmarks/gpu/EXTENSION.md) combines multiple searches and does not measure this command’s accuracy. Keep the [CPU results](../../benchmarks/results/precision09/README.md) separate too.

## Use your own structures

The H100 example ran on Linux with Python 3.12 and PyTorch 2.8.0 built for CUDA 12.8. For that environment, after installing the project requirements, run the following commands from the checkout.

```sh
source build/.venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
python -m unittest -v fixed_dock.gpu.test_cli
```

If you have a PDB receptor and an SDF library, replace the center with the pocket coordinates in your receptor’s frame. The example uses the center of the 3PTB site.

```sh
python -m fixed_dock --device cuda --receptor receptor.pdb --chain A \
  --center -1.7591 14.4610 16.9158 --ligand library.sdf \
  --diverse-conformers --starts 512 --modes 5 --out-dir library-poses
```

For a small installation check without an NVIDIA GPU, run the same PyTorch code on the CPU with a single SMILES string.

```sh
python -m fixed_dock --device torch-cpu \
  --receptor benchmarks/structures/3PTB.cif --chain A --cocrystal-instance C \
  --smiles 'NC(=N)c1ccccc1' --starts 16 --modes 3 --out-dir torch-check
```

## Developer checks

```sh
python -m unittest -v fixed_dock.gpu.test_geometry
```

The test always runs on CPU and adds each available GPU backend. To require a single visible H100 before testing a new CUDA environment, run this check first.

```sh
nvidia-smi
python - <<'PY'
import torch
if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
    raise SystemExit("Expected exactly one visible H100")
print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)
PY
```

For a prepared pose pool, pass the same receptor, CCD, ligand atom names and coordinates in Å used by the CPU geometry scorer. All coordinates must be in the receptor frame.

```python
from pathlib import Path
from fixed_dock.refine import physics
from fixed_dock.refine.precision import coefficients
from fixed_dock.refine.rigid import _native
from fixed_dock.gpu.refinement import proposals

complexes = physics.encode(receptor, ccd, names, xyz, native=_native.library(), chain=chain)
weights = coefficients(Path("benchmarks/weights/refinement"))
initial, proposed, coordinates = proposals(complexes, weights, device="cuda")
```

The optimizer adjusts translation and rotation, including polar axes, and retains the best geometry score within 0.85 Å RMSD of the input. It uses continuous features before the CPU ranker's half-precision rounding and standardization. The 0.9 geometry fit is only one component of the ranker. A higher geometry score does not establish improved RMSD, physical validity or activity. Preserve the input pool as a control and evaluate experimental proposals separately.

This first implementation materializes all ligand–receptor atom pairs within a batch. Lower the batch size for large receptors. CUDA reductions can differ slightly in rounding order. There is no validated GPU speedup or accuracy claim.
