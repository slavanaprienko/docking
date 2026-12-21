# Experimental GPU geometry and refinement

This module computes the 890 interaction measurements used in the Fixed Dock 0.9 geometry correction. It uses PyTorch with explicit CUDA, MPS or CPU device selection. The CLI still uses the CPU implementation. PyTorch is optional for the rest of Fixed Dock.

Start with the [native refiner and Python environment](../../docs/installation.md). Install a PyTorch build appropriate for the host in that environment. Run from the source root.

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
