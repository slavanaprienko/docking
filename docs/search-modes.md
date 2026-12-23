# Choose a docking workflow

| Workflow | Command | Site input |
| --- | --- | --- |
| Trim CPU | `./docking cpu` | Coordinates, residues, co-crystal, prepared pocket or a predicted site |
| Mooring GPU | `./docking gpu` | Positioned ligand or site shape file, or a co-crystal ligand instance |

Run `./docking cpu --help` or `./docking gpu --help` for the full options. The [CPU example](workflows.md#trim-cpu-docking) and [GPU example](workflows.md#mooring-gpu-docking) use the same included receptor and six query molecules.

Trim can incorporate earlier co-crystals by [calibrating the pocket](preparation.md#calibrate-a-pocket-for-precision-ranking). Mooring uses a site shape for search and ranking. Use the same coordinates as the receptor, and use earlier ligand information that would have been available before making the prediction.

## Legacy and research interfaces

The `fixed-dock` native CLI and `python -m fixed_dock` remain available for original energy-based search, scoring experiments and reproduction. The Python module's `--mode` options (`standard`, `precision`, `vote`, `combined`) are used by earlier studies. The legacy GPU `--device cuda` path differs from Mooring. The [0.10.0 release notes](release-notes.md#fixed-dock-0100) and [GPU research protocols](../benchmarks/gpu/) record the relevant methods.

Use `python -m fixed_dock --mode MODE --help` for advanced research options. Trim is also available through `python -m fixed_dock.refine` for compatibility.
