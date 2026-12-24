# Choose a docking workflow

| Workflow | Command | Site input |
| --- | --- | --- |
| Trim CPU, site-guided | `./bin/docking cpu --site SITE` | Positioned site ligand in the receptor frame |
| Trim CPU, box-only | `./bin/docking cpu --center X Y Z` | Coordinates, residues, prepared pocket or a predicted site. Add `--box-only` for either occupied-site selector. |
| Mooring GPU | `./bin/docking gpu` | Positioned ligand or site shape file, or a co-crystal ligand instance |

Run `./bin/docking cpu --help` or `./bin/docking gpu --help` for the full options. The [CPU example](workflows.md#trim-cpu-docking) and [GPU example](workflows.md#mooring-gpu-docking) use the same included receptor and six query molecules.

Trim uses Quay and an additional site-guided search when supplied a site molecule. Weft conditions flexible queries, while Spinnaker serves the remaining occupied queries. A deposited ligand instance supplied with `--cocrystal-instance` selects the same workflow. With a box alone, Trim uses wide Precision ranking. Both ordinary workflows select the first pose using Ballast and Rigging, then apply Fender refinement. It can incorporate earlier co-crystals by [calibrating the pocket](preparation.md#calibrate-a-pocket-for-precision-ranking). Mooring uses a site shape for search and ranking. Use the same coordinates as the receptor, and use earlier ligand information that would have been available before making the prediction.

## Legacy and research interfaces

The `docking` native CLI and `python -m docking.native` remain available for original energy-based search, scoring experiments and reproduction. The Python module's `--mode` options (`standard`, `precision`, `vote`, `combined`) are used by earlier studies. The legacy GPU `--device cuda` path differs from Mooring. The [0.10.0 release notes](https://github.com/slavanaprienko/docking/releases/tag/v0.10.0) and [GPU research protocols](../benchmarks/gpu/) record the relevant methods.

Use `python -m docking.native --mode MODE --help` for advanced research options. Trim is also available through `python -m docking.refine`.
