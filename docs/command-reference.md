# Command reference

## Dock ligands

| Interface | Inputs and output |
| --- | --- |
| `python -m fixed_dock` | Accepts protein PDB, ENT, or mmCIF and ligands from SMILES, SMILES files, SDF, MOL, single-molecule MOL2, or CCD CIF. Supports gzip inputs and one or more ligand files. Writes indexed pose mmCIFs, `scores.tsv`, `run.json`, and native diagnostics. |
| `fixed-dock --ligand query.cif --out poses.cif` | Runs a single CCD ligand against a receptor mmCIF. For this native command, include `--receptor`, `--center`, and `--size`. |
| `fixed-dock --ligand-batch library.cif --scores-out scores.tsv` | Streams a multi-block CCD library through shared maps. A dash reads stdin or writes stdout. |
| `fixed-dock --ligand-list paths.txt --scores-out -` | Reads a prepared CCD path per line. Use input `-` for a persistent process and a blank line to flush a request. Add `--out-dir` to save poses with the score stream. |
| `fixed-dock --grid-cache maps --prepare-maps` | Prepares atom-type maps for the supplied receptor box and exits. Ordinary docking can populate and reuse maps as needed. |

The Python frontend generates conformers from SMILES and 2D MOL/SDF. For usable 3D MOL, SDF, or MOL2 it preserves supplied heavy-atom coordinates, adds explicit hydrogens as needed, and checks stereochemistry. `--regenerate-3d` embeds a fresh conformer for structural inputs. CCD files retain their atom names and ideal coordinates by default. Use SDF or CCD with explicit bond orders for ligand coordinates originating in a PDB file.

Use `--center X Y Z`, `--site-residues`, `--cocrystal-instance`, `--predicted-pockets`, or `--site-manifest` to specify the box in the frontend. Native `--chain` takes an mmCIF label ID. The frontend maps a PDB author chain to its converted label chain. Coordinates and widths use Å. `--keep-prepared` exports the converted receptor and ligand batch for reuse.

The frontend reserves a new output directory. `scores.tsv` preserves original ligand IDs and identifies rejected preparations and missing poses. A partial run returns status 1 and retains successful results. Invocation or input setup errors return status 2. The native TSV and log retain the engine's original output. Use `--scores-only` for libraries where pose files would be large.

## Set up the protein and search

| Command | Purpose |
| --- | --- |
| `predict_site.py` | Build a protein-only receptor and run P2Rank. Output `site.json` and pocket predictions. |
| `prepare_receptor.py` | Annotate histidine states from an mmCIF structure and a specified pH. Output another mmCIF. |
| `prepare_placement_guide.py` | Prepare an optional related-ligand guide from a co-crystal. |
| `fixed-dock --help` | List native search budgets, seeds, restart policies, grid settings, fitted weights, and output formats. |
| `fixed-dock-pose-terms` and `fit_pose_weights.py` | Export native interaction features and fit experimental coefficient profiles. |
| `calibrate_pocket.py` | Fit a one-receptor score against experimental poses and native decoys. |
| `pocket_evidence.py` and `pocket_campaign.py catalog/review` | Collect public data and inventory pocket structures, contacts, ions, and water. |
| `pocket_campaign.py prepare/screen` | Fit and qualify a frozen one- or multi-receptor recipe, then apply it to a prepared library. |

Python helper filenames in these tables live under `benchmarks/`. Run `python benchmarks/NAME.py --help` for exact options. The [benchmark guide](../benchmarks/README.md) documents the optional interaction fields, water sites, contact triplets, and search comparators.

## Rank a library

| Command | Purpose |
| --- | --- |
| `ligand_ensemble.py --train measured.tsv --library library.tsv --out ranked.tsv` | [Rank a complete query pool](workflows.md#rank-an-unlabeled-library-with-measured-controls) from measured labels. Optionally blend native docking ranks with `--rank-by ligand_native`. |
| `pocket_screen.py measured.tsv held-out.tsv` | Evaluate a fingerprint classifier with and without the native energy on held-out scaffolds. |
| `selectivity.py matrix.tsv --output ranks.csv` | Compare four unsupervised rankings of a complete compound-by-target energy table. |
| `fingerprint_screen.py build/fit/scan` | Cache SMILES fingerprints, fit a model from labeled actives and inactives, and rank a library. |
| `fingerprint_screen.py similarity/similarity-panel` | Rank by nearest known binder for one or more targets. |
| `fingerprint_screen.py diverse` | Sample candidates with no labels or binders. |
| `fingerprint_screen.py panel` | Scan one library cache with several models. |
| `rerank_shortlist.py` and `rerank_panel.py` | Reorder candidate lists with an ensemble trained on measured labels. |
| `dock_shortlist.py` and `dock_panel.py` | Convert SMILES to CCD, dock against one or more sites, and optionally rescore a smaller first-pass list. |
| `pocket_screen_model.py fit/screen/shortlist` | Fit a ligand-only model from a qualified campaign, score prepared compounds, and choose a scaffold-diverse shortlist. |
| `source_index.py` | Index a large SMILES file for repeated shortlist lookup. |

The original [local development notes](../benchmarks/local-workflows.md) describe additional streaming and benchmarking wrappers. Several require external programs or specific local research binaries.

## Evaluate poses and benchmarks

| Command | Purpose |
| --- | --- |
| `pose_reference.py` | Compare predicted poses to complete deposited ligand copies in the receptor frame. |
| `pose_checks.py` | Apply the recorded PoseBusters checks to a benchmark report. |
| `pose_selector.py --receptor protein.cif --ligand query.cif --poses poses.cif` | [Rank up to nine poses](../benchmarks/results/transfer/README.md#reproduce-the-coefficient-fit) from the CASF thorough profile using a frozen model. Build `fixed-dock-pose-terms` first. |
| `pose_diagnostics.py` | Diagnose ranking, geometry, and native energy contributions in a pose set. |
| `run.py`, `astex.py`, and `posebusters_panel.py` | Run bundled known-pocket docking panels and compute pose recovery. |
| `second_baseline.py` | Use separately installed smina or rDock under the comparison harness. |
| `dock_accuracy.py` | Run a deep native search and, when supplied, an external neural ranker. |

```sh
python benchmarks/pose_reference.py \
  --structure benchmarks/structures/3PTB.cif --component benchmarks/components/BEN.cif \
  --label-asym-id C --poses build/redock/poses/ligand-1-poses.cif
```

The [benchmark protocols](../benchmarks/README.md) give inputs and budgets. The [research snapshot](../benchmarks/results/README.md) gives measured comparisons and limits.
