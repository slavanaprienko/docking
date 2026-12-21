# Command reference

## Dock ligands

| Interface | Inputs and output |
| --- | --- |
| `python -m fixed_dock` | Accepts protein PDB, ENT, or mmCIF and ligands from SMILES, SMILES files, SDF, MOL, single-molecule MOL2, or CCD CIF. Supports gzip inputs and one or more ligand files. Writes indexed pose mmCIFs, `scores.tsv`, `run.json`, and native diagnostics. |
| `python -m fixed_dock --device cuda` | [Experimental GPU search and ranking](../fixed_dock/gpu/README.md) writes multi-record SDF files, `scores.tsv` and `run.json`. Requires the refiner library and CUDA PyTorch. Use `torch-cpu` to test this algorithm on CPU. |
| `python -m fixed_dock.refine` | Uses the same molecule formats for the optional [pose refiner](#refine-a-shortlist). Exports the original and adjusted selections as both SDF and mmCIF. |
| `fixed-dock --ligand query.cif --out poses.cif` | Runs a single CCD ligand against a receptor mmCIF. For this native command, include `--receptor`, `--center`, and `--size`. |
| `fixed-dock --ligand-batch library.cif --scores-out scores.tsv` | Streams a multi-block CCD library through shared maps. A dash reads stdin or writes stdout. |
| `fixed-dock --ligand-list paths.txt --scores-out -` | Reads a prepared CCD path per line. Use input `-` for a persistent process and a blank line to flush a request. Add `--out-dir` to save poses with the score stream. |
| `fixed-dock --grid-cache maps --prepare-maps` | Prepares atom-type maps for the supplied receptor box and exits. Ordinary docking can populate and reuse maps as needed. |

The Python frontend generates conformers from SMILES and 2D MOL/SDF. For usable 3D MOL, SDF, or MOL2 it preserves supplied heavy-atom coordinates, adds explicit hydrogens as needed, and checks stereochemistry. `--regenerate-3d` embeds a fresh conformer for structural inputs. CCD files retain their atom names and ideal coordinates by default. Use SDF or CCD with explicit bond orders for ligand coordinates originating in a PDB file.

Use `--center X Y Z`, `--site-residues`, `--cocrystal-instance`, `--predicted-pockets`, or `--site-manifest` to specify the box in the frontend. Native `--chain` takes an mmCIF label ID. The frontend maps a PDB author chain to its converted label chain. Coordinates and widths use Å. `--keep-prepared` exports the converted receptor and ligand batch for reuse.

The frontend reserves a new output directory. `scores.tsv` preserves original ligand IDs and identifies rejected preparations and missing poses. A partial run returns status 1 and retains successful results. Invocation or input setup errors return status 2. The native TSV and log retain the engine's original output. Use `--scores-only` for libraries where pose files would be large.

### Refine a shortlist

Run [the worked example](workflows.md#spend-more-cpu-time-on-pose-accuracy) after enabling the refiner in CMake. Use the same receptor, pocket and molecule options as in the example. Run `python -m fixed_dock.refine --help` for the complete list. The refiner always retains its prepared inputs and pose files.

| Option | Meaning |
| --- | --- |
| `--method precision` | Default in 0.9. Combine local atom scores with interaction geometry, then apply the bounded adjustment. |
| `--pocket DIR` | Use a [prepared pocket](preparation.md#calibrate-a-pocket-for-precision-ranking) with precision. The directory supplies the receptor, chain, center and size. |
| `--method both` | Use the 0.8 unassisted atom selection and adjustment. |
| `--method choice` | Change the selection while keeping all coordinates fixed. |
| `--method rigid` | Adjust the original learned selections without changing their order. |
| `--threads 4` | Use four native search and atom-scoring workers per ligand. The default is one. |
| `--modes 1` | Write only the first pose from each stage. The default and maximum are nine. |
| `--timeout 180` | Limit each native search to 180 seconds. |
| `--archive-binary`, `--refinement-library`, `--model-dir` | Override the archive exporter, compiled library or refinement weight directory. |

For successful rows in `scores.tsv`, open `baseline_pose_file` for the original order, `input_pose_file` for the selected poses before adjustment and `pose_file` for the final poses. Each mmCIF has a companion SDF with candidate IDs, original energies and displacement in Å. The first selected pose's original energy is in `input_native_score`. The `score` column stays empty because the refiner does not recompute energy at the final coordinates. Check `fallback` for small pools that retained the original predictions. Inspect `run.json` for parameters and model hashes and `ranking.jsonl` for per-query diagnostics. When fewer than 24 modes are available, the refiner returns the original ranked poses and marks the fallback. See [model fitting](../benchmarks/pose_refinement/README.md) for the optional training recipe.

### Select poses and control protonation

Use `--pose-ranker benchmarks/weights/pose-pool.fdpose` in the Python frontend or the native CLI to select placements from the entire refined pool. This option enables the thorough preset unless you select `--iterative`. Do not supply individual search budgets with a preset. The reported score is the native energy of the returned placement. The pose order can differ from energy order.

Use `--ligand-protonation auto` to honor the `_fixed_dock_ligand.protonation supplied` tag on individual CCD records and infer roles on the rest. Use `supplied` to rely on each formal charge and its explicit bonded hydrogens or `infer` to force the default rules. See [state preparation and diagnostics](preparation.md).

| Command | Inputs and outputs |
| --- | --- |
| `python -m fixed_dock.history prepare` | Align earlier co-crystals or import positioned binders. Add `--calibrate` to generate redocks for `refine --pocket`. Write `pocket.json`, receptor, ligand files and residue contacts. |
| `python -m fixed_dock.history dock` | Screen against a prepared pocket. Add `--guided` for shared-core starts and `--contact-prior` for the mapped contact profile. Inspect `ranking.jsonl`, `scores.tsv` and pose files. |
| `python -m fixed_dock.ensemble` | Align runs from several prepared pockets and trace each retained pose to its receptor. |
| `python -m fixed_dock.ligand_states` | Enumerate supplied or pH-dependent states with parent identities and a record of failures. |
| `python -m fixed_dock.interactions` | Inspect contacts with `--run DIR` or [`--ensemble DIR`](preparation.md#trace-an-interaction-to-the-receptor-that-generated-the-pose). Add `--plip` or `--prolif` for interaction types. |
| `python benchmarks/receptor_relaxation/prepare.py` | Prepare a standard receptor with PDBFixer and restrained OpenMM minimization. Read `quality.json` before using a variant. |
| `python examples/pocket_demo.py` | Exercise a two-structure workflow with the included examples. |
| `python benchmarks/pose_ranking/fetch.py` | Retrieve or verify the registered development inputs. See [training and archives](../benchmarks/pose_ranking/README.md). |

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
| `reference_stereo.py` | Check the input ligand and optional poses for tetrahedral geometry that disagrees with a deposited ligand. |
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

A low RMSD can hide a reversed stereocenter. Check the ligand before interpreting a redocking result. This example uses the bundled BRD4 complex.

```sh
python benchmarks/reference_stereo.py \
  --structure benchmarks/structures/3MXF.cif --component benchmarks/components/JQ1.cif \
  --label-asym-id B > stereo.json
```

Use `--query prepared.cif` for a separately prepared ligand CCD. Add `--poses poses.cif` to compare each ranked model with each complete deposited alternative. The JSON lists the atoms and geometry behind each flag. Review `opposite`, `ambiguous` and `unknown` before interpreting the result. A ligand with `no_assessable_center` had no eligible tetrahedral center. The checker leaves inputs unchanged. See the [905-case diagnostic](../benchmarks/results/preparation/README.md#can-the-input-reproduce-the-reference-stereochemistry).

The [benchmark protocols](../benchmarks/README.md) give inputs and budgets. The [research snapshot](../benchmarks/results/README.md) gives measured comparisons and limits.
