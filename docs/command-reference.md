# Command reference

## Compare CPU profiles

Run these commands from the source directory with Python 3.11 or later. They read the [packaged CPU comparison](../benchmarks/pareto/COMPARISON.md) offline.

```sh
./bin/docking --version
./bin/docking profiles
./bin/docking profiles --frontier
./bin/docking profiles --frontier --panel occupied
./bin/docking profiles --max-mean 3
./bin/docking profiles --max-mean 3 --panel flexible
./bin/docking profiles --all
```

The default view shows the four presets. `--frontier` keeps a setting when none of the other 23 settings matches or improves both accuracy and mean runtime while improving at least one. `--max-mean 3` prints flags for the most accurate setting that averaged at most three seconds on the benchmark CPU. The command breaks ties in favor of the lower mean. Hardware and ligand size affect runtime. To limit search time on your machine, see `--timeout` below.

By default the selector uses all 2,772 cases. The `--panel` option restricts **both** accuracy and timing to a published subset. It reads aggregate statistics offline and never inspects your query.

| Use case | Option | Cases |
|---|---|---:|
| Cross-docking | `--panel cross` | 2,464 |
| A different molecule marks the pocket | `--panel occupied` | 2,229 |
| Marked pocket, query with at least four rotatable bonds | `--panel flexible` | 1,500 |
| Marked pocket, query with fewer than four rotatable bonds | `--panel less-flexible` | 729 |
| Astex apo receptor | `--panel apo` | 235 |
| PoseX-CD, original human cases | `--panel posex` | 463 |
| PoseX-CD, original and added cases | `--panel posex-combined` | 926 |
| Primary and companion studies | `--panel all` | 3,612 |

Run `./bin/docking profiles --help` for every panel. The selector uses the host-tuned build times. See [Linux package results](../benchmarks/pareto/LINUX.md) for the portable builds. That check used Scout at 1/16 and the other three profiles at their defaults. `--all` includes the five box controls, the previous release and the other CPU engines. Only this view uses all 35 rows to identify the frontier.

## Dock ligands

| Interface | Inputs and output |
| --- | --- |
| `./bin/docking cpu` | Trim CPU docking supports PDB and mmCIF receptors, SMILES, SDF, MOL, MOL2 and CCD ligands. Writes original, selected and adjusted poses in mmCIF and SDF. |
| `./bin/docking gpu` | [Mooring](../docking/gpu/README.md) uses a positioned site ligand and flexible CUDA search. Writes ranked multi-record SDF files, `scores.tsv` and `run.json`. Requires native refiner and CUDA PyTorch. |
| `python -m docking.refine` | Python module entry point for Trim. |
| `python -m docking.native` | Native search and research-mode interface. Writes indexed pose mmCIFs, scores, run metadata and native diagnostics. |
| `docking --ligand query.cif --out poses.cif` | Runs a single CCD ligand against a receptor mmCIF. For this native command, include `--receptor`, `--center`, and `--size`. |
| `docking --ligand-batch library.cif --scores-out scores.tsv` | Streams a multi-block CCD library through shared maps. A dash reads stdin or writes stdout. |
| `docking --ligand-list paths.txt --scores-out -` | Reads a prepared CCD path per line. Use input `-` for a persistent process and a blank line to flush a request. Add `--out-dir` to save poses with the score stream. |
| `docking --grid-cache maps --prepare-maps` | Prepares atom-type maps for the supplied receptor box and exits. Ordinary docking can populate and reuse maps as needed. |

The Python frontend generates conformers from SMILES and 2D MOL/SDF. For usable 3D MOL, SDF, or MOL2 it preserves supplied heavy-atom coordinates, adds explicit hydrogens as needed, and checks stereochemistry. `--regenerate-3d` embeds a fresh conformer for structural inputs. CCD files retain their atom names and ideal coordinates by default. Use SDF or CCD with explicit bond orders for ligand coordinates originating in a PDB file.

Trim supports `--center X Y Z`, `--site-residues`, `--cocrystal-instance`, `--predicted-pockets`, `--site-manifest`, `--site` or a prepared `--pocket` to define the site. Mooring requires `--site` or `--cocrystal-instance`. Add `--lodestar` for shared-scaffold reranking. A site file contains known coordinates in SDF, MOL or PDB format. Native `--chain` takes an mmCIF label ID. The frontend maps a PDB author chain to its converted label chain. Coordinates and widths use Å. `--keep-prepared` exports the converted receptor and ligand batch for reuse.

### Trim CPU options

Choose a [Trim profile](../docking/refine/README.md) to set the search budget and the ranker together. The default is Deep. A site file or co-crystal instance enables guidance from the molecule that marks the pocket. A numerical box leaves the ranker to work with receptor and query chemistry alone.

| Option | Meaning |
| --- | --- |
| `--profile NAME` | `sprint` uses the native ranking and optional site adjustment. `scout` adds learned rescoring and coordinate shifts. `cruise` adds neural voting. `deep` also enables conditioned conformers on eligible queries. Applies to ordinary `--method precision` without `--pocket` or `--inlay`. |
| `--rosette` | Enable site guidance, the default for `--site` and `--cocrystal-instance`. |
| `--box-only` | Derive the same search box from `--site` or `--cocrystal-instance` and discard the marker for the rest of the run. |
| `--wide-rank` | Search the broad candidate set for ordinary numerical boxes. Scout, Cruise and Deep select this automatically. Incompatible with Sprint. |
| `--inlay` | Select the earlier shape-and-element site ranking without Quay or the additional guided search. |
| `--no-fender` | Omit the final bounded local refinement. |
| `--search-budget LEVEL` | Override the profile’s starts, restarts and conformer budget with `full`, `half`, `quarter`, `eighth`, `sixteenth` or `thirtysecond`. The fraction scales native search effort. The ranker stays the same. |
| `--pipeline` | Overlap search and ranking for a ligand library. The option requires more than one CPU thread to overlap work. |

A small search can return fewer candidates than a ranker needs. Trim records a fallback to native ranking in `scores.tsv` when the pool is too small. If there are no poses, the ligand receives `docking_failed` and the command exits with a nonzero status. Other ligands keep their results. Retry a failed ligand in a new directory with a larger search budget or a different seed. The benchmarks count the original failure.

Cruise and Deep score up to nine candidates even with `--modes 1`. Two Ballast checkpoints and Rigging vote with equal standardized weights and a selection threshold of 0.15. Deep can spend up to 60 seconds on Weft conformer generation for a marked pocket with at least four rotatable bonds in the query. On timeout it continues with the original query. All four profiles use Fender by default to repair severe contacts and internal strain.

```sh
./bin/docking cpu --receptor protein.pdb --site bound.sdf --ligand library.sdf \
  --pipeline --threads 2 --out-dir build/trim-library
```

See the [CPU comparisons](../benchmarks/pareto/COMPARISON.md) for accuracy and timing against other programs, [profile measurements](../benchmarks/pareto/PROFILES.md) for single queries and libraries, and the [component study](../benchmarks/pareto/COMPONENTS.md) for changes to the ranker.

### Outputs

The frontend reserves a new output directory. `scores.tsv` preserves original ligand IDs and identifies rejected preparations and missing poses. A partial run returns status 1 and retains successful results. Invocation or input setup errors return status 2. The native TSV and log retain the engine's original output. The native and Mooring frontends accept `--scores-only` for libraries where pose files would be large.

### Refine a shortlist

Run [the worked example](workflows.md#trim-cpu-docking) after enabling the refiner in CMake. Use the same receptor, pocket and molecule options as in the example. Run `./bin/docking cpu --help` for the complete list. The refiner always retains its prepared inputs and pose files.

| Option | Meaning |
| --- | --- |
| `--site PATH` | Derive the center and box from the heavy-atom coordinates of a positioned ligand. The position is the midpoint of the heavy-atom extrema. Each box width is the larger of 20 Å and the corresponding span plus 8 Å. Use `--site` without `--size`. |
| `--cocrystal-instance ID` | Select the deposited ligand using its label chain or author chain and residue. Guided Trim uses the same midpoint and minimum box widths as `--site`, unless you supply an explicit `--size`. |
| `--seed N` | Native search seed. Defaults to 17 for ordinary Precision and 1 for earlier methods. Weft uses a fixed seed of 17. |
| `--method precision` | Default for Trim. Select site-guided or box-only Precision based on the input and flags, including Fender local refinement. |
| `--pocket DIR` | Use a [prepared pocket](preparation.md#calibrate-a-pocket-for-precision-ranking) with Trim. The directory supplies the receptor, chain, center and size. |
| `--method both` | Use the 0.8 unassisted atom selection and adjustment. |
| `--method choice` | Change the selection while keeping all coordinates fixed. |
| `--method rigid` | Adjust the original learned selections without changing their order. |
| `--threads 4` | Use four native search and atom-scoring workers per ligand. The default is one. |
| `--modes 1` | Write only the first pose from each stage. The default and maximum are nine. |
| `--timeout 180` | Limit each native search to 180 seconds. |
| `--archive-binary`, `--refinement-library`, `--model-dir` | Override the archive exporter, compiled library or refinement weight directory. |

For successful rows in `scores.tsv`, open `baseline_pose_file` for the original order, `input_pose_file` for the selected poses before adjustment and `pose_file` for the final poses. Each mmCIF has a companion SDF with candidate IDs, original energies and displacement in Å. The first selected pose's original energy is in `input_native_score`. The `score` column stays empty because the refiner does not recompute energy at the final coordinates. Check `fallback` for small pools that retained the original predictions. Inspect `ranking.jsonl` for per-query diagnostics and the Fender record for each returned pose. The `fender` entries identify accepted rigid and strain corrections (`rigid`, `strain`, `second_move`) or a repair error. `displacement_before_fender_A` records the previous movement and `displacement_A` records movement from the selected input pose after Fender.

With fewer than 24 candidates, Trim keeps the native shortlist and records the fallback. The Cruise and Deep votes can still move a candidate to first place. Fender can adjust the retained poses when enabled. See [model fitting](../benchmarks/pose_refinement/README.md) for the optional training recipe.

`run.json` records the profile, search budget, native timeout, ligand preparation and ranking options, model digests and hashes of the prepared inputs and native binaries. The `versions` field identifies Docking, Python and each CPU dependency. `box_only` records whether you explicitly passed `--box-only`. For a guided run, it also records the hash of `prepared/site-field.txt`. Scout, Cruise and Deep record a Quay digest for marked sites. `ranking.jsonl` reports which poses each query produced and which one moved to first place. For queries eligible for Weft, it records any conditioning timeout. Look in `prepared/conditioned/` for the resulting CCD files.

### Mooring GPU

Run `./bin/docking gpu --help` for the available options. See [the GPU guide](../docking/gpu/README.md) for a worked example.

| Option | Meaning |
| --- | --- |
| `--site PATH` | Read the positioned ligand or site shape from a single SDF, MOL or PDB file, in the receptor frame. |
| `--cocrystal-instance ID` | Use the coordinates of the deposited ligand instance by mmCIF label chain or PDB author chain and residue (`A:123`). Choose one site option. |
| `--device cuda` | Run CUDA search and ranking (default). `torch-cpu` runs the same method on CPU for testing. |
| `--modes N` | Return up to N ranked poses (1–40, default 9). |
| `--scores-only` | Write the score records without pose files. |
| `--keep-prepared` | Retain converted receptor and ligand files. |
| `--regenerate-3d` | Embed fresh query conformers from the input chemistry. |
| `--threads N` | CPU PyTorch thread count (default 1). |
| `--ligand-protonation` | `infer` (default) uses inferred protonation. `auto` rejects supplied-protonation tags. |

Both CPU and GPU runs accept `--ligand` and `--smiles` repeatedly. Mooring's higher-is-better combined pose score describes poses of one query molecule and incorporates the supplied site coordinates. Use an earlier independent ligand for site information in prospective tests.

### Select poses and control protonation

Use `--pose-ranker benchmarks/weights/pose-pool.fdpose` in the Python frontend or the native CLI to select placements from the entire refined pool. This option enables the thorough preset unless you select `--iterative`. Do not supply individual search budgets with a preset. The reported score is the native energy of the returned placement. The pose order can differ from energy order.

Use `--ligand-protonation auto` to honor the `_docking_ligand.protonation supplied` tag on individual CCD records and infer roles on the rest. Use `supplied` to rely on each formal charge and its explicit bonded hydrogens or `infer` to force the default rules. See [state preparation and diagnostics](preparation.md).

| Command | Inputs and outputs |
| --- | --- |
| `python -m docking.history prepare` | Align earlier co-crystals or import positioned binders. Add `--calibrate` to generate redocks for `refine --pocket`. Write `pocket.json`, receptor, ligand files and residue contacts. |
| `python -m docking.history dock` | Screen against a prepared pocket. Add `--guided` for shared-core starts and `--contact-prior` for the mapped contact profile. Inspect `ranking.jsonl`, `scores.tsv` and pose files. |
| `python -m docking.ensemble` | Align runs from several prepared pockets and trace each retained pose to its receptor. |
| `python -m docking.ligand_states` | Enumerate supplied or pH-dependent states with parent identities and a record of failures. |
| `python -m docking.interactions` | Inspect contacts with `--run DIR` or [`--ensemble DIR`](preparation.md#trace-an-interaction-to-the-receptor-that-generated-the-pose). Add `--plip` or `--prolif` for interaction types. |
| `python benchmarks/receptor_relaxation/prepare.py` | Prepare a standard receptor with PDBFixer and restrained OpenMM minimization. Read `quality.json` before using a variant. |
| `python examples/pocket_demo.py` | Exercise a two-structure workflow with the included examples. |
| `python benchmarks/pose_ranking/fetch.py` | Retrieve or verify the registered development inputs. See [training and archives](../benchmarks/pose_ranking/README.md). |

## Set up the protein and search

| Command | Purpose |
| --- | --- |
| `predict_site.py` | Build a protein-only receptor and run P2Rank. Output `site.json` and pocket predictions. |
| `prepare_receptor.py` | Annotate histidine states from an mmCIF structure and a specified pH. Output another mmCIF. |
| `prepare_placement_guide.py` | Prepare an optional related-ligand guide from a co-crystal. |
| `docking --help` | List native search budgets, seeds, restart policies, grid settings, fitted weights, and output formats. |
| `docking-pose-terms` and `fit_pose_weights.py` | Export native interaction features and fit experimental coefficient profiles. |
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
| `pose_selector.py --receptor protein.cif --ligand query.cif --poses poses.cif` | [Rank up to nine poses](../benchmarks/results/transfer/README.md#reproduce-the-coefficient-fit) from the CASF thorough profile using a frozen model. Build `docking-pose-terms` first. |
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
