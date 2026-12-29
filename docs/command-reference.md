# Command reference

## Saros

```sh
./bin/docking saros protein.pdb query.sdf box.json pose.sdf
```

Saros docks one ligand in a known pocket on one CPU thread. Supply a receptor PDB without the query or reference ligand, a single connected 3D query conformer in SDF and a JSON search box. The box is `[[x, y, z], [dx, dy, dz]]` in ångströms. Give the center and full side lengths in the receptor coordinate frame.

Saros generates alternative conformers from the query and returns one ranked pose in a new SDF. The output contains the heavy-atom graph and the properties `engine=saros` and `rank=1`. It has no predicted affinity or calibrated confidence. The standalone command `./bin/saros` takes the same four arguments.

[Install the CPU extensions](installation.md#install-the-box-only-cpu-engines) · [Run the example](workflows.md#saros-cpu-docking) · [Training comparisons](../research/armillary/README.md)

## Truss

```sh
./bin/docking truss protein.pdb query.sdf box.json pose.sdf
```

Use the [Truss and Jade environment](installation.md#install-the-box-only-cpu-engines). The [four file arguments](#jade) have the same meaning in both engines. Truss runs six searches on one CPU thread and writes one pose. Its standalone command, `./bin/truss`, accepts the same four paths. Choose a new output file in an existing directory.

Supply the receptor without the query or a reference ligand. Truss reads one connected 3D query conformer and can generate three alternatives. It uses the numerical box to locate the site. The `--explain` and `--model` options belong to Jade.

[Run the example](workflows.md#truss-cpu-docking) · [How the 999 coefficients work](../research/keystone/README.md#what-the-coefficients-do)

## Jade

```sh
./bin/docking jade protein.pdb query.sdf box.json pose.sdf --explain decision.json
```

Use the [Jade environment](installation.md#install-the-box-only-cpu-engines). The standalone `./bin/jade` command accepts the same arguments. Each invocation processes one molecule on one CPU thread.

| Argument | Meaning |
|---|---|
| `protein.pdb` | Receptor in PDB format, with the query and any pocket-defining ligand removed. The first model supplies the receptor. Water and hydrogen atoms are ignored. |
| `query.sdf` | One connected ligand with a 3D starting conformer and 3 to 160 heavy atoms. Supply the protonation and stereochemistry you intend to dock. |
| `box.json` | Two arrays of three numbers, the center and full lengths in Å. For example, `[[11, -3, 9], [20, 20, 20]]`. Each length must be positive and at most 60 Å. |
| `pose.sdf` | New output file for one heavy-atom pose in the receptor frame. |
| `--explain PATH` | Optional new JSON file with the candidate counts, neighborhood support, score terms and displacement. |
| `--model PATH` | Optional path to an independently rebuilt model. Omit it for the distributed coefficients. |

Use different, unused output paths with existing parent directories. Unsupported elements or invalid inputs produce an error. Jade scores poses of the same query. Neither the linear score nor neighborhood support estimates affinity or the probability of binding. [Example](workflows.md#jade-cpu-docking) · [Selection and refinement](../research/rapids/METHODS.md)

## Plumbline

```sh
./bin/docking plumbline leyden --receptor protein.pdb --ligand query.sdf \
  --center 12.5 -4.0 8.0 --size 22 20 24 --out poses.sdf --explain > decision.json
```

Supply exactly one molecule. [Run a bundled example](workflows.md#plumbline-cpu-docking) or list all measured profiles with `./bin/docking plumbline --help`. The profile fixes the search, coefficients and correction rules. The command runs on one CPU thread.

| Argument | Meaning |
|---|---|
| `PROFILE` | Positional name. Use `leyden` for accuracy or `lugwall` and `sprit` for smaller equations. |
| `--receptor`, `--chain` | Use a PDB or mmCIF receptor and an optional chain. Leyden also accepts a prepared receptor directory. |
| `--ligand` | One query, for example a SMILES record, SDF or CCD component. |
| `--center X Y Z`, `--size DX DY DZ` | Required center and full edge lengths in ångströms in the receptor frame. |
| `--out` | New SDF path. All poses have a one-based `rank`. Leyden writes decision scores in rank order in the JSON `scores` list. Other profiles also write `plumbline_score` in the SDF. |
| `--modes` | Maximum number of poses to report, from 1 to 9. The default is 9. |
| `--explain` | Add the winner, competing pose and per-term contributions to the JSON written to standard output. |

The raw candidate indices in the JSON start at zero. The SDF starts with the top-ranked pose. Compare scores within one query. The fitted score is on an arbitrary scale. [Research options and training](../benchmarks/plumbline/PROTOCOL.md)

### Prepare a Leyden receptor

```sh
./bin/docking plumbline prepare --receptor protein.pdb --out prepared
./bin/docking plumbline leyden --receptor prepared --ligand query.sdf \
  --center 12.5 -4.0 8.0 --size 22 20 24 --out poses.sdf
```

Use a new directory for `prepare`. The cache contains the receptor, `fields.npz` and `report.json`. If you need one chain, supply `--chain` during preparation. Docking reuses that selection. Prepare a new cache for a different selection or a changed structure.

Use `--reduce PATH` with `prepare` or with `leyden` on an uncached structure to specify the executable. The complete downloads include it. [Source installation](installation.md#build-reduce-for-leyden) · [Charges, hydrogen positions and ranking](../benchmarks/plumbline/galvani/README.md)

## Compare CPU profiles

Run these commands in a checkout or an unpacked download with Python 3.11 or later. They read the [packaged Trim results](../benchmarks/trim/COMPARISON.md) offline. For Plumbline, see the [CPU comparison](../benchmarks/plumbline/RESULTS.md).

```sh
./bin/docking --version
./bin/docking profiles
./bin/docking profiles --box-only --frontier
./bin/docking profiles --reference-guided --panel occupied
./bin/docking profiles --box-only --max-mean 3
./bin/docking profiles --panel flexible --max-mean 3
./bin/docking profiles --all
```

The default view shows Sprint, Scout, Cruise and Deep. Choose the mode that matches your inputs.

- `--box-only` shows results for a numerical search box. Supply the center and dimensions or derive them from a reference ligand.
- `--reference-guided` uses a co-crystallized reference ligand when available. The other cases use the same box-only command. Use `--panel occupied` to restrict the comparison to cases with a reference ligand.
- `--frontier` shows settings for which no measured Trim alternative in the same mode is both at least as fast and at least as accurate, with an improvement on one measure.
- `--max-mean 3` prints flags for the most accurate setting that averaged at most three seconds, breaking ties in favor of the lower mean. The limit applies to the published average. For a search timeout on your machine, see `--timeout`.
- `--all` includes every measured budget in the selected modes and five external CPU configurations.

Use `--panel` to choose the same cases for accuracy and timing. Run `./bin/docking profiles --help` for the full list.

| Panel | Option | Cases |
| --- | --- | ---: |
| All cases | `--panel main` | 2,772 |
| Cross-docking | `--panel cross` | 2,464 |
| Cross-docking with a reference ligand | `--panel occupied` | 2,229 |
| Reference ligand and at least four rotatable bonds in the query | `--panel flexible` | 1,500 |
| Reference ligand and zero to three rotatable bonds in the query | `--panel less-flexible` | 729 |
| Astex apo | `--panel apo` | 235 |
| PoseBusters redocking | `--panel posebusters` | 308 |
| Original datasets | `--panel original` | 2,094 |
| Added cross-docks | `--panel added` | 678 |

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

Choose a [Trim profile](../docking/refine/README.md) to set the search budget and ranking method. Deep is the default. With `--center X Y Z`, Trim uses the box alone. With `--site` or `--cocrystal-instance`, Trim also uses the reference ligand’s heavy-atom positions and element types. Add `--box-only` to use just its bounding box.

| Option | Meaning |
| --- | --- |
| `--profile NAME` | `sprint` uses the native ranking and optional site adjustment. `scout` adds learned rescoring and coordinate shifts. `cruise` adds neural voting. `deep` also enables conditioned conformers on eligible queries. Applies to ordinary `--method precision` without `--pocket` or `--inlay`. |
| `--rosette` | Enable reference-ligand guidance, the default for `--site` and `--cocrystal-instance`. |
| `--box-only` | Derive the box from `--site` or `--cocrystal-instance` and discard the reference ligand before search and ranking. |
| `--wide-rank` | Search the broad candidate set for ordinary numerical boxes. Scout, Cruise and Deep select this automatically. Incompatible with Sprint. |
| `--inlay` | Select the earlier shape-and-element site ranking without Quay or the additional guided search. |
| `--no-fender` | Omit the final bounded local refinement. |
| `--search-budget LEVEL` | Override the profile’s starts, restarts and conformer budget with `full`, `half`, `quarter`, `eighth`, `sixteenth` or `thirtysecond`. The fraction scales native search effort. The ranker stays the same. |
| `--pipeline` | Overlap search and ranking for a ligand library. The option requires more than one CPU thread to overlap work. |

A small search can return fewer candidates than a ranker needs. Trim records a fallback to native ranking in `scores.tsv` when the pool is too small. If there are no poses, the ligand receives `docking_failed` and the command exits with a nonzero status. Other ligands keep their results. Retry a failed ligand in a new directory with a larger search budget or a different seed. The benchmarks count the original failure.

In box-only mode, Scout, Cruise and Deep compare 24 candidates when the search returns a full shortlist. With a reference ligand, Cruise and Deep use two Ballast models and Rigging to choose among up to nine candidates. `--modes` limits the number written. Deep can spend up to 60 seconds generating conformers with Weft for a query with at least four rotatable bonds and a reference ligand. On timeout it continues with the original query. All profiles use Fender by default to repair severe contacts and internal strain.

```sh
./bin/docking cpu --receptor protein.pdb --site bound.sdf --ligand library.sdf \
  --pipeline --threads 2 --out-dir build/trim-library
```

See the [CPU comparisons](../benchmarks/trim/COMPARISON.md) and [model descriptions](models.md).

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
