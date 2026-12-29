# Docking and screening workflows

Run the examples from the checkout after [installation](installation.md). Use a fresh output directory for each run. The six molecules in [the sample library](../examples/ligands.smi) demonstrate input and output handling. Their IDs carry no activity labels.

| Inputs | Workflow |
| --- | --- |
| One query and a known pocket, with more time for conformer sampling | [Saros](#saros-cpu-docking) |
| A receptor PDB, one 3D query SDF and a numerical box | [Truss](#truss-cpu-docking) |
| The same inputs with a shorter runtime or a score breakdown | [Jade](#jade-cpu-docking) |
| One query and a numerical box, with a score you can inspect | [Plumbline CPU](#plumbline-cpu-docking) |
| One receptor and a known pocket center, residues or co-crystal | [Trim CPU](#trim-cpu-docking) |
| A receptor, NVIDIA GPU and an independently positioned site ligand | [Mooring GPU](#mooring-gpu-docking) |
| Earlier co-crystals and a new ligand | [Calibrate a pocket for Trim](preparation.md#calibrate-a-pocket-for-precision-ranking) |
| Ambiguous ligand or receptor chemistry | [Compare chemical states and contacts](preparation.md#try-alternative-ligand-states) |
| Several receptor states | [Compare receptor states](preparation.md#compare-receptor-states) |
| No known ligand or pocket | [Predict a pocket and dock](#dock-without-known-ligands) |
| Known binders, or measured assay controls | [Ligand-based screening](#rank-with-known-binders) or [held-out assay ranking](#rank-an-unlabeled-library-with-measured-controls) |
| Co-crystals and measured active and inactive controls | [Qualify a campaign](#fit-and-qualify-a-pocket-campaign) |

## Saros CPU docking

[Install the CPU extensions](installation.md#install-the-box-only-cpu-engines). The query supplies chemical identity and an initial conformation. Saros can generate several other low-energy conformers before searching the pocket. It uses only the numerical box to locate the binding site.

```sh
mkdir saros-result
./bin/docking saros examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json saros-result/pose.sdf
```

To use your own pocket, replace the three example paths. If you have a reference ligand, you can calculate the box from its coordinates, then remove the ligand from the receptor. The reference molecule is absent from the search and scoring steps. Use [Trim](#trim-cpu-docking) to dock with the reference ligand as a structural template.

## Truss CPU docking

This example docks benzamidine in trypsin. [Install the CPU extensions](installation.md#install-the-box-only-cpu-engines) and activate the environment. For a source checkout, [compile the required extensions](installation.md#build-the-box-only-cpu-engines-from-source).

```sh
mkdir truss-result
./bin/docking truss examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json truss-result/pose.sdf
```

Open `truss-result/pose.sdf` and `examples/jade/receptor.pdb` in the same viewer without realigning them. The conformer came from SMILES. The box supplies the binding site. To compare Truss and Jade on identical inputs, run the Jade example below.

## Jade CPU docking

Activate the [box-only CPU environment](installation.md#install-the-box-only-cpu-engines). This example docks benzamidine into trypsin. Use an empty output directory so that the files from the run stay together.

```sh
mkdir jade-result
./bin/docking jade examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json jade-result/pose.sdf --explain jade-result/decision.json
python - <<'PY'
import json
from pathlib import Path
result = json.loads(Path("jade-result/decision.json").read_text())
print("Search attempts", result["attempts"])
print("Retained poses", result["candidates"])
print("Selected pose rank before refinement", result["candidate_score_rank"])
print("Movement in angstroms", result["movement_angstrom"])
PY
```

Open the receptor PDB and the output SDF together. Jade may select a pose below rank one in the original linear score when several alternatives support a nearby orientation. Its final adjustment can move the ligand again. The score contributions describe the selected candidate before this adjustment. [Inputs and outputs](command-reference.md#jade)

## Plumbline CPU docking

Choose [Plumbline](../benchmarks/plumbline/README.md) when you have a single query and a search box. Start with [Leyden](../benchmarks/plumbline/galvani/README.md) for accuracy. It uses fixed protein charges and oriented polar hydrogens. The full downloads include Reduce. If you have several queries, [prepare the receptor once](command-reference.md#prepare-a-leyden-receptor). Lugwall and Sprit run without Reduce. This example creates a one-record SMILES file from the bundled library.

```sh
head -n 1 examples/ligands.smi > build/one.smi
./bin/docking plumbline leyden \
  --receptor benchmarks/structures/3PTB.cif --chain A --ligand build/one.smi \
  --center -1.759 14.461 16.916 --size 20 20 20 --modes 1 \
  --out build/leyden.sdf --explain > build/leyden.json
```

Open the SDF alongside the receptor. Inspect `explanation.winner`, `explanation.gap` and `explanation.terms` in the JSON. The [explanation](../benchmarks/plumbline/ARCHITECTURE.md#inspect-one-decision) describes the selection before final coordinate corrections. To compare profiles, give each the same input file and choose new output paths. Use Trim for a multi-record library or to supply a reference ligand directly.

<a id="spend-more-cpu-time-on-pose-accuracy"></a>

## Trim CPU docking

Trim docks a query ligand or a library into a known protein pocket. Supply either a search box or a reference ligand from a co-crystal structure. The reference ligand must be in the receptor’s coordinate frame.

`--profile` controls search and ranking. Sprint uses the native ranking. Scout rescores the candidates using protein–ligand interactions. Cruise adds a neural ensemble. Deep, the default, searches more extensively and can use the reference ligand to generate conformers for a flexible query. [Compare CPU settings](../benchmarks/trim/COMPARISON.md).

Install the native refiner and Python dependencies using the [installation guide](installation.md). This example uses deposited benzamidine to define the site in trypsin. Benzamidine also appears in the query library, so treat this as an installation check. The deposited ligand supplies the site positions and elements.

```sh
. build/.venv/bin/activate
./bin/docking cpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --threads 4 --out-dir build/trim-example
```

For your own structures, provide a receptor PDB or mmCIF and an earlier bound ligand whose positions are in the receptor frame.

```sh
./bin/docking cpu --receptor protein.pdb --site earlier-binder.sdf \
  --ligand library.sdf --threads 4 --out-dir build/trim-library
```

Keep the query ligand’s experimental pose separate for evaluation. Use `--ligand library.smi` to read SMILES or `--smiles 'NC(=N)c1ccccc1'` for a single query. To compare the two modes on the same box, repeat the command with `--box-only` and a fresh output directory.

```sh
./bin/docking cpu --receptor protein.pdb --site earlier-binder.sdf --box-only \
  --ligand library.sdf --threads 4 --out-dir build/trim-library-box
```

### Dock with a search box

When you already know the box, supply its center and three edge lengths in Å. The example uses the trypsin pocket. For your own protein, use coordinates in your receptor’s frame and remove any bound reference ligand from the receptor.

```sh
./bin/docking cpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --center -1.7591 14.4610 16.9158 --size 20 20 20 \
  --ligand examples/ligands.smi --threads 4 --out-dir build/trim-box
```

Use `--box-only --site earlier-binder.sdf` or `--box-only --cocrystal-instance ID` to compute the box from a reference ligand. Trim discards its coordinates and element types before docking.

### Inspect the poses

Open `scores.tsv` for the original inputs, status and pose paths. Load an SDF from `poses/` with the receptor in its original coordinate frame. The files in `baseline/` record original ranked poses, and those in `before/` record the selections before adjustment. The energy `input_native_score` belongs to the selected input pose. The final energy is unreported.

For a library, pass one multi-record file or repeat `--ligand` in the same command. Trim reuses compatible receptor grids. With multiple threads, `--pipeline` overlaps search and ranking. The [command reference](command-reference.md#trim-cpu-options) explains how to change search effort independently of scoring.

To compare the four profiles on your own receptor, run the following loop with a new output directory for each. The example uses the small library included in the repository.

```sh
for profile in sprint scout cruise deep
do
  ./bin/docking cpu --profile "$profile" \
    --receptor benchmarks/structures/3PTB.cif --chain A \
    --cocrystal-instance C --ligand examples/ligands.smi \
    --threads 1 --modes 1 --out-dir "build/compare-$profile"
done
```

Inspect `run.json` for the actual search budget and model files. If two profiles disagree, compare the first poses in `poses/`. A higher pose score on one ligand does not establish that it binds more tightly than another ligand.

Trim can also use [earlier bound structures](preparation.md#calibrate-a-pocket-for-precision-ranking) by preparing an aligned pocket and running `./bin/docking cpu --pocket DIR`.

## Mooring GPU docking

Mooring requires an NVIDIA GPU with CUDA-enabled PyTorch and an independently positioned ligand or site shape in the same frame as the receptor. It uses those coordinates as a spatial prior during pose ranking. Use a previously observed binder to define the site when predicting a new molecule. In a retrospective test, using the experimental query ligand as the site supplies information about the answer.

```sh
. build/.venv/bin/activate
./bin/docking gpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --out-dir build/mooring-example
```

The bundled co-crystal defines the site shape. The first query is benzamidine, so this example checks the program and output formats. For new molecules, use `--ligand library.sdf`, or a SMILES file. If you have site coordinates from an earlier structure already aligned to the receptor, use `--site site.sdf` in place of `--cocrystal-instance C`.

Open `scores.tsv` and `run.json` to check per-ligand status and the executed settings. The SDF records under `poses/` contain ranked structures and scores. See [the GPU guide](../docking/gpu/README.md) for site requirements, GPU setup and the score definition. GPU and CPU scores describe different pose-ranking procedures.

## Additional research workflows

The following examples preserve interfaces and protocols used in the historical studies. They include native scoring, screening and preparation experiments. Use Trim or Mooring above for the corresponding primary workflows.

## Redock at a co-crystal pocket

Supply the receptor mmCIF and its bound ligand's mmCIF label chain. The center comes from the selected deposited ligand's heavy atoms. The query starts from the CIF's ideal geometry or a conformer prepared from the supplied molecule.

```sh
. build/.venv/bin/activate
python -m docking.native --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand benchmarks/components/BEN.cif \
  --threads 2 --seed 1 --out-dir build/redock
```

Use [`pose_reference.py`](command-reference.md#evaluate-poses-and-benchmarks) to compare the output with the observed pose. The same co-crystal can define the pocket for an unrelated query. Supply `--smiles 'NC(=N)c1ccccc1'`, `--ligand candidate.sdf`, or a prepared CCD file.

For other input formats, this command reads a protein PDB and a multi-record ligand SDF. Repeat `--ligand` to add a SMILES library in the same run. Replace the center with coordinates in the receptor's frame.

```sh
python -m docking.native --receptor protein.pdb --chain A \
  --center 10 20 30 --ligand candidates.sdf --ligand candidates.smi \
  --keep-prepared --grid-cache build/maps --out-dir build/mixed-input
```

Open the result's `scores.tsv` for original input IDs and the corresponding pose files. `--keep-prepared` also saves `prepared/receptor.cif` and `prepared/library.cif` for use by the native and campaign tools.

### Advanced native search presets

For the original [full-pool ranker](preparation.md#rank-a-pose-pool), pass `--pose-ranker benchmarks/weights/pose-pool.fdpose` to `python -m docking.native` or the native binary. It runs the thorough search and may keep a placement that would otherwise be discarded. Neither method estimates activity across different molecules.

For a separate energy-based comparison, try the fitted thorough search. It samples more ligand shapes and refines up to 1,152 placements per ligand.

```sh
python -m docking.native --native build/docking \
  --receptor benchmarks/structures/3PTB.cif --chain A --cocrystal-instance C \
  --ligand examples/ligands.smi --thorough \
  --score-weights benchmarks/weights/casf-two-range.fdweights \
  --out-dir build/thorough-search
```

If the first pose matters most, try `--iterative` in place of `--thorough` and choose a new output directory. It explores up to 24 independent walks with up to 2,560 total refinements. Both presets run entirely in the native CPU engine. Omit `--score-weights` to retain the default scoring function. Use a single scoring function when comparing ligands.

The [larger search comparison](../benchmarks/results/deep-search/README.md) reports gains on redocking and mixed results on protein-predicted sites. Neither preset changes the default. Avoid combining a preset with manual search budgets or `--staged`.

To test the 0.6 profile, replace `casf-two-range.fdweights` with `pb-pairwise.fdweights` and write to a new directory. The profile changes the search itself. A separate [pose selector](../benchmarks/results/transfer/README.md#reproduce-the-coefficient-fit) reranks the original CASF poses. It was trained on that specific profile.

### Test a less certain pocket center

Try the following search when the reference ligand may occupy a different part of the pocket. It uses up to 24 of 96 refinements for rotations near the supplied center. Before selecting those rotations, `--relax-box` lets each move up to 3 Å along the grid energy gradient toward lower energy.

```sh
python -m docking.native --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --starts 72 --box-restart 24 --diverse-conformers --relax-box \
  --out-dir build/relaxed-search
```

For a precisely known center, also try the same command without `--relax-box` and with a fresh output directory. Compare both with the default on your own controls. The [search experiment](../benchmarks/results/search-profiles/README.md) measured geometric pose recovery. Use separate assay controls to evaluate screening enrichment.

## Rank an unlabeled library with measured controls

Use one assay with both measured actives and measured inactives. A training TSV needs `id`, `smiles` and `active` (1 or 0). A candidate TSV needs `id` and `smiles`. Use unique IDs and one connected chemical structure per row. Keep candidates separate from the training compounds.

The two example files below contain **invented labels and energies** for testing the commands. They have no experimental meaning.

```sh
python benchmarks/ligand_ensemble.py \
  --train examples/toy-assay.tsv --library examples/toy-library.tsv \
  --out build/ligand-ranking.tsv
```

Read the first rows of `build/ligand-ranking.tsv` for the highest ranked candidates. The ensemble combines a fingerprint classifier, similarity to measured actives and a gradient-boosted model of molecular descriptors and fingerprint bits. Its scores are relative to the entire candidate pool. Rank the whole library together. Running batches separately changes the percentiles.

To include docking, supply a `native_energy` column in the library. Use one receptor, preparation and score profile throughout. Join scores by the original ligand ID from `scores.tsv`. A blank or `NA` falls back to the ligand ensemble. The optional blend gives the native rank 20% of the weight.

```sh
python benchmarks/ligand_ensemble.py \
  --train examples/toy-assay.tsv --library examples/toy-library.tsv \
  --rank-by ligand_native --out build/blended-ranking.tsv
```

Choose the ranking rule on held-out controls. In the [five-assay study](../benchmarks/results/transfer/README.md), the fixed blend lost early hits overall. If you have only positive examples, use [similarity to known binders](#rank-with-known-binders). If you have no measured compounds, use [direct docking](#dock-without-known-ligands).

### Check whether the native score adds information

The following diagnostic fits a separate pair of logistic classifiers, one with fingerprints and one with fingerprints plus a native score. It holds out groups of related molecules in five folds. Each training record needs `native_energy`, with missing values recorded as `NA`.

```sh
python benchmarks/pocket_screen.py examples/toy-assay.tsv build/held-out.tsv
```

Join the two higher-is-better margins back to the measured labels by ID. Compare how many actives each method recovers in your intended shortlist. Use a separate test panel for the final estimate if you used this comparison to pick a method.

## Rank with known binders

When you have binder structures or SMILES and few reliable inactive labels, rank candidates by maximum Morgan Tanimoto similarity to the binders. This path can run without a receptor. The example uses the BEN CCD as a reference.

```sh
mkdir -p build/screening
python benchmarks/fingerprint_screen.py build --source examples/ligands.smi \
  --cache build/screening/fingerprints
python benchmarks/fingerprint_screen.py similarity --cache build/screening/fingerprints \
  --ccd benchmarks/components/BEN.cif --keep 4 > build/screening/similar.json
python benchmarks/dock_shortlist.py --shortlist build/screening/similar.json \
  --source examples/ligands.smi --docking build/docking \
  --receptor benchmarks/structures/3PTB.cif --chain A --cocrystal-instance C \
  --threads 2 --workers 1 --pose-dir build/screening/poses > build/screening/docking.json
```

For your own data, supply `--references known-binders.smi` or repeated `--ccd` or `--smiles` values. The fingerprints and docking shortlist must use the same SMILES source.

When you have measured actives **and** inactives, put them in a JSON `compounds` array with `id`, `smiles`, and Boolean `active` fields. Use consistent assay endpoints and preserve separate scaffolds or later publications for evaluation. Fit and scan the cached library, then pass `ranked.json` to the same docking command.

```sh
python benchmarks/fingerprint_screen.py fit --known measured.json --weights build/screening/model.npz
python benchmarks/fingerprint_screen.py scan --cache build/screening/fingerprints \
  --weights build/screening/model.npz --keep 100 > build/screening/ranked.json
```

A similarity or model score ranks candidates for follow-up. The docking poses provide geometries for inspection. A co-crystal, a binding measurement, and a docking score answer different questions.

## Dock without known ligands

Use an annotated pocket center or a set of mmCIF `label_seq_id` residues. For a small library, dock directly at the chosen box. To reduce a large SMILES library before docking, sample a diverse subset with `fingerprint_screen.py diverse`.

```sh
./bin/docking cpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --center -1.7591 14.4610 16.9158 --ligand examples/ligands.smi \
  --out-dir build/at-supplied-site
python benchmarks/fingerprint_screen.py diverse --cache build/screening/fingerprints \
  --keep 4 --pool-size 6 --seed 42 > build/screening/diverse.json
```

The example center is supplied to make the run reproducible. When the receptor is the only evidence, use an installed P2Rank launcher or supply a P2Rank predictions CSV. The repository's Python helper builds a protein-only receptor and emits a reusable `site.json`.

```sh
python benchmarks/predict_site.py --receptor benchmarks/structures/3PTB.cif --chain A \
  --prank /path/to/prank --out-dir build/predicted-site
./bin/docking cpu --site-manifest build/predicted-site/site.json \
  --ligand examples/ligands.smi --out-dir build/predicted-docking
```

Use `--predicted-pockets results.csv --pocket-rank 2` to test a different box with the receptor that generated those coordinates. A predicted pocket and its poses remain hypotheses without external evidence.

## Compare receptor states

Use independent pocket centers in each structure's coordinate frame. The [CA II example](../examples/ca2-sites.json) gives two human carbonic anhydrase II structures with reference-derived boxes. Run the same exploratory shortlist through both. Keep the site IDs and per-state rankings when you inspect the result.

```sh
python benchmarks/dock_panel.py --targets examples/ca2-sites.json \
  --shortlist build/screening/diverse.json --source examples/ligands.smi \
  --docking build/docking --rescore-top 2 --threads 1 --workers 1 \
  --grid-cache build/ca2-maps > build/screening/ca2-panel.json
```

For independently predicted pockets, predict each state separately or verify a structural alignment before transferring any site. A panel can also cover different targets. Treat raw energies as receptor-specific. For a calibrated same-pocket ensemble, use the campaign below.

## Fit and qualify a pocket campaign

Use co-crystals to fit pose scoring and verify predicted contacts. Use measured actives and inactives, or declared matched decoys, to test whether the same recipe can prioritize your library. Reserve ligand scaffolds before selection and use separate train, tune, and test splits.

1. Use `pocket_evidence.py` to collect structures and binding evidence for a UniProt accession, with ChEMBL and optional BindingDB. Use `pocket_campaign.py catalog` and `review` to inspect aligned structures, contacts, waters, and metals.
2. Register receptor states and observed ligands in a campaign manifest. Include measured tuning and test controls where available. Each state can use an independently prepared receptor. `prepare_receptor.py` can write histidine annotations before you register a state.
3. Run `prepare`. It fits native coefficients, compares eligible states, seals the selected recipe and then measures pose and screening performance on the test split.
4. Read `report.json`. A qualified recipe can screen a CCD library with `screen`. The library command verifies the recipe and its recorded artifact hashes.

The [CA II campaign example](../examples/ca2-campaign.json) runs locally with two co-crystals and no assay controls. It illustrates alignment, fitting and a held-out pose check. It will report an unqualified campaign because it has too little assay evidence.

```sh
cmake --build build --target docking-pose-terms
python benchmarks/pocket_campaign.py prepare --manifest examples/ca2-campaign.json \
  --binary build/docking --pose-terms build/docking-pose-terms \
  --prior benchmarks/weights/casf-two-range.fdweights \
  --starts 24 --box-restart 0 --rounds 1 --seeds 1729 --threads 1 \
  --output build/ca2-campaign
```

For your own qualified bundle, use the **same workspace** and binary used during qualification. Recipe files reference the prepared artifacts by path and digest.

```sh
python benchmarks/pocket_campaign.py screen --bundle build/my-qualified-pocket \
  --library prepared-library.cif --output build/my-campaign-screen
python benchmarks/pocket_screen_model.py fit --bundle build/my-qualified-pocket \
  --output build/my-ligand-model.json
python benchmarks/pocket_screen_model.py shortlist --bundle build/my-qualified-pocket \
  --model build/my-ligand-model.json --library prepared-library.cif \
  --count 100 --output build/my-ligand-shortlist.tsv
```

The [campaign protocol](../benchmarks/README.md#prepare-and-qualify-a-target) documents manifest fields, evaluation thresholds, and cohort results. For pose supervision from one known receptor and too little screening evidence to qualify a full campaign, see [single-pocket calibration](../benchmarks/README.md#fit-a-known-pocket).
