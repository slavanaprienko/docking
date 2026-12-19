# Prepare a pocket and inspect its poses

Start with the deposited receptor. Keep a separate run for each change to the structure or ligand chemistry. A better energy after repair does not tell you whether the first pose is closer to the crystal or whether a screen will find more active compounds.

Run the examples from the source root with Python 3.12. Each example writes to new directories. The structures and component dictionaries are included.

| Inputs | Suggested first run | What to inspect |
| --- | --- | --- |
| Receptor and a defined site | [Rank a pose pool](#rank-a-pose-pool) | The first pose and alternatives |
| Earlier co-crystals of the same pocket | [Calibrate the pocket](#calibrate-a-pocket-for-precision-ranking) | Aligned references and redocked alternatives |
| Several receptor structures | [Compare receptor states](#compare-receptor-states) | Which receptor generated each pose |
| A ligand with uncertain ionization | [Try alternative ligand states](#try-alternative-ligand-states) | State identities, charge and parent-level coverage |
| A suspected histidine ambiguity | [Inspect protein protonation](#inspect-protein-protonation) | Ring assignments and metal coordination |
| A receptor with incomplete side chains | [Try local relaxation](#try-local-relaxation) | The quality report and shifts of observed atoms |
| A few poses worth reviewing | [Read residue contacts](#read-residue-contacts) | Consistent contacts, disagreements and missing assignments |
| Measured actives and inactives | [Qualify a campaign](workflows.md#fit-and-qualify-a-pocket-campaign) | Performance on compounds held out by chemical series |

## Rank a pose pool

Follow [installation](installation.md) for the main dependencies. Enable the additional archive executable for the co-crystal examples.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_BUILD_POSE_ARCHIVE=ON
cmake --build build --parallel
. build/.venv/bin/activate
python -m fixed_dock --receptor benchmarks/structures/3MXF.cif --chain A \
  --cocrystal-instance B --ligand benchmarks/components/JQ1.cif \
  --pose-ranker benchmarks/weights/pose-pool.fdpose --keep-prepared \
  --threads 1 --out-dir build/brd4
```

The co-crystal defines the box. The ligand starts from its ideal CCD geometry. For a site without a co-crystal replace `--cocrystal-instance B` with `--center X Y Z` in Å or use the [site prediction workflow](workflows.md#dock-without-known-ligands). Use `--ligand library.smi`, `--ligand candidates.sdf` or `--smiles 'CCO'` for new molecules.

The optional selector scores the entire pool of refined placements. It normally enables the thorough search. The native energy in `scores.tsv` belongs to the selected first pose. A later pose can have a lower energy. The selector learned pose quality and has no calibration to binding affinity. Use the [training notes](../benchmarks/pose_ranking/README.md) to check for overlap before evaluating it.

## Calibrate a pocket for precision ranking

This workflow uses an earlier ligand in a measured binding position. With only a list of binders, start with [ligand similarity](workflows.md#rank-with-known-binders). If you have no earlier ligands, give [the refiner](workflows.md#spend-more-cpu-time-on-pose-accuracy) the receptor and box directly.

For a worked example, assemble a pocket from two human carbonic anhydrase II complexes. The target receptor is 3HS4, the protein chain is A and the bound ligand instance that defines the center is D. Each `--template` supplies a structure, a protein chain, a ligand instance and the ligand’s chemical dictionary.

```sh
python -m fixed_dock.history prepare \
  --receptor benchmarks/structures/3HS4.cif --chain A --cocrystal-instance D \
  --template benchmarks/structures/3HS4.cif A D benchmarks/components/AZM.cif \
  --template benchmarks/astex/structures/1OQ5.cif A C benchmarks/astex/components/CEL.cif \
  --calibrate --threads 2 --out-dir build/ca-template

python -m fixed_dock.refine --pocket build/ca-template \
  --smiles 'CCC(=O)Nc1nnc(S(N)(=O)=O)s1' --threads 2 --out-dir build/ca-single
```

The two commands do different jobs. Preparation aligns each structure, redocks its ligand into the original receptor and maps up to nine alternatives into the target frame. It stores a receptor, observed ligand coordinates, contact information, chemical dictionaries, redock outcomes and checksums. Inspect `pocket.json` and `calibration.json` before starting a large run. A failed redock leaves the observed template available for matching. The local fit requires at least two alternatives for that ligand.

At prediction time, the command selects at most six distinct earlier molecules for each query. It excludes matching source IDs and identical elemental connectivity. The connectivity rule can also exclude a different charge state or tautomer. The software cannot determine whether a file was available at the date of an experiment. Remove later structures and the query’s own co-crystal before preparing a pocket.

If the bound molecules are already in the target coordinate frame, repeat `--bound observed.sdf` instead of or alongside `--template`. MOL and MOL2 are also accepted. This path uses the supplied internal geometry for redocking into the target receptor, since there is no source receptor. Use measured 3D positions, with the correct bonds and stereochemistry. Unpositioned compounds and generated conformers belong in the query library.

### Read the diagnostic record

Open `build/ca-single/ranking.jsonl`. The bundled analogue uses both earlier ligands. Each line belongs to one query in `scores.tsv`.

| Field | What to inspect |
| --- | --- |
| `templates` and `rejected` | Source IDs, mappings and reasons a template was excluded |
| `typed_ligands` and `calibrated_ligands` | Counts available for chemical matching and for the local fit |
| `history_confidence` | Strength of the evidence used for the earlier-ligand vote. This is not a probability of binding. |
| `calibration.train` | How often the observed reference outranked its own redocks in the fit |
| `calibration.held_earlier` | The same comparison after leaving one earlier ligand out of the fit, when several are available |
| `unassisted_order`, `order` and `selected` | Candidate indices before and after adding earlier evidence, and the indices actually written |
| `displacement_A` | Per-pose RMSD from the selected input geometry to the adjusted coordinates |

A positive margin means the observed pose scored higher than a redock. These checks use earlier ligands only. A perfect training count says little about a new scaffold. With no usable alternatives, `calibration` is null. A pocket prepared without `--calibrate` still supplies shape and common-core information. Prepare a fresh directory with the flag to include typed matching and the local fit.

### Check whether the extra information helps

Run the same library with the same receptor, chain, center, box and seed, omitting all templates. The following control uses the same default 20 Å box and seed 1.

```sh
python -m fixed_dock.refine \
  --receptor benchmarks/structures/3HS4.cif --chain A --cocrystal-instance D \
  --smiles 'CCC(=O)Nc1nnc(S(N)(=O)=O)s1' --threads 2 --out-dir build/ca-control
```

For your own study, measure first-pose accuracy and shortlist coverage on withheld complexes. For screening, reserve labeled compounds and [measure active recovery](workflows.md#rank-an-unlabeled-library-with-measured-controls). The example analogue has no assigned outcome. See [the paired study](../benchmarks/results/precision09/README.md) for performance with and without earlier structures.

### Run both calibrated receptors

```sh
python examples/pocket_demo.py --precision --threads 2 --out-dir build/ca-precision
python -m fixed_dock.interactions --ensemble build/ca-precision/ensemble --out-dir build/ca-precision-contacts
```

This invokes calibration for each structure, docks nine molecules in each receptor, combines the two ranked lists and reports contacts for 81 selected poses. Read the [receptor comparison](#compare-receptor-states) before interpreting the consensus. The [guided workflow](#prepare-a-reusable-pocket) below can also start native searches from shared cores.

## Prepare a reusable pocket

Run the complete example with two human carbonic anhydrase structures and nine queries.

```sh
python examples/pocket_demo.py --out-dir build/ca-demo
```

The script prepares two receptors, docks the same library on each and writes the combined poses to `build/ca-demo/ensemble/ensemble.sdf`. It includes the two original ligands as input checks. The six molecules in `examples/ligands.smi` and the synthetic analogue have no assigned activity labels. Do not infer a hit rate from this example.

To run one receptor at a time, give each co-crystal's file, protein chain, ligand instance and matching ligand dictionary after `--template`.

```sh
python -m fixed_dock.history prepare \
  --receptor benchmarks/structures/3HS4.cif --chain A --cocrystal-instance D \
  --template benchmarks/structures/3HS4.cif A D benchmarks/components/AZM.cif \
  --template benchmarks/astex/structures/1OQ5.cif A C benchmarks/astex/components/CEL.cif \
  --out-dir build/ca-pocket
python -m fixed_dock.history dock --pocket build/ca-pocket \
  --ligand examples/ligands.smi --smiles 'CCC(=O)Nc1nnc(S(N)(=O)=O)s1' \
  --guided --contact-prior --save-archives --out-dir build/ca-query
```

To use earlier contacts without adding new starting poses, run the same queries with the prepared pocket and omit `--guided`. On [624 human PoseX cross-docks](../benchmarks/results/external07/README.md#when-earlier-co-crystals-are-available) this recovered 288 valid first poses, compared with 270 using the earlier ligand overlays alone and 285 with both contacts and guided starts. The three-hit difference is small. The common input set includes cases with no appropriate earlier ligand.

```sh
python -m fixed_dock.history dock --pocket build/ca-pocket \
  --ligand examples/ligands.smi --smiles 'CCC(=O)Nc1nnc(S(N)(=O)=O)s1' \
  --contact-prior --save-archives --out-dir build/ca-prior
```

Check the `contacts_used`, `contact_sources` and `guided_starts` fields in `ranking.jsonl`. The included seven-query example should give seven successful rows in `scores.tsv` and zero guided starts.

Only supply structures and binders available before the intended prediction. The software checks the supplied coordinates and chemistry. It does not fetch structures, verify assay provenance or enforce a publication cutoff. An identical heavy-atom graph is excluded as a guide for that query. For a known bound ligand already in the receptor frame, use `--bound bound.sdf` instead of a complex. MOL and MOL2 are also accepted. A conformer generated from SMILES has no experimentally established position in this frame.

- `pocket.json` records the box, alignment, template sources and file hashes. Keep it with the receptor, template files and `contacts.json`.
- `residue-contacts.tsv` maps contacts observed in each source complex to residues in the prepared pocket. An aligned ligand file alone has no source protein contacts.
- `--guided` adds starting positions from a related ligand's shared core, then releases the restraints. The original search still runs. No eligible core gives the ordinary search.
- `--contact-prior` favors interaction patterns supported by the source complexes. It falls back to the available template or pose evidence when no profile applies.
- `ranking.jsonl` records accepted and rejected templates, guided start counts, added candidates and the competing orders for each prepared query. Candidate indices are zero-based. `scores.tsv` covers preparation failures as well.
- `--save-archives` retains the candidate coordinates, energies and ranking evidence. Omit it when disk space is limited.

## Compare receptor states

The example already ran the consensus method. Use the two saved runs to compare another allocation of the nine available slots.

```sh
python -m fixed_dock.ensemble \
  --run build/ca-demo/run-3HS4 --run build/ca-demo/run-1OQ5 \
  --method roundrobin --modes 9 --out-dir build/ca-roundrobin
```

Keep the ligand inputs and ordering identical. Standard frontend runs need `--keep-prepared`. History runs retain those inputs automatically. The ensemble compares coordinates after protein alignment. It saves each pose **in its generating receptor's frame**. Match `ensemble.sdf` to the receptor copy given by `ensemble.tsv`. Check `ensemble.json` for unavailable poses. Energy values from different receptor states cannot establish which state is biologically relevant.

## Install the optional analysis environment

Use a second environment for the newer chemistry libraries. Keep the main environment for reproducing the trained selector.

```sh
python3.12 -m venv build/analysis-env
build/analysis-env/bin/python -m pip install -r benchmarks/requirements-interactions.txt
build/analysis-env/bin/obabel -V
```

The pins record the tested macOS ARM64 environment. Wheel availability depends on the platform. A working external `obabel` or `pdb2pqr` executable can be specified by path. The built-in heavy-atom distance analysis needs only the main environment.

## Try alternative ligand states

```sh
build/analysis-env/bin/python -m fixed_dock.ligand_states \
  --ligand examples/ligands.smi --smiles 'NCC(=O)O' --smiles 'c1ncc[nH]1' \
  --method obabel dimorphite --ph 7 --obabel build/analysis-env/bin/obabel \
  --out-dir build/ligand-states
```

The input graph is retained alongside distinct proposals from [Open Babel](https://openbabel.org/docs/Command-line_tools/babel.html) and [Dimorphite-DL](https://pypi.org/project/dimorphite-dl/). Read `parents.tsv` for warnings or failed parents. `states.tsv` links each block of `states.cif` to its parent, methods, charge and SMILES. These are hypotheses. They carry no population estimates.

Fixed Dock reads state tags automatically. The `supplied` policy requires formal charges and bonded hydrogens on polar atoms in a CCD. The `infer` policy applies the original basic-group rules even to tagged ligands. Compare each parent once in a screen. Choosing the best energy from an unequal number of states gives some molecules more chances.

## Inspect protein protonation

This example writes a histidine overlay for the BRD4 receptor with [PROPKA](https://github.com/jensengroup/propka) and docks the preceding state library. The H in `--pH` is uppercase in this command.

```sh
build/analysis-env/bin/python benchmarks/prepare_receptor.py \
  benchmarks/structures/3MXF.cif --chain A --pH 7 --out build/brd4-his.cif \
  > build/brd4-his.json
python -m fixed_dock --receptor build/brd4-his.cif --chain A --cocrystal-instance B \
  --ligand build/ligand-states/states.cif --threads 1 \
  --pose-ranker benchmarks/weights/pose-pool.fdpose --keep-prepared \
  --out-dir build/brd4-states
```

Read `brd4-his.json` for the selected rings and the pH assumption. This command changes how the engine interprets histidines. It does not equilibrate the receptor or supply a complete pH-dependent charge model.

## Read residue contacts

```sh
python -m fixed_dock.interactions --run build/brd4 --index 1 \
  --modes 3 --out-dir build/brd4-distances
build/analysis-env/bin/python -m fixed_dock.interactions \
  --run build/brd4-states --index 1 2 --modes 2 --plip --prolif \
  --pdb2pqr build/analysis-env/bin/pdb2pqr --ph 7 --out-dir build/brd4-contacts
```

Indices refer to the one-based rows in `scores.tsv`. Check `summary.json` before comparing `interactions.tsv` and `frequencies.tsv`. Fractions count successful poses per method. [PLIP](https://github.com/pharmai/plip) assigns its own chemistry. The [ProLIF](https://prolif.readthedocs.io/en/latest/) path uses [PDB2PQR](https://pdb2pqr.readthedocs.io/en/latest/), PROPKA and RDKit. These two paths analyze the protein and ligand. Use the heavy-atom distances for metal contacts. The number of methods reporting a contact is not a binding probability.

### Trace an interaction to the receptor that generated the pose

For the [two-receptor example](#prepare-a-reusable-pocket), inspect the first three ensemble ranks for all nine ligands. Then use both optional profilers on the first two ligands.

```sh
python -m fixed_dock.interactions --ensemble build/ca-demo/ensemble \
  --modes 3 --out-dir build/ca-distances

build/analysis-env/bin/python -m fixed_dock.interactions \
  --ensemble build/ca-demo/ensemble --index 1 2 --modes 3 --plip --prolif \
  --pdb2pqr build/analysis-env/bin/pdb2pqr --ph 7 --out-dir build/ca-contacts
```

Use `rank` to locate a pose in the combined list. Use `source` and `source_model` to find its receptor and model in the original run. A residue number can refer to different sites in two structures. The report keeps frequencies separate by ligand, source and method. For instance, a contact seen in both poses from one source counts as 2/2 even if another source contributed seven poses.

The reader checks the receptor copies, TSV, SDF and heavy-atom names against `ensemble.json`. If an older ensemble lacks checksums or atom names, rerun `python -m fixed_dock.ensemble` on its saved runs and choose a new output directory. Keep the original files intact. [Contact verification on six BRD4 states](../benchmarks/results/preparation/README.md#can-contacts-be-traced-back-to-the-original-receptor).

## Try local relaxation

The [OpenMM workflow](../benchmarks/receptor_relaxation/README.md) keeps the observed coordinate frame and records every retained chain, repair and numerical check. Use its BRD4 example to compare the original, repaired and minimized receptors. Reject an unusable preparation by consulting `quality.json`. Keep the unmodified structure as a control. The workflow covers standard protein chemistry and restrained minimization. It does not parameterize a metal center, simulate a bound ligand or generate an equilibrated trajectory.
