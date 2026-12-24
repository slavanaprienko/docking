# Trim CPU docking

Trim predicts poses of a query ligand in a known protein pocket. Every profile runs the C++ search and a learned native pose score. The profile controls the number of search starts and the work Trim spends selecting a pose. The pocket input determines which information it can use.

| Profile | Default search | Box only | Reference ligand |
|---|---:|---|---|
| `sprint` | 1/32 | Native ranking | Native ranking with a correction for the reference ligand’s shape and elements |
| `scout` | 1/8 | Compare poses with Sounder and Gannet | Rescore contacts and reference geometry with Quay |
| `cruise` | 1/4 | Add the neural ensemble and local motion model | Use Spinnaker to make a shortlist and three networks to choose the first pose |
| `deep` | Full | Use Cruise’s scoring models with the full search | Also generate conformers guided by the reference ligand for eligible flexible queries |

Use `--profile deep` for the default search. A separate `--search-budget` option changes the number of search starts, restarts and initial conformers. It leaves the profile’s ranking method in place. Preparation, scoring and output also take time.

[Install](../../docs/installation.md) · [Measured accuracy and latency](../../benchmarks/trim/COMPARISON.md) · [Profile browser](../../docs/command-reference.md#compare-cpu-profiles) · [Model inventory](../../docs/models.md)

## Define the binding pocket

Supply the center and edge lengths of a rectangular box in ångströms. Replace these example values with the coordinates of your binding site.

```sh
./bin/docking cpu --receptor protein.pdb --ligand library.smi \
  --center 12.5 -4.0 8.0 --size 22 20 24 --out-dir build/trim-box
```

If you know the bound pose of another ligand in the same coordinate frame, pass it to `--site`. To compare the two input modes, repeat the command with `--box-only`. The second run uses the same box and drops the reference coordinates before search and scoring.

```sh
./bin/docking cpu --receptor protein.pdb --ligand library.smi \
  --site reference.sdf --out-dir build/trim-guided
./bin/docking cpu --receptor protein.pdb --ligand library.smi \
  --site reference.sdf --box-only --out-dir build/trim-bounds
```

For a co-crystal in one mmCIF file, use `--cocrystal-instance` to select the reference ligand. See the [trypsin example](../../docs/workflows.md#trim-cpu-docking). Keep the experimental query pose separate for evaluation.

## How Trim chooses a pose

**Box only.** [Passage](passage.py) compares 24 candidates when the search returns enough poses. [Sounder](sounder.py) scores interactions and agreement between placements. [Gannet](gannet.py) uses the ligand graph to estimate how well each atom fits. Scout gives these models equal weight. Cruise and Deep add the Ballast and Rigging networks. Their relative weights come from [external calibration](../../benchmarks/box/README.md).

[Helm](helm.py) predicts how the candidates could move. [Shearwater](shearwater.py) applies translations, rotations and torsions about eligible bonds. The neural ensemble scores the corrected poses. [Crosswind](crosswind.py) assesses agreement among the resulting poses in the receptor frame, accounting for molecular symmetry and discounting near-duplicates. If a search yields fewer than 24 candidates, Trim uses the available poses and records `short-archive` in `ranking.jsonl`.

**With a reference ligand.** [Rosette](rosette.py) compares the query placements to the heavy-atom positions and elements of the reference ligand. [Quay](quay.py) evaluates learned interaction terms. Cruise and Deep use [Spinnaker](spinnaker.py) to select candidates. When the query has at least four rotatable bonds, Deep can instead use [Weft](weft.py) to align compatible substructures and add up to four conformers. If generation exceeds 60 seconds, Trim keeps the starting input and uses Spinnaker. Two Ballast models and Rigging compare up to nine shortlisted poses.

**Both modes.** [Fender](fender.py) limits severe clashes and internal strain before writing the result. The `--modes` flag limits output. Asking for one pose still allows the model to compare the internal shortlist. The default native search seed is 17. Weft uses its own fixed seed of 17.

## Inspect a run

- `scores.tsv` records one row per input molecule. Use the identifiers to find the ranked SDF files in `poses/`.
- `run.json` records the pocket, parameters, package versions and model hashes.
- `ranking.jsonl` records the selected candidates and ranking diagnostics. For example, `box_selector` identifies the box-only scoring path.

Use `./bin/docking profiles --frontier --box-only` to inspect the best measured speed and accuracy tradeoffs for a box. Use `--reference-guided --panel occupied` to restrict the comparison to cross-docks with reference ligands. These commands read the results locally.

The four profiles work with the five [CPU requirements](../../benchmarks/requirements-cpu.txt). [Tiller](tiller.py) reads the original neural weights and [Quay](quay.py) evaluates the fitted trees. Training and checkpoint parity tests have a separate [research environment](../../docs/installation.md#verify). The `--pocket`, `--inlay` and alternative `--method` workflows have their own scoring rules.
