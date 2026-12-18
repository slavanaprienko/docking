# Fixed Dock

Fixed Dock is an independent docking engine for small molecules. Give it a protein pocket and a ligand, and it predicts up to nine ways the molecule could bind. It runs locally on a CPU.

**In 612 matched human cross-docking cases, Fixed Dock’s first nine predictions included a correct pose 64.4% of the time, compared with 43.0% for AutoDock Vina.** Both engines knew the pocket and started with the same ligand geometry. A hit required a heavy-atom RMSD below 2 Å from the experimental pose and a pass on every physical check.

[Download 0.7.0](https://github.com/slavanaprienko/fixed-dock/releases/tag/v0.7.0) · [Run the example](#install-and-run) · [Inspect the benchmark](benchmarks/results/external07/README.md)

> **Unmaintained research artifact.** AI coding agents created Fixed Dock autonomously. The author provides no maintenance or support.

## Why keep nine poses?

Suppose you have a crystal structure of a protein bound to one molecule. How would a *different* molecule fit into that pocket? This is cross-docking. The search often finds the right orientation, but a plausible alternative can score better on energy.

In the 612 PoseX cases above, sorting Fixed Dock’s candidates by energy put a correct pose first **98 times**. The optional pose ranker raised that to **222**. The ranker looks at which atoms make contact, how well the protein surrounds the ligand and whether other placements support the same orientation. It then picks a diverse set for review.

| Same pocket and starting ligand | Correct first pose | Correct pose among nine |
| --- | ---: | ---: |
| Fixed Dock, thorough search with energy ordering | 98 | 248 |
| AutoDock Vina 1.2.7, exhaustiveness 8 | 159 | 263 |
| **Fixed Dock, thorough search with pose ranking** | **222** | **394** |

The strongest evidence favors keeping several poses. After excluding receptors from an earlier PoseBusters study, Fixed Dock and Vina were nearly tied at rank one (87 versus 88 of 236). Within nine poses, Fixed Dock still led 163 to 119. [See the paired intervals, failures and overlap audit](benchmarks/results/external07/README.md). Several methods recovered more first poses than Fixed Dock in a [separate comparison using local alignment](benchmarks/results/external07/ALIGNED.md).

## Install and run

The [source archive](https://github.com/slavanaprienko/fixed-dock/releases/download/v0.7.0/fixed-dock-0.7.0-source.tar.gz) includes the Python tools, examples, model weights and benchmark records. For a ready-to-run CLI on Apple Silicon with macOS 14 or later, download the [native archive](https://github.com/slavanaprienko/fixed-dock/releases/download/v0.7.0/fixed-dock-0.7.0-macos-arm64.tar.gz) and follow its [three examples](docs/native-package.md).

To build from source, install a C++20 compiler, CMake 3.20 or newer, the Gemmi C++ headers and Python 3.12. On macOS, Homebrew provides CMake and Gemmi with `brew install cmake gemmi`. Run these commands from the project root.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_BUILD_POSE_ARCHIVE=ON
cmake --build build --parallel
python3.12 -m venv build/.venv
build/.venv/bin/python -m pip install -r benchmarks/requirements.txt
```

Start with trypsin. The crystal structure shows where benzamidine binds. Fixed Dock uses that location to dock six molecules from a SMILES file, including benzamidine itself.

```sh
build/.venv/bin/python -m fixed_dock \
  --receptor benchmarks/structures/3PTB.cif --chain A --cocrystal-instance C \
  --ligand examples/ligands.smi --pose-ranker benchmarks/weights/pose-pool.fdpose \
  --out-dir build/first-docking
```

Check `build/first-docking/scores.tsv` for six rows with `status` set to `docked`. The `pose_file` column links each ligand to its predictions. If a molecule fails preparation, its row explains why.

Start with the first row, benzamidine. Open `build/first-docking/poses/ligand-1-poses.cif` alongside the original trypsin structure. Compare the nine predictions with the benzamidine already in the pocket. The table reports the energy of the first selected pose. A later pose can have a lower energy.

For your own experiment, use a PDB or mmCIF receptor and a SMILES, SDF or CCD ligand file. If you know the pocket coordinates, replace `--cocrystal-instance C` with `--center X Y Z` in Å. Choose a fresh output directory for each run. [Input formats and options](docs/command-reference.md) · [Build and verification guide](docs/installation.md)

## What else do you know about the pocket?

**If you have earlier co-crystals**, use them to identify recurring contacts and align shared parts of the ligands. On 624 human cross-docking cases, adding that information raised correct first poses from 227 to 288. [See how the historical controls worked](benchmarks/results/external07/README.md#when-earlier-co-crystals-are-available).

Try the same workflow on two carbonic anhydrase structures.

```sh
build/.venv/bin/python examples/pocket_demo.py --out-dir build/ca-demo
```

The example produced 81 poses for nine ligands in our release test. Open `build/ca-demo/ensemble/ensemble.sdf` and find the corresponding row in `ensemble.tsv`. The `receptor` column tells you which structure to load alongside that pose. This matters when you [check residue contacts with PLIP or ProLIF](docs/preparation.md#read-residue-contacts), because the two receptors can place the same side chain differently.

**If you have assay results**, use them to decide which compounds to test. A model that chooses a pose for one molecule has a different job from a model that ranks thousands of molecules. Across five assays with held-out chemical scaffolds, a ligand-only model found 48 actives in 492 shortlist slots. Adding docking rank reduced that to 40. [Compare both rankings on your own controls](docs/workflows.md#rank-an-unlabeled-library-with-measured-controls) before committing to a screen.

| Starting point | Workflow |
| --- | --- |
| A protein with no known ligand | [Choose or predict a pocket](docs/workflows.md#dock-without-known-ligands) |
| Known binders without measured inactives | [Select a shortlist by similarity](docs/workflows.md#rank-with-known-binders) |
| Several receptor structures | [Compare the same ligands across states](docs/workflows.md#compare-receptor-states) |
| Co-crystals and assay controls | [Fit and evaluate a pocket-specific campaign](docs/workflows.md#fit-and-qualify-a-pocket-campaign) |
| Uncertain protonation or missing side chains | [Test chemical states and receptor preparation](docs/preparation.md#try-alternative-ligand-states) |

## Reproduce the research

Read the [pose model and training guide](benchmarks/pose_ranking/README.md), [benchmark protocols](benchmarks/README.md) and [per-case evidence](benchmarks/results/README.md). The [screening study](benchmarks/results/transfer/README.md#screening-with-known-assay-labels) includes the held-out assay results and instructions for refitting the model.

For planning CPU time, the [original Astex speed test](benchmarks/results/runtime/astex-vina.json) recorded medians of 37 ms for Fixed Dock 0.2.1 and 4.41 s for Vina 1.2.7 on four Apple M2 threads. Both found a correct pose among nine in 61 of 80 cases. This test predates the [thorough search](docs/workflows.md#spend-more-cpu-time-on-pose-accuracy) used by the current ranker.

From a checkout, invoke [`$fixed-dock` in Codex](.agents/skills/fixed-dock/SKILL.md) or [`/fixed-dock` in Claude Code](.claude/skills/fixed-dock/SKILL.md) to follow the workflows with an agent.
