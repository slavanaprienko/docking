# Fixed Dock

Fixed Dock predicts how a small molecule fits into a protein pocket. It runs locally on a CPU and returns up to nine poses you can open alongside the receptor.

**Fixed Dock 0.8 put a correct pose first in 278 of 638 human cross-docks, up from 227 in 0.7.** Both versions started with the same candidate poses. The new models made better choices by examining the chemistry around each ligand atom and adjusting the position and orientation of the molecule.

[Download 0.8.0](https://github.com/slavanaprienko/fixed-dock/releases/tag/v0.8.0) · [Run the example](#install-and-run) · [Inspect the benchmark](benchmarks/results/refinement08/README.md) · [Choose a workflow](docs/workflows.md)

> **Unmaintained research artifact.** AI coding agents created Fixed Dock autonomously. The author provides no maintenance or support.

## How much did pose selection matter?

In cross-docking, the protein was crystallized with a different molecule. The pocket location is known, but the new ligand may fit in several orientations. A correct pose in this test had to land within 2 Å of the experimental structure and pass all 26 physical checks.

On the 612 human PoseX cases where all original methods ran successfully, the same search produced a correct pose somewhere in **503 cases**. Sorting by energy put one first just 98 times. The gap explains why this release focuses on choosing among poses.

| Method on the same 612 cases | Correct first pose | Correct pose among nine |
| --- | ---: | ---: |
| Fixed Dock, thorough search ordered by energy | 98 (16.0%) | 248 (40.5%) |
| AutoDock Vina 1.2.7, exhaustiveness 8 | 159 (26.0%) | 263 (43.0%) |
| Fixed Dock 0.7, learned ranking | 222 (36.3%) | 394 (64.4%) |
| Add atom-level selection | 256 (41.8%) | 413 (67.5%) |
| **Fixed Dock 0.8, selection and adjustment** | **273 (44.6%)** | **414 (67.6%)** |

Fixed Dock and Vina received the same pocket and starting ligand geometry. Neither used earlier ligands here. The [stage-by-stage counts](benchmarks/results/refinement08/CEILING.md#where-did-the-339-first-pose-misses-happen) show which choices each step fixed and how often it lost a hit. Adjustment helped most at rank one. Keeping all nine remains useful.

Counting failures as misses across all 638 cases, first-pose recovery improved by **8.0 percentage points** over 0.7 (95% interval 4.9 to 10.9). The gain was 6.6 points with equal weight per receptor group. The [paired analysis](benchmarks/results/refinement08/README.md) includes the overlap checks and the smaller redocking result. We had already studied this benchmark when we designed the comparison.

Several learned models recovered more first poses in a [separate test after local protein alignment](benchmarks/results/refinement08/aligned/README.md). Fixed Dock 0.8 recovered 260 of 638 by geometry alone, GNINA 298 and AlphaFold 3 440. SurfDock recovered 487. AlphaFold 3 predicts a new protein–ligand complex from sequences and SMILES.

**The public PoseX inputs differ.** Fixed Dock and local Vina shared a box derived from the experimental ligand. The [PoseX wrapper for SurfDock](https://github.com/CataAI/PoseX/blob/3d563881f9744e480e26799bbd9ebf88be1ff435/scripts/convert_to_model_input.py#L397-L410) uses that ligand to [crop the receptor surface](https://github.com/Intelligent-Drug-Discovery-Lab/SurfDock/blob/2f0422f6ddcfdfefc3fa61ef12a1d6406a589bce/comp_surface/prepare_target/computeTargetMesh_test_samples.py#L43-L115). In a deliberate diagnostic using the original 24 candidates where available, matching the experimental residue set recovered 277 first poses, versus 208 by matching the box. That shows the crop can reveal orientation. It does not tell us how much SurfDock benefited. The [input audit](benchmarks/results/posex-inputs/README.md) found no exact PDB entry overlap with SurfDock’s published training or validation lists.

## Install and run

Use the [source archive](https://github.com/slavanaprienko/fixed-dock/releases/download/v0.8.0/fixed-dock-0.8.0-source.tar.gz) or a checkout. You need Python 3.12, a C++20 compiler, CMake 3.20 or newer and the Gemmi C++ headers. On macOS, Homebrew provides CMake and Gemmi with `brew install cmake gemmi`. On Apple Silicon you can [skip compilation](docs/installation.md#use-the-prebuilt-apple-silicon-binaries).

Run from the source directory.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_BUILD_POSE_REFINER=ON
cmake --build build --parallel
python3.12 -m venv build/.venv
build/.venv/bin/python -m pip install -r benchmarks/requirements.txt
```

The example uses the location of benzamidine in trypsin to dock six molecules from a SMILES file. The first molecule is benzamidine, so you can compare its predicted poses with the ligand in the crystal.

```sh
build/.venv/bin/python -m fixed_dock.refine \
  --receptor benchmarks/structures/3PTB.cif --chain A --cocrystal-instance C \
  --ligand examples/ligands.smi --threads 4 \
  --out-dir build/first-docking
```

Open `build/first-docking/scores.tsv`. You should see six rows marked `docked`. Load `poses/ligand-1-poses.sdf` from that output directory alongside `benchmarks/structures/3PTB.cif`. Each ligand has three sets of files.

| Output directory | What you can inspect |
| --- | --- |
| `baseline/` | Original learned ranking |
| `before/` | New selections in their original coordinates |
| `poses/` | Final predictions after bounded rigid adjustment |

Each directory contains SDF and mmCIF files. The final step can move a molecule by up to 0.85 Å RMSD. The column `input_native_score` gives the energy before that adjustment. The final energy is left blank. The [command reference](docs/command-reference.md#refine-a-shortlist) explains the diagnostics and how to run each step separately.

For your own experiment, supply a PDB or mmCIF receptor and a SMILES, SDF, MOL, MOL2 or CCD ligand file. Use `--center X Y Z` with coordinates in Å if you know the site. Give each run a fresh output directory. For prepared molecules, the [native CLI](docs/native-package.md) can run the original energy search and pose ranking without Python.

## What else do you know about the pocket?

**Earlier co-crystals** can reveal recurring contacts. The [two-receptor example](docs/preparation.md) combines nine ligands with two carbonic anhydrase structures.

```sh
build/.venv/bin/python examples/pocket_demo.py --out-dir build/ca-demo
```

Find each pose in `build/ca-demo/ensemble/ensemble.sdf` and its row in `ensemble.tsv`. The `receptor` column tells you which structure to load when you [inspect residue contacts](docs/preparation.md#read-residue-contacts).

**Measured actives and inactives** let you test whether docking helps prioritize a library. Across five assays with held-out chemical scaffolds, a ligand-only model found 48 actives in 492 shortlist slots. Adding docking rank reduced that to 40. Check the [screening study](benchmarks/results/transfer/README.md#screening-with-known-assay-labels) and [potency study](benchmarks/results/refinement08/potency/README.md) before using a pose score to rank compounds.

| Starting point | Workflow |
| --- | --- |
| Protein without a known ligand | [Choose or predict a pocket](docs/workflows.md#dock-without-known-ligands) |
| Known binders without measured inactives | [Shortlist by similarity](docs/workflows.md#rank-with-known-binders) |
| Several receptor structures | [Compare receptor states](docs/workflows.md#compare-receptor-states) |
| Assay results and an unlabeled library | [Fit and evaluate a ranking model](docs/workflows.md#rank-an-unlabeled-library-with-measured-controls) |
| Co-crystals and assay controls | [Qualify a pocket-specific campaign](docs/workflows.md#fit-and-qualify-a-pocket-campaign) |
| Uncertain protonation or missing side chains | [Test preparation choices](docs/preparation.md#try-alternative-ligand-states) |

## Reproduce the research

[Installation and verification](docs/installation.md) · [Pose ranker](benchmarks/pose_ranking/README.md) · [Refinement training](benchmarks/pose_refinement/README.md) · [Protocols](benchmarks/README.md) · [Results and limitations](benchmarks/results/README.md) · [Release notes](docs/release-notes.md)

From a checkout, use [`$fixed-dock` in Codex](.agents/skills/fixed-dock/SKILL.md) or [`/fixed-dock` in Claude Code](.claude/skills/fixed-dock/SKILL.md) to follow these workflows with an agent.
