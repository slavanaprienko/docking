# Fixed Dock

Fixed Dock predicts how small molecules fit into protein pockets. **The latest release, 0.10.0, includes both CPU precision docking and NVIDIA CUDA docking.** Choose CPU precision for the strongest measured pose recovery in this release.

[**Download Fixed Dock 0.10.0**](https://github.com/slavanaprienko/fixed-dock/releases/tag/v0.10.0) · [Run on CPU](#install-and-run) · [Run on CUDA](#run-on-cuda) · [Choose a workflow](docs/workflows.md)

**On 612 human cross-docks, Fixed Dock found a correct pose among its first nine in 175 cases that AutoDock Vina missed. Vina did the same in 17 cases.**

| Known-pocket cross-docking | Correct first pose | Correct pose in the first nine |
| --- | ---: | ---: |
| **Fixed Dock · CPU precision** | **45.1%** (276) | **68.8%** (421) |
| AutoDock Vina 1.2.7 | 26.0% (159) | 43.0% (263) |

Both programs started with the same ligand geometry and a receptor crystallized with a different ligand. Neither used earlier co-crystals. A hit required less than 2 Å RMSD and all 26 physical checks on the same pose. The [benchmark](benchmarks/results/precision09/README.md#comparison-with-other-engines) tested the CPU precision method included unchanged in 0.10.0.

> **Unmaintained research artifact.** AI coding agents created Fixed Dock autonomously. The author provides no maintenance or support.

## Which mode should I use?

| Your goal | Start here |
|---|---|
| Recover a pose in a known pocket | [CPU precision](#install-and-run) searches, ranks and adjusts up to nine final poses. |
| Use an NVIDIA GPU | [CUDA docking](#run-on-cuda) runs flexible search, neural ranking and coordinate repair on the GPU. |
| Use earlier structures of the same pocket | [Calibrate CPU precision](#use-earlier-co-crystals) with known co-crystals. |

On [86 human cross-docks](benchmarks/gpu/CLI.md), CPU precision recovered 63 correct shortlists. CUDA recovered 52 with extra conformers and 46 with default settings.

On one H100, the complete CUDA command wrote 54 ranked poses for six example molecules in 8.04 seconds. A [separate batched search](benchmarks/gpu/FLEX_SCREEN.md) processed 115 prepared ligands per second, excluding preparation and final reranking.

[Ongoing ranking research](benchmarks/gpu/FOLLOWUP.md) raised successful shortlists from 73 to 95 on 157 cross-docks by scoring all 256 candidates and letting nearby poses vote. These results describe work after 0.10.0.

## How an eighth choice became the first

Consider the human enzyme NOTUM. The [test receptor](https://www.rcsb.org/structure/7BCD) had been crystallized with a different molecule. Where would a new ligand, SWT, sit? A [second structure](https://www.rcsb.org/structure/7B4X) supplied the experimental answer.

Fixed Dock's first prediction was 4.24 Å from the answer. Its eighth was just **0.96 Å** away and passed all 26 physical checks. When we gave the ranker six earlier co-crystals, it put that same pose first.

![The first predicted pose of SWT moves from 4.24 Å to 0.96 Å RMSD when the ranker uses earlier co-crystals. Gray shows the experimental pose in both panels.](benchmarks/results/precision09/notum.svg)

Fixed Dock can learn from earlier structures by redocking their ligands. It compares the contacts in the crystal with those in alternative poses, then uses those differences alongside distance, angle and packing measurements to rank a new molecule. A final step adjusts each selected pose as a rigid body.

Across the full 638-case panel, using earlier structures where available turned 60 first-pose misses into hits and 31 hits into misses. Correct first poses rose from **283 to 312**, and correct shortlists from **432 to 455**. The benefit varied by protein. The [case study](benchmarks/results/precision09/README.md#how-an-earlier-ligand-changed-the-ranking) shows the ranks, measurements and uncertainty behind those numbers.

## What the comparison measures

In this retrospective PoseX test, the pocket location was known, and the receptor had been solved with another ligand. A correct pose had to fall below 2 Å symmetry-aware heavy-atom RMSD from the experimental pose in the supplied frame and pass all 26 PoseBusters checks. The comparison with Vina at exhaustiveness 8 covers the 612 cases completed by all original methods. The [full analysis](benchmarks/results/precision09/README.md) counts failures as misses and reports uncertainty across related receptors.

For [CPU timings](benchmarks/results/precision09/speed/README.md), we measured the full command, including preparation, ranking and output. On an Apple M2, docking 24 molecules in eight batches took 57 seconds with four threads. Running the same molecules one at a time took 76 seconds. Both produced the same poses.

In a [separate comparison with local alignment](benchmarks/results/precision09/aligned/README.md) on 638 cases, the CPU workflow with earlier co-crystals recovered 282 physically valid first poses. Published results after relaxation reached 302 for GNINA and 460 for SurfDock. The methods received [different inputs](benchmarks/results/posex-inputs/README.md). Predicting which compounds bind is a [separate screening task](#can-it-prioritize-active-compounds).

## Install and run

Use the [source archive](https://github.com/slavanaprienko/fixed-dock/releases/download/v0.10.0/fixed-dock-0.10.0-source.tar.gz) or a checkout. You need Python 3.12, a C++20 compiler, CMake 3.20 or newer and the Gemmi C++ headers. On macOS, Homebrew provides CMake and Gemmi with `brew install cmake gemmi`. On Apple Silicon you can [skip compilation](docs/installation.md#use-the-prebuilt-apple-silicon-binaries).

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

## Run on CUDA

Build the source as above on Linux with an NVIDIA GPU. Install a CUDA-enabled PyTorch build in the same environment. The [GPU guide](fixed_dock/gpu/README.md) gives the tested versions, a device check and examples for your own files.

```sh
build/.venv/bin/python -m fixed_dock --device cuda \
  --receptor benchmarks/structures/3PTB.cif --chain A --cocrystal-instance C \
  --ligand examples/ligands.smi --out-dir build/cuda-example
```

Open `build/cuda-example/poses/ligand-1-poses.sdf` to see benzamidine’s ranked poses. With 256 starting placements per ligand, one H100 returned nine poses for each of the six molecules in 8.04 seconds, including Python startup and file output. This single run checks that the command works. Use `scores.tsv` to identify failures and `run.json` to verify the device and settings.

For CPU docking without neural ranking, use the same command with `--device cpu` and a fresh output directory. For the CPU accuracy comparison above, use `fixed_dock.refine`.

## Use earlier co-crystals

The [calibration example](docs/preparation.md#calibrate-a-pocket-for-precision-ranking) uses two structures of human carbonic anhydrase II. Fixed Dock aligns the bound ligands, redocks each one and saves the alternatives. You can reuse this pocket for a new library.

```sh
build/.venv/bin/python -m fixed_dock.history prepare \
  --receptor benchmarks/structures/3HS4.cif --chain A --cocrystal-instance D \
  --template benchmarks/structures/3HS4.cif A D benchmarks/components/AZM.cif \
  --template benchmarks/astex/structures/1OQ5.cif A C benchmarks/astex/components/CEL.cif \
  --calibrate --threads 2 --out-dir build/ca-template

build/.venv/bin/python -m fixed_dock.refine --pocket build/ca-template \
  --smiles 'CCC(=O)Nc1nnc(S(N)(=O)=O)s1' --threads 2 --out-dir build/ca-single
```

Check `build/ca-single/ranking.jsonl` for the ligands used, any rejections and the fit against the redocked alternatives. For a fair evaluation, keep each query’s own structure and any later evidence out of the input set. Compare with an unassisted run on the same pocket.

To combine predictions from both receptor structures, run the [nine-ligand example](docs/preparation.md#compare-receptor-states).

```sh
build/.venv/bin/python examples/pocket_demo.py --precision --threads 2 --out-dir build/ca-demo
```

Find the combined poses in `build/ca-demo/ensemble/ensemble.sdf`. The `receptor` column in `ensemble.tsv` identifies the structure to open when you [inspect residue contacts](docs/preparation.md#read-residue-contacts).

## Can it prioritize active compounds?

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

[Installation and verification](docs/installation.md) · [Pose ranker](benchmarks/pose_ranking/README.md) · [Geometry coefficients](benchmarks/pose_refinement/physics/README.md) · [Refinement training](benchmarks/pose_refinement/README.md) · [Protocols](benchmarks/README.md) · [Results and limitations](benchmarks/results/README.md) · [Release notes](docs/release-notes.md)

From a checkout, use [`$fixed-dock` in Codex](.agents/skills/fixed-dock/SKILL.md) or [`/fixed-dock` in Claude Code](.claude/skills/fixed-dock/SKILL.md) to follow these workflows with an agent.
