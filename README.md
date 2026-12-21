# Fixed Dock

Fixed Dock predicts how small molecules bind in a known protein pocket. **[Fixed Dock 0.10.0](https://github.com/slavanaprienko/fixed-dock/releases/tag/v0.10.0) is the latest release.** It includes CPU precision docking and adds flexible docking on NVIDIA GPUs.

[Download 0.10.0](https://github.com/slavanaprienko/fixed-dock/releases/tag/v0.10.0) · [Run on CPU](#install-and-run) · [Run on CUDA](#run-on-cuda) · [Choose a workflow](docs/workflows.md)

## Pose accuracy against AutoDock Vina

**Fixed Dock recovered a valid pose in its first nine predictions on 69% of 612 human cross-docks, compared with 43% for Vina.** Fixed Dock succeeded on 175 cases that Vina missed. Vina succeeded on 17 that Fixed Dock missed.

| Human PoseX cross-docking | Correct first pose | Correct pose in the first nine |
|---|---:|---:|
| **Fixed Dock · CPU precision** | **45.1%** (276) | **68.8%** (421) |
| AutoDock Vina 1.2.7 · exhaustiveness 8 | 26.0% (159) | 43.0% (263) |

Both engines started with the same ligand geometry and a receptor crystallized with a different ligand. Neither used earlier co-crystals. The same pose had to pass all 26 PoseBusters checks and fall below 2 Å symmetry-aware heavy-atom RMSD in the supplied frame. The [matched comparison](benchmarks/results/precision09/README.md#comparison-with-other-engines) covers cases completed by all original methods. The CPU precision method carries over unchanged in 0.10.0.

## CPU speed against Vina and QuickVina

On the human Astex redocking subset, **Vina took 50× as long as standard Fixed Dock and QuickVina took 32× as long**. Fixed Dock led on top-nine recovery. Vina led on first-pose recovery.

| Apple M2 · one thread | Total time · 39 cases | Median per case | First pose <2 Å | Any of nine <2 Å |
|---|---:|---:|---:|---:|
| **Fixed Dock 0.10.0 · standard** | **2.16 s** | **0.054 s** | 16/41 | **30/41** |
| QuickVina 2.1 | 69.13 s | 1.785 s | 16/41 | 18/41 |
| AutoDock Vina 1.2.7 | 108.58 s | 2.445 s | **20/41** | 23/41 |

Times cover the 39 cases all three engines completed. Accuracy includes all 41 cases. QuickVina rejected the CG0 atom type in 1MZC and 1U4D, which count as misses. Both Vina programs used exhaustiveness 1. This [single-run test](benchmarks/results/speed010/README.md) measures geometry only and excludes external input preparation. The speed ratios apply only to standard search. [CPU precision timings](benchmarks/results/precision09/speed/README.md) cover a separate workload.

## First-pose accuracy against learned models

On a broader human PoseX panel, **Fixed Dock with earlier co-crystals recovered 282 valid first poses, alongside 281 for GNINA before relaxation**. SurfDock gained the most from relaxation, reaching 460.

| Method | Cross-docking · 638 cases | Redocking · 221 cases |
|---|---:|---:|
| Fixed Dock · CPU precision | 251 | 125 |
| Fixed Dock · CPU precision with earlier co-crystals | 282 | 142 |
| GNINA | 281 → 302 | 152 → 159 |
| AlphaFold 3 | 361 → 403 | 115 → 151 |
| SurfDock | 251 → **460** | 112 → **179** |

Arrows show published counts before and after relaxation. Fixed Dock has one result per workflow. This [comparison](benchmarks/results/precision09/aligned/README.md) uses local protein alignment, RMSD ≤2 Å and physical validity. The [inputs and compute differ](benchmarks/results/posex-inputs/README.md). For example, the public PoseX workflow uses the experimental ligand to crop SurfDock’s protein surface. AlphaFold 3 can change the receptor.

## Which mode should I use?

| Fixed Dock 0.10.0 | First pose · 86 cross-docks | First nine · 86 cross-docks | Best use |
|---|---:|---:|---|
| [CPU precision](#install-and-run) | **40** | **63** | Highest measured cross-docking recovery |
| [CUDA with diverse conformers](#run-on-cuda) | 35 | 52 | Explore more starting ligand shapes on NVIDIA GPUs |
| [CUDA default](#run-on-cuda) | 31 | 46 | Run flexible search and neural ranking on NVIDIA GPUs |

The [release comparison](benchmarks/gpu/CLI.md) tested the same 86 cases in each mode. If you have [earlier co-crystals](#use-earlier-co-crystals), CPU precision can learn which contacts to favor. On the [full 638-case panel](benchmarks/results/precision09/README.md#how-an-earlier-ligand-changed-the-ranking), this raised fixed-frame first-pose hits from 283 to 312.

On one H100, the complete CUDA command wrote 54 ranked poses for six example molecules in **8.04 seconds**. A [separate batched search](benchmarks/gpu/FLEX_SCREEN.md) processed **115 prepared ligands per second**, excluding preparation and final reranking.

[Virtual screening results](#can-it-prioritize-active-compounds) · [Research since 0.10.0](benchmarks/gpu/FOLLOWUP.md)

> **Unmaintained research artifact.** AI coding agents created Fixed Dock autonomously. The author provides no maintenance or support.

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
