# Docking

Dock small molecules into known protein pockets. **Trim** runs on CPUs and **Mooring** runs on NVIDIA GPUs. Both accept protein structures, common ligand formats and a molecule that marks the binding site. Trim also accepts a search box.

On the 1,112-case Astex Non-native benchmark, Trim recovered **343 physically valid first poses**, compared with 342 for GNINA default and 164 for AutoDock Vina. Trim averaged **2.88 seconds per ligand** on one CPU thread, 39× faster than GNINA default and 31× faster than Vina. On the 1,017 cases where all six engines completed successfully, the speed ratios were 37× and 25× respectively.

On AlignDockBench, template-guided Trim recovered **266 of 369 poses within 2 Å (72.1%)** in 1.51 seconds per ligand on an Apple M2 CPU. Published FitDock and FMA-PO results are 45.5% and 69.4%, respectively. See the [full comparison](#aligndockbench).

[Download Docking 0.13.0](https://github.com/slavanaprienko/docking/releases/tag/v0.13.0) · [Installation](docs/installation.md)

## CPU benchmarks

A valid top-1 recovery requires symmetry-aware heavy-atom RMSD ≤2 Å and all 20 PoseBusters physical checks on the first returned pose. All tables use predictions before separate relaxation. Failures and timeouts count as misses.

The four additional studies timed fresh processes with one CPU thread each on AMD EPYC hosts. All six engines for a case ran on the same host with the same query chemistry, starting conformer and source of pocket information. Timings include engine startup, internal preparation and output, and exclude shared external conversion and evaluation. The time limit was 300 seconds per invocation. Docking 0.13.0 includes the benchmarked Trim workflow. [Full methods and per-case results](benchmarks/cpu/README.md).

### Astex Non-native

Cross-docking into 1,112 alternative receptor structures across 65 targets. For occupied receptors, Trim uses Rosette with the deposited site molecule. For apo receptors, it uses a box defined by the aligned native pocket's protein residues.

| CPU engine | Occupied (877) | Apo (235) | All 1,112 | Failed runs | s/ligand |
|---|---:|---:|---:|---:|---:|
| **Trim** | **300/877 (34.2%)** | 43/235 (18.3%) | **343/1,112 (30.8%)** | 3 | 2.88 |
| GNINA default | 294/877 (33.5%) | 48/235 (20.4%) | 342/1,112 (30.8%) | 3 | 113.65 |
| GNINA fast | 260/877 (29.6%) | 36/235 (15.3%) | 296/1,112 (26.6%) | 3 | 76.16 |
| smina | 171/877 (19.5%) | 13/235 (5.5%) | 184/1,112 (16.5%) | 49 | 90.21 |
| QuickVina 2 | 164/877 (18.7%) | 12/235 (5.1%) | 176/1,112 (15.8%) | 10 | 47.78 |
| AutoDock Vina | 151/877 (17.2%) | 13/235 (5.5%) | 164/1,112 (14.7%) | 91 | 88.48 |

### PoseX-CD Human 463 — Independent Pocket

A different bound molecule defines the site for each query. Trim with Rosette full matches GNINA default on CPUs and on the previously measured GPU run.

| CPU workflow | Valid top-1 | Within 2 Å | Apple M2 s/ligand | EPYC s/ligand |
|---|---:|---:|---:|---:|
| **Trim + Rosette full** | **200/463 (43.2%)** | 206 | **0.302** | — |
| GNINA default | 200/463 (43.2%) | 212 | — | 105.43 |
| **Trim + Rosette half** | **195/463 (42.1%)** | 198 | **0.231** | — |
| GNINA fast | 192/463 (41.5%) | 201 | — | 67.18 |
| Trim + Inlay | 186/463 (40.2%) | 193 | — | — |
| Trim + Rosette quarter | 178/463 (38.4%) | 184 | 0.213 | — |
| AutoDock Vina | 128/463 (27.6%) | 133 | — | — |
| smina | 125/463 (27.0%) | 130 | — | — |
| QuickVina 2 | 120/463 (25.9%) | 125 | — | — |

The Apple M2 measurements cover 42 ligands in six libraries using two threads and pipelining for Rosette. The EPYC measurements cover all 463 single-ligand attempts using one thread. Seven GNINA default invocations failed. [Independent Pocket protocol](benchmarks/independent/README.md) · [Trim timing study](benchmarks/independent/trim/README.md).

### PoseBusters v2

Redocking 308 crystal complexes using supplied query starting conformers and a crystal-centered search box. Trim uses its box-only workflow.

| CPU engine | Valid top-1 | Within 2 Å | Failed runs | s/ligand |
|---|---:|---:|---:|---:|
| GNINA default | 195/308 (63.3%) | 201 | 14 | 113.83 |
| GNINA fast | 193/308 (62.7%) | 198 | 14 | 80.13 |
| **Trim** | **183/308 (59.4%)** | 198 | 0 | 3.20 |
| AutoDock Vina | 151/308 (49.0%) | 153 | 33 | 94.18 |
| smina | 149/308 (48.4%) | 150 | 24 | 86.28 |
| QuickVina 2 | 146/308 (47.4%) | 148 | 15 | 49.06 |

### Wierbowski cross-docking

The 178-case generalization subset published by GNINA 1.0. The separately bound site ligand defines the pocket. Trim uses Rosette.

| CPU engine | Valid top-1 | Within 2 Å | Failed runs | s/ligand |
|---|---:|---:|---:|---:|
| GNINA default | 44/178 (24.7%) | 45 | 7 | 77.15 |
| GNINA fast | 42/178 (23.6%) | 43 | 7 | 58.75 |
| **Trim + Rosette** | **35/178 (19.7%)** | 38 | 0 | 1.81 |
| smina | 31/178 (17.4%) | 31 | 14 | 67.29 |
| QuickVina 2 | 24/178 (13.5%) | 30 | 7 | 25.88 |
| AutoDock Vina | 24/178 (13.5%) | 29 | 17 | 74.99 |

### Tide 2026

A temporal panel of 33 human protein targets. The receptor and site ligand come from a structure released in 2025, and the query reference comes from a different structure released in 2026. [Selection and alignment protocol](benchmarks/tide/PROTOCOL.md).

| CPU engine | Valid top-1 | Within 2 Å | Failed runs | s/ligand |
|---|---:|---:|---:|---:|
| GNINA fast | 12/33 (36.4%) | 12 | 0 | 27.55 |
| AutoDock Vina | 12/33 (36.4%) | 12 | 0 | 39.56 |
| GNINA default | 12/33 (36.4%) | 12 | 0 | 40.99 |
| **Trim + Rosette** | **11/33 (33.3%)** | 12 | 0 | 1.14 |
| smina | 11/33 (33.3%) | 11 | 0 | 33.42 |
| QuickVina 2 | 10/33 (30.3%) | 10 | 1 | 16.91 |

These retrospective benchmarks measure known-pocket pose recovery. Rosette uses the heavy-atom positions and elements of the site molecule, while the box-based engines use its bounds. The apo and redocking configurations use box-only Trim. See the [complete evidence](benchmarks/cpu/README.md) for input preparation, exact training-entry overlap checks, successful-run timings and the archived outcome manifest.

### AlignDockBench

Template-guided cross-docking of 369 ligands from 61 template groups. Trim uses the template receptor and its bound ligand, with an independently generated query conformer. The geometric endpoint here is RMSD <2 Å, following the published benchmark. The joint endpoint also requires all 20 physical checks.

| Method | Compute | Within 2 Å | Valid top-1 | Mean s/ligand |
|---|---|---:|---:|---:|
| FMA-PO+ | GPU + CPU | 287/369 (77.8%) | — | 27.96 |
| **Trim + Rosette** | **1 CPU thread** | **266/369 (72.1%)** | **242/369 (65.6%)** | **1.51** |
| FMA-PO | GPU + CPU | 256/369 (69.4%) | — | 3.66 |
| FMA | GPU | 239/369 (64.8%) | — | 0.83 |
| LSalign | CPU | 200/369 (54.2%) | — | 5.67 |
| AutoDock Vina | 4 CPU cores | 174/369 (47.2%) | — | 72.98 |
| FitDock | 1 CPU core | 168/369 (45.5%) | — | 19.71 |
| rDock | 1 CPU core | 127/369 (34.4%) | — | 20.68 |
| ROSHAMBO | GPU | 112/369 (30.4%) | — | 4.90 |

Trim ran using the released Docking 0.13.0 package on an M2 Mac. Other methods' results are from [Bergues et al., Table 1](https://arxiv.org/html/2506.06305v2#S4), with their own input preparation and hardware. All geometric percentages use the full 369-case denominator. [Protocol, timing and per-case outcomes](benchmarks/aligndock/README.md).

## GPU benchmarks

### PoseX-CD Human 463 — Independent Pocket

| Engine | Valid first poses | Within 2 Å | Failed runs | Batch s/output |
|---|---:|---:|---:|---:|
| **Mooring + Lodestar** | 209/463 (45.1%) | 215/463 | 0 | — |
| **Mooring** | 202/463 (43.6%) | 209/463 | 0 | 2.81 |
| GNINA | 200/463 (43.2%) | 212/463 | 0 | 8.55 |
| Uni-Dock | 133/463 (28.7%) | 135/463 | 0 | 3.22 |
| Vina-GPU 2.1 | 127/463 (27.4%) | 131/463 | 26 | 3.99 |
| AutoDock-GPU | 124/463 (26.8%) | 124/463 | 0 | 2.65 |
| Uni-Dock 2 | 123/463 (26.6%) | 125/463 | 0 | 2.94 |
| SurfDock | 119/463 (25.7%) | 168/463 | 0 | 3.02 |

Lodestar reranks Mooring's candidates by matching chemical substructures to the site molecule. The nine-hit difference from GNINA has a group-bootstrap 95% interval of −4.1 to +8.7 percentage points. Its two-second matching limit can affect [repeatability](benchmarks/independent/README.md#ranking-replay).

GPU batch times measure seconds between successful outputs on shared hardware with varying worker counts and search budgets. The combined Mooring and Lodestar workflow has no comparable timing. [GPU comparison protocol](benchmarks/independent/README.md).

## Choose an engine

| If you have… | Use | How it works |
|---|---|---|
| A CPU and a known site or search box | [Trim](docs/workflows.md#trim-cpu-docking) | Searches candidate poses, ranks them using local chemistry and geometry, then adjusts their position and orientation. |
| An NVIDIA GPU and a bound molecule in the receptor’s coordinate frame | [Mooring](docking/gpu/README.md) | Searches 1,024 placements, scores the candidates with three neural networks and compares the best candidates with the occupied site. |

## Install and run

From the source directory, use Python 3.12, a C++20 compiler, CMake 3.20 or newer and the Gemmi C++ headers. [Installation and troubleshooting](docs/installation.md) covers prerequisites and build options.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDOCKING_BUILD_POSE_REFINER=ON
cmake --build build --parallel
python3.12 -m venv build/.venv
. build/.venv/bin/activate
python -m pip install -r benchmarks/requirements.txt
```

The example docks six molecules into trypsin. The structure contains benzamidine at instance C. Benzamidine also appears in the input library, so treat this as an installation check.

```sh
./bin/docking cpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --rosette --pipeline --threads 2 --out-dir build/trim-example
```

## Run on CUDA

[Install CUDA-enabled PyTorch](docs/installation.md#set-up-cuda-for-mooring) in the same environment, then run the GPU example.

```sh
./bin/docking gpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --lodestar --out-dir build/mooring-example
```

Omit `--lodestar` to run Mooring alone.

Open `scores.tsv` in the output directory to check each molecule’s status. Load a ranked SDF from `poses/` alongside the receptor to inspect its binding geometry. Keep a separate output directory for each run. Scores order candidates within a workflow and do not measure binding affinity.

## Dock your own compounds

Use a receptor PDB or mmCIF and a positioned site ligand from the same structure. A SMILES string describes chemistry but does not locate the pocket. Use `--site` for the bound molecule and `--ligand` for the new molecules.

```sh
./bin/docking cpu --receptor protein.pdb --site bound.sdf \
  --ligand library.smi --rosette --search-budget half --pipeline --threads 2 \
  --out-dir build/library
```

[More examples](examples/README.md) · [Command reference](docs/command-reference.md) · [Protein and ligand preparation](docs/preparation.md) · [Workflows for known binders, multiple receptors and screening](docs/workflows.md) · [Codex skill](.agents/skills/docking/SKILL.md) · [Claude Code skill](.claude/skills/docking/SKILL.md)

## Research and support

The author of this repository only chose the direction of the research. All code was written by AI agents. This is an unmaintained research artifact. The author provides no support or maintenance.
