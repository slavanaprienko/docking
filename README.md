# Docking

Docking predicts small-molecule poses in known protein pockets. Use [Trim on a CPU](docking/refine/README.md) or [Mooring on an NVIDIA GPU](docking/gpu/README.md). Both accept protein and ligand files and a positioned molecule that marks the site. Trim also accepts a search box.

On AlignDockBench, Trim recovered **292 of 369 first poses within 2 Å (79.1%)** in 5.38 seconds per ligand on one CPU thread. The published FMA-PO+ result is 287/369 (77.8%) in 27.96 seconds using GPU and CPU. Trim also recovered 273 physically valid poses (74.0%). See the [comparison and protocol](#aligndockbench).

On Astex Non-native, Trim recovered **378 physically valid first poses out of 1,112**, compared with 342 for GNINA default and 164 for AutoDock Vina. Trim averaged **4.94 seconds per ligand** on one CPU thread. The earlier comparison measured 113.65 seconds for GNINA and 88.48 for Vina. On PoseX Independent Pocket, Trim recovered 224/463 valid first poses, compared with 200 for GNINA.

Across the five other CPU benchmarks, Trim recovered 846 valid first poses, up from 772 in Docking 0.13. In a separate 60-case single-core timing study, the mean runtime rose from 2.27 to 3.28 seconds.

[Installation](docs/installation.md) · [Download Docking 0.14.0](https://github.com/slavanaprienko/docking/releases/tag/v0.14.0) · [Workflows](docs/workflows.md) · [Benchmark leaderboards](benchmarks/leaderboard/README.md) · [Release notes](docs/release-notes.md)

## CPU benchmarks

The [CPU leaderboard](benchmarks/leaderboard/CPU.md) collects per-cohort and overall scores. The [expanded CPU leaderboard](benchmarks/leaderboard/EXPANDED_CPU.md) covers 2,772 frozen cases, including 678 additional cross-docks. The [benchmark registry](benchmarks/leaderboard/COHORTS.md) lists the rosters, pocket information and per-case records.

These retrospective benchmarks give each engine a known pocket. A valid first pose must have symmetry-aware heavy-atom RMSD ≤2 Å and pass all 20 PoseBusters checks. The scores are from predictions before separate relaxation. Failures and timeouts count as misses.

For an occupied pocket, every workflow starts from the same receptor, independently prepared query ligand and deposited site molecule belonging to the receptor structure. Trim uses the heavy-atom positions and elements of that site molecule to guide docking. Vina, QuickVina, smina and GNINA use its bounds to define their search box. The query's experimental pose is reserved for scoring. This comparison measures how effectively each docking workflow uses the same available structural information. For the apo and redocking panels, every workflow receives the same defined search box. [Pocket definition and engine inputs](benchmarks/independent/README.md).

Trim adds a second search using only the site marker’s atom positions and elements as the guide. Quay ranks the combined candidate pool using a model trained on 2,807 external cross-docks. Fender corrects severe contacts and strain within local bounds in both site-guided and box-only runs. On PoseBusters, box-only Trim ranks a wider set of candidates.

The 0.14 results cover 2,094 fresh invocations of the packaged engine on an AMD EPYC 7713 host, one pinned logical CPU per invocation and up to 16 concurrent invocations. The timing study runs both releases on the same core in alternating order. [Methods, paired timings and per-case results](benchmarks/cpu/v014/README.md).

Comparator results come from earlier runs on AMD EPYC hosts. Times include startup, input preparation, search and output. Shared external conversion and evaluation occur outside the timed invocation. Each invocation had a 300-second limit. Hardware and worker counts vary across the two studies. [Comparator methods and original results](benchmarks/cpu/README.md).

### Astex Non-native

Cross-docking into 1,112 alternative receptor structures across 65 targets. Trim uses the deposited site molecule for 877 occupied receptors and a box defined by aligned native pocket residues for 235 apo receptors.

| CPU engine | Occupied (877) | Apo (235) | All 1,112 | Failed runs | s/ligand |
|---|---:|---:|---:|---:|---:|
| **Trim 0.14** | **334/877 (38.1%)** | 44/235 (18.7%) | **378/1,112 (34.0%)** | 3 | **4.94** |
| GNINA default | 294/877 (33.5%) | 48/235 (20.4%) | 342/1,112 (30.8%) | 3 | 113.65 |
| GNINA fast | 260/877 (29.6%) | 36/235 (15.3%) | 296/1,112 (26.6%) | 3 | 76.16 |
| smina | 171/877 (19.5%) | 13/235 (5.5%) | 184/1,112 (16.5%) | 49 | 90.21 |
| QuickVina 2 | 164/877 (18.7%) | 12/235 (5.1%) | 176/1,112 (15.8%) | 10 | 47.78 |
| AutoDock Vina | 151/877 (17.2%) | 13/235 (5.5%) | 164/1,112 (14.7%) | 91 | 88.48 |

### PoseX-CD Human 463 — Independent Pocket

A different bound molecule defines the site for each query. Trim completed all 463 runs.

| CPU engine | Valid top-1 | Within 2 Å | Failed runs |
|---|---:|---:|---:|
| **Trim 0.14** | **224/463 (48.4%)** | 226 | 0 |
| GNINA default | 200/463 (43.2%) | 212 | 7 |
| GNINA fast | 192/463 (41.5%) | 201 | 0 |
| AutoDock Vina | 128/463 (27.6%) | 133 | 0 |
| smina | 125/463 (27.0%) | 130 | 2 |
| QuickVina 2 | 120/463 (25.9%) | 125 | 26 |

Mean wall time per ligand on one CPU thread was **4.97 s for Trim**, 67.18 s for GNINA fast and 105.43 s for GNINA default, measured across all 463 attempts. [Independent Pocket protocol](benchmarks/independent/README.md).

### PoseBusters v2

Redocking 308 crystal complexes using supplied query starting conformers and a crystal-centered search box. Trim uses the box-only workflow with wider candidate ranking and Fender.

| CPU engine | Valid top-1 | Within 2 Å | Failed runs | s/ligand |
|---|---:|---:|---:|---:|
| GNINA default | 195/308 (63.3%) | 201 | 14 | 113.83 |
| GNINA fast | 193/308 (62.7%) | 198 | 14 | 80.13 |
| **Trim 0.14** | **184/308 (59.7%)** | 198 | 0 | **5.38** |
| AutoDock Vina | 151/308 (49.0%) | 153 | 33 | 94.18 |
| smina | 149/308 (48.4%) | 150 | 24 | 86.28 |
| QuickVina 2 | 146/308 (47.4%) | 148 | 15 | 49.06 |

### Wierbowski cross-docking

The 178-case generalization subset published by GNINA 1.0. The separately bound site ligand defines the pocket.

| CPU engine | Valid top-1 | Within 2 Å | Failed runs | s/ligand |
|---|---:|---:|---:|---:|
| **Trim 0.14** | **48/178 (27.0%)** | 48 | 0 | **5.25** |
| GNINA default | 44/178 (24.7%) | 45 | 7 | 77.15 |
| GNINA fast | 42/178 (23.6%) | 43 | 7 | 58.75 |
| smina | 31/178 (17.4%) | 31 | 14 | 67.29 |
| QuickVina 2 | 24/178 (13.5%) | 30 | 7 | 25.88 |
| AutoDock Vina | 24/178 (13.5%) | 29 | 17 | 74.99 |

### Tide 2026

A temporal panel of 33 human protein targets. The receptor and site ligand come from a structure released in 2025, and the query reference comes from a different structure released in 2026. [Selection and alignment protocol](benchmarks/tide/PROTOCOL.md).

| CPU engine | Valid top-1 | Within 2 Å | Failed runs | s/ligand |
|---|---:|---:|---:|---:|
| **Trim 0.14** | **12/33 (36.4%)** | 13 | 0 | **5.02** |
| GNINA fast | 12/33 (36.4%) | 12 | 0 | 27.55 |
| AutoDock Vina | 12/33 (36.4%) | 12 | 0 | 39.56 |
| GNINA default | 12/33 (36.4%) | 12 | 0 | 40.99 |
| smina | 11/33 (33.3%) | 11 | 0 | 33.42 |
| QuickVina 2 | 10/33 (30.3%) | 10 | 1 | 16.91 |

### AlignDockBench

Template-guided cross-docking of 369 ligands from 61 template groups. Trim uses the template receptor, its bound ligand and an independently generated query conformer. The benchmark's geometric endpoint is RMSD <2 Å. Trim also recovers 273/369 physically valid first poses (74.0%), passing all 20 checks in PoseBusters.

| Method | Compute | Within 2 Å | Mean s/ligand |
|---|---|---:|---:|
| **Trim 0.14** | **1 CPU thread** | **292/369 (79.1%)** | **5.38** |
| FMA-PO+ | GPU + CPU | 287/369 (77.8%) | 27.96 |
| FMA-PO | GPU + CPU | 256/369 (69.4%) | 3.66 |
| FMA | GPU | 239/369 (64.8%) | 0.83 |
| LSalign | CPU | 200/369 (54.2%) | 5.67 |
| AutoDock Vina | 4 CPU cores | 174/369 (47.2%) | 72.98 |
| FitDock | 1 CPU core | 168/369 (45.5%) | 19.71 |
| rDock | 1 CPU core | 127/369 (34.4%) | 20.68 |
| ROSHAMBO | GPU | 112/369 (30.4%) | 4.90 |

Trim ran on an AMD EPYC 7713. The other results are from [Bergues et al., Table 1](https://arxiv.org/html/2506.06305v2#S4), with the authors' preparation and hardware. All geometric percentages use the full 369-case panel. [Protocol, timing and per-case outcomes](benchmarks/aligndock/README.md).

## GPU benchmarks

Mooring searches 1,024 placements, scores candidates with three neural networks and compares them with the occupied site. The table uses the released Mooring workflows.

### PoseX-CD Human 463 — Independent Pocket

| Engine | Valid first poses | Within 2 Å | Failed runs | Batch s/output |
|---|---:|---:|---:|---:|
| **Mooring + Lodestar** | 209/463 (45.1%) | 215/463 | 0 | Not timed |
| **Mooring** | 202/463 (43.6%) | 209/463 | 0 | 2.81 |
| GNINA | 200/463 (43.2%) | 212/463 | 0 | 8.55 |
| Uni-Dock | 133/463 (28.7%) | 135/463 | 0 | 3.22 |
| Vina-GPU 2.1 | 127/463 (27.4%) | 131/463 | 26 | 3.99 |
| AutoDock-GPU | 124/463 (26.8%) | 124/463 | 0 | 2.65 |
| Uni-Dock 2 | 123/463 (26.6%) | 125/463 | 0 | 2.94 |
| SurfDock | 119/463 (25.7%) | 168/463 | 0 | 3.02 |

Lodestar reranks Mooring's candidates by matching chemical substructures to the site molecule. The nine-hit difference from GNINA has a group-bootstrap 95% interval of −4.1 to +8.7 percentage points. Its two-second matching limit can affect [repeatability](benchmarks/independent/README.md#ranking-replay).

GPU batch times measure seconds between successful outputs on shared hardware with varying worker counts and search budgets. [GPU comparison protocol](benchmarks/independent/README.md).

## Install and run

You need Python 3.12, a C++20 compiler, CMake 3.20 or newer and the Gemmi C++ headers. See [installation](docs/installation.md) for build options. Run these commands from the source directory.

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
  --pipeline --threads 2 --out-dir build/trim-example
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

Supply a receptor PDB or mmCIF and a bound ligand from the same coordinate frame. Pass the earlier binder to `--site` and the compounds you want to dock to `--ligand`. Trim also accepts a pocket center with `--center X Y Z`.

```sh
./bin/docking cpu --receptor protein.pdb --site bound.sdf \
  --ligand library.smi --pipeline --threads 2 \
  --out-dir build/library
```

[More examples](examples/README.md) · [Command reference](docs/command-reference.md) · [Protein and ligand preparation](docs/preparation.md) · [Workflows for known binders, multiple receptors and screening](docs/workflows.md) · [Codex skill](.agents/skills/docking/SKILL.md) · [Claude Code skill](.claude/skills/docking/SKILL.md)

## Research and support

The author of this repository only chose the direction of the research. All code was written by AI agents. This is an unmaintained research artifact. The author provides no support or maintenance.
