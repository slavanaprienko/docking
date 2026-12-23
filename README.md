# Docking

Predict how a small molecule fits into a known protein pocket. **Trim** runs on CPUs and **Mooring** runs on NVIDIA GPUs. Both accept a receptor, a molecule that marks the binding site, and one or more compounds to dock.

**Docking 0.12.0** adds Rosette to Trim. On the same 463 cross-docks, CPU Rosette and GPU-assisted GNINA each recovered **200 valid first poses**. [Download the release](https://github.com/slavanaprienko/docking/releases/tag/v0.12.0).

## PoseX-CD Human 463 — Independent Pocket

A different bound molecule (A) defined each pocket for the query (B). The query’s crystal coordinates were used only for evaluation. We scored each engine’s first pose as returned, without separate relaxation.

### CPU docking

| Workflow | Valid first poses | Within 2 Å | Apple M2 s/ligand |
|---|---:|---:|---:|
| **Trim + Rosette, full** | **200/463 (43.2%)** | 206/463 | 0.302 |
| **Trim + Rosette, half** | **195/463 (42.1%)** | 198/463 | 0.231 |
| Trim + Inlay | 186/463 (40.2%) | 193/463 | — |
| Trim + Rosette, quarter | 178/463 (38.4%) | 184/463 | 0.213 |
| Trim 0.11.0, local control | 159/463 (34.3%) | 166/463 | 0.407 |
| AutoDock Vina | 128/463 (27.6%) | 133/463 | — |
| smina | 125/463 (27.0%) | 130/463 | — |
| QuickVina 2 | 120/463 (25.9%) | 125/463 | — |

**For libraries, try half budget.** It gave up five hits relative to full search and took 23% less time per ligand. The [matched CPU study](benchmarks/independent/trim/README.md) timed six seven-ligand libraries with two threads on an Apple M2. Rosette runs overlapped search and ranking. The Linux reference runs used different hardware and worker counts. The original Linux Trim control scored 160/463.

### GPU docking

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

A **valid first pose** falls within 2 Å of a crystal pose after pocket alignment and passes all 20 physical checks. The distance-only column includes poses that failed a physical check. Failed runs count as misses in both columns.

GPU batch times are average seconds between successful outputs on shared hardware. Worker counts and search settings varied. We did not time Mooring and Lodestar together.

Lodestar reranks Mooring’s candidates by matching chemical substructures with the site molecule. We developed it after reviewing results on this panel. It changed 43 first choices and added seven net hits. Its two-second matching limit can affect [repeatability](benchmarks/independent/README.md#ranking-replay).

All engines started with the same receptor, query conformer and source of pocket information. They used that information differently. The Trim control and other box-based engines used the bounds of molecule A. Rosette also compared the chemical neighborhoods around individual atoms in A and B. SurfDock used A to crop a molecular surface. Mooring also compared candidate poses with A’s shape and protein contacts. The engines had different search budgets.

Mooring with Lodestar led GNINA by nine hits. The 95% interval for the difference spans −4.1 to +8.7 percentage points when resampling receptor groups.

This is a retrospective development panel. It tests pose recovery at a known site. Blind docking and virtual screening require separate evaluations. [Read the protocol and check the results](benchmarks/independent/README.md).

## Choose an engine

| If you have… | Use | How it works |
|---|---|---|
| A CPU and a known site or search box | [Trim](docs/workflows.md#trim-cpu-docking) | Searches candidate poses, ranks them using local chemistry and geometry, then adjusts their position and orientation. |
| An NVIDIA GPU and a bound molecule in the receptor’s coordinate frame | [Mooring](fixed_dock/gpu/README.md) | Searches 1,024 placements, scores the candidates with three neural networks and compares the best candidates with the occupied site. |

## Install and run

From the source directory, use Python 3.12, a C++20 compiler, CMake 3.20 or newer and the Gemmi C++ headers. [Installation and troubleshooting](docs/installation.md) covers prerequisites and build options.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_BUILD_POSE_REFINER=ON
cmake --build build --parallel
python3.12 -m venv build/.venv
. build/.venv/bin/activate
python -m pip install -r benchmarks/requirements.txt
```

The example docks six molecules into trypsin. The structure contains benzamidine at instance C. Benzamidine also appears in the input library, so treat this as an installation check.

```sh
./docking cpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --rosette --pipeline --threads 2 --out-dir build/trim-example
```

## Run on CUDA

[Install CUDA-enabled PyTorch](docs/installation.md#set-up-cuda-for-mooring) in the same environment, then run the GPU example.

```sh
./docking gpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --lodestar --out-dir build/mooring-example
```

Omit `--lodestar` to run Mooring alone.

Open `scores.tsv` in the output directory to check each molecule’s status. Load a ranked SDF from `poses/` alongside the receptor to inspect its binding geometry. Keep a separate output directory for each run. Scores order candidates within a workflow and do not measure binding affinity.

## Dock your own compounds

Use a receptor PDB or mmCIF and a positioned site ligand from the same structure. A SMILES string describes chemistry but does not locate the pocket. Use `--site` for the bound molecule and `--ligand` for the new molecules.

```sh
./docking cpu --receptor protein.pdb --site bound.sdf \
  --ligand library.smi --rosette --search-budget half --pipeline --threads 2 \
  --out-dir build/library
```

[More examples](examples/README.md) · [Command reference](docs/command-reference.md) · [Protein and ligand preparation](docs/preparation.md) · [Workflows for known binders, multiple receptors and screening](docs/workflows.md)

## Research and support

AI coding agents created this software autonomously. **This is an unmaintained research artifact. The author provides no support or maintenance.**

The project was previously called Fixed Dock. The Python package, native executables and existing [Codex](.agents/skills/fixed-dock/SKILL.md) and [Claude Code](.claude/skills/fixed-dock/SKILL.md) skills retain their original identifiers for compatibility. See the [historical results](benchmarks/results/README.md) and [release notes](docs/release-notes.md).
