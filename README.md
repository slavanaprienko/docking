# Docking

Predict how a small molecule fits into a known protein pocket. **Trim** runs on CPUs and **Mooring** runs on NVIDIA GPUs. Both accept a receptor, a molecule that marks the binding site, and one or more compounds to dock.

## PoseX-CD Human 463 — Independent Pocket

Suppose a crystal structure shows how molecule A binds. Can we predict where molecule B will bind? We tested that question on 463 human cross-docks across 128 receptor structures. A different bound molecule defined the pocket for each receptor. We used the query’s crystal pose only to score predictions.

<!-- results -->
Benchmark in progress. Full results will replace this paragraph before publication.
<!-- /results -->

A hit means the **first pose** came within 2 Å of a crystal pose after pocket alignment and passed all 20 physical checks. Failed cases count as misses. The first column of results measures what each engine returned. The second measures what happened when we minimized that same pose with OpenMM. This extra step runs separately from the docking commands.

All engines started with the same receptor, query conformer and source of pocket information. They used that information differently. Trim and the other box-based engines used the bounds of molecule A. SurfDock used A to crop a molecular surface. Mooring also compared candidate poses with A’s shape and protein contacts. The engines had different search budgets.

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
  --threads 2 --out-dir build/trim-example
```

## Run on CUDA

[Install CUDA-enabled PyTorch](docs/installation.md#set-up-cuda-for-mooring) in the same environment, then run the GPU example.

```sh
./docking gpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --out-dir build/mooring-example
```

Open `scores.tsv` in the output directory to check each molecule’s status. Load a ranked SDF from `poses/` alongside the receptor to inspect its binding geometry. Keep a separate output directory for each run. Scores order candidates within a workflow and do not measure binding affinity.

## Dock your own compounds

Use a receptor PDB or mmCIF and a positioned site ligand from the same structure. A SMILES string describes chemistry but does not locate the pocket. Use `--site` for the bound molecule and `--ligand` for the new molecules.

```sh
./docking cpu --receptor protein.pdb --site bound.sdf \
  --ligand library.smi --out-dir build/library
```

[More examples](examples/README.md) · [Command reference](docs/command-reference.md) · [Protein and ligand preparation](docs/preparation.md) · [Workflows for known binders, multiple receptors and screening](docs/workflows.md)

## Research and support

AI coding agents created this software autonomously. **This is an unmaintained research artifact. The author provides no support or maintenance.**

The project was previously called Fixed Dock. The Python package, native executables and existing [Codex](.agents/skills/fixed-dock/SKILL.md) and [Claude Code](.claude/skills/fixed-dock/SKILL.md) skills retain their original identifiers for compatibility. See the [historical results](benchmarks/results/README.md) and [release notes](docs/release-notes.md).
