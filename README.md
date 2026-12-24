# Docking

[Trim on a CPU](docking/refine/README.md) and [Mooring on an NVIDIA GPU](docking/gpu/README.md) predict how small molecules bind in a known protein pocket.

**We compare docking engines as products.** In our CPU benchmarks, every workflow starts with the same receptor, query conformer and pocket definition. If a different molecule marks the pocket, its structure is available to every workflow. Some use it to set the search box. Trim also uses its shape and chemistry to generate and rank poses. **How each product uses the available data is part of what we measure.** [Input rules and commands](#how-the-cpu-engines-use-the-pocket)

Trim 0.15 recovered **1,321 of 2,772 physically valid first poses (47.7%)**, up from 1,185 with Trim 0.14. The largest increase came on PoseX-CD, where the number of recoveries rose from 487 to 546 out of 926 cases.

[Installation](docs/installation.md) · [Download 0.15.0](https://github.com/slavanaprienko/docking/releases/tag/v0.15.0) · [Workflows](docs/workflows.md) · [Models](docs/models.md) · [Release results](benchmarks/leaderboard/RELEASE.md) · [Independent benchmarks](https://github.com/slavanaprienko/docking-benchmarks)

## CPU results at release

A recovery requires symmetry-aware heavy-atom RMSD ≤2 Å and all 20 PoseBusters checks on the first pose before any separate relaxation. All failures count as misses.

This table keeps the [measurements used for the 0.15 comparison](https://github.com/slavanaprienko/docking-benchmarks/blob/main/results/ARCHIVE.md). The independent project separately reports [corrected results](https://github.com/slavanaprienko/docking-benchmarks/blob/main/results/CORRECTIONS.md) after repairing four inputs and an SDF reader. The numbers below use the original inputs and reader throughout.

| CPU engine | Astex (1,112) | PoseX-CD (926) | PoseBusters (308) | Wierbowski (356) | Tide (70) | Total (2,772) |
|---|---:|---:|---:|---:|---:|---:|
| **Trim 0.15** | **431** | **546** | 194 | **112** | **38** | **1,321 (47.7%)** |
| Trim 0.14 | 378 | 487 | 184 | 105 | 31 | 1,185 (42.7%) |
| GNINA default | 342 | 383 | **195** | 96 | 31 | 1,047 (37.8%) |
| GNINA fast | 296 | 353 | 193 | 89 | 30 | 961 (34.7%) |
| smina | 184 | 235 | 149 | 57 | 27 | 652 (23.5%) |
| AutoDock Vina | 164 | 247 | 151 | 52 | 24 | 638 (23.0%) |
| QuickVina 2 | 176 | 240 | 146 | 52 | 24 | 638 (23.0%) |

Trim 0.15 recovered 390/678 (57.5%) on the newly added cross-docks, up from 339/678 (50.0%) for 0.14. The new model’s accuracy comes from fresh prepared-input searches using the release configuration. See the [complete 0.15 leaderboard](benchmarks/leaderboard/RELEASE.md) for species, per-cohort accuracy, group-weighted results and paired confidence intervals.

### CPU runtime

The matched 0.14 timing campaign on the 678 added cross-docks used the same CPU allocation for every engine in each case. The table reports mean wall seconds per attempted invocation, including startup, internal preparation and output. External format conversion and evaluation are outside the clock. Each engine runs on one pinned logical CPU. The PoseX cases are distributed across AMD EPYC hosts. Wierbowski and Tide use EPYC 9965.

| CPU engine | PoseX added (463) | Wierbowski added (178) | Tide added (37) |
|---|---:|---:|---:|
| **Trim 0.14** | **3.85** | **3.68** | **2.94** |
| GNINA default | 97.55 | 81.05 | 67.45 |
| GNINA fast | 67.97 | 60.01 | 48.48 |
| smina | 77.85 | 73.00 | 57.47 |
| AutoDock Vina | 82.74 | 90.33 | 76.18 |
| QuickVina 2 | 38.99 | 34.12 | 29.24 |

On the EPYC 9965, the 0.15 prepared-search, ranking and correction stages averaged 2.90 s for the added human PoseX cases, 3.48 s for nonhuman PoseX, 4.50 s for Wierbowski and 4.08 s for Tide. These stage measurements and the complete invocation measurements above use different clock boundaries.

[Hardware-specific and common-success timings](benchmarks/leaderboard/TIMING.md) · [Cohorts and input preparation](https://github.com/slavanaprienko/docking-benchmarks/blob/main/datasets/README.md) · [Per-case accuracy and failure records](benchmarks/leaderboard/COHORTS.md).

### How the CPU engines use the pocket

Consider a protein crystallized with molecule A. The task is to predict how molecule B binds to that structure. The deposited coordinates of A are available before docking. B’s experimental pose stays with the evaluator.

| Starting evidence | Trim | Vina, QuickVina 2, smina and GNINA runs |
|---|---|---|
| A different molecule marks the pocket | Its bounds define the search box. Its atom positions and elements also guide sampling and ranking. | The same molecule defines the box center and dimensions supplied to the program. |
| Astex apo | A 24 Å cube centered on matched pocket residues | Same box |
| PoseBusters redocking | A 24 Å cube centered on the experimental ligand’s centroid | Same box |

For occupied pockets, each box spans the molecule’s heavy atoms plus 4 Å on each side, with a minimum width of 20 Å per axis. Trim accepts `--site site.sdf`. Add `--box-only` to keep the same bounds and disable all further use of the reference molecule. See the [CPU protocol](benchmarks/cpu/README.md), [box definitions](https://github.com/slavanaprienko/docking-benchmarks/blob/main/docs/protocol.md#information-available-at-inference) and [comparator commands](https://github.com/slavanaprienko/docking-benchmarks/blob/main/docking_benchmarks/cpu/launch.py).

Trim combines physics-inspired native search with marker-conditioned conformer sampling (Weft), a learned chemical and geometric score (Quay), contextual shortlist ranking (Spinnaker, Ballast and Rigging) and bounded local correction (Fender). [Trim implementation](docking/refine/README.md) · [CPU benchmarking methods](benchmarks/cpu/README.md) · [PoseX alignment and information protocol](benchmarks/independent/README.md).

### AlignDockBench

In the 369-case template-guided cross-docking benchmark, Trim 0.14 recovered 292 first poses within 2 Å and 273 physically valid first poses. The published FMA-PO+ result is 287 geometric recoveries with GPU and CPU acceleration.

| Method | Within 2 Å | Valid top-1 | Mean s/ligand | Compute |
|---|---:|---:|---:|---|
| **Trim 0.14** | **292/369 (79.1%)** | **273/369 (74.0%)** | **5.38** | 1 CPU thread |
| FMA-PO+ | 287/369 (77.8%) | — | 27.96 | GPU + CPU |
| FMA-PO | 256/369 (69.4%) | — | 3.66 | GPU + CPU |
| AutoDock Vina | 174/369 (47.2%) | — | 72.98 | 4 CPU cores |
| FitDock | 168/369 (45.5%) | — | 19.71 | 1 CPU core |

Other methods' numbers are from [Bergues et al., Table 1](https://arxiv.org/html/2506.06305v2#S4), with their own preparation and compute. [Full comparison and per-case evidence](benchmarks/leaderboard/CPU.md#aligndockbench).

## Datasets and evaluation

[Docking benchmarks](https://github.com/slavanaprienko/docking-benchmarks) provides the original 2,094 cases, 678 added cross-docks, per-case results for other programs and a common CPU runner and scorer. The additions more than double the combined size of the PoseX, Wierbowski and Tide panels, from 674 to 1,352 cases.

This repository contains [Trim and Mooring measurements](benchmarks/leaderboard/ENGINE_ONLY.md), [development studies](benchmarks/README.md) and [instructions for reproducing the release comparisons](benchmarks/leaderboard/README.md). Docking runs without a benchmark checkout.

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
python -m pip install -r benchmarks/requirements-cpu.txt
```

This installs the CPU rankers with PyTorch. For Mooring, follow the CUDA installation instructions below.

The example docks six molecules into trypsin. The structure contains benzamidine at instance C. Benzamidine also appears in the input library, so treat this as an installation check.

```sh
./bin/docking cpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --pipeline --threads 2 --out-dir build/trim-example
```

## Run on CUDA

[Set up the CUDA environment](docs/installation.md#set-up-cuda-for-mooring), then run the GPU example.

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
