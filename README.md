# Docking

[Trim](docking/refine/README.md) is a CPU docking engine that predicts the pose of a query ligand in a known protein binding site. [Mooring](docking/gpu/README.md) runs on NVIDIA GPUs.

Choose the Trim mode that matches what you know about the pocket.

- **Box only.** Supply the box center and dimensions with `--center` and `--size`. You can also have Trim calculate the box from a bound ligand and discard the ligand before docking.
- **Reference ligand.** If you have a co-crystal structure with a different ligand bound in the pocket, pass that ligand to `--site`. Trim uses its heavy-atom coordinates and element types to generate and rank poses of the query.

Every CPU workflow starts with the same receptor structure, query conformer and search box. When a reference ligand is available, every workflow can use it to define the box. We ran Trim twice with those bounds to measure how much its accuracy changes when it can also use the reference ligand during docking.

[Download 0.17.0](https://github.com/slavanaprienko/docking/releases/tag/v0.17.0) · [Install](docs/installation.md) · [Examples](docs/workflows.md) · [Compare CPU settings](benchmarks/trim/COMPARISON.md) · [Benchmark datasets](https://github.com/slavanaprienko/docking-benchmarks)

## CPU accuracy and speed

On 2,229 cross-docks with the same search boxes, **Trim Deep recovered 1,098 valid first poses (49.3%) with the reference ligand and 857 (38.4%) with the box alone**. That’s 241 additional recoveries.

Across all 2,772 cases, box-only Trim Deep recovered **39.2%** in **3.44 seconds** per case on average. GNINA default recovered 38.3% in 52.78 seconds.

| CPU engine | Pocket input | Valid top-1 (2,772) | Mean s | Median s | P95 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trim Deep | Reference | **1,329 (47.9%)** | 4.67 | 3.84 | 9.70 |
| Trim Cruise | Reference | 1,237 (44.6%) | 2.10 | 2.02 | 2.86 |
| Trim Scout | Reference | 1,105 (39.9%) | 1.80 | 1.72 | 2.46 |
| Trim Deep | Box only | 1,088 (39.2%) | 3.44 | 3.38 | 4.78 |
| GNINA default | Box only | 1,063 (38.3%) | 52.78 | 45.41 | 108.94 |
| Trim Cruise | Box only | 1,060 (38.2%) | 2.10 | 2.02 | 2.89 |
| GNINA fast | Box only | 976 (35.2%) | 36.63 | 29.05 | 90.93 |
| Trim Scout | Box only | 901 (32.5%) | 1.72 | 1.65 | 2.38 |
| Trim Sprint | Reference | 774 (27.9%) | 1.24 | 1.18 | 1.69 |
| smina | Box only | 675 (24.4%) | 43.26 | 30.58 | 134.74 |
| AutoDock Vina | Box only | 665 (24.0%) | 53.18 | 29.40 | 210.01 |
| QuickVina 2 | Box only | 644 (23.2%) | 22.13 | 18.91 | 55.43 |
| Trim Sprint | Box only | 439 (15.8%) | **1.21** | 1.15 | 1.68 |

A **valid top-1** result means the first pose is within 2 Å of the experimental pose by symmetry-aware heavy-atom RMSD and passes all 20 PoseBusters checks. We requested up to nine poses, counted failures as misses and scored the first pose before any separate relaxation.

With the box alone, Deep recovered 423 more valid first poses than AutoDock Vina. Its smaller lead over GNINA default was 25 cases. The 95% interval for that difference spans zero (−2.4 to +4.3 percentage points) when we resample receptor groups.

**Reference** means Trim uses a co-crystallized reference ligand on the 2,229 cross-docks that have one. The other 543 cases use the box alone in both modes.

Times include startup, preparation inside each program, search, ranking and output on one CPU thread. They cover the same 2,766 cases per setting. Six cases failed preparation for at least one program before timing began. Trim ran on an AMD EPYC 9654. The other engines ran separately on an AMD EPYC 9575F. The times reflect both the programs and the machines.

[Explore the interactive chart offline](https://github.com/slavanaprienko/docking/releases/download/v0.17.0/docking-0.17.0-cpu.html) · [Download the CSV](benchmarks/trim/comparison.csv) · [Paired comparisons and uncertainty](benchmarks/trim/COMPARISON.md#paired-comparisons) · [Reproduce the results](benchmarks/trim/README.md)

### Valid first poses by benchmark

| CPU engine | Pocket input | Astex (1,112) | PoseX-CD (926) | PoseBusters (308) | Wierbowski (356) | Tide (70) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trim Deep | Reference | **451** | **549** | 182 | **111** | **36** |
| Trim Cruise | Reference | 399 | 500 | 193 | 110 | 35 |
| Trim Scout | Reference | 360 | 446 | 174 | 92 | 33 |
| Trim Deep | Box only | 349 | 427 | 182 | 94 | **36** |
| GNINA default | Box only | 345 | 392 | **199** | 96 | 31 |
| Trim Cruise | Box only | 346 | 402 | 193 | 89 | 30 |
| GNINA fast | Box only | 299 | 359 | **199** | 89 | 30 |
| Trim Scout | Box only | 300 | 328 | 174 | 75 | 24 |
| Trim Sprint | Reference | 248 | 326 | 104 | 68 | 28 |
| smina | Box only | 187 | 244 | 158 | 59 | 27 |
| AutoDock Vina | Box only | 172 | 258 | 159 | 52 | 24 |
| QuickVina 2 | Box only | 178 | 246 | 144 | 52 | 24 |
| Trim Sprint | Box only | 160 | 132 | 104 | 36 | 7 |

With reference ligands where available, Trim Deep recovered **1,147 of 2,464** cross-docks. Box-only Deep recovered 906, and GNINA default recovered 864. On PoseBusters redocking, GNINA default recovered 199 of 308 and Deep recovered 182.

### What the reference ligand adds

[![Trim profiles with the same search boxes, with and without the reference ligand](benchmarks/trim/reference.svg)](benchmarks/trim/COMPARISON.md#effect-of-the-reference-ligand)

For these paired cross-docks we remove the reference ligand from the receptor. Its heavy-atom bounds define the box, with 4 Å of padding on each side and a minimum width of 20 Å along each axis. The experimental pose of the query ligand plays no role in defining the box, generating candidates or ranking them.

The two remaining subsets use the experimental query pose during benchmark setup. The 235 Astex apo cases use a 24 Å cube centered on the corresponding binding-site residues. The 308 PoseBusters redocks use a 24 Å cube centered on the query’s experimental heavy-atom centroid. All engines receive the resulting box. The query’s experimental coordinates stay out of docking.

[Input rules](benchmarks/trim/README.md#what-changes-between-modes) · [External commands](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docking_benchmarks/cpu/launch.py)

### Choose a Trim profile

| Profile | Search budget | When to use it |
|---|---:|---|
| Deep | Full | Start here for accuracy. Deep can generate extra conformers for flexible queries when a reference ligand is available. |
| Cruise | 1/4 | Keep the neural ensemble and reduce the number of search starts. |
| Scout | 1/8 | Rescore the candidate poses with a smaller set of models. |
| Sprint | 1/32 | Use the native ranking with an optional adjustment for the reference ligand. |

On the full suite, Cruise with a reference ligand when available recovered **1,237 (44.6%)** in 2.10 seconds per case. With a box alone, Cruise recovered **1,060 (38.2%)** in 2.10 seconds.

The budget sets the initial search effort. Preparation and ranking take time at every setting. These commands let you compare the published measurements offline with Python 3.11 or later. The last command prints the most accurate measured option in each mode that averaged at most three seconds per case.

```sh
./bin/docking profiles
./bin/docking profiles --box-only --frontier
./bin/docking profiles --reference-guided --panel occupied
./bin/docking profiles --max-mean 3
```

[All measured budgets](benchmarks/trim/COMPARISON.md#search-budgets) · [How the models work](docs/models.md)

## Install and run

Choose the [Linux x86-64](https://github.com/slavanaprienko/docking/releases/download/v0.17.0/docking-0.17.0-Linux-x86_64.tar.gz) or [macOS Apple Silicon](https://github.com/slavanaprienko/docking/releases/download/v0.17.0/docking-0.17.0-Darwin-arm64.tar.gz) package. [Verify and unpack the download or build from source](docs/installation.md). From the resulting directory, install the five Python dependencies for Trim. All four profiles run without PyTorch or LightGBM.

```sh
python3.12 -m venv build/.venv
. build/.venv/bin/activate
python -m pip install -r benchmarks/requirements-cpu.txt
./bin/docking --version
./bin/docking profiles
```

Try the included six-molecule library against trypsin. The co-crystallized ligand, benzamidine (instance C), also appears in the library. This example checks your installation.

```sh
./bin/docking cpu --profile cruise \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --pipeline --threads 2 --out-dir build/trim-example
```

Check the six entries in `build/trim-example/scores.tsv`. The ranked SDF files are under `poses/`. The `run.json` file records the profile, budget, software versions and model hashes. Use a fresh output directory for each run. Scores rank candidate poses within a workflow. They do not measure binding affinity.

### Dock your own compounds

Use a receptor in PDB or mmCIF format. The query file can contain SMILES or three-dimensional structures. With only a search box, supply the center coordinates and edge lengths in ångströms. Replace the example values with those for your pocket.

```sh
./bin/docking cpu --receptor protein.pdb --ligand library.smi \
  --center 12.5 -4.0 8.0 --size 22 20 24 --out-dir build/box
```

With a reference ligand, supply its bound pose in the same coordinate frame as the receptor. The first command uses the reference ligand for guidance. The second uses it only to calculate the box.

```sh
./bin/docking cpu --receptor protein.pdb --ligand library.smi \
  --site reference.sdf --out-dir build/guided
./bin/docking cpu --receptor protein.pdb --ligand library.smi \
  --site reference.sdf --box-only --out-dir build/same-box
```

[More examples](examples/README.md) · [Command reference](docs/command-reference.md) · [Protein and ligand preparation](docs/preparation.md) · [Known binders, multiple receptors and screening](docs/workflows.md) · [Codex skill](.agents/skills/docking/SKILL.md) · [Claude Code skill](.claude/skills/docking/SKILL.md)

## Expanded benchmarks

We expanded the PoseX-CD, Wierbowski and Tide panels from 674 to 1,352 cross-docks. The [docking-benchmarks repository](https://github.com/slavanaprienko/docking-benchmarks) publishes the 678 additions alongside all 2,094 original cases, the evaluation scripts and the results for other engines. The CPU tables here use those registered cases and the same evaluator. You can inspect the [original and added cases separately](benchmarks/trim/COMPARISON.md#original-and-added-cases). Docking runs without a benchmark checkout.

## Mooring on NVIDIA GPUs

Mooring searches 1,024 placements and scores candidates with three neural networks. Lodestar reranks the candidates by matching chemical substructures to the reference ligand. The GPU results below come from a separate PoseX-CD study. The new measurements in 0.17 cover Trim on CPUs.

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

GPU batch times measure seconds between successful outputs on shared hardware with varying worker counts and search budgets. Lodestar’s two-second matching limit can affect repeatability. The nine-hit difference from GNINA has a receptor-group bootstrap 95% interval of −4.1 to +8.7 percentage points. [GPU comparison protocol](benchmarks/independent/README.md)

[Set up CUDA](docs/installation.md#set-up-cuda-for-mooring), then run the GPU example. Omit `--lodestar` to run Mooring alone.

```sh
./bin/docking gpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --lodestar --out-dir build/mooring-example
```

## Research and support

The author of this repository only chose the direction of the research. All code was written by AI agents. This is an unmaintained research artifact. The author provides no support or maintenance.
