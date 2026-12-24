# Docking

[Trim on a CPU](docking/refine/README.md) and [Mooring on an NVIDIA GPU](docking/gpu/README.md) predict how small molecules bind in a known protein pocket.

For each CPU benchmark case, every engine uses the same receptor structure, starting conformer of the query ligand, and search box. In 2,229 cross-docking cases, the receptor was crystallized with a different ligand. All workflows use this **reference ligand** to define the search box. Trim has two docking modes.

- **Box-only docking** uses only the box center and dimensions to define the binding site. You can supply them directly or have Trim calculate them from a reference ligand.
- **Reference-guided docking** uses the same box. Trim also uses the positions and element types of the reference ligand’s heavy atoms to generate and rank poses of the query ligand.

[Input rules and commands](#how-the-cpu-engines-use-the-pocket) · [Install](docs/installation.md) · [Download 0.16.0](https://github.com/slavanaprienko/docking/releases/tag/v0.16.0) · [Examples](docs/workflows.md) · [Full CPU results](benchmarks/pareto/COMPARISON.md) · [Independent benchmarks](https://github.com/slavanaprienko/docking-benchmarks)

## CPU accuracy and speed

**Trim Deep recovered 1,317 of 2,772 valid first poses (47.5%) in an average of 3.00 seconds per case.** GNINA default recovered 1,063 (38.3%) in 52.78 seconds per case. Deep returned the same first pose as Trim 0.15 in every case and cut mean runtime by 43%.

Each of the 2,772 cases counts once. A hit means the **first pose** is within 2 Å of the experimental pose by symmetry-aware heavy-atom RMSD and passes all 20 PoseBusters checks. We score the pose as returned, before any separate relaxation. Errors count as misses.

| CPU engine | Valid top-1 (2,772) | Within 2 Å | Errors | Mean s | Median s | P95 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trim Deep full | **1,317 (47.5%)** | 1,345 | 0 | 3.00 | 2.52 | 6.08 |
| Trim 0.15 | **1,317 (47.5%)** | 1,345 | 0 | 5.25 | 4.78 | 8.39 |
| Trim Cruise 1/4 | 1,211 (43.7%) | 1,250 | 0 | 1.38 | 1.37 | 1.87 |
| Trim Scout 1/8 | 1,075 (38.8%) | 1,105 | 0 | 1.20 | 1.17 | 1.67 |
| GNINA default | 1,063 (38.3%) | 1,131 | 5 | 52.78 | 45.41 | 108.94 |
| GNINA fast | 976 (35.2%) | 1,035 | 5 | 36.63 | 29.05 | 90.93 |
| Trim Sprint 1/32 | 763 (27.5%) | 777 | 0 | **0.82** | 0.82 | 1.12 |
| smina | 675 (24.4%) | 690 | 24 | 43.26 | 30.58 | 134.74 |
| AutoDock Vina | 665 (24.0%) | 691 | 60 | 53.18 | 29.40 | 210.01 |
| QuickVina 2 | 644 (23.2%) | 674 | 77 | 22.13 | 18.91 | 55.43 |

We requested up to nine poses from every program and ran each case on one pinned logical CPU. Trim and the comparison programs ran in separate time windows on the same AMD EPYC 9575F host. Each case kept its CPU assignment across programs. The table uses source builds of Trim tuned for that CPU. [Linux package results](benchmarks/pareto/LINUX.md) cover the prebuilt download. The clock includes startup, preparation inside the command, search, ranking and output. It excludes external file conversion and evaluation. Timings cover the 2,766 cases where every program launched. P95 is the time within which 95% of those calls finished.

[Compare all 35 configurations](benchmarks/pareto/COMPARISON.md) · [Download the interactive chart](https://github.com/slavanaprienko/docking/releases/download/v0.16.0/docking-0.16.0-cpu.html) · [CSV](benchmarks/pareto/comparison.csv) · [Reproduce the tables](benchmarks/pareto/README.md) · [Check 83,160 pose distances](benchmarks/pareto/REPLAY.md)

[![Valid first-pose recovery versus mean time. The line connects the fastest Trim settings at each level of accuracy.](benchmarks/pareto/frontier.svg)](https://github.com/slavanaprienko/docking/releases/download/v0.16.0/docking-0.16.0-cpu.html)

### Valid first poses by benchmark

The main comparison includes 2,464 cross-docks and 308 PoseBusters redocks. Bold counts mark the best result in each column among these ten configurations. We reran Trim 0.15 and the other programs with the same inputs and scorer as 0.16. The [previous release table](benchmarks/leaderboard/RELEASE.md) used an earlier [input and scoring protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/results/CORRECTIONS.md).

| CPU engine | Astex (1,112) | PoseX-CD (926) | PoseBusters (308) | Wierbowski (356) | Tide (70) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trim Deep full | **431** | **551** | 186 | **112** | **37** |
| Trim 0.15 | **431** | **551** | 186 | **112** | **37** |
| Trim Cruise 1/4 | 387 | 502 | 181 | 105 | 36 |
| Trim Scout 1/8 | 345 | 440 | 160 | 97 | 33 |
| GNINA default | 345 | 392 | **199** | 96 | 31 |
| GNINA fast | 299 | 359 | **199** | 89 | 30 |
| Trim Sprint 1/32 | 243 | 323 | 99 | 70 | 28 |
| smina | 187 | 244 | 158 | 59 | 27 |
| AutoDock Vina | 172 | 258 | 159 | 52 | 24 |
| QuickVina 2 | 178 | 246 | 144 | 52 | 24 |

Cross-docking accounted for the lead. Deep recovered **1,131 of 2,464** cross-docks, against 864 for GNINA default. GNINA led on PoseBusters redocking with 199 of 308, against 186 for Deep. Across all five benchmarks, Deep’s lead was 9.2 percentage points. The [95% interval](benchmarks/pareto/COMPARISON.md#paired-comparisons) from resampling receptor groups was +4.9 to +13.3 points.

### Choose a Trim profile

Deep is the default and had the highest recovery rate. Cruise uses the same neural vote with a smaller search and skips the extra conformers for flexible queries. Scout scores protein–ligand interactions without the vote. Sprint ranks the native candidates with a site adjustment when a bound molecule is available.

Each profile has a default search budget. Use `--search-budget` to choose any of six levels. These commands read the published measurements offline, even before you install the chemistry packages.

```sh
./bin/docking profiles
./bin/docking profiles --frontier
./bin/docking profiles --frontier --panel flexible
./bin/docking profiles --max-mean 3
```

Twelve of the 24 settings lie on the observed frontier, including all four defaults. For a mean under one second, `--profile sprint --search-budget quarter` recovered **1,035 valid poses (37.3%)** at 0.984 seconds per case. Closer to full accuracy, `--profile deep --search-budget half` recovered **1,307 (47.2%)** at 2.50 seconds.

Use `--panel flexible` to see both accuracy and time for the 1,500 cross-docking cases with a reference ligand and at least four rotatable bonds in the query ligand. `--max-mean 3` prints flags for the most accurate setting that averaged at most three seconds here. Individual ligands can take longer. See the [single-pose and library timings](benchmarks/pareto/PROFILES.md) and [contributions of the individual models](benchmarks/pareto/COMPONENTS.md).

### How the CPU engines use the pocket

In cross-docking, we predict how a query ligand binds to a receptor structure determined without that ligand. When a co-crystallized reference ligand is available, we remove it from the receptor before docking. Its bound pose defines the search box independently of the query ligand’s experimental pose. The Astex apo and redocking protocols use the query’s experimental pose to locate the binding site.

| Protocol | Trim | Vina, QuickVina 2, smina and GNINA runs |
|---|---|---|
| Cross-docking with a co-crystallized reference ligand | Search box plus the atomic coordinates and element types of the reference ligand | Same search box, supplied as its center and dimensions |
| Astex apo | A 24 Å cube centered on receptor residues matched to those around the query ligand in its crystal structure | Same box |
| PoseBusters and PoseX-SD redocking | A 24 Å cube centered on the centroid of the query ligand’s heavy atoms in its crystal structure | Same box |

For each axis, we center the box halfway between the outermost heavy atoms of the reference ligand. We add 4 Å on each side and set a minimum width of 20 Å. Use `--site site.sdf` for reference-guided docking in Trim. Add `--box-only` to use the same box and discard the reference ligand before pose generation and ranking. See the [CPU protocol](benchmarks/pareto/README.md), [box definitions](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docs/protocol.md#information-available-at-inference) and [comparator commands](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docking_benchmarks/cpu/launch.py).

The default Deep profile combines physics-inspired native search with conformer sampling guided by the reference ligand (Weft), a learned chemical and geometric score (Quay), contextual shortlist ranking (Spinnaker, Ballast and Rigging) and bounded local correction (Fender). [Trim implementation](docking/refine/README.md) · [Profile comparisons](benchmarks/pareto/COMPARISON.md) · [PoseX alignment and information protocol](benchmarks/independent/README.md).

On 2,229 cross-docks with identical search boxes, Deep recovered **772** valid first poses with the box alone and **1,091** with guidance from the reference ligand, a gain of 14.3 percentage points. [Paired results and confidence intervals](benchmarks/pareto/COMPARISON.md#pocket-marker)

### AlignDockBench

In an earlier 369-case template-guided cross-docking study, Trim 0.14 recovered 292 first poses within 2 Å and 273 physically valid first poses. The published FMA-PO+ result is 287 geometric recoveries with GPU and CPU acceleration.

| Method | Within 2 Å | Valid top-1 | Mean s/ligand | Compute |
|---|---:|---:|---:|---|
| **Trim 0.14** | **292/369 (79.1%)** | **273/369 (74.0%)** | **5.38** | 1 CPU thread |
| FMA-PO+ | 287/369 (77.8%) | — | 27.96 | GPU + CPU |
| FMA-PO | 256/369 (69.4%) | — | 3.66 | GPU + CPU |
| AutoDock Vina | 174/369 (47.2%) | — | 72.98 | 4 CPU cores |
| FitDock | 168/369 (45.5%) | — | 19.71 | 1 CPU core |

Other methods' numbers are from [Bergues et al., Table 1](https://arxiv.org/html/2506.06305v2#S4), with their own preparation and compute. [Full comparison and per-case evidence](benchmarks/leaderboard/CPU.md#aligndockbench).

## Datasets and evaluation

We expanded the PoseX-CD, Wierbowski and Tide panels from 674 to 1,352 cross-docks. The [independent benchmark repository](https://github.com/slavanaprienko/docking-benchmarks) publishes those 678 additions alongside the 2,094 original cases, the commands, the evaluator and the results for other engines. Docking runs without a benchmark checkout.

Two additional tests reverse the direction of 488 Astex cross-docks and add 352 PoseX-SD redocks. The [full report](benchmarks/pareto/COMPARISON.md#additional-tests) keeps those results separate and repeats 16 Astex cases with a different reference ligand. The [offline chart](benchmarks/pareto/README.md#explore-the-table-offline) also lets you inspect all 3,612 cases together, remove repeated inputs and retired structures, or restrict the analysis to cross-docking.

## GPU benchmarks

Mooring searches 1,024 placements, scores candidates with three neural networks and compares them with the occupied site. These results come from the earlier GPU study. The 0.16 measurements above cover CPUs only.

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

Lodestar reranks Mooring's candidates by matching chemical substructures to the reference ligand. The nine-hit difference from GNINA has a group-bootstrap 95% interval of −4.1 to +8.7 percentage points. Its two-second matching limit can affect [repeatability](benchmarks/independent/README.md#ranking-replay).

GPU batch times measure seconds between successful outputs on shared hardware with varying worker counts and search budgets. [GPU comparison protocol](benchmarks/independent/README.md).

## Install and run

Choose the [Linux x86-64](https://github.com/slavanaprienko/docking/releases/download/v0.16.0/docking-0.16.0-Linux-x86_64.tar.gz) or [macOS Apple Silicon](https://github.com/slavanaprienko/docking/releases/download/v0.16.0/docking-0.16.0-Darwin-arm64.tar.gz) package. [Verify and unpack the download or build from source](docs/installation.md). From the resulting directory, install the five Python dependencies for Trim. All four profiles run without PyTorch or LightGBM.

```sh
python3.12 -m venv build/.venv
. build/.venv/bin/activate
python -m pip install -r benchmarks/requirements-cpu.txt
./bin/docking --version
./bin/docking profiles
```

Try a six-molecule library against trypsin. The co-crystallized ligand, benzamidine (instance C), also appears in the library. Use this example to check your installation.

```sh
./bin/docking cpu --profile cruise \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --pipeline --threads 2 --out-dir build/trim-example
```

Check the six entries in `build/trim-example/scores.tsv`. The ranked SDF files are under `poses/`. The `run.json` file records the profile, budget, software versions and model hashes. Use a fresh output directory for each run. The scores order candidate poses within a workflow. They do not measure binding affinity.

## Run on CUDA

[Set up the CUDA environment](docs/installation.md#set-up-cuda-for-mooring), then run the GPU example.

```sh
./bin/docking gpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --lodestar --out-dir build/mooring-example
```

Omit `--lodestar` to run Mooring alone.

## Dock your own compounds

Supply a receptor PDB or mmCIF and a bound ligand from the same coordinate frame. Pass the earlier binder to `--site` and the compounds you want to dock to `--ligand`. Trim also accepts a pocket center with `--center X Y Z`.

```sh
./bin/docking cpu --profile deep --receptor protein.pdb --site bound.sdf \
  --ligand library.smi --pipeline --threads 2 \
  --out-dir build/library
```

[More examples](examples/README.md) · [Command reference](docs/command-reference.md) · [Protein and ligand preparation](docs/preparation.md) · [Workflows for known binders, multiple receptors and screening](docs/workflows.md) · [Codex skill](.agents/skills/docking/SKILL.md) · [Claude Code skill](.claude/skills/docking/SKILL.md)

## Research and support

The author of this repository only chose the direction of the research. All code was written by AI agents. This is an unmaintained research artifact. The author provides no support or maintenance.
