# Docking

Docking predicts how a small molecule binds in a known protein pocket. Give **[Truss](research/keystone/README.md)** a receptor, one 3D conformer of the query ligand and a search box. It returns one pose on a single CPU thread. It needs no reference ligand or neural network.

[Download 0.21.0](#install-and-run) · [Choose an engine](#which-engine-should-i-use) · [Explore the results](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-truss.html) · [Download CSV](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-truss.csv) · [Release notes](docs/release-notes.md)

## How often did the first pose match the experiment?

On the **Headwaters test**, Truss recovered **361 of 600 cross-docks**, 59 more than [Jade](research/rapids/README.md). In cross-docking, the receptor comes from a different structure. Redocking uses the receptor crystallized with the query ligand.

| Headwaters 1.0 test | Protein groups | Truss | Jade | Truss group mean (95% interval) | Jade group mean |
|---|---:|---:|---:|---:|---:|
| Cross-docking | 33 | **361/600** | 302/600 | **64.25%** (51.40–76.32%) | 57.26% |
| Redocking | 94 | **286/385** | 241/385 | **72.29%** (64.43–79.92%) | 63.76% |

One protein group accounts for 424 of the 600 cross-docks. Our primary measure gives each group equal weight. Counting cases instead gives 60.2% for Truss and 50.3% for Jade.

A hit requires the first pose to lie within 2 Å of the experimental pose by symmetry-aware heavy-atom RMSD **and** pass all 20 PoseBusters checks. We score the output before any separate relaxation. Failed runs count as misses.

### Seven CPU benchmarks

Truss recovered more poses than Jade on all seven panels. The largest gains over GNINA default came in redocking, with **47 more hits on PoseBusters v2** and **62 more on PoseX-SD**. The five cross-docking comparisons are closer. Each paired 95% interval for Truss versus GNINA default includes zero.

| Panel | Cases | Truss | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PoseX-CD human | 463 | **48.8%** | 41.3% | 43.2% | 41.5% | 27.0% | 28.9% | 27.2% |
| Astex Non-native | 1,112 | **33.6%** | 29.0% | 31.0% | 26.9% | 16.8% | 15.5% | 16.0% |
| Astex reverse | 488 | 39.1% | 33.8% | **40.8%** | 33.6% | 21.9% | 21.3% | 21.3% |
| Wierbowski | 178 | **25.3%** | 23.6% | 24.7% | 23.6% | 18.5% | 13.5% | 13.5% |
| Tide | 33 | **45.5%** | 33.3% | 36.4% | 36.4% | 33.3% | 36.4% | 30.3% |
| PoseBusters v2 | 308 | **79.9%** | 73.1% | 64.6% | 64.6% | 51.3% | 51.6% | 46.8% |
| PoseX-SD | 352 | **65.6%** | 54.5% | 48.0% | 43.2% | 38.1% | 34.4% | 34.9% |

The first five rows measure cross-docking. Every engine started with the same receptor geometry, query conformer and search box for each case. In most cross-docks a different bound ligand defined the box. In redocking the experimental ligand supplied the box center. Truss uses only the numerical box to locate the site.

[Case counts, intervals and timings](research/keystone/external/README.md) · [How we defined each pocket](research/rapids/EXTERNAL.md#what-did-each-program-know) · [Benchmark inputs and evaluator](https://github.com/slavanaprienko/docking-benchmarks/tree/headwaters-v1.0.0)

### How much time does Truss take?

Truss averaged **11.05 seconds per Headwaters test cross-dock**. In a separate comparison on the same 160 training cases and CPU, Truss took 13.09 seconds per ligand and Jade took 2.70. Choose Jade when turnaround matters more than the extra recoveries.

On PoseX-CD, mean times were 4.62 seconds for Truss, 1.79 for Jade, 39.91 for Vina and 47.47 for GNINA default. These runs used different processors and concurrent loads. Times include program startup, internal preparation, search, scoring and writing the pose. [Timing protocol](research/keystone/external/README.md#mean-wall-seconds-per-invocation)

## Install and run

Download the full package for [Linux x86-64](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-Linux-x86_64.tar.gz) or [Apple Silicon](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-Darwin-arm64.tar.gz). [Verify and unpack it](docs/installation.md#use-a-prebuilt-cpu-package), then run these commands from the package directory. For a Git checkout, [build the CPU extensions](docs/installation.md#build-truss-and-jade-from-source) first.

```sh
python3.12 -m venv .venv-jade
. .venv-jade/bin/activate
python -m pip install -r docking/rapids/requirements.txt

./bin/docking truss examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json pose.sdf
```

Open `pose.sdf` with `examples/jade/receptor.pdb` in a molecular viewer to see benzamidine in the trypsin pocket. Both CPU engines use this example. To inspect the score terms for Jade’s prediction, run [Jade with `--explain`](docs/workflows.md#jade-cpu-docking).

For your own system, supply a receptor PDB without the query ligand, one connected 3D conformer in SDF and a JSON box. For example, `[[11, -3, 9], [20, 20, 20]]` gives the center and **full side lengths** in ångströms. Choose a new output path for each run. [Input requirements](docs/command-reference.md#truss) · [Example files](examples/jade)

## What improved pose recovery?

Truss runs six searches from up to four ligand conformations and keeps up to 960 candidate poses. A fitted score ranks them, a second equation adjusts their coordinates, and a small logistic model compares competing orientations. Together these steps use [999 fitted coefficients](docking/keystone/truss.json).

**The largest gain came from scoring the same poses better.** Across the five training folds, refitting the score on the same three searches added 156 correct cross-docks on balance. It measures which parts of the ligand surface touch the receptor, how polar groups line up and how far nearby protein groups would need to move. Expanding from three searches to six added another 39 hits. [Component comparisons and failure analysis](research/keystone/LITERATURE.md)

### How we separated training from evaluation

We fitted Truss on 4,469 [Headwaters training cases](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/datasets/headwaters/README.md). During development, each of five folds held out entire protein groups and removed close chemical matches from the fitting data. We froze one model before validation and used the same archive for the test and all seven external panels.

No validation, test or evaluated external cases entered the fit. Jade had already run on the Headwaters test. Earlier engines used the historical panels during development. We excluded all 678 benchmark additions because 33 of them contributed to training.

[Split and overlap audit](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/datasets/headwaters/AUDIT.md) · [Validation and test results](research/keystone/README.md) · [Reproduce the checks](research/keystone/REPRODUCE.md) · [Frozen evaluation archive](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/truss-1.0.0.tar)

## Which engine should I use?

| What you have | Command | What it does |
|---|---|---|
| A box and one 3D query conformer | [`docking truss`](docs/workflows.md#truss-cpu-docking) | Predict one pose with six CPU searches. |
| The same inputs and a shorter time budget | [`docking jade`](docs/workflows.md#jade-cpu-docking) | Predict one pose on a CPU and inspect the scoring terms. |
| A single query in SMILES, SDF or CCD format | [`docking plumbline`](docs/workflows.md#plumbline-cpu-docking) | Generate and rank up to nine poses. Leyden can reuse a prepared receptor. |
| A ligand library or a co-crystallized reference ligand | [`docking cpu`](docs/workflows.md#trim-cpu-docking) | Run Trim with a numerical box or guide it with a reference ligand’s shape and chemistry. |
| An NVIDIA GPU and a known site | [`docking gpu`](docs/workflows.md#mooring-gpu-docking) | Run Mooring with optional reference-guided reranking. |
| A Headwaters control to reproduce | [`docking rill`, `flint` or `canopy`](research/tributary/README.md) | Compare a hand-written potential, a linear model and a tree ensemble. |

Trim can use the full structure of a different ligand bound in the pocket. On 2,229 earlier cross-docks, Trim Deep recovered 1,098 valid first poses with that reference and 857 with the same box alone. The [Plumbline and Trim comparison](docs/cpu-comparison.md) covers that separate development study. [GPU benchmarks](benchmarks/independent/README.md) describe the Mooring comparison.

## Screening and preparation

Truss and Jade rank poses of one molecule. Their scores have no binding-affinity units. To prioritize compounds, evaluate the ranking on measured actives and inactives for the target.

- [Find a pocket](docs/workflows.md#dock-without-known-ligands) or [compare receptor conformations](docs/workflows.md#compare-receptor-states).
- [Prepare a receptor and inspect contacts](docs/preparation.md) or [compare ligand chemical states](docs/preparation.md#try-alternative-ligand-states).
- [Rank a library using known binders](docs/workflows.md#rank-with-known-binders) and [check whether docking improves the ranking](docs/workflows.md#check-whether-the-native-score-adds-information).

[Installation](docs/installation.md) · [Command reference](docs/command-reference.md) · [Examples](examples/README.md) · [Model guide](docs/models.md) · [All studies](benchmarks/README.md) · [Codex](.agents/skills/docking/SKILL.md) · [Claude Code](.claude/skills/docking/SKILL.md)

## Research and support

The author of this repository only chose the direction of the research. All code was written by AI agents. This is an unmaintained research artifact. The author provides no support or maintenance.
