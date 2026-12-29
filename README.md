# Docking

Docking predicts how a small molecule fits into a known protein binding site. **[Jade](research/rapids/README.md)**, the new CPU engine in [0.20.0](https://github.com/slavanaprienko/docking/releases/tag/v0.20.0), uses 679 fitted coefficients and no neural networks. Give it a receptor, a starting ligand conformer and a search box. It returns one pose and can show how each term contributed to the score.

[Download](#install-and-run) · [Choose an engine](#which-engine-should-i-use) · [Interactive results](https://github.com/slavanaprienko/docking/releases/download/v0.20.0/docking-0.20.0-jade.html) · [Results CSV](https://github.com/slavanaprienko/docking/releases/download/v0.20.0/docking-0.20.0-jade.csv) · [Release notes](docs/release-notes.md)

**Current research.** [Truss](research/keystone/README.md) recovered 361 of 600 Headwaters test cross-docks, compared with 302 for Jade. It took about five times as long in a separate same-CPU comparison. The [scoring study](research/keystone/LITERATURE.md) explains what changed and where both engines still miss. Truss is available in the source tree. The 0.20.0 packages contain Jade.

## How often did Jade recover the experimental pose?

On the **held-out Headwaters test**, Jade recovered **302 of 600 cross-docks (50.3%)** in an average of **2.10 seconds per ligand** on one CPU thread. One protein group contributed 424 cases. To keep that group from dominating the result, we chose the average recovery across the 33 protein groups as our primary measure. Jade scored **57.3%** by that measure (95% interval 44.3–69.7%).

A hit requires the first pose to fall within 2 Å of the experimental pose by symmetry-aware heavy-atom RMSD and pass all 20 PoseBusters checks. We scored each engine’s first output before any separate relaxation. Failed runs count as misses.

### Seven external CPU benchmarks

Jade recovered more poses than AutoDock Vina on six panels and QuickVina 2 on all seven. GNINA default led on the five **cross-docking** panels, where the receptor comes from a different structure. Jade led on both **redocking** panels, where the receptor was solved with the query ligand. On PoseBusters v2, Jade recovered 225 of 308 poses against GNINA’s 199, a gain of 8.4 percentage points (paired 95% interval +2.6 to +14.3).

| Panel | Cases | Jade | GNINA default | Vina | QuickVina 2 | Jade mean s |
|---|---:|---:|---:|---:|---:|---:|
| PoseX-CD human | 463 | 41.3% | **43.2%** | 28.9% | 27.2% | 1.79 |
| Astex Non-native | 1,112 | 29.0% | **31.0%** | 15.5% | 16.0% | 1.83 |
| Astex reverse | 488 | 33.8% | **40.8%** | 21.3% | 21.3% | 1.88 |
| Wierbowski | 178 | 23.6% | **24.7%** | 13.5% | 13.5% | 1.86 |
| Tide | 33 | 33.3% | **36.4%** | **36.4%** | 30.3% | 1.81 |
| PoseBusters v2 | 308 | **73.1%** | 64.6% | 51.6% | 46.8% | 1.89 |
| PoseX-SD | 352 | **54.5%** | 48.0% | 34.4% | 34.9% | 1.71 |

For each case, all engines received the same receptor, query conformer and search box. In most cross-docks a different bound ligand defined the box. The redocking controls used the experimental ligand’s center. Jade used only the box to locate the pocket. [How we defined each pocket](research/rapids/EXTERNAL.md#what-did-each-program-know)

On PoseX-CD, Jade averaged **1.79 seconds** per command, Vina **39.91** and GNINA **47.47**. Times include startup, internal preparation, search, scoring and writing the pose. The hardware and load differed. We ran 12 single-threaded commands at a time for Jade on an AMD EPYC 9754 and 32 for the other engines on an EPYC 9575F. [All six CPU configurations, paired intervals and timings](research/rapids/EXTERNAL.md) · [Benchmark inputs and evaluator](https://github.com/slavanaprienko/docking-benchmarks/tree/headwaters-v1.0.0)

## Install and run

Download the full package for [Linux x86-64](https://github.com/slavanaprienko/docking/releases/download/v0.20.0/docking-0.20.0-Linux-x86_64.tar.gz) or [Apple Silicon](https://github.com/slavanaprienko/docking/releases/download/v0.20.0/docking-0.20.0-Darwin-arm64.tar.gz). [Verify and unpack it](docs/installation.md#use-a-prebuilt-cpu-package), then run these commands from the package directory with CPython 3.12. For a Git checkout, [compile Jade’s search module first](docs/installation.md#build-jade-from-source).

```sh
python3.12 -m venv .venv-jade
. .venv-jade/bin/activate
python -m pip install -r docking/rapids/requirements.txt

./bin/docking jade examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json pose.sdf --explain decision.json
```

Open `pose.sdf` alongside `examples/jade/receptor.pdb` to see benzamidine in the trypsin pocket. The starting conformer was generated from SMILES. `decision.json` records the number of candidates, the selected pose’s score terms and how far the ligand moved during refinement.

For your own system, supply a receptor PDB without the query ligand, one connected 3D conformer in SDF and a JSON box. For example, `[[11, -3, 9], [20, 20, 20]]` specifies the center and the **full side lengths** in ångströms. Use new output paths for each run. [Input and output details](docs/command-reference.md#jade) · [Example files](examples/jade)

## How Jade chooses a pose

Two searches place the ligand, rotate its flexible bonds and minimize an approximate interaction energy in the rigid receptor. Jade keeps up to 288 candidates. A linear score ranks them by contacts, hydrogen-bond geometry, packing and ligand strain. Among the top 48, nearby poses can support the same binding orientation. Jade averages those poses, then adjusts the ligand while limiting clashes.

The two fitted equations use **679 coefficients** in total, 373 for ranking and 306 for refinement. Jade uses no neural networks or pretrained docking weights. The [equations and search settings](research/rapids/METHODS.md) and [all fitted coefficients](docking/rapids/jade.json) are available for inspection.

### Training, validation and the one-time test

We fitted Jade from scratch on 4,469 [Headwaters training cases](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/datasets/headwaters/README.md). We compared designs in five folds, keeping protein groups together and excluding close chemical matches from the fitting side of each fold. Across the training folds, the group average rose from 47.2% with a simple linear ranker to 56.8% with Jade. [What improved recovery](research/rapids/TRAINING.md)

We froze Jade before running it on the validation set. It recovered 31 more cross-docks than Canopy, a gain of 6.6 percentage points averaged across protein groups (paired 95% interval +2.8 to +11.1). Only Jade ran on the release test. We used the same frozen archive for both runs.

| Headwaters cross-docking · 366 cases | Mean over 22 groups | Valid ≤2 Å | Valid ≤1 Å | Mean s |
|---|---:|---:|---:|---:|
| Jade | 62.3% | 221 (60.4%) | 94 | 1.24 |
| Canopy | 55.8% | 190 (51.9%) | 77 | 0.66 |
| Flint | 50.8% | 201 (54.9%) | 81 | 0.64 |
| Rill | 39.3% | 167 (45.6%) | 64 | 0.61 |

None of the 2,934 cases in the seven external panels entered training. We trained on 33 cases from a separate collection of 678 benchmark additions and excluded that entire collection from these comparisons. Earlier benchmark experience and aggregate validation scores for the three controls informed our design. We managed the held-out evaluation internally.

[Split and overlap audit](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/datasets/headwaters/AUDIT.md) · [Full Headwaters results](research/rapids/README.md) · [Reproduce the study](research/rapids/REPRODUCE.md) · [Frozen evaluation archive](https://github.com/slavanaprienko/docking/releases/download/v0.20.0/jade-1.0.0.tar)

## Which engine should I use?

| What you have | Command | What it does |
|---|---|---|
| A box and a 3D query conformer | [`docking jade`](docs/workflows.md#jade-cpu-docking) | Predict one pose on a CPU and inspect the scoring terms. |
| A single query in SMILES, SDF or CCD format | [`docking plumbline`](docs/workflows.md#plumbline-cpu-docking) | Generate and rank up to nine poses. Leyden can reuse a prepared receptor. |
| A ligand library or a co-crystallized reference ligand | [`docking cpu`](docs/workflows.md#trim-cpu-docking) | Run Trim with a numerical box or guide it with a reference ligand’s shape and chemistry. |
| An NVIDIA GPU and a known site | [`docking gpu`](docs/workflows.md#mooring-gpu-docking) | Run Mooring with optional reference-guided reranking. |
| A Headwaters control to reproduce | [`docking rill`, `flint` or `canopy`](research/tributary/README.md) | Compare a hand-written potential, a linear model and a tree ensemble. |

Trim can use the full structure of a different ligand bound in the pocket. On 2,229 earlier cross-docks, Trim Deep recovered 1,098 valid first poses with that reference and 857 with the same box alone. The [Plumbline and Trim comparison](docs/cpu-comparison.md) covers that separate development study. [GPU benchmarks](benchmarks/independent/README.md) describe the Mooring comparison.

## Screening and preparation

Jade scores alternative poses of one molecule. Its score has no binding-affinity units. To prioritize compounds, evaluate the ranking on measured actives and inactives for the target.

- [Find a pocket](docs/workflows.md#dock-without-known-ligands) or [compare receptor conformations](docs/workflows.md#compare-receptor-states).
- [Prepare a receptor and inspect contacts](docs/preparation.md) or [compare ligand chemical states](docs/preparation.md#try-alternative-ligand-states).
- [Rank a library using known binders](docs/workflows.md#rank-with-known-binders) and [check whether docking improves the ranking](docs/workflows.md#check-whether-the-native-score-adds-information).

[Installation](docs/installation.md) · [Command reference](docs/command-reference.md) · [Examples](examples/README.md) · [Model guide](docs/models.md) · [All studies](benchmarks/README.md) · [Codex](.agents/skills/docking/SKILL.md) · [Claude Code](.claude/skills/docking/SKILL.md)

## Research and support

The author of this repository only chose the direction of the research. All code was written by AI agents. This is an unmaintained research artifact. The author provides no support or maintenance.
