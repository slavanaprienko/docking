# Docking

Docking predicts how a small molecule binds in a known protein pocket. Give **[Saros](research/armillary/README.md)** a protein structure, one 3D conformer of the query ligand and a search box. It returns one pose on a single CPU thread. It needs no reference ligand and uses no neural network.

[Install 0.22.0](#install-and-run) · [Choose an engine](#which-engine-should-i-use) · [Explore results offline](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-results.html) · [Benchmark CSV](research/armillary/external/panels.csv) · [Release notes](docs/release-notes.md)

## How often did the first pose match the experiment?

On the **Headwaters test**, Saros recovered **387 of 600 cross-docks** and **297 of 385 redocks**, 26 and 11 more than Truss. The average across protein groups rose by **0.37 percentage points** in cross-docking and **6.05 points** in redocking.

| Headwaters test | Groups | Saros | Truss | Jade | Saros mean | Truss mean | Jade mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross-docking | 33 | **387/600** | 361/600 | 302/600 | **64.62%** | 64.25% | 57.26% |
| Redocking | 94 | **297/385** | 286/385 | 241/385 | **78.34%** | 72.29% | 63.76% |

One protein group contributes 424 of the 600 cross-docks. Counting every case equally gives Saros a 4.33-point lead over Truss. Our primary measure, the **group mean**, gives each of the 33 groups equal weight. By that measure the two engines finished close together. [Test results and 95% intervals](research/armillary/README.md#headwaters-release-test)

In **Headwaters cross-docking**, a different ligand co-crystallized with the protein defines the search box. The engine sees only the box as site information. The experimental query pose plays no part in setting it. **Redocking** uses the protein structure solved with the query ligand and derives the box from that ligand.

We count a hit when the first pose is within 2 Å of the experimental pose by symmetry-aware heavy-atom RMSD and passes all 20 PoseBusters checks. We evaluate the output before any separate relaxation. Failures count as misses.

### Eight CPU methods on seven benchmarks

Saros recovered more valid first poses than GNINA default on all seven panels. The clearest gains came in redocking. On **PoseBusters v2**, Saros recovered **262 of 308** poses and GNINA recovered **199**. On **PoseX-SD**, the counts were **242 of 352** and **169**. On each of the five cross-docking panels, the paired 95% interval for the difference in case rates included zero.

| Panel | Cases | Saros | Truss | Jade | GNINA default | GNINA fast | smina | AutoDock Vina | QuickVina 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PoseX-CD human | 463 | 48.4% | **48.8%** | 41.3% | 43.2% | 41.5% | 27.0% | 28.9% | 27.2% |
| Astex Non-native | 1,112 | **35.9%** | 33.6% | 29.0% | 31.0% | 26.9% | 16.8% | 15.5% | 16.0% |
| Astex reverse | 488 | **41.6%** | 39.1% | 33.8% | 40.8% | 33.6% | 21.9% | 21.3% | 21.3% |
| Wierbowski | 178 | **27.5%** | 25.3% | 23.6% | 24.7% | 23.6% | 18.5% | 13.5% | 13.5% |
| Tide | 33 | **45.5%** | **45.5%** | 33.3% | 36.4% | 36.4% | 33.3% | 36.4% | 30.3% |
| PoseBusters v2 | 308 | **85.1%** | 79.9% | 73.1% | 64.6% | 64.6% | 51.3% | 51.6% | 46.8% |
| PoseX-SD | 352 | **68.8%** | 65.6% | 54.5% | 48.0% | 43.2% | 38.1% | 34.4% | 34.9% |

The first five panels measure cross-docking and the last two measure redocking. Saros led in five rows and tied Truss on Tide. Truss recovered two more poses on PoseX-CD human. For each case, every engine started with the same receptor geometry, query conformer and numerical box. In most cross-docks, a different bound ligand defined the box. In redocking, the center came from the experimental query position.

[Counts, paired intervals and timing](research/armillary/external/README.md) · [How we defined each pocket](research/armillary/external/README.md#where-did-the-box-come-from) · [Benchmark inputs and evaluator](https://github.com/slavanaprienko/docking-benchmarks/tree/headwaters-v1.0.0)

### How long does a prediction take?

On the same CPU and 160 training cross-docks, **Saros averaged 28.57 seconds per ligand and Truss averaged 11.03**. These times include startup, conformer generation, search, scoring and writing the pose. [Matched timing study](research/armillary/README.md#how-much-extra-cpu-time-did-saros-use)

Saros averaged 30.07 seconds per Headwaters test cross-dock. On PoseX-CD, the means were 20.59 seconds for Saros, 4.62 for Truss, 1.79 for Jade, 39.91 for Vina and 47.47 for GNINA default. Those runs used different processors and concurrent loads. [Timing by panel](research/armillary/external/README.md#mean-wall-seconds-per-invocation)

## Install and run

Download the full package for [Linux x86-64](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-Linux-x86_64.tar.gz) or [Apple Silicon](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-Darwin-arm64.tar.gz). [Verify and unpack it](docs/installation.md#use-a-prebuilt-cpu-package), then run these commands from the package directory. If you cloned the repository, [build the CPU extensions](docs/installation.md#build-the-box-only-cpu-engines-from-source) first.

```sh
python3.12 -m venv .venv-jade
. .venv-jade/bin/activate
python -m pip install -r docking/saros/requirements.txt

./bin/docking saros examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json pose.sdf
```

Open `pose.sdf` and `examples/jade/receptor.pdb` together in a molecular viewer to see benzamidine in the trypsin pocket. [Run the same example with Truss or Jade](examples/README.md#saros) to compare their predictions.

For your own system, supply a receptor PDB with bound ligands removed, one connected 3D ligand in SDF and a JSON box. For example, `[[11, -3, 9], [20, 20, 20]]` defines a 20 Å cube centered at (11, −3, 9). Use a new output path for each run. [Input requirements](docs/command-reference.md#shared-inputs-for-saros-truss-and-jade)

## What changed in Saros?

Two early scoring methods recovered almost the same number of cross-docks from the same searches, 2,206 and 2,204. On **362 of 3,521 training cases**, only one chose a correct pose. We built Saros to use this disagreement when choosing the first pose.

Saros runs up to 18 searches from different starting conformations and random seeds. Three scoring functions vote on up to five orientations. They consider how atoms make contact, how the pose responds to small movements and which other searches found similar poses. Saros then adjusts the winning pose. The full model has [3,989 fitted coefficients](research/armillary/METHODS.md#what-counts-as-a-fitted-value).

Across five training folds, Saros recovered **109 more valid cross-docks than Truss**. Scoring and adjusting poses from the same six searches accounted for 80. Additional searches contributed another 29. The extra searches mattered more when we weighted groups equally. They added 2.74 points to the group mean after the scoring changes added 2.22. At 1 Å, they accounted for 52 of the 95 extra hits.

[Component comparisons](research/armillary/README.md#what-made-the-biggest-difference) · [Explore the training results offline](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-armillary.html) · [Training CSV](research/armillary/evidence/study.csv)

### How we separated training from evaluation

We developed Saros on 4,469 [Headwaters training cases](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/datasets/headwaters/README.md). Each fold held out entire protein groups and removed close chemical matches from the fitting data. We chose one model, froze the code and coefficients, and ran validation once. It passed the [release criteria](research/armillary/RELEASE.md). The same archive produced the test and benchmark predictions.

No validation, test or evaluated benchmark case entered the fit. Truss and Jade had already run on the Headwaters test. Earlier engines used the seven historical panels during development. We excluded the 678 benchmark additions because 33 contributed to training.

[Split audit](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/datasets/headwaters/AUDIT.md) · [Reproduce the checks](research/armillary/REPRODUCE.md) · [Frozen Saros archive](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/saros-1.0.0.tar)

## Which engine should I use?

| What you need | Command | What it does |
|---|---|---|
| A thorough search in a known box | [`docking saros`](docs/workflows.md#saros-cpu-docking) | Compare alternative conformers and select one pose by a three-way vote. |
| A shorter search with the same inputs | [`docking truss`](docs/workflows.md#truss-cpu-docking) | Predict one pose with six searches and 999 fitted coefficients. |
| A fast pose and a score breakdown | [`docking jade`](docs/workflows.md#jade-cpu-docking) | Predict one pose and inspect the scoring terms with `--explain`. |
| A single query in SMILES, SDF or CCD format | [`docking plumbline`](docs/workflows.md#plumbline-cpu-docking) | Generate and rank up to nine poses. Leyden can reuse a prepared receptor. |
| A ligand library or a co-crystallized reference ligand | [`docking cpu`](docs/workflows.md#trim-cpu-docking) | Run Trim with a numerical box or guide it with a reference ligand’s shape and chemistry. |
| An NVIDIA GPU and a known site | [`docking gpu`](docs/workflows.md#mooring-gpu-docking) | Run Mooring with optional reference-guided reranking. |
| A Headwaters control to reproduce | [`docking rill`, `flint` or `canopy`](research/tributary/README.md) | Compare a hand-written potential, a linear model and a tree ensemble. |

Trim can use the full structure of a different ligand bound in the pocket. On 2,229 earlier cross-docks, Trim Deep recovered 1,098 valid first poses with that reference and 857 with the same box alone. The [Plumbline and Trim comparison](docs/cpu-comparison.md) covers that separate development study. [GPU benchmarks](benchmarks/independent/README.md) describe the Mooring comparison.

## Screening and preparation

Saros, Truss and Jade rank poses of one molecule. Their scores have no binding-affinity units. To prioritize compounds, evaluate the ranking on measured actives and inactives for the target.

- [Find a pocket](docs/workflows.md#dock-without-known-ligands) or [compare receptor conformations](docs/workflows.md#compare-receptor-states).
- [Prepare a receptor and inspect contacts](docs/preparation.md) or [compare ligand chemical states](docs/preparation.md#try-alternative-ligand-states).
- [Rank a library using known binders](docs/workflows.md#rank-with-known-binders) and [check whether docking improves the ranking](docs/workflows.md#check-whether-the-native-score-adds-information).

[Installation](docs/installation.md) · [Command reference](docs/command-reference.md) · [Examples](examples/README.md) · [Model guide](docs/models.md) · [All studies](benchmarks/README.md) · [Codex](.agents/skills/docking/SKILL.md) · [Claude Code](.claude/skills/docking/SKILL.md)

## Research and support

The author of this repository only chose the direction of the research. All code was written by AI agents. This is an unmaintained research artifact. The author provides no support or maintenance.
