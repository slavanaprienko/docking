# Docking 0.22.0

**Saros** predicts a single binding pose from a receptor, a 3D query conformer and a numerical box. It runs up to 18 searches on one CPU thread. Three scoring functions vote on the ligand’s orientation, and a fitted contact potential guides small coordinate changes. The model has 3,989 fitted coefficients and uses no neural network.

## Headwaters test

On the **Headwaters test**, Saros recovered **387 of 600 cross-docks** and **297 of 385 redocks**, 26 and 11 more than Truss. The average across protein groups rose by **0.37 percentage points** in cross-docking and **6.05 points** in redocking.

| Headwaters test | Groups | Saros | Truss | Jade | Saros mean | Truss mean | Jade mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross-docking | 33 | **387/600** | 361/600 | 302/600 | **64.62%** | 64.25% | 57.26% |
| Redocking | 94 | **297/385** | 286/385 | 241/385 | **78.34%** | 72.29% | 63.76% |

A hit requires the first pose to be within 2 Å of the experimental pose by symmetry-aware heavy-atom RMSD and pass all 20 PoseBusters checks. We score the pose before any separate relaxation and count failed runs as misses. The primary measure gives every protein group equal weight. One group supplies 424 of the 600 cross-docks. [Test results, uncertainty and timing](../research/armillary/README.md#headwaters-release-test)

On validation, Saros recovered 268 of 366 cross-docks and Truss recovered 256. The average across 22 groups rose from 70.82% to 75.55%, a gain of 4.73 percentage points with a paired 95% interval of +0.58 to +10.88. We selected Saros on the five Headwaters training folds and froze one archive before validation. We used it unchanged for the registered test and the seven historical panels. Previous releases used these evaluation sets. None of their cases entered this fit.

## Comparisons with other CPU methods

Saros recovered more valid first poses than GNINA default on all seven panels. The clearest gains came in redocking. On **PoseBusters v2**, Saros recovered **262 of 308** poses and GNINA recovered **199**. On **PoseX-SD**, the counts were **242 of 352** and **169**. On each of the five cross-docking panels, the paired 95% interval for the difference in case rates included zero.

With equal weight per protein group, Saros had the highest observed recovery on six panels and tied Truss on Tide. PoseX-CD illustrates why the choice of measure matters. Truss recovered 226 cases and Saros recovered 224, while Saros led Truss by 4.4 points on the group mean (paired 95% interval −0.8 to +10.5).

The [full comparison](../research/armillary/external/README.md) covers 2,934 cases on seven panels. All methods received the same receptor geometry, starting query conformer and numerical box. We reused the archived control results. The hardware and concurrent load differed between runs.

## Why run the extra searches?

Across 3,521 training cross-docks, changing the scoring and coordinate adjustment added 80 valid first poses to the six-search Truss result. Expanding the search added 29 more. At the stricter 1 Å threshold, the extra searches accounted for 52 of 95 additional hits.

On the same 160 training cross-docks and the same CPU, Saros averaged **28.57 seconds** per ligand and Truss averaged **11.03**. These timings cover the complete command. Truss and Jade remain available for shorter runs with the same input files.

[Component comparisons](../research/armillary/README.md#what-made-the-biggest-difference) · [How Saros works](../research/armillary/METHODS.md) · [Reproduce the checks](../research/armillary/REPRODUCE.md)

## Try Saros

Download the full package for [Linux x86-64](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-Linux-x86_64.tar.gz) or [Apple Silicon](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-Darwin-arm64.tar.gz). [Check and unpack the download](installation.md#use-a-prebuilt-cpu-package), then run the following from the package directory.

```sh
python3.12 -m venv .venv-jade
. .venv-jade/bin/activate
python -m pip install -r docking/saros/requirements.txt
./bin/docking saros examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json pose.sdf
```

Open `pose.sdf` with the example receptor in a molecular viewer. [Compare Saros with Truss and Jade](../examples/README.md#saros) on the same input. If you already have the Truss environment, install the Saros requirements to add SciPy. For a source checkout, also [build the two new extensions](installation.md#build-the-box-only-cpu-engines-from-source).

## Downloads

- [CPU comparisons](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-results.html) and [panel CSV](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-panels.csv). The viewer includes the Headwaters test and the seven historical panels. The CSV contains 56 panel and method combinations.
- [Training comparisons](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-armillary.html) and [training CSV](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-armillary.csv). Both HTML files work offline.
- [Saros 1.0.0](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/saros-1.0.0.tar), [Truss 1.0.0](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/truss-1.0.0.tar) and [Jade 1.0.0](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/jade-1.0.0.tar) contain the exact inference source and coefficients used in each evaluation.
- [Source archive](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/docking-0.22.0-source.tar.gz) · [Build instructions](installation.md#build-the-box-only-cpu-engines-from-source) · [SHA256SUMS](https://github.com/slavanaprienko/docking/releases/download/v0.22.0/SHA256SUMS). Choose a full download to run Saros. The smaller `docking-native` packages contain the standalone C++ tools and example data.

The full downloads include software developed in the Richardson Lab at Duke University and by the University of California, San Francisco. [Third-party notices](../third_party/README.md)
