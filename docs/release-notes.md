# Docking 0.21.0

**Truss recovered 361 of 600 Headwaters test cross-docks, 59 more than Jade.** It takes a receptor PDB, a 3D query conformer and a numerical search box. Six searches and 999 fitted coefficients produce one pose on a single CPU thread. Truss uses no neural networks or reference ligand.

| Headwaters test | Truss | Jade | Truss mean across protein groups (95% interval) | Jade group mean |
|---|---:|---:|---:|---:|
| Cross-docking | **361/600** | 302/600 | **64.25%** (51.40–76.32%) | 57.26% |
| Redocking | **286/385** | 241/385 | **72.29%** (64.43–79.92%) | 63.76% |

The first pose must be within 2 Å by symmetry-aware heavy-atom RMSD and pass all 20 PoseBusters checks before separate relaxation. Failures count as misses. Each of the 33 cross-docking protein groups contributes equally to the primary measure. One group accounts for 424 cases.

The largest gain came from ranking the same poses more accurately. Truss measures the ligand surface in contact with the receptor, the geometry of polar contacts and the cost of moving nearby protein groups. It also searches more starting conformations. In a separate comparison on the same CPU and 160 training cases, **Truss averaged 13.09 seconds per ligand and Jade averaged 2.70**. Both engines ship in this release.

[Where the gains came from](../research/keystone/LITERATURE.md) · [Model and timing details](../research/keystone/README.md) · [Reproduce the checks](../research/keystone/REPRODUCE.md)

## Seven CPU benchmarks

Truss led by case count on six panels. GNINA default led on Astex reverse. On the five cross-docking panels, each paired 95% interval for the difference between Truss and GNINA default included zero. The clearest gains came in redocking.

| Redocking panel | Truss | GNINA default | Difference in percentage points (paired 95% interval) |
|---|---:|---:|---:|
| PoseBusters v2 | 246/308 | 199/308 | +15.3 (+9.5 to +21.0) |
| PoseX-SD | 231/352 | 169/352 | +17.6 (+11.9 to +23.7) |

We froze Truss before validation and used the same archive for the Headwaters test and the seven historical panels. These cases stayed out of the fit. Jade had run on the same test, and earlier projects used the historical panels. The [full comparison](../research/keystone/external/README.md) includes every CPU method, the pocket definitions and timings on each processor.

## Try Truss

Download the full package for [Linux x86-64](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-Linux-x86_64.tar.gz) or [Apple Silicon](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-Darwin-arm64.tar.gz). [Check the download and unpack it](installation.md#use-a-prebuilt-cpu-package), then run these commands from the package directory.

```sh
python3.12 -m venv .venv-jade
. .venv-jade/bin/activate
python -m pip install -r docking/rapids/requirements.txt
./bin/docking truss examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json pose.sdf
```

Open `pose.sdf` with the example receptor in a molecular viewer. For a faster prediction with a score breakdown, [use Jade](workflows.md#jade-cpu-docking) in the same environment.

## Downloads

- [Explore the results offline](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-truss.html) or [download the CSV](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-truss.csv) covering seven CPU methods on seven panels.
- [Truss 1.0.0](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/truss-1.0.0.tar) and [Jade 1.0.0](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/jade-1.0.0.tar) contain the exact inference source and coefficients used for evaluation.
- [Source archive](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/docking-0.21.0-source.tar.gz) · [Build instructions](installation.md#build-truss-and-jade-from-source) · [SHA256SUMS](https://github.com/slavanaprienko/docking/releases/download/v0.21.0/SHA256SUMS). The smaller `docking-native` downloads contain only the standalone C++ tools and example data.

The full downloads include software developed in the Richardson Lab at Duke University and by the University of California, San Francisco. [Third-party notices](../third_party/README.md)
