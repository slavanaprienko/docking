# Docking 0.20.0

**Jade** predicts a ligand pose from a receptor, a 3D starting conformer and a search box. It needs one CPU thread and no reference ligand. Two searches generate up to 288 candidate poses. Jade ranks and refines them with 679 fitted coefficients. The optional JSON report shows how each term contributed to the score.

## Headwaters test

On a held-out set of 600 cross-docks, Jade recovered **302 experimental poses** in **2.10 seconds per ligand** on average. One protein group supplied 424 cases, so we chose the average across protein groups as the primary measure before the test.

| Task | Valid first poses within 2 Å | Average across protein groups (95% CI) | Mean time |
|---|---:|---:|---:|
| Cross-docking | 302/600 (50.3%) | **57.3%** across 33 groups (44.3–69.7%) | 2.10 s |
| Redocking | 241/385 (62.6%) | **63.8%** across 94 groups (55.0–72.2%) | 1.90 s |

A hit required the same pose to pass all 20 PoseBusters checks and meet the symmetry-aware heavy-atom RMSD cutoff before any separate relaxation. Failures count as misses. Times include startup, preparation, docking and output. We ran 12 single-threaded commands concurrently on an AMD EPYC 9754.

We fitted Jade from scratch on 4,469 Headwaters training cases. We froze the model, settings and code before validation and used the same archive for the one-time test. The project managed the evaluation internally. [Protocol and audit](../research/rapids/RELEASE.md) · [Test report](../research/rapids/README.md) · [Reproduction guide](../research/rapids/REPRODUCE.md)

## Comparisons with other CPU engines

Jade recovered more valid first poses than Vina on six of seven panels and QuickVina 2 on all seven. GNINA default led Jade on all five cross-docking panels. Jade led GNINA on both redocking panels, **225 to 199** on PoseBusters v2 and **192 to 169** on PoseX-SD.

These comparisons cover 2,934 cases outside Jade’s fit. We excluded all 678 benchmark additions because 33 entered training. Earlier work on these public benchmarks influenced the design. Each engine received the same receptor geometry, query conformer and box. The archived comparison runs used different hardware and concurrency. [Full results and paired intervals](../research/rapids/EXTERNAL.md)

## Run Jade

Choose the full Linux x86-64 or Apple Silicon download, verify it with `SHA256SUMS` and [unpack the package](installation.md#use-a-prebuilt-cpu-package). From the package directory, run the trypsin example with CPython 3.12.

```sh
python3.12 -m venv .venv-jade
. .venv-jade/bin/activate
python -m pip install -r docking/rapids/requirements.txt
./bin/docking jade examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json pose.sdf --explain decision.json
```

Open `pose.sdf` with the receptor in a molecular viewer. Inspect `decision.json` for the score breakdown and refinement distance. [Use your own inputs](command-reference.md#jade) · [Build Jade from source](installation.md#build-jade-from-source)

## What to download

- The two full packages include the compiled Jade module, fitted weights, source, examples and native tools. Keep Jade in its own environment because [Trim and Plumbline](installation.md#install-the-python-tools) use a different RDKit version.
- `docking-0.20.0-jade.html` opens offline in a browser. The companion CSV covers six CPU configurations on each of seven panels.
- `jade-1.0.0.tar` contains the exact inference source and coefficients used for validation and testing. Jade’s model version is separate from the Docking release number.
- `docking-0.20.0-source.tar.gz` contains the full source. The smaller `docking-native` archives contain only the standalone C++ tools and their example data.

The full downloads include software developed in the Richardson Lab at Duke University and by the University of California, San Francisco. [Third-party notices](../third_party/README.md)
