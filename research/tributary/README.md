# Tributary

Three CPU docking engines predict a ligand’s binding pose in a known protein pocket. **Rill** uses a hand-written potential. **Flint** adds a linear ranker and a coordinate correction with 934 fitted coefficients in all. **Canopy** combines Flint’s ranker with 256 decision trees and applies the same correction. All three search the same poses.

We rebuilt the search and fit the models from scratch on [Headwaters 1.0.0](https://github.com/slavanaprienko/docking-benchmarks/tree/headwaters-v1.0.0). This study uses no previous engine’s weights, pose predictions, or training caches. It has no reference-ligand mode. We stopped these three models at validation. [Jade](../rapids/README.md) builds on their search and is the only model we evaluated on the release test.

## Headwaters validation

**Flint recovered 201 of 366 cross-docks**, 34 more than Rill. Each protein group gets one vote in the primary comparison. By that measure Flint went from Rill’s 39.3% to 50.8%. It improved on 12 groups, tied on seven and lost on three. Dropping any single group leaves an advantage between 9.6 and 13.6 percentage points.

**Canopy had the highest group average, 55.8%.** The trees helped some small groups but cost 11 hits overall compared with Flint. Of their 41 disagreements, Canopy won 15 and Flint won 26. Leaving out a single group can reduce Canopy’s lead to half a point. The interval on the paired difference includes zero. These data give us little reason to prefer the extra complexity for a small CPU engine.

The first pose has to match the experimental ligand within 2 Å by symmetry-aware heavy-atom RMSD in the receptor frame **and** pass all 20 PoseBusters checks. We measured the engine output directly. A missing or unusable pose counts as a miss. The judge scored all 1,821 submissions, one prediction per engine on each of 607 validation cases.

| Headwaters cross-docking · 366 cases | Mean over 22 groups | Valid ≤2 Å | Valid ≤1 Å | Within 2 Å | All checks passed | Median s | Mean s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Canopy | 55.8% (40.8% to 70.4%) | 190 (51.9%) | 77 | 199 | 349 | 0.67 | 0.66 |
| Flint | 50.8% (35.3% to 65.8%) | 201 (54.9%) | 81 | 205 | 352 | 0.66 | 0.64 |
| Rill | 39.3% (25.0% to 54.2%) | 167 (45.6%) | 64 | 168 | 357 | 0.62 | 0.61 |

| Headwaters redocking · 241 cases | Mean over 41 groups | Valid ≤2 Å | Valid ≤1 Å | Within 2 Å | All checks passed | Median s | Mean s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Canopy | 61.5% (50.6% to 72.0%) | 155 (64.3%) | 80 | 159 | 230 | 0.67 | 0.67 |
| Flint | 61.2% (50.1% to 71.8%) | 150 (62.2%) | 79 | 154 | 228 | 0.67 | 0.65 |
| Rill | 43.4% (31.7% to 55.1%) | 125 (51.9%) | 61 | 127 | 237 | 0.62 | 0.62 |

| Change in method | Cross-docking wins | Losses | Difference in group means, points | Redocking difference, points |
|---|---:|---:|---:|---:|
| Rill → Flint | 54 | 20 | +11.4 (+2.5 to +20.5) | +17.8 (+6.9 to +29.0) |
| Rill → Canopy | 50 | 27 | +16.4 (+5.5 to +29.3) | +18.1 (+7.5 to +28.7) |
| Flint → Canopy | 15 | 26 | +5.0 (−4.0 to +16.9) | +0.4 (−2.8 to +3.4) |

**Reading the tables.** The first percentage is the mean of the individual protein groups’ valid 2 Å success rates. The percentage beside the hit count gives each case equal weight. “Within 2 Å” uses distance alone. “All checks passed” counts plausible poses at any distance. The 1 Å column requires both distance and validity. For example, 205 of Flint’s cross-docks were within 2 Å and four of those failed the protein distance check.

The intervals are 95% bootstrap intervals from 10,000 draws of whole protein groups with seed 17. Each paired draw uses the same groups for both methods. A win means that the second method succeeded where the first missed. There are only 22 cross-docking groups. Selection on this validation set can affect subsequent estimates.

**Timing.** The Headwaters worker launched up to 12 simultaneous single-threaded commands on 16 AMD EPYC 9655P vCPUs. Time includes process startup, model loading, receptor and ligand preparation, search, ranking, correction where applicable, and writing the SDF. It excludes extracting the three inputs and scoring. The commands ran in sequence by engine. Small timing differences may reflect machine load. Earlier releases used other data and hardware.

[Aggregate results](evidence/validation.json) · [Paired counts for each group](evidence/validation-groups.csv) · [Frozen commands and file hashes](evidence/freeze.json) · [Inference log](evidence/inference.txt) · [Training, validation and release criteria](PROGRESSION.md)

## Dock a molecule

Start in the docking repository. Use Python 3.12 with development headers and a C++17 compiler. Inference needs RDKit and NumPy. The build also uses pybind11. These commands install the same versions used in the Linux study, including Pillow for RDKit.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4 rdkit==2024.9.6 pybind11==2.13.6 pillow==11.3.0
python -m docking.tributary.build
```

Use a receptor PDB with the query ligand removed. Provide one connected 3D conformer as an SDF. A box is a JSON array of two vectors. The first is the center in the PDB coordinate frame. The second gives the **full side lengths** along x, y, and z, in Å. Replace the example values with your own site coordinates.

```sh
printf '%s\n' '[[14.1, -3.0, 26.5], [20, 22, 20]]' > box.json
bin/docking rill   protein.pdb query.sdf box.json rill.sdf
bin/docking flint  protein.pdb query.sdf box.json flint.sdf
bin/docking canopy protein.pdb query.sdf box.json canopy.sdf
```

For a worked example with an authorized Headwaters development kit, set `KIT` to its path. The reader extracts the first training input without the label. Choose new output paths for each run.

```sh
python -B "$KIT/reader.py" "$KIT/training.zip" --out example
bin/docking flint --poses 3 --explain choice.json \
    example/protein.pdb example/query.sdf example/box.json first-three.sdf
```

The SDF contains heavy atoms in the receptor frame. The first record is the prediction used for evaluation. The command returns up to the requested number of distinct modes. Asking for more poses leaves the first record unchanged. `choice.json` includes the model fingerprint, search effort, initial energy rank, strain, movement, and each nonzero contribution to the winning pose’s linear score. Canopy combines the standardized linear and tree scores. Use these scores to compare poses within a single run. They do not estimate affinity or rank compounds.

### Python

The API accepts bytes for all three inputs. Reuse the model in memory across independent calls. Each call starts a new search with seed 17. Set BLAS and OpenMP thread limits before importing NumPy if you need single-thread operation in an existing process.

```python
from pathlib import Path
from docking.tributary.engine import Engine

engine = Engine("flint")
case = Path("example")
prediction = engine.predict(
    (case / "protein.pdb").read_bytes(),
    (case / "query.sdf").read_bytes(),
    (case / "box.json").read_bytes(),
    count=3,
)
print(prediction.decision["poses"][0])
with Path("python-poses.sdf").open("x") as out:
    out.write(prediction.sdf)
```

## What information is available?

In **cross-docking**, a different co-crystallized molecule defines the pocket in the receptor. For the new PDB cases, Headwaters uses the midpoint of that molecule’s coordinate extrema and adds 8 Å to its spans, with a minimum side length of 20 Å. The engine gets only the resulting box. The query’s measured pose plays no role in the box. The 33 historical training additions keep their registered boxes.

In **redocking**, the receptor comes from the query’s own complex and its experimental ligand defines the box. That supplies information about the query’s location and binds the task to the cognate receptor conformation. We keep this control separate throughout.

The input parser accepts a connected query with 3 to 160 heavy atoms and boxes up to 60 Å per side. These input limits extend beyond the range evaluated here. Prepare charge states and a suitable ring conformation before docking. The method keeps the receptor rigid, ignores explicit water and hydrogen atoms, and uses approximate charge classes. See [the methods](METHODS.md) for the physical terms, types, and limits.

## What we checked

* **Training boundaries.** The trainer authenticates the release allowlist and training files before loading the data reader. The five folds keep protein groups intact and omit ligand conflicts from each fit. All 4,469 training cases appear on the check side once. Candidate generation takes only the three inputs. A later pass computes the pose targets.
* **Model selection.** The [study plan](STUDY.md) predates sampling. The [training record](SELECTION.md) includes stronger and weaker designs, the larger search, component fits, and a label-permutation control. We refit the chosen designs on training data only.
* **Reproduction.** Separate builds on AMD EPYC 7713 and 9655P processors reproduced every standard and adaptive pose pool, feature array, and distance list. The tree files matched byte for byte. The largest coefficient differences were about 1.55 × 10⁻⁷ for Flint and 8 × 10⁻¹⁵ for Eddy. Replaying both fits on the standard training pools gave the same winning pose and serialized molecular coordinates in all 4,469 cases for both rankers. Scores can differ in the last digits. [Rebuild comparison](evidence/replication.json) · [Prediction comparison](evidence/parity.json)
* **Isolation.** The training machines received no validation inputs or keys. The inference machine received only a frozen runtime and the input kit. A fresh, restricted process handled each case. We sealed the three submissions before transferring the validation key to a separate judge. A single operator controls these roles here. This separation does not provide independent third-party custody.

## Verify the study

From the repository root, the first command uses only the Python standard library. It checks the model lineage, runtime fingerprints, validation counts, and paired intervals from the published group counts. It cannot check a molecular prediction against its experimental target. The second command runs the tests for this study after building the native extension. Install [the training dependencies](requirements.txt) before running the tests. The last command renders the tables from the verified record.

```sh
python3 -BS -m research.tributary.verify
python -B -m unittest discover -s tests -p 'test_tributary*.py'
python3 -BS -m research.tributary.tables
```

[Rebuild the models and repeat validation](REPRODUCE.md) · [Study plan](STUDY.md) · [Algorithm and fitted terms](METHODS.md) · [Training decisions](SELECTION.md)
