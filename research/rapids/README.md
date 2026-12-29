# Jade

Jade predicts a single ligand pose from a receptor PDB, a starting conformer and a box around a known binding site. Two searches generate up to 288 poses. A linear score picks a likely region, and a second linear model adjusts the ligand within that region. The entire engine uses **679 fitted coefficients** and runs on one CPU thread. It requires no reference ligand, neural network or external docking engine.

## Headwaters release test

Jade recovered **302 of 600 cross-docks** with a physically valid first pose within 2 Å. Its mean over 33 protein groups was **57.3%**. One group supplied 424 cases, which explains why we report both the group average and the fraction of successful cases. The wide interval around the group mean reflects how much recovery varied among proteins.

| Task | Groups | Mean over groups (95% CI) | Valid ≤2 Å | Case rate (95% CI) | Valid ≤1 Å | Mean s |
|---|---:|---:|---:|---:|---:|---:|
| Cross-docking | 33 | 57.3% (44.3% to 69.7%) | 302/600 | 50.3% (45.2% to 74.5%) | 145 | 2.10 |
| Redocking | 94 | 63.8% (55.0% to 72.2%) | 241/385 | 62.6% (56.8% to 71.1%) | 136 | 1.90 |

The first pose must satisfy both the symmetry-aware heavy-atom RMSD cutoff and all 20 physical checks. There is no separate relaxation. Redocking uses the receptor solved with the query. Cross-docking uses a structure solved with a different ligand.

We fixed the [model, source and settings](evidence/freeze.json) before validation. The [release decision](RELEASE.md) preceded the [one-time issue](evidence/release/issue.json) of the test inputs. The test archive was identical to the validation archive. A fresh CPU worker ran all 985 cases. The custodian sealed the returned files before a separate judge used the key. The project managed both roles. The judge scored all cases and reported three [force-field typing warnings](evidence/release/scoring.txt). Only aggregate test results leave the judge.

Mean time includes process startup, preparation, both searches, pose selection, refinement and writing the SDF. It excludes the judge. The test host used an AMD EPYC 9754 with 12 concurrent calls. A CPU inventory command expected a newer cgroup interface. We read the same information from cgroup v1 before starting the runner and verified both compiled digests. [Execution log](evidence/release/inference.txt) · [Official results and timing](evidence/release/report.json)

## How does Jade compare with other CPU engines?

On [seven historical benchmarks](EXTERNAL.md), Jade recovered more valid first poses than AutoDock Vina on six panels and QuickVina 2 on all seven. It led GNINA default on both redocking controls, **225 to 199** on PoseBusters v2 and **192 to 169** on PoseX-SD. GNINA default led by case count on all five cross-docking panels. The largest gap was on Astex reverse, where Jade recovered 165 of 488 cases against GNINA’s 199.

Mean times on the shared timed cases ranged from 1.71 to 1.89 seconds per Jade command. The archived controls ran on a different CPU with more concurrent jobs. [Paired differences and uncertainty](EXTERNAL.md#which-cases-did-the-engines-recover) · [All timings](EXTERNAL.md#seconds-per-command) · [Make an offline comparison chart](REPRODUCE.md#explore-the-results)

## Dock a molecule

The [full downloads](../../docs/installation.md#install-the-box-only-cpu-engines) include the compiled search module. For a source build on macOS, use the [portable requirements](../../docs/installation.md#build-the-box-only-cpu-engines-from-source). For the exact Linux x86-64 study dependencies, use Python 3.12 and a C++17 compiler. Start in the repository root and install the pinned packages in a clean environment.

```sh
python3.12 -m venv .venv-jade
. .venv-jade/bin/activate
python -m pip install --only-binary=:all: --require-hashes \
    -r research/tributary/validation/infer-linux.lock
python -m docking.tributary.build
./bin/jade protein.pdb query.sdf box.json pose.sdf --explain choice.json
```

Provide the receptor without the query ligand, a single connected 3D query conformer and a JSON file containing the box center followed by the **full side lengths** in Å. For a 20 Å cube centered on (11, −3, 9), use `[[11, -3, 9], [20, 20, 20]]`. The box can come from site annotations or a different bound ligand. Its source matters when interpreting results.

The output SDF contains one pose. The optional JSON lists the searches, score contributions, neighborhood agreement and movement. A score ranks alternatives for a single ligand. It has no binding-affinity units. Give each output file a new name.

If you already have the approved training kit, this example extracts one input triple without its label.

```sh
python "$KIT/reader.py" "$KIT/training.zip" --out example
./bin/jade example/protein.pdb example/query.sdf example/box.json \
    example/pose.sdf --explain example/choice.json
```

## Headwaters validation

On the same 366 cross-docks, Jade gained 46 cases over Canopy and lost 15. Ten protein groups improved and twelve tied. Against Flint, eleven groups improved, nine tied and two declined. All four programs used the same input files. Only Jade ran on the release test.

| Headwaters cross-docking · 366 cases | Mean over 22 groups | Valid ≤2 Å | Valid ≤1 Å | Within 2 Å | All checks passed | Median s | Mean s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Jade | 62.3% (46.9% to 76.9%) | 221 (60.4%) | 94 | 222 | 364 | 1.17 | 1.24 |
| Canopy | 55.8% (40.8% to 70.4%) | 190 (51.9%) | 77 | 199 | 349 | 0.67 | 0.66 |
| Flint | 50.8% (35.3% to 65.8%) | 201 (54.9%) | 81 | 205 | 352 | 0.66 | 0.64 |
| Rill | 39.3% (25.0% to 54.2%) | 167 (45.6%) | 64 | 168 | 357 | 0.62 | 0.61 |

| Headwaters redocking · 241 cases | Mean over 41 groups | Valid ≤2 Å | Valid ≤1 Å | Within 2 Å | All checks passed | Median s | Mean s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Jade | 72.1% (60.7% to 82.5%) | 180 (74.7%) | 100 | 180 | 239 | 1.17 | 1.27 |
| Canopy | 61.5% (50.6% to 72.0%) | 155 (64.3%) | 80 | 159 | 230 | 0.67 | 0.67 |
| Flint | 61.2% (50.1% to 71.8%) | 150 (62.2%) | 79 | 154 | 228 | 0.67 | 0.65 |
| Rill | 43.4% (31.7% to 55.1%) | 125 (51.9%) | 61 | 127 | 237 | 0.62 | 0.62 |

| Change in method | Cross-docking wins | Losses | Difference in group means, points | Redocking difference, points |
|---|---:|---:|---:|---:|
| Rill → Jade | 73 | 19 | +23.0 (+12.6 to +34.9) | +28.8 (+19.3 to +39.0) |
| Flint → Jade | 39 | 19 | +11.6 (+4.4 to +22.2) | +11.0 (+1.7 to +20.2) |
| Canopy → Jade | 46 | 15 | +6.6 (+2.8 to +11.1) | +10.6 (+1.2 to +20.3) |

Intervals resample whole protein groups 10,000 times. Mean and median times cover one complete invocation. These validation runs used AMD EPYC 9655P CPUs, twelve concurrent cases and one thread per case. The earlier models ran on a separate machine. [Validation receipts](evidence/validation.json) · [Earlier study](../tributary/README.md)

## What changed?

Projecting the force step away from short contacts recovered 80 previously missed cross-docks on the training folds. Combining two search budgets and averaging nearby poses helped distinguish plausible alternatives. The model improved the training group mean by 9.58 percentage points over linear ranking alone. Some interventions helped only in combination, and several expensive alternatives lost on the group mean.

We developed the model on five purged training folds. Each check group was excluded from fitting, along with chemically conflicting cases. We examined the earlier models’ aggregate validation results before developing Jade. Repeated choices can favor a particular panel even with few fitted coefficients. The test was held back until the final decision. One project operator handled both development and custody, so this is an internal evaluation.

## Where did Jade lose good poses?

In at least **72.4% of missed training cross-docks**, the search had already retained a pose that met both criteria. This [lower bound](TRAINING.md#how-much-room-is-left-in-pose-selection) uses the known answer to evaluate the search. It cannot tell us how often the first score discarded the correct orientation, the neighborhood vote favored a different orientation, or refinement moved a good pose too far. Those are the three decisions to measure on the training folds before increasing the search budget again.

[Training results and comparisons](TRAINING.md) · [Equations and search budgets](METHODS.md) · [Reproduction guide](REPRODUCE.md) · [Inspect all 679 coefficients](../../docking/rapids/jade.json)
