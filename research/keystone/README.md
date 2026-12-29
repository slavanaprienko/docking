# Truss

Truss is a CPU docking engine for a known binding pocket. It takes a protein, one starting conformer of the query ligand and a box. It returns one pose. Six searches explore the pocket, and 999 fitted coefficients score contacts, adjust coordinates and choose among competing orientations. There is no reference ligand or neural network.

On the Headwaters release test, Truss recovered **361 of 600 cross-docks**, up from **302 for Jade**. Giving each protein group equal weight, recovery rose from **57.26% to 64.25%**. Truss took about five times as long in a separate comparison on the same CPU.

[Release tables](RESULTS.md) · [Where the gains came from](LITERATURE.md) · [Seven CPU benchmarks](external/README.md) · [128 annotated sources](READING.md) · [Training comparisons](evidence/trials.csv) · [Reproduce the study](REPRODUCE.md)

## How often did the first pose match the experiment?

A hit requires symmetry-aware heavy-atom RMSD of at most 2 Å in the receptor frame and all 20 PoseBusters checks on the same pose. We measure the first output before any separate relaxation. Every registered case counts. Cross-docking uses a receptor from a different structure. Redocking uses the query's own receptor.

| Headwaters 1.0 | Groups | Truss hits | Jade hits | Truss group mean (95% interval) | Jade group mean | Change |
|---|---:|---:|---:|---:|---:|---:|
| **Test cross-docking** | 33 | **361/600** | 302/600 | **64.25%** (51.40–76.32%) | 57.26% | +6.98 pp |
| Test redocking | 94 | 286/385 | 241/385 | 72.29% (64.43–79.92%) | 63.76% | +8.53 pp |
| Validation cross-docking | 22 | 256/366 | 221/366 | 70.82% (57.54–82.94%) | 62.34% | +8.48 pp |
| Validation redocking | 41 | 195/241 | 180/241 | 73.58% (62.39–83.69%) | 72.15% | +1.43 pp |

The primary measure averages recovery within each protein group, then gives each group equal weight. One group contributes 424 of 600 cross-docks to the test. Counting cases instead gives 60.17% for Truss and 50.33% for Jade. At the stricter 1 Å threshold, Truss recovered 176 cross-docks and 165 redocks. Jade recovered 145 and 136.

Intervals resample entire groups 10,000 times. Differences in percentage points use unrounded estimates. On validation, Truss gained 44 cross-docks and lost nine against Jade. The paired interval for the group difference was +0.27 to +19.27 points. On validation redocking it was −3.16 to +5.68. The test custodian publishes aggregates only, so we cannot calculate a paired test interval.

[Truss test record](evidence/release/report.json) · [Jade test record](../rapids/evidence/release/report.json) · [Paired validation](evidence/validation.json)

## How does it compare with other CPU engines?

Truss recovered more cases than Jade on all seven historical panels. It led the seven CPU methods by count on six. We reused earlier results after checking the input packets, case order, protocol and score files.

| Panel | Truss | Jade | GNINA default | Truss minus GNINA, percentage points (paired 95% interval) |
|---|---:|---:|---:|---:|
| PoseX-CD human | **226/463** | 191 | 200 | +5.6 (−1.3 to +13.9) |
| Astex Non-native | **374/1,112** | 322 | 345 | +2.6 (−5.1 to +9.8) |
| Astex reverse | 191/488 | 165 | **199** | −1.6 (−8.2 to +4.3) |
| Wierbowski | **45/178** | 42 | 44 | +0.6 (−4.9 to +6.6) |
| Tide | **15/33** | 11 | 12 | +9.1 (−9.1 to +27.3) |
| PoseBusters v2 | **246/308** | 225 | 199 | +15.3 (+9.5 to +21.0) |
| PoseX-SD | **231/352** | 192 | 169 | +17.6 (+11.9 to +23.7) |

The first five panels test cross-docking. Every interval against GNINA default includes zero there. The two redocking panels show clearer gains. These comparisons use case counts, and we resampled protein groups in pairs for the intervals. The [full comparison](external/README.md) also reports group means, runtime, site definitions and results for GNINA fast, Vina, QuickVina 2 and smina. The historical timings come from different processors.

## Which changes helped?

On the five purged training folds, **refitting the energy on the same three searches added 156 correct cross-docks on balance**. It accounted for the largest single improvement. The new score measures how much of each kind of ligand surface touches the protein, which polar groups have geometrically compatible partners and how much nearby protein groups would have to move. The fitted score is a ranking function. Its values have no thermodynamic units.

Adding a third search with a different starting shape had gained 82. The first orientation selector added 14. Increasing from three to six searches added 39. The final pair-of-contacts change lost three pooled hits while improving the group average. These comparisons depend on the order of the changes. [Gains, losses and intervals](LITERATURE.md#how-much-did-each-change-buy)

The [error analysis](LITERATURE.md#how-far-can-a-rigid-move-take-us) suggests two different next steps. For all 219 small-ligand misses, rigid alignment to the answer put the predicted shape within 2 Å. For 47 of the 49 misses involving a large ring it could not. The small-ligand problem calls for testing competing orientations against chemically distinct sites in the pocket. The ring problem calls for sampling new internal conformations. The ring examples cover only two protein groups.

The [orientation study](rivet/ORIENTATION.md) asks which measurements distinguish two poses of the same molecule at nearly the same position. It uses earlier training predictions. On 410 cross-docks, counting nearby poses and weighting them by score distinguished the correct orientation more often than a single score. That advantage disappeared on the small-ligand subset.

## What the coefficients do

| Stage | Fitted values | Purpose |
|---|---:|---|
| [Candidate scoring](truss.py) | 609 | 357 contact, geometry and strain terms, 144 surface terms, 58 polar terms, 34 for local protein response and 16 for pairs of contacts |
| [Local correction](../tributary/eddy.py) | 306 | Adjust the position of a candidate using local gradients |
| [Choice of orientation](optic.py) | 84 | Compare up to five refined candidates against the current first choice using a logistic model of relative preference |

The [six searches](../../docking/keystone/truss.py) use the supplied shape and up to three [alternatives](../../docking/keystone/origami.py) generated from the query itself. Together they keep at most 960 raw poses. The 999 [fitted coefficients](../../docking/keystone/truss.json) exclude fixed atom definitions, thresholds, random seeds and search budgets. A compact model can still overfit. The final selector estimates a relative preference. We have no calibrated probability that a pose is correct.

## What it costs

Each invocation uses one numerical thread. Timings include process startup, reading the prepared inputs, query conformer generation, the docking calculation and writing the pose. They exclude staging and evaluation.

| EPYC 7713 | Cases | Mean seconds | Median | 90th percentile |
|---|---:|---:|---:|---:|
| Truss on test cross-docks | 600 | 11.05 | 10.09 | 17.55 |
| Truss on test redocks | 385 | 9.70 | 8.34 | 17.11 |
| Truss, random training sample | 160 | 13.09 | 9.72 | 29.38 |
| Jade, same training sample | 160 | 2.70 | 2.12 | 4.86 |

The registered test used twelve concurrent jobs. The [same-host comparison](evidence/replay.json) interleaved seven concurrent jobs on the training folds. The ratio of mean times was 4.86. On a second sample of one case per group, the means were 10.99 and 2.81 seconds. The two samples overlap. The [historical comparisons](external/README.md#mean-wall-seconds-per-invocation) ran on different machines.

## How we kept training separate

We used the [Headwaters 1.0](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/headwaters.md) training handoff for development. The [plan](PLAN.md) required five purged folds. Training a selector also required predictions that excluded the example and the outer check fold from upstream fits. The [complete ledger](evidence/trials.csv) contains 543 geometric comparisons and 297 with physical checks. Some variants appear in both. Trying many designs makes the training intervals descriptive.

Truss passed the training criteria with 63.25% mean recovery on 92 cross-docking groups, up 6.49 points from Jade (paired 95% interval +2.13 to +10.95). It recovered 2,134 of 3,521, including 972 within 1 Å. All five folds improved. Redocking reached 706 of 948 and a 70.28% group mean.

We [froze one fit](evidence/freeze.json) before validation, [recorded acceptance](evidence/validation.json) before issuing the test, and used the same inference archive on the seven historical panels. No validation, test or evaluated historical benchmark rows entered the fit. Jade had already used the release test, and earlier projects used the historical panels. We excluded all 678 later benchmark additions from the comparison because 33 contributed to training. The test comparison measures a frozen successor on a previously issued panel. We have no fresh prospective comparison.

Two [later training studies](rivet/README.md) used the already saved three-search lists to investigate site competition and bridging waters. Both sit outside the 840 comparisons used in development. Neither changed the submitted model.

## Run one prediction

The [full packages](../../docs/installation.md#install-the-box-only-cpu-engines) include the compiled modules. For a source checkout, use Python 3.12 and a C++17 compiler. From the repository root, choose a new output path.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r docking/rapids/requirements.txt
python -m docking.tributary.build
python -m docking.keystone.build key skin trellis
python bin/truss examples/jade/receptor.pdb examples/jade/query.sdf examples/jade/box.json pose.sdf
```

Supply one 3D SDF conformer. The JSON box contains the center followed by the full side lengths in ångströms, for example `[[-1.759,14.461,16.916],[20,20,20]]`. The command writes one SDF record and refuses to overwrite an existing file. The example checks the command. The headline accuracy comes from Headwaters.
