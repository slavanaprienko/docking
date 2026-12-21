# Does a wider range of training errors help?

Training with translations raised first-pose recovery on the 993
historical cross-docks from 321 to 355. It gained 103 hits and lost
69, a change of +3.4 percentage points (95% paired interval +1.1 to
+5.8). Across 46 protein accessions, 16 improved, ten declined and
20 tied. Giving each accession equal weight reduced the gain to +1.2
points. Top-nine recovery fell by 17 cases (interval −4.3 to −0.1
points). The original ensemble still leads on cross-docking.

| First / nine | Historical cross, 993 | Historical self, 1,196 | Extension cross, 157 | Extension self, 69 |
|---|---:|---:|---:|---:|
| Existing baseline | 435 / 642 | 792 / 1,075 | 65 / 102 | 48 / 63 |
| Control | 321 / 608 | 674 / 1,042 | 42 / 94 | 45 / 65 |
| Augmented | 355 / 591 | 686 / 1,024 | 46 / 97 | 47 / 65 |
| Control blend | 415 / 634 | 786 / 1,071 | 63 / 102 | 47 / 64 |
| Augmented blend | 419 / 628 | 806 / 1,072 | 63 / 103 | 47 / 63 |

The extension cross-docking difference between augmented and control
was +2.5 points (−4.3 to +8.2). The augmented blend recovered 14 more
historical redocks than the earlier ensemble at rank one, with an
interval spanning zero (−1.3 to +4.2 points). No default changed.

## Matched training

We trained two 4,071,473-parameter models with the same initial weights,
case order, optimizer, learning rates and 14 passes over the same 7,217
training cases. Both saw 24 poses at a time. The control reused all 24
archived poses. The second model replaced 12 randomly chosen poses in
each list with translations on each pass. Both runs processed 2,424,912
pose presentations. The augmented run included **1,212,456 generated
placements**. These transformations add no new protein structures.

The model recomputes contacts for each placement. Ligand atoms exchange
messages with up to 16 protein neighbors within 7 Å. The messages use
chemical roles, residue and backbone identity, distances and directions.
Four ligand graph layers and two cross-pose attention layers predict
which pose to select. The network sees the candidate list but receives
no explicit search rank. The two models use the same input representation.
The [older model](README.md) also used handcrafted features. Comparing
the new models to that ensemble cannot isolate the effect of model size.

## Labels

Each perturbation translates all atoms by a common vector with a random
direction and length 0.25 + 3.75 U² Å, where U is uniform on [0,1].
A translation by t changes squared RMSD from d² to

    d² + ||t||² − 2 t · mean(reference − pose)

Every atom permutation has the same centroid, so every valid mapping
gets the same correction. This preserves the minimizing mapping. We
used the original symmetry-aware RMSD and stored half-precision
displacement targets, which introduce rounding error. A synthetic
symmetry test checks the formula against explicit minimization.

The source archive retained protein atoms within 11.5 Å of generated
and experimental poses. Even at the maximum translation, atoms within
the 7 Å cutoff lie within 11 Å of a generated pose. We checked the
centered coordinates against all original candidate arrays before
training. The validation sets receive no perturbations during ranking.

## Protocol

The primary comparison is first-pose geometric recovery below 2 Å
on the 993 historical cross-docks, augmented versus control. The 1,196
redocks and top-nine results are secondary. The historical baseline
is the three-network Contest ensemble without an index prior. Blends
average standardized within-case logits.

The extension uses 27 candidates and the original [mixed ranker](CONTRAST.md).
We retain its coverage and rank weights, replacing the logits for the
single-model tests or adding half the standardized new score for the
blends. The fixed-frame endpoint requires both geometry and all 26
conditioned physical checks on the same pose. One missing redock counts
as a miss. Intervals resample historical protein accessions or extension
dependency groups in pairs over 10,000 draws. Earlier work used both
panels, so these comparisons remain retrospective.

## Movement test

For a separate exploratory test, we fixed the first candidate selected
by the original mixed ranker. We differentiated each model's score
with respect to a translation of that pose alone, with all other poses
held fixed. We took a 0.25 Å step along the gradient and a matched
reverse step. All four variants underwent independent geometry and
physical checks. The models saw no experimental coordinates in the
movement calculation.

The augmented gradient moved 93 of 157 cross-docks closer to the
reference, compared with 77 for the control model. It beat its reverse
direction in 102 cases. The number passing geometry alone went from
65 to 66, but two of those 66 failed physical checks. We retained
the original coordinates.

| Joint first poses | Cross / 157 | Redock / 69 |
|---|---:|---:|
| Unchanged | 65 | 48 |
| Control forward / reverse | 63 / 58 | 47 / 47 |
| Augmented forward / reverse | 64 / 56 | 46 / 48 |

## Reproduction

The H100 training loops took 93 and 95 seconds respectively, excluding
data transfer, loading, checkpoint export, validation and physical audits.
The research checkpoints remain local. Their SHA-256 digests are
`d8f7dd2c5c62d23012c111c7dae0940edaa37035a16ee7439e6dad04c4fc2efa`
(control) and
`5bba99d486a89ca41f995dcb71ba3e72a8dd7a48dddd433ec6190d4c6457eb76`
(augmented).


With the original private inputs, use
`python -m benchmarks.gpu.train_shift ROOT` on CUDA. ROOT must contain
the Contest bank under `bank`, matched displacement arrays under `edges`
and protein coordinates, roles and residue categories under `pockets`.
The two models share the case-order generator. Only the augmented run
uses the separate perturbation generator.

Run `python -m benchmarks.gpu.check_shift` to verify [historical](shift_history.csv)
and [extension](shift_extension.csv) results. To regenerate them from
the private archives, append `--history MODELS CONTEST --extension MODELS POSES FEATURES POCKETS`.

Run `python -m benchmarks.gpu.shift_step` to replay the
[movement checks](shift_step.csv). To regenerate coordinates, append
`--predict MODELS POSES FEATURES POCKETS OUTPUT`. After the physical
audit, use `--collect BASELINE_AUDITS MOVEMENT_AUDITS` to rebuild the CSV.
