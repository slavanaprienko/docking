# Can a larger network identify a good pose on its own?

The independent classifier recovered 341 of 993 historical cross-docks
at rank one. The [Contest ensemble](README.md) recovered 435. The change
was −9.5 percentage points (paired 95% interval −15.4 to −3.3).
Even the individual Contest networks recovered 391 to 418. The experiment
changes both architecture and size, so it cannot isolate either effect.

## Results

Each cell gives first / best of nine. The [historical split](verifier_history.csv)
uses symmetry-aware RMSD below 2 Å on the same 24 candidates with no
archive rank prior. We standardized each model's logits within each
case before averaging for the blend.

| Historical geometry | Cross / 993 | Redock / 1,196 |
|---|---:|---:|
| Contest ensemble | 435 / 642 | 792 / 1,075 |
| Independent verifier | 341 / 643 | 602 / 1,055 |
| Equal blend | 396 / 657 | 755 / 1,081 |

The verifier alone promoted 67 cross-docks that Contest missed at rank
one and lost 161. The blend gained 32 top-nine hits and lost 17
(+1.5 points, interval +0.1 to +3.6). This secondary result did not
transfer to the [extension](verifier_extension.csv).

| Extension with physical checks | Cross / 157 | Redock / 69 |
|---|---:|---:|
| Mixed ranker | 65 / 102 | 48 / 63 |
| Verifier logits | 54 / 100 | 44 / 64 |
| Mixed plus verifier | 64 / 102 | 49 / 63 |

Here we retained the original [coverage selection and rank prior](PARTIAL.md)
on 27 poses. The blend adds half the standardized verifier logit to
the mixed logit. Recovery requires all 26 conditioned checks and RMSD
below 2 Å in the supplied frame on the same pose. One missing redock
counts as a miss. Both panels are retrospective. Intervals use 10,000
paired draws over accessions for history and dependency groups for
the extension, without adjustment for multiple comparisons.

## Model and replay

The 1,319,729-parameter network uses 222 pocket and interaction features
per ligand atom and 69 ligand features. Four attention layers use
ligand distances and bonds to weight messages. Each forward prediction
sees one pose independently. Training uses a ranking loss over groups
of 24, atom error supervision and classification at 1, 2 and 4 Å.
Only the 2 Å logit enters ranking. It is not a calibrated probability
of binding. The pocket representation summarizes contacts and does
not include an explicit graph of protein atoms.

The 7,217 training cases supplied 173,208 poses with 32,110 below 2 Å.
Training took 118 seconds on one H100 for 16 epochs with seed 711,
excluding setup, data preparation, loading, validation and transfer.
Run `python -m benchmarks.gpu.check_verifier` to replay the tables.
Training via `python -m benchmarks.gpu.train_verifier ROOT` requires
the private Contest training arrays in `ROOT/bank`. The local checkpoint
SHA-256 is `dfb328db2157209c90ea120f30d0f25bb7ffee681ae953918af50ddbdac65f70`.
The checkpoint stays outside the release. To regenerate the hit tables,
use `--history CONTEST_DIRECTORY VALIDATION_JSON` and
`--extension CANDIDATE_DIRECTORY FEATURE_DIRECTORY CHECKPOINT` with
the checker and private prediction arrays.
