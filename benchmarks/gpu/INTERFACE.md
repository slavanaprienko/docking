# Can explicit protein atoms improve ranking and geometry?

The interface model fell short of the Contest ensemble on the primary
historical cross-docking comparison. It gained 58 first poses and lost
100, a change of −4.2 points (95% interval −7.5 to −1.0). The blend
gained two first poses on extension cross-docks and lost two on redocks.
The rigid correction erased part of the cross-docking gain and lost
another four redocks. Neither change enters the default pipeline.

| First / nine | Historical cross, 993 | Historical self, 1,196 | Extension cross, 157 | Extension self, 69 |
|---|---:|---:|---:|---:|
| Baseline | 435 / 642 | 792 / 1,075 | 65 / 102 | 48 / 63 |
| Interface | 393 / 632 | 756 / 1,075 | 59 / 105 | 44 / 62 |
| Blend | 427 / 642 | 814 / 1,079 | 67 / 102 | 46 / 63 |
| Blend with rigid step, first only | — | — | 66 | 42 |

## Design

The interface model combines pose competition with local messages from
individual receptor atoms. It was trained from scratch on the [Contest
split](README.md). For each ligand atom, the 12 nearest protein atoms
within 7 Å supply chemical roles, residue identity, backbone membership,
radial features and unit directions. Learned weights convert those
directions to vectors. The ranker receives their lengths and pooled
scalar messages. A second head combines the vectors to predict how far
and in which direction the ligand atom should move.

The original raw archive retained protein atoms near both the experimental
and the generated poses. We restricted the new messages to predicted-pose
neighborhoods inside the original 11.5 Å retention radius. The coordinates
of all 9,406 cases matched the original centered pose arrays exactly.
We compared the RMS magnitude of symmetry-matched displacement targets
against the stored RMSD for every pose. Reference positions enter the
correction loss as targets. Training used 7,217 cases, 14 epochs, seed
712 and 204,338 trainable parameters.

## Evaluation

The primary comparison uses unassisted geometric first-pose recovery on
993 historical cross-docks, compared with the mean of three Contest
networks. It uses 24 poses per case, no rank prior, and symmetry-aware
RMSD below 2 Å. The historical blend averages standardized scores.

The secondary [extension](EXTENSION.md) tests a different candidate
distribution. The mixed baseline uses two H100 lists and one CPU list,
each with nine poses. All variants keep the same greedy selection
procedure. The interface variant replaces the baseline logits. The blend
adds half the standardized interface score to them. We apply a single
rigid least-squares step to the blend's first pose, halving predicted
movements until every atom moves at most 0.75 Å. This preserves internal
geometry. The fixed-frame endpoint also requires the same pose to pass
all 26 conditioned physical checks. Failed preparation counts as a miss.

These panels have informed earlier experiments. Individual 95% intervals
use 10,000 paired bootstrap draws grouped by historical accession or
extension dependency cluster. The extension has only seven cross-docking
clusters. Comparisons to published locally aligned poses require separate
evaluation.

## Replay

Run `python -m benchmarks.gpu.check_interface` to check the
[historical](interface_history.csv) and [extension](interface_extension.csv)
hit counts against saved baselines. The original and replayed rankings
and corrected coordinates agreed exactly for all 225 prepared cases.

Training requires private Contest arrays in `ROOT/bank` and matching
protein neighbor and displacement arrays in `ROOT/edges`. The command
`python -m benchmarks.gpu.train_interface ROOT` fits the model. On one
H100 the training loop took 72 seconds, excluding setup and data loading.
The local checkpoint SHA-256 is
`cec04bdb53f04e917edac6072528ce75f96bf3a0d08950a741d6635f149554fa`.

The prediction command `python -m benchmarks.gpu.predict_interface ROOT FEATURES CHECKPOINTS CONTEST`
reads the private 27-pose lists in `ROOT/inputs`, encoded neighbor
files in `ROOT/live`, Contest features and both sets of model outputs.
After independent physical and geometry audits in `ROOT/audits`,
use `--collect ROOT` with the checker to regenerate the extension CSV.
