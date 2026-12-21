# Does a wider Contest network select better poses?

Widening the ranker alone cost 30 first-pose hits on 993 historical
cross-docks, a difference of −3.0 percentage points (95% interval
−6.3 to −1.0). Combining the old and new networks helped on the same
historical panel but lost ground on the extension. The existing ranker
remains the default.

| First / nine | Historical cross, 993 | Historical redock, 1,196 | Extension cross, 157 | Extension redock, 69 |
|---|---:|---:|---:|---:|
| Original | 435 / 642 | 792 / 1,075 | 65 / 102 | 48 / 63 |
| Wide | 405 / 640 | 799 / 1,065 | 63 / 104 | 49 / 63 |
| Wide, slower learning rate | 415 / 628 | 755 / 1,069 | 64 / 103 | 48 / 64 |
| All nine networks | 453 / 636 | 828 / 1,082 | 62 / 103 | 47 / 63 |

The combined model gained 52 first-pose hits and lost 34 on historical
cross-docks (+1.8 points, +0.4 to +3.9). On historical redocks it
gained 85 and lost 49 (+3.0 points, +1.1 to +5.4). It also lost six
top-nine hits on historical cross-docks. Across the extension cross-docks
it gained no first-pose hits and lost three (−1.9 points, −4.3 to −0.4).
The nine-network experiment is a secondary analysis.

Among 690 historical cross-docks with both good and bad candidates,
mean pair accuracy was 85.9% for the original, 82.1% for wide, 83.8%
for wide with slower learning and 86.3% for all nine. At least one
three-network ensemble picked a correct first pose in 529 cases.
Selecting those winners would require information unavailable at
prediction time.

## Matched experiment

We changed the hidden width of [Contest](README.md) from 64 to 512.
Each network grew from 85,890 to 4,357,122 parameters. This kept
the 222 atom-level interaction features, 69 ligand features, ligand
graph, cross-pose attention, atom supervision and ranking objective.
The same 7,217 cases provided 24 poses each. We used the same random
seed identifiers (41, 113 and 997), batch sizes, AdamW settings and
12 epochs. Changing the width changes the random initialization and
may change the minibatch sequence.

The primary comparison uses the original 0.002 learning rate, divided
by four after eight epochs. A second ensemble starts at 0.0007 with
the same schedule. Each ensemble averages the three final score vectors.
The nine-network combination gives each ensemble a third of the
weight. We retained every seed. No validation results were used to
choose checkpoints or exclude runs.

## Outcomes

The primary outcome is symmetry-aware RMSD below 2 Å for the top
prediction on 993 historical cross-docks. Historical results use
24 fixed candidates and no rank prior. The [extension](EXTENSION.md)
uses 27 candidate coordinates from two H100 lists and one CPU list.
We replace only the neural scores in the [mixed ranker](CONTRAST.md).
The tree scores and contact contributions are frozen. The original
within-list scaling of the tree scores follows the neural score
spread. The extension requires passing all 26 conditioned physical
checks and the geometry test on the same pose in the supplied frame.
One missing redock counts as a miss.

We report individual paired 95% intervals from 10,000 bootstrap draws
by historical protein accession or extension dependency group. Prior
development used these panels. The [recent temporal panel](winter/README.md)
did not enter this experiment.

## Cost

Each wide training loop took about 28 seconds on one H100, excluding
data loading, validation and checkpoint export. One high-rate training
run ended at a loss of 3.48 while the other two reached about 2.94.
The lower rate brought all three runs to approximately 2.42. Lower
training loss did not reliably translate to better rankings.

On an Apple M2, PyTorch 2.9.1 with two threads took 1.72 seconds to
score the 225 prepared extension lists with the original three models
and 7.72 seconds with the three lower-rate wide models. Median times
were 7.6 and 33.1 ms per 27-pose list. The test alternated execution
order after six warm-up lists per model, with the features cached in
memory. It excludes docking and featurization and does not measure
the nine-network ensemble. Run
`python -m benchmarks.gpu.width_timing FEATURES ROOT/slow/checkpoints`
to repeat it.

## Replay

Run `python -m benchmarks.gpu.check_width` for paired comparisons from
the [historical](width_history.csv) and [extension](width_extension.csv)
flags. Run `python -m benchmarks.gpu.width_metrics` for a secondary
[within-case analysis](width_metrics.csv). Pair accuracy is the fraction
of hit versus miss pairs where the hit received the higher logit,
giving ties half credit. We average over cases containing both labels.

Training via `python -m benchmarks.gpu.train_width ROOT` requires the
original private arrays in `ROOT/bank` and writes two sets of three
checkpoints in `ROOT/wide/checkpoints` and `ROOT/slow/checkpoints`.
The ranker loader accepts either full set as well as the original
width-64 files. To reproduce the flags, pass
`--history ORIGINAL ROOT --extension ROOT POSES FEATURES` to the checker
with the original predictions and private extension inputs. To repeat
the pair analysis, pass `--history ORIGINAL ROOT` to the metrics script.
