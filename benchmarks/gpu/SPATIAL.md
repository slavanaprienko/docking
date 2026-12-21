# Can a larger model recognize a well-placed ligand?

The original model still wins on cross-docking. The primary spatial
ensemble gained 52 historical first poses and lost 70, a change of
−1.8 percentage points (95% paired interval −4.6 to +0.4). The
lower-rate ensemble gained 60 and lost 71 (−1.1 points, −4.9 to +2.8).
On the extension the lower-rate ensemble gained no valid first poses
and lost three cross-docks and two redocks. We retained the original.

| First / nine | Historical cross, 993 | Historical redock, 1,196 | Extension cross, 157 | Extension redock, 69 |
|---|---:|---:|---:|---:|
| Original | 435 / 642 | 792 / 1,075 | 65 / 102 | 48 / 63 |
| Width 512 at 0.0007 | 415 / 628 | 755 / 1,069 | 64 / 103 | 48 / 64 |
| Spatial at 0.0007 | 417 / 635 | 779 / 1,070 | 61 / 104 | 49 / 63 |
| Spatial at 0.00015 | 424 / 642 | 798 / 1,075 | 62 / 103 | 46 / 64 |

Seed 113 initially gave almost identical scores to every pose.
The median within-case standard deviation of its historical cross-dock
logits was 0.0000018, compared with about 1 for the other two seeds.
At the lower rate all three were between 0.97 and 1.05. Training
stability improved, but the primary accuracy gap persisted.

Intervals use 10,000 paired bootstrap draws by accession on historical
data and by dependency group on the extension. The extension has only
seven cross-dock groups. Treat the secondary comparisons as exploratory.

## Experiment

[Contest](README.md) compares where the same atom lands across poses.
The new network also lets each atom attend to every other ligand atom
in the same pose. Three attention heads favor nearby atoms at different
distances and one sees the entire ligand without a distance penalty.
This lets the model combine pocket contacts at opposite ends of a folded
ligand even when many chemical bonds separate them.

Each model has 6,459,906 parameters. The [width control](WIDTH.md)
has 4,357,122 and the original has 85,890. The new model also adds
dropout and a feedforward block, so this experiment cannot isolate
the contribution of distance alone. All models used 7,217 training
cases with 24 poses each, the same input features and the original
pose and atom losses. No new experimental labels were added.

We averaged logits across seeds 41, 113 and 997 after 12 epochs.
The primary run used the width control's learning rate of 0.0007.
After seed 113 plateaued during training we started a secondary run
at 0.00015 before inspecting validation scores. Both runs divided the
rate by four after epoch eight. We kept every seed.

The primary endpoint was first-pose symmetry-aware RMSD below 2 Å
on historical cross-docks without a rank prior. The extension held
the search outputs fixed and changed the neural component of the
[mixed ranker](CONTRAST.md). It required the same pose to meet the
geometry threshold and pass all 26 physical checks. A missing redock
counts as a miss. The panels have been used in prior development.
The winter panel remained sealed.

## Replay

Run both comparisons from the committed per-case flags.

```sh
python -m benchmarks.gpu.check_width --spatial primary
python -m benchmarks.gpu.check_width --spatial low
```

Training requires the private arrays in ROOT/bank. Run
`python -m benchmarks.gpu.train_spatial ROOT` and use a separate
root with `--low` for the second run. To regenerate flags, append
`--checkpoints ROOT/checkpoints --history ORIGINAL WIDTH --extension WIDTH POSES FEATURES`
to each comparison using the corresponding run directory and the
[width study inputs](WIDTH.md).
