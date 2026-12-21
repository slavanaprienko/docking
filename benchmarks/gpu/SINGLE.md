# Can the ranker recognize a lone near-native pose?

Training on one hit per list recovered seven more historical cross-docks
than uniform sampling. It gained 52 and lost 45 (+0.7 percentage points,
95% interval −1.4 to +3.3). On the 101 cases with a single geometry hit,
recovery rose from 26 to 33 (−0.7 to +15.5 points for the difference).
Neither model beat the original on the extension at rank one. We kept
the existing default.

| First / nine | Historical cross, 993 | Historical redock, 1,196 | Extension cross, 157 | Extension redock, 69 |
|---|---:|---:|---:|---:|
| Original | 435 / 642 | 792 / 1,075 | 65 / 102 | 48 / 63 |
| Uniform | 432 / 640 | 807 / 1,080 | 63 / 102 | 47 / 63 |
| Single hit | 439 / 650 | 807 / 1,094 | 64 / 103 | 47 / 63 |
| Single hit with prioritized misses | 422 / 652 | 805 / 1,086 | 65 / 103 | 47 / 64 |

## Design

An [earlier experiment](EXTRA.md) sampled 24 poses uniformly from
each enlarged archive. Here we changed only how those training lists
were drawn. Where possible we sampled one pose below 2 Å symmetry-aware
RMSD and 23 poses at or above 2 Å, without replacement. One model drew
the misses uniformly. A second gave priority to misses in the original
top 24 search results. We sorted the sampled indices back into archive
order so the hit had no designated slot. The model uses no rank feature.
The supplemental archive itself had been selected partly by RMSD, so
these lists are only for training.

| Training set | Can draw one hit | No hits | Too few misses |
|---|---:|---:|---:|
| Cross-docking | 2,638 | 413 | 60 |
| Redocking | 3,824 | 118 | 164 |

We used uniform draws where the requested mix was impossible. All
models used the original top 24 on even epochs and sampled lists on
odd epochs, with 12 epochs in total. We held the width at 64, kept
the original losses, learning rate of 0.002 and schedule, and averaged
all three seeds (41, 113 and 997) per model. The evaluation lists
were identical across methods.

The primary comparison was geometric top-one recovery on all 993
historical cross-docks against the uniform model. We also examined
the 101 historical cross-docks with exactly one hit, redocking, top
nine, and the second sampling strategy. The extension measures the
effect of replacing only the neural scores in the existing mixed
ranker. It requires geometry and all 26 physical checks on the same
pose. Intervals use 10,000 paired bootstrap draws by historical
protein accession or extension dependency group. Secondary comparisons
are exploratory. Both panels have been used in prior research. The
winter panel was excluded.

## Does shortlist selection suppress a lone hit?

In 18 extension cross-docks, exactly one of the 27 candidates met both
checks. The mixed score put that pose first in zero cases and in the
first nine in seven cases. Adding the search-rank prior and greedy
coverage kept five in the first nine. Across all 157 cross-docks raw
score order recovered 64 first and 103 in nine, compared with 65 and
102 for the usual selection. On 69 redocks raw score order recovered
43 and 58, compared with 48 and 63. Removing the selection step did
not solve the first-pose problem.

## Why keep a separate contact score?

In those 18 cases each neural ensemble placed two hits in its first
nine. The contact term alone placed 12 there, with median rank six.
We therefore tested an exploratory rule that kept the first six
standard picks and filled three slots by descending contact score.
Each addition needed at least 1 Å atom-order RMSD from every retained
pose. Any unfilled slots reverted to the original order.

| Extension ranking | Cross first / nine | Redock first / nine |
|---|---:|---:|
| Existing mixed ranking | 65 / 102 | 48 / 63 |
| First six plus contact picks | 65 / 104 | 48 / 63 |
| Contact score alone | 45 / 108 | 40 / 60 |

The contact-only shortlist gained eight cross-docks and lost two
(+3.8 points, +0.8 to +7.4), but lost 20 net first poses and three
top-nine redocks. This follow-up used the same panel that prompted
it. The intervals do not account for that selection. The 27 candidates
had already passed through earlier scoring stages.

## Replay

Run `python -m benchmarks.gpu.check_width --single` to compare the
[historical](single_history.csv) and [extension](single_extension.csv)
results with the stored uniform control and original model.
`python -m benchmarks.gpu.train_single ROOT` trains both variants from
the same private arrays as the expanded training study. To regenerate
flags append `--history ORIGINAL ROOT --extension ROOT POSES FEATURES`
to the checker with the [width study](WIDTH.md) inputs.

For the exploratory [raw score ordering](score_order.csv), run
`python -m benchmarks.gpu.check_coverage`. Supply POSES to regenerate
the file. Run `python -m benchmarks.gpu.single_components` to inspect
[ranks of lone hits](single_components.csv) before applying the search
prior and coverage step. Use `--export ROOT POSES FEATURES` to regenerate
those ranks. Ties follow the stored candidate order.

Run `python -m benchmarks.gpu.contact_reserve` to check the
[contact selections](contact_reserve.csv). Append POSES FEATURES
to regenerate them.
