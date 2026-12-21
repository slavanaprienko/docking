# Choosing the first pose and filling the shortlist

Keeping the current first pose and filling the remaining eight slots
by contact score recovered a physically valid near-native pose on
**109 of 157 cross-docks**, up from 102. It also lost three redocks.
The learned correction we set out to test lost three first poses on
cross-docks and gained none. We kept the existing defaults.

| Selection | Cross first / nine, 157 | Redock first / nine, 69 |
|---|---:|---:|
| Existing mixed ranker | 65 / 102 | 48 / 63 |
| Learned correction | 62 / 101 | 46 / 63 |
| Two fixed coefficients | 62 / 101 | 45 / 63 |
| Shuffled training labels | 43 / 95 | 42 / 65 |
| Equal weight by hit-count group | 61 / 101 | 49 / 63 |
| Keep first, then contact order | 65 / 107 | 48 / 60 |
| Keep first, then contact order without exact duplicates | 65 / 109 | 48 / 60 |

## Where the extra hits came from

In 18 cross-docks only one of 27 candidates passed both checks.
The final rule retained 13 of those poses, compared with five for
the original mixed ranker. It lost one net hit in the other 139 cases.
Across all 157 it gained nine and lost two (+4.5 percentage points,
paired 95% interval +1.7 to +7.4). Removing each of seven dependency
groups in turn gave differences from +3.1 to +5.0 points.

We tried the shortlist rules after inspecting the [single-hit
results](SINGLE.md). The intervals use 10,000 bootstrap samples by
dependency group and do not account for trying multiple methods on
this panel. These retrospective results need independent confirmation.
The winter cases were excluded.

The first candidate always comes from the existing mixed ranker.
We then sort the remaining candidates by the learned directional
[contact potential](HYBRID.md), with ties in archive order. The last
row skips exact coordinate repeats in stored atom order, including
duplicates of the winner. It does not cluster similar poses. Each
successful case requires one pose within 2 Å by symmetry-aware RMSD
in the supplied frame and passing all 26 conditioned physical checks.
One failed redock counts as a miss.

## What the model learned from

We used the [selector split](SELECTOR.md) with 91 disjoint pilot
cases. Of 64 training cross-docks, just 11 had one to four valid
hits, compared with 70 of 157 on the extension. Only three training
cross-docks had exactly one hit. The main fit gave equal weight to
each of 83 cases with both positive and negative examples.

We fit a pairwise logistic correction to the original pose log weights,
with an L2 penalty of 0.04 times the squared coefficient norm. Two
features capture the standardized tree and neural blend and contact
score. Five more scale their difference using spatial support, agreement
between scorers, relative dispersion, magnitude of disagreement and
the search rank prior. The same greedy coverage algorithm selects poses
after calibration. We also tested two coefficients alone and shuffled
labels within each case. A follow-up gave equal weight to cases grouped
by one, two to four, or five or more hits.

## Replay

Run `python -m benchmarks.gpu.check_gate` to audit the [ordered indices](gate.csv)
against the same [per-pose flags](partial.csv). The [coefficients](gate.json)
are experimental. To refit, supply a directory of private case archives
named CASE.npz. Each contains the original 27 coordinates in x, combined
tree and neural logits without the contact term in net, directional shell
scores in contact, and original permutation in order. Cases use three
nine-pose lists in broad, grid and CPU order. The checker verifies that
zero correction reproduces the original ordering before saving predictions.
