# Does recognizing a good pose help find actives?

On nine retrospective LIT-PCBA AVE assays, adding pose evidence cost six
hits in the first 1% of the ranking. Five came from ALDH1 and one from
MTORC1. The paired 95% interval across eight proteins ranged from 16
lost hits to zero (10,000 bootstrap draws). We retained the ligand ensemble.

| Ranking | Hits at 1% | Hits at 0.1% | Protein-mean average precision |
|---|---:|---:|---:|
| [Ligand ensemble](SCREEN.md) | 162 | 25 | 0.0604 |
| Selected versus displaced poses | 156 | 25 | 0.0599 |
| Contact table alone | 158 | 25 | 0.0599 |
| Contest alone | 151 | 24 | 0.0599 |
| Displaced poses alone | 153 | 24 | 0.0607 |
| Randomly reversed differences | 158 | 26 | 0.0603 |
| Assay model on pose differences | 162 | 21 | 0.0572 |
| Assay model on displaced poses | 155 | 21 | 0.0655 |

## How much could reordering achieve?

Of 180,041 validation entries, 9,003 from an earlier 5% shortlist could
change places. They included 382 of 1,795 actives. Within the 1,806
top slots, 417 were fixed and already contained 44 hits. Even perfect
knowledge of activity could yield only 317 hits under these constraints.
For each assay we added fixed hits to the smaller of the movable slot
count and the available active count. ALDH1 alone accounts for 106 of
the 155 possible extra hits. This upper bound uses validation labels.

## Experiment

We rescored archived CPU searches locally. Each ligand supplied nine
selected poses and nine alternatives matched on energy, favoring placements
at least 4 Å from the first pose. These alternatives can still bind plausibly.
Of 9,006 validation compounds and 1,540 training compounds, six failed
preparation. We evaluated 189,720 poses.

The primary score subtracts the log-sum-exp of alternative pose scores
from that of selected poses. Each pose receives the sum of the Contest
and contact table scores without an archive rank term. We added 0.35
times the standardized difference to negative log rank, flooring the
standard deviation at 0.02 and clipping standardized values to ±2.5.

The secondary logistic model learns from matched active and inactive
training pairs using softmax-weighted contact features. Of 770 pairs,
767 were complete. ESR1 agonist had only six complete pairs, below the
eight-pair minimum, so the supervised runs kept its original ranking.
The displaced control achieved the highest average precision. This
experiment gives little evidence that selected geometry explains activity.

We froze rankings before joining validation labels. Earlier work used
these assays, so the comparison remains exploratory. Run
`python -m benchmarks.gpu.check_activity` from the repository root
to check [aggregate results](activity.csv) and [bounds](activity_ceiling.csv).
The private pose archive is required to regenerate the rankings.
