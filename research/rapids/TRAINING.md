# What improved first-pose recovery?

On the five purged Headwaters training folds, Jade recovered 1,846 of 3,521 cross-docks. The original ranking model recovered 1,604. Jade gained 428 cases and lost 186. Tightening the cutoff to 1 Å kept 760 hits for Jade and 602 for the original model.

**The protein-group average rose from 47.18% to 56.76%.** The paired 95% interval for the gain was +4.88 to +14.72 percentage points. Forty-one groups improved, 42 tied and nine declined. Removing any one of the 92 groups left a gain of 8.59 to 10.23 points. Group sizes ranged from 1 to 454 cross-docks, including 18 singletons.

All results here are for development. We used the training folds to choose this design. The intervals capture variation across protein groups and omit uncertainty due to choosing among many designs. [Plan](PLAN.md) · [Selection decision](DECISION.md) · [Scoring method](METHODS.md)

## Same cases, different decisions

Each hit requires a valid first pose within the stated distance. The two tasks use separate group averages. The redocking set contains 948 cases and 145 groups.

| Method | Cross-docking mean | Cross ≤2 Å | Cross ≤1 Å | Redocking mean | Redock ≤2 Å |
|---|---:|---:|---:|---:|---:|
| Original linear ranker | 47.18% | 1,604 | 602 | 53.62% | 551 |
| Add the force step | 47.12% | 1,582 | 642 | 51.94% | 531 |
| Add clearance constraints | 49.93% | 1,662 | 668 | 55.11% | 563 |
| Larger search, revised score and clearance | 53.75% | 1,754 | 707 | 61.40% | 612 |
| Same, with hydrogen correction | 54.37% | 1,763 | 708 | 61.65% | 616 |
| Larger search, local pose agreement, no hydrogen correction | 54.47% | 1,812 | 748 | 64.26% | 639 |
| Both searches, choose a neighborhood | 55.48% | 1,816 | 740 | 64.90% | 630 |
| Both searches, also average nearby poses | 56.14% | 1,836 | 758 | 65.42% | 640 |
| **Jade, including hydrogen correction** | **56.76%** | **1,846** | **760** | **66.14%** | **642** |
| Jade with a different second seed | 56.54% | 1,848 | 760 | 62.56% | 625 |

**Correcting clashes made the force step useful.** Moving the original winners closer to the target raised the geometric count from 1,635 to 1,673. More poses failed the physical checks, so the net number of successes fell. Projecting the motion away from short contacts kept the geometric count at 1,673 and recovered 80 previously missed cases without losing a hit. The group gain over the unguarded motion was +2.81 points, with a paired interval of +0.89 to +5.69.

**Agreement helped choose a pose.** With the same two search pools and neighborhood winner, averaging close alternatives in translation, rotation and torsion coordinates gained 33 cases and lost 13. That amounts to +0.65 points (+0.11 to +1.54). Adding the short search to the longer one with all other settings fixed before hydrogen correction gained 76 and lost 52, or +1.67 points (−0.31 to +4.50).

**Hydrogen correction helped less.** On both searches together, eleven missed cases became hits and one hit became a miss. The gain of 0.62 points has a wide interval (−1.05 to +2.74). We kept the correction because both tasks gained hits. The first implementation depended on how an input was rotated. The replacement passed [a change-of-frame check](evidence/rotation.json) on every training case.

The [main scorecard](evidence/folds.json) includes all fully assessed variants available at selection. A [second scorecard](evidence/controls.json) includes two single-search controls that finished later. Both keep the same first-pose scores for every shared method. The tables record joint outcomes by group so the paired calculations can be repeated without molecular files.

## How often did the improvement repeat?

| Check fold | Groups | Cases | Ranking baseline | Jade | Change in hits |
|---|---:|---:|---:|---:|---:|
| 1 | 18 | 719 | 50.51% | 69.15% | +36 |
| 2 | 18 | 727 | 62.94% | 67.58% | +36 |
| 3 | 18 | 708 | 48.82% | 48.36% | +53 |
| 4 | 19 | 662 | 38.65% | 50.42% | +79 |
| 5 | 19 | 705 | 36.07% | 49.07% | +38 |

Fold 3 gained 53 hits but lost 0.46 points when every group counted equally. For all folds together, the hit rate over cases was 52.43%. The group mean was 56.76% (95% interval 49.78–63.70%). On redocking the gain over the baseline was 12.52 points (+7.91 to +17.20).

Switching the second seed from 71 to 157 produced almost the same overall cross-docking score, but the two runs differed on 210 outcomes. Relative to the alternate seed, the selected version gained 104 cases and lost 106. The difference in group means was +0.22 points (−2.65 to +2.50).

## Which choices did we reject?

[605 geometric comparisons](evidence/trials/ranking.csv) and [141 steric screens](evidence/trials/screen.csv) include repeated controls. We used those faster tests to compare regression targets, atom types, neighborhood sizes, difficult incorrect poses, alternate interaction features and search budgets. They omit some or all of the physical checks.

Using all four searches together produced 1,870 provisional cross-docking hits against 1,850 for the selected pair before hydrogen correction. Its group average was lower at 55.59% versus 57.35%. We chose the pair under the recorded selection rule. A higher pool size can make the best candidate harder to distinguish from plausible alternatives.

## Checks before validation

We replayed all 4,469 folded pose selections with the inference code. The coordinates and output SDF matched exactly. We also reran the native searches and measurements on 74 prespecified inputs. [Replay receipt](evidence/parity.json)

The final fit used 821,169 poses to fit 373 score coefficients. The displacement fit used 4,240 training cases that had sufficiently close poses from the smaller search. It produced 306 coefficients. Rebuilding the native module and fitting from the same cached training data in a fresh Python environment produced byte-identical model and training files with three workers instead of five. This checks the fit with a shared search cache. [Fit receipt](evidence/training.json) · [Frozen archive](evidence/freeze.json)

## How much room is left in pose selection?

**At least 1,213 of the 1,675 missed cross-docks (72.4%) already had a usable candidate.** The search retained a verified hit in at least 3,059 training cases. Jade recovered 1,846 cases after ranking and refinement. Even if every success came from a pool with a verified hit, at least 3,059 − 1,846 = 1,213 such pools remain among the misses. Some good candidates may have dropped out of the top 48 before the neighborhood vote. Others may have lost the vote or moved during refinement.

We inspected the closest retained pose to the experimental target in the **training** data. Only this diagnostic can see the answer. For each case, it picks the nearest candidate and runs the full physical checks on that candidate. A different, slightly farther pose might still pass. This gives a lower bound on the fraction of pools with a valid hit. The geometric count gives an upper bound for selection without moving a pose.

| Cross-docking search | Closest pose ≤2 Å | Valid closest pose ≤2 Å | Group mean for the valid closest pose |
|---|---:|---:|---:|
| First and Reach, the two Jade searches | 3,191 | 3,059 | 84.32% |
| All four searches | 3,275 | 3,143 | 87.72% |

For the two searches, the corresponding geometric group mean is 87.86%. Of 3,191 close candidates, 132 failed physical checks. The most common reason was a short protein contact, flagged in 116 cases. The distance screen agreed with the judge at 2 Å on every one of the 8,938 comparisons.

In 16 more cases, the closest pose from the two searches passed while the closest pose from all four failed. Counting either pose gives a lower bound of 3,159 cases (87.96% over groups) for the four-search pool. More sampling can still help. The larger gap lies between the two-search bound and Jade’s actual 56.76% first-pose recovery. Jade can also move a pose after selection, so these bounds describe the original candidates only. [Search coverage](evidence/coverage.json) · [Physical checks on the closest poses](evidence/bounds.json)
