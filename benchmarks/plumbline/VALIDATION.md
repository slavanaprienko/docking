# Where Plumbline gains accuracy

In 699 of 950 failures on a 1,600-case validation set, the search had already placed a ligand within 2 Å of the experimental coordinates. In 501 of those failures, a good pose was among the 50 highest scores. **Choosing the first pose is the largest source of error.** The remaining 251 cases had no good pose anywhere in the raw search.

These studies measure symmetry-aware heavy-atom RMSD alone. A miss includes a missing prediction. The [public comparison](README.md) also requires 20 physical checks on that first pose. All results below use the external validation split. Its 181 protein accessions are disjoint from the training accessions.

## Physics and fitting

We gave every scoring function the same candidate poses on 11,965 cases. The coordinates never changed. To test the value of fitting, we chose [16 terms](calibration.py) with an unambiguous preferred direction. For example, a buried hydrogen bond counts in favor of a pose and a buried unsatisfied charge counts against it. The control gives each term equal weight after scaling by its typical variation within a search. The scale estimates use training candidates without their pose labels.

| How the first pose was selected | Cross-docking (8,739) | Redocking (3,226) | All (11,965) | Mean by protein |
|---|---:|---:|---:|---:|
| Original search order | 1,085 | 569 | 1,654 (13.8%) | 19.2% |
| Equal weights and physical signs, 16 terms | 1,221 | 563 | 1,784 (14.9%) | 17.1% |
| Fitted weights with the same signs and terms | 1,727 | 822 | 2,549 (21.3%) | 24.4% |
| Fit only search energy, shape and box position, 12 terms | 1,450 | 754 | 2,204 (18.4%) | 23.6% |
| Fit only contacts, geometry and chemistry, 355 terms | 2,199 | 1,134 | 3,333 (27.9%) | 33.6% |
| Fit both groups together, 367 terms | 2,391 | 1,219 | **3,610 (30.2%)** | **36.9%** |

Fitting the 16 weights gained 1,098 cases and lost 333. The difference was +6.39 percentage points, with a 95% interval of +5.34 to +7.58 after resampling protein accessions. Normalizing the equal-weight control separately for each query recovered 1,648. Other hand-designed scores could do better. This comparison isolates fitting for one explicit choice of measurements and scaling.

The last three rows refit each subset from scratch. Adding the 355 physical measurements to the 12 basic terms gained 11.75 points. Adding the 12 basic terms to the physical measurements gained 2.32 points. Those differences depend on what is already present. They cannot be added to estimate independent shares of the improvement. The 355 terms include both protein–ligand and intraligand geometry. All methods use the same candidates, so the physical search still shapes the result even when its energy is absent from the score.

### How much training data helps?

Keeping the 367 terms, regularization and training objective fixed, we fitted each equation to a longer prefix of the same training list. The [paired results](evidence/calibration.csv.gz) cover every validation case, including four missing searches. The largest fit uses 31,658 of the 32,663 training examples. Nine searches failed and 996 had too little useful variation or no pose within 4 Å.

| Training examples | 64 | 256 | 1,024 | 4,096 | 7,063 | 31,658 |
|---|---:|---:|---:|---:|---:|---:|
| Correct first poses | 2,096 | 3,031 | 3,483 | 3,584 | 3,604 | 3,610 |
| Recovery | 17.5% | 25.3% | 29.1% | 30.0% | 30.1% | 30.2% |

Moving from 7,063 to 31,658 training examples changed the outcome on 318 cases. The new fit gained 162 and lost 156. The net change was +0.05 points (95% interval −0.34 to +0.54). The training prefixes are nested and the estimates use one search protocol. This result leaves open whether different data or new measurements could improve the fit.

The larger 917-term equation with voting and two force updates recovered 4,203 cases with the smaller fit and 4,246 with the full fit. Here the training set for the 68 force terms also increased, from 3,280 to 30,748 usable examples. The [paired difference](evidence/scale.csv.gz) was +0.36 points (−0.39 to +1.21). The larger fit changed the pose selection and the force field at the same time.

## Which measurements matter in Nacre?

Nacre has 905 weights. Of those, 847 multiply measurements of physical contacts, chemical environment and geometry. The other 58 describe search energy, ligand shape, position in the box and agreement with low-energy placements. We [refitted each subset](decompose.py) on the same 7,063 training examples. An earlier equation selected the same difficult training alternatives for every subset. In validation each equation independently scored every candidate. All rows use fixed coordinates, with no voting or force corrections.

| Inputs to the equation | Weights | Cross-docking | Redocking | Within 2 Å out of 11,965 | Mean by protein |
|---|---:|---:|---:|---:|---:|
| Search energy, shape, box and agreement | 58 | 1,489 | 790 | 2,279 | 24.8% |
| Basic contacts and local geometry | 355 | 2,229 | 1,155 | 3,384 | 34.7% |
| Basic contacts plus solvent exposure | 451 | 2,375 | 1,202 | 3,577 | 34.7% |
| Basic contacts plus detailed chemical environments | 751 | 2,399 | 1,190 | 3,589 | 38.1% |
| All physical terms | 847 | 2,470 | 1,229 | 3,699 | 39.8% |
| Full score without box terms | 898 | 2,482 | 1,218 | 3,700 | 38.9% |
| Full score without solvent exposure | 809 | 2,564 | 1,250 | 3,814 | 38.1% |
| Full score without pose agreement (Jetty) | 859 | 2,617 | 1,309 | **3,926** | **39.9%** |
| Full score (Nacre) | 905 | 2,614 | 1,286 | 3,900 | 39.7% |

The physical measurements carry most of the signal. Adding them to the 58 other terms gained 1,621 cases. Adding the 58 terms to the physical measurements gained 201 cases, about the same as adding the seven box terms to the rest of the equation. The search used the same box in every row. Equal weighting by protein reduced the apparent advantage of the 905-term score over the physical terms alone to −0.05 percentage points.

Solvent exposure helped even when we removed every search and box term. The extra 96 measurements raised recovery by 110 cases over the 751-term equation, or +0.92 points (95% interval +0.32 to +1.44). The corresponding difference with equal weight by protein was +1.72 points (+0.27 to +3.59).

We found little evidence that the 46 agreement terms helped in this setting. Removing them and refitting gained 191 cases and lost 165. The [paired result](evidence/decompose.csv.gz) was +0.22 points (−0.14 to +0.51). Jetty can score a candidate without calculating its agreement with the 48 lowest-energy poses. This is a separate question from whether voting after ranking improves the result.

## What a better score buys

We kept each candidate set fixed on 2,707 validation cases from 128 protein accessions. The first three equations below rank candidates before any coordinate changes. The [decision table](evidence/fits.csv.gz) records each comparison on the same cases.

| Treatment | First pose within 2 Å |
|---|---:|
| Native search order | 371 |
| Fit 367 contact and geometry terms | 800 |
| Add 46 terms measuring agreement between poses | 811 |
| Let similar poses vote, discounting near-duplicates | 853 |
| Allow two force updates with flexible bonds | 908 |
| Resolve contacts by ligand atom type and receptor environment | 936 |
| Refit using high-scoring wrong poses and a lower penalty | **946** |
| Further fit through the voting step | 910 |

The 367-term score lost 119 recoveries when we removed the radial interactions and 91 when we removed the local packing and chemical environment terms. We left all other coefficients fixed. These differences measure the effect of removing information from one fitted equation. A refit could compensate for some of the loss.

The two force updates gained 65 cases and lost 10. The fit through the voting step, [Regatta](regatta.py), illustrates why we use a separate validation set. It reduced the training objective and still lost 36 recoveries on validation. The margin over the preceding fit was −1.33 percentage points, with a 95% interval of −2.51 to −0.38 points when resampling whole protein accessions.

Across these cases, the raw search found a pose within 2 Å somewhere in the pool 1,950 times. Before voting and force updates, the 413-term score retained one in its top nine 1,313 times and in its top 128 1,815 times.

## What another search buys

We changed the search on a different set of 1,600 validation cases from 119 protein accessions. The [case records](evidence/search.csv.gz) cover both experiments in this section. Each comparison uses identical boxes and query inputs. The cohorts come from different parts of the same validation split. Some proteins occur in both.

With 413 energy terms and 68 force coefficients, a single full search recovered 575 first poses. Repeating it with a different seed raised that to 589. Adding fragment and contact starts to the second search gave 585. Adding alternative low-strain ligand conformations as well gave **622**. The gain of 47 over a single search comprised 104 wins and 57 losses. A local average restricted to translations, rotations and rotatable bonds brought the count to 640.

We then kept the more detailed 917-term energy and the local average fixed. Two half searches use different starting conformations and placement strategies. Only the second search changes grid spacing in the last row.

| Search | Any raw pose | First pose after voting and motion |
|---|---:|---:|
| One full search at 0.375 Å | 1,303 | 600 |
| One full search at 0.60 Å | 1,305 | 613 |
| Two half searches, both at 0.375 Å | 1,344 | 635 |
| Two half searches, 0.375 Å and 0.60 Å | **1,348** | **650** |

The 50 additional recoveries over a single fine grid came from 131 wins and 81 losses. Resampling protein accessions gave a 95% interval of +1.12 to +5.01 percentage points for the pooled difference. Giving each accession equal weight gave +3.99 points with a wider interval of −0.48 to +8.58. Changing the spacing of a single grid alone gained 13 cases, with an interval that included zero. These runs use two uniform grids. They do not establish a benefit from locally adaptive grid spacing.

| Which raw searches found a pose within 2 Å? | Cases | Two grids won | One fine grid won |
|---|---:|---:|---:|
| Both | 1,247 | 109 | 78 |
| Two grids only | 101 | 21 | 0 |
| One fine grid only | 56 | 0 | 3 |
| Neither | 196 | 1 | 0 |

A force update can move a candidate across the 2 Å threshold. This happened once even though neither raw pool contained a qualifying candidate. When both pools already had a good pose, the two-grid approach gained a net 31 first poses. Those gains can reflect changes in the quality and distribution of candidates as well as ranking.

### An extra search and a different interaction field

With the same 1,600 validation cases, we held the first two searches fixed and used Tack's refitted coefficients. A third search used the alternative conformers again, with a different random seed and a 0.45 Å grid. In a separate run we also applied the fitted pair forces to this grid. The [search results](evidence/current.csv.gz) and [shortlist results](evidence/third.csv.gz) use the same cases.

| Search | Any candidate | Among top 128 | Highest score | After voting | After two force steps | After local averaging |
|---|---:|---:|---:|---:|---:|---:|
| Two grids | 1,348 | 1,261 | 593 | 627 | 647 | 656 |
| Add a third grid | 1,387 | 1,260 | 611 | 650 | 671 | **681** |
| Add the third grid with fitted pair forces | 1,375 | 1,265 | 623 | 655 | 664 | 677 |

The extra search found a good pose for 39 more cases. The number of cases with a good pose in the top 128 stayed almost identical. The final first pose improved by 25 cases (66 gains and 41 losses). This gave a pooled increase of 1.56 points, with a 95% interval of +0.17 to +2.77. Giving each protein equal weight changed the estimate to −0.44 points (−3.57 to +2.24). The additional search helped some well-represented proteins. The data leave considerable uncertainty about other proteins.

The force-guided grid improved the initial selection by 12 over the ordinary third grid. After voting and coordinate changes, it finished four cases behind. This comparison gives little reason to add the forces to the search itself.

### Can we learn better voting rules?

We held Tack's equation and the pose pools fixed. The [Foresail experiment](foresail.py) tuned five continuous voting settings on 6,949 training examples. The number of voters stayed at 128. We then tested the settings on all 11,965 validation examples before moving any atoms. The original rule recovered 3,967. The three fitted alternatives recovered [3,790, 3,790 and 3,821](evidence/voting.csv.gz). Even the best of those three lost 146 recoveries. We kept the original rule.

## Recompute the counts

```bash
python -m benchmarks.plumbline.validation calibration
python -m benchmarks.plumbline.validation decompose
python -m benchmarks.plumbline.validation scale
python -m benchmarks.plumbline.validation fits
python -m benchmarks.plumbline.validation search
python -m benchmarks.plumbline.validation current
python -m benchmarks.plumbline.validation third
python -m benchmarks.plumbline.validation voting
```

The [reader](validation.py) verifies each ordered pair against the registered external validation split. The first cohort contains the validation rows from the first 10,000 entries. The second contains the next 1,600 validation rows. Each column records whether that method met the 2 Å criterion. The pool and top-k columns record whether any candidate in the specified set met it. Those columns are diagnostics and never enter the score. Each interval uses 10,000 paired bootstrap samples over accessions. They describe these data and do not adjust for the number of alternatives tried.
