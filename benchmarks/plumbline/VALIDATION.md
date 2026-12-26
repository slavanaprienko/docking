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

## Measuring the fit between surfaces

We replaced the outermost band of atom-pair distances with either the amount of solvent-accessible surface buried on binding or the fit between the van der Waals surfaces. To include both, we also removed the next outermost band. Each replacement exchanges 108 distance coefficients for 96 surface coefficients. The [2,707 validation cases](evidence/direct.csv.gz) use identical candidate pools and the same force correction.

| Physical terms | Score weights | After voting | After two force updates |
|---|---:|---:|---:|
| Four distance bands | 917 | 883 | 936 |
| Solvent exposure | 905 | 919 | 967 |
| Direct surface fit | 905 | 920 | 970 |
| Both surfaces | 893 | 942 | **997** |
| Four bands, refit on difficult poses | 917 | 894 | 946 |
| Solvent exposure, refit | 905 | 937 | 985 |
| Both surfaces, refit | 893 | 947 | **1,004** |

The first comparison gained 121 cases and lost 60 when we exchanged the two outer bands for both surfaces. The refit gained 126 and lost 68. For the refit, the pooled difference was +2.14 percentage points (95% interval +0.74 to +3.43). Giving each protein equal weight yielded +2.06 points (+0.17 to +4.08). Adding direct contacts to an equation that already had solvent exposure gave a smaller gain of 19, with an interval that included zero.

### More structures or better physics?

We repeated the solvent comparison on the [full 11,965 cases](evidence/surface.csv.gz), including the 2,707 above. Each row uses the same force model for both columns. The final row uses more training data for both the score and the forces.

| Training | Four distance bands | Replace the outer band with solvent exposure | Net gain |
|---|---:|---:|---:|
| 7,063 cases | 4,149 | 4,243 | 94 |
| 7,063 cases, refit on difficult poses | 4,203 | 4,302 | 99 |
| 31,658 cases, refit on difficult poses | 4,246 | 4,323 | 77 |

On the middle row the solvent terms gained 395 cases and lost 296 (+0.83 percentage points, 95% interval +0.14 to +1.44). Before the force correction, they gained a net 102 cases. Of the final 99 additional hits, 60 came from the 9,258 examples outside the original comparison. These additional cases include proteins from the original set.

In the solvent model, scaling up the training data gained 264 cases and lost 243 (+0.18 points, −0.48 to +0.92). The larger fit helped some proteins and hurt others. The evidence for adding solvent exposure was stronger than the evidence for increasing the number of training cases.

The [full surface comparison](evidence/contour.csv.gz) also measures direct contact between the van der Waals surfaces. In the first row above, using that measurement alone raised recovery from 4,149 to 4,271. Combining it with solvent exposure reached **4,390** with 24 fewer weights than the distance equation. The net gain of 241 came from 553 wins and 312 losses (+2.01 points, 95% interval +1.23 to +2.79). Before the force update, the net gain was 234.

After refitting on difficult poses, both surfaces together gave 4,389 recoveries with the smaller training set. The [larger fit](evidence/volume.csv.gz) reached 4,410. Its 21 extra hits amount to +0.18 points (−0.33 to +0.70). On the same 11,965 cases, the 410-weight Lugsail score reached 4,236 against 4,203 for the 917-weight Tack score. The interval for that difference spans −0.97 to +1.38 points.

### How small can the equation be?

On [the same 2,707 cases](evidence/compact.csv.gz), Lugsail recovered 67 more first poses than Wake with three fewer weights. The difference was already 58 cases before moving any atoms. The scores below use the same search candidates, voting rule and force correction. Their fitting procedures differ, so the comparison measures the complete scoring equations.

| Equation | Score weights | After voting | After two force updates |
|---|---:|---:|---:|
| Wake | 413 | 853 | 908 |
| Scull | 302 | 881 | 936 |
| Lugsail | 410 | 911 | 975 |
| Tack | 917 | 894 | 946 |
| Cove | 893 | 947 | 1,004 |

Scull and Lugsail both measure solvent exposure and the fit between surfaces. Adding one band of 108 chemical contact terms to Scull gained 107 cases and lost 68 (+1.44 percentage points, 95% interval +0.34 to +2.45). Lugsail trailed Cove by 29 recoveries. The interval for Cove's advantage extended from −0.15 to +2.45 points. The comparison with Wake was clearer, at +2.48 points for Lugsail (+1.21 to +4.20).

### What do the two surfaces have in common?

We removed the 46 pose-agreement terms from Cove and refit the remaining 847 terms. Each row then adds one set of measurements to that starting equation. Each fit used 7,063 training examples, the same search on 2,707 validation cases and the same 68 force coefficients. The [case results](evidence/substitutions.csv.gz) distinguish selection from the two subsequent force updates.

| Additional measurements | Score weights | After voting | After two updates |
|---|---:|---:|---:|
| None | 847 | 944 | 996 |
| Agreement with low-energy poses | 893 | 947 | 1,004 |
| Internal ligand strain | 881 | 953 | 1,010 |
| Chemical contact specificity | 919 | 955 | 999 |
| Contrast with other candidates | 899 | 940 | 989 |
| **Area by pair of chemical types** | **911** | **969** | **1,020** |

[Meniscus](ARCHITECTURE.md#which-chemical-groups-face-one-another) gained 54 and lost 30 against the 847-term score. The gain was 0.89 percentage points, with a 95% interval of +0.25 to +1.56. Giving each protein equal weight yielded +1.37 points (+0.20 to +2.87). The net gain was 25 before the force updates and 24 after. The paired areas helped choose which pose to move. These intervals describe individual comparisons among several ideas tested on the same validation split.

### Can we get useful gains from fewer than 100 score weights?

Sprit refits Skiff's 94 weights using the mistakes of the initial fit. On the [same 2,707 cases](evidence/small.csv.gz), with identical voting, it recovered 790 against Skiff's 777. Two alternative equations used 88 weights each. Coracle recovered 775 and Davit recovered 770. These counts exclude the separate 68-term force field. Adding that field to Sprit increased the count to 855 and put the model beyond 100 parameters.

### Does the frequency of each protein in training matter?

We held the candidates, starting coefficients and training examples fixed. [Before voting or coordinate updates](evidence/balance.csv.gz), equal weighting per example gave 4,019 hits on 11,965 validation cases. The usual partial correction for protein frequency gave 4,000 and the stronger capped correction gave 3,955. The 19-case gain for equal weighting corresponds to +0.16 points (−0.13 to +0.46). We kept the usual weighting.

### Does moving a pose twice improve precision?

The [first force update](evidence/sandbar.bins.csv.gz) helped at every tolerance. The second update traded precision for a small gain near 2 Å. Sandbar used the same winning candidate throughout this experiment, before any averaging of nearby poses.

| Flexible force updates | Within 0.5 Å | Within 1 Å | Within 1.5 Å | Within 2 Å |
|---|---:|---:|---:|---:|
| None | 76 | 1,098 | 2,736 | 4,187 |
| One | **116** | **1,296** | **2,987** | 4,396 |
| Two | 93 | 1,206 | 2,967 | **4,410** |
| Three | 66 | 1,092 | 2,883 | 4,384 |

At 2 Å, the second step gained 69 cases and lost 55 (+0.12 points, 95% interval −0.16 to +0.37). At 1 Å it gained 66 and lost 156 (−0.75 points, −1.14 to −0.40). These 11,965 cases measure geometry alone. The [public table](RESULTS.md#how-close-is-the-first-pose) applies the 20 physical checks at each tolerance.

### Can we improve placement without changing the selected pose?

On [1,600 external cases](evidence/precision.bins.csv.gz) we locked the candidate order from Cove. Each row applies the specified force updates and the same local averaging procedure. The two-step Leeway control reproduced the earlier Cove decisions on all 1,600 cases at 2 Å. All five fields have 68 coefficients each.

| Motion after selection | Within 0.5 Å | Within 1 Å | Within 1.5 Å | Within 2 Å |
|---|---:|---:|---:|---:|
| Local averaging alone | 31 | 252 | 503 | 677 |
| Leeway, one step | 26 | 256 | 524 | 689 |
| Leeway, two steps | 15 | 219 | 502 | **695** |
| Pendulum, two steps | 27 | 253 | 518 | 691 |
| Binnacle, two steps | 35 | 262 | 525 | 693 |
| Sextant, two steps | 37 | 274 | **528** | 691 |
| Astrolabe, two steps | **40** | **275** | 527 | 690 |

Pendulum refits the field on the new candidate lists. Binnacle gives greater weight to poses near the experimental coordinates. Sextant also learns from the error remaining after one Leeway step. [Astrolabe](astrolabe.py) adds a restoring force objective. We displaced each training ligand in opposite directions and trained the field to push it back. We also penalized movement at the experimental coordinates. The [training record](weights/astrolabe-force.run.json) covers 6,857 complexes. A prediction uses only the new [68 weights](weights/astrolabe-force.json) for motion.

At 1 Å, Astrolabe gained 62 and lost six relative to two Leeway steps (+3.50 percentage points, 95% interval +2.08 to +5.25). Taking one Leeway step instead of two already gained 37 hits on net. Against that stronger control at 1 Å, Astrolabe gained 23 and lost four (+1.19 points, +0.51 to +2.01). Sextant came within one hit of Astrolabe. The specific contribution of the synthetic displacements remains uncertain. At 2 Å Astrolabe gained seven and lost 12 compared with two Leeway steps (−0.31 points, −0.83 to +0.30). These comparisons use geometry alone.

### Is search or ranking limiting recovery?

We scored every candidate in [11,965 validation cases](evidence/coverage.csv.gz) with the two refitted surface equations. Each count asks whether any candidate in the specified set was within 2 Å, before voting or moving the ligand. Both rows use the same single search.

| Score | First | Top 9 | Top 50 | Top 128 | Entire search |
|---|---:|---:|---:|---:|---:|
| Nacre | 3,900 | 6,204 | 7,638 | 8,167 | 8,674 |
| Cove | 4,000 | 6,250 | 7,696 | 8,218 | 8,674 |

Cove's first choice missed 7,965 cases. In 4,218 of them a good candidate was already in the first 128. Another 456 had one deeper in the search. The remaining 3,291 included four failed searches. The physical validity of these candidates is unknown.

### Can a water molecule bridge a gap?

[Littoral](../../docking/plumbline/littoral.py) searches for a position where a water molecule could connect two polar groups without colliding with their neighbors. It uses no observed water coordinates. We added 48 terms to the 859-term solvent equation that omits agreement between poses. In both conditions we refitted the score.

On [2,707 validation cases](evidence/water.csv.gz), possible water bridges increased recovery from 978 to 987. With training focused on difficult poses, the count rose from 984 to 989. The latter gain consisted of 32 wins and 27 losses (+0.18 points, 95% interval −0.38 to +0.70). We have little evidence that these additional calculations improve pose recovery.

## Which contacts should the score use?

The same two searches produced all the candidates below. We measured contacts at the original coordinates and again after two force updates. In each column we ranked the poses with a different combination of these measurements. Every prediction still received the force updates and local averaging. The [paired records](evidence/backstay.csv.gz) cover 1,600 cases across 119 protein accessions.

| Score | Original contacts | Average of both | Updated contacts |
|---|---:|---:|---:|
| Tack | 656 | 648 | 610 |
| Refit on the original contacts | 640 | 628 | 589 |
| Refit on the average | 633 | 644 | 597 |
| Refit on updated contacts | 637 | 651 | 624 |
| Average plus contact mechanics | 668 | 664 | 614 |
| Pennant, fit to separate good poses from misses | 681 | 662 | 632 |
| Jib, Pennant with contact mechanics | **694** | 684 | 644 |

Moving a pose can improve the coordinates and erase evidence about which pose to select. For Tack, using only the updated contacts lost 46 first poses. For Jib, the strongest combination used the original contact measurements together with the mechanical constraints calculated after movement. The mechanical terms describe how contacts oppose translation and rotation.

Pennant and Jib trained on the same 6,002 examples containing both a correct pose and a miss among the 128 candidates. Jib replaced the outermost 108 distance terms with 96 mechanical measurements. That change gained 47 cases and lost 34, a net +0.81 percentage points (95% interval −0.19 to +1.96). The difference between Tack and Jib was larger, with 94 wins and 56 losses (+2.38 points, +0.50 to +4.26). It also includes the new training examples and objective. Weighting each accession equally reduced the latter estimate to +0.55 points (−3.17 to +3.78). We chose this configuration after examining these comparisons.

The [search diagnostics](evidence/nominations.csv.gz) locate the gain. The raw search contained a candidate within 2 Å in 1,348 cases. Tack kept one in its 128 candidates 1,261 times and Jib 1,255 times. Before voting and coordinate updates, the first candidates succeeded 593 and 603 times respectively. Jib made more successful final choices despite the slightly smaller number of cases with a good candidate on its shortlist.

### Do internal rotations help identify the correct pose?

The [repeat](evidence/rigging.csv.gz) reproduced every decision for Tack, Pennant and Jib under each of the three rules for scoring contacts. The [training flags](evidence/rigging-membership.csv.gz) reproduce the ordered list of 6,002 examples used to fit both Pennant and Jib. We then tried three changes. The initial selection uses the contact terms alone. The final selection adds mechanical terms and voting, then returns the adjusted coordinates.

| Equation | Within 2 Å among 128 | First by contacts | First after voting and movement |
|---|---:|---:|---:|
| Jib | 1,255 | 603 | 694 |
| Jib fitted on original contacts | 1,260 | 585 | **701** |
| Shackle, remove agreement with other poses | 1,253 | 607 | 694 |
| Downhaul, add 42 terms for internal rotation | 1,252 | 607 | 694 |

Fitting Jib on the original contacts reduced recovery before voting by 18 cases. After voting and movement it gained 36 and lost 29 relative to Jib (+0.44 percentage points, 95% interval −0.59 to +1.33). The change from Shackle to Downhaul gained nine and lost nine. These data give little reason to pay the extra cost of the torsion calculation.

### When several atoms compete for the same hydrogen bond

[Clasp](ARCHITECTURE.md#can-several-partners-use-the-same-polar-site) limits the total strength assigned to contacts that share a polar atom. Its 48 additional terms also measure competition with internal bonds and exposure to water. We refit all 907 coefficients on the same 6,002 training examples as Shackle, with the same loss and regularization. Both equations start with the same score. The [validation file](evidence/clasp.csv.gz) reproduces all 11 columns shared with the preceding experiment.

| Equation | Good pose among 128 nominees | First nominee | Cross-docking after selection and movement | Redocking after selection and movement | Combined |
|---|---:|---:|---:|---:|---:|
| Tack | 1,261 | 593 | 442 / 1,173 | 214 / 427 | 656 / 1,600 |
| Shackle | 1,253 | 607 | 475 / 1,173 | 219 / 427 | 694 / 1,600 |
| Clasp with 48 weights set to zero | 1,248 | 583 | 460 / 1,173 | 219 / 427 | 679 / 1,600 |
| Latch | 1,248 | 585 | 498 / 1,173 | 226 / 427 | 724 / 1,600 |
| Clasp | 1,248 | 583 | 500 / 1,173 | 226 / 427 | **726 / 1,600** |

The initial shortlist lost five recoveries and the first nominee lost 24. The gains came in the second stage, which evaluates the additional contacts on the nominees, applies the mechanical score, combines votes and adjusts the coordinates. Clasp gained 42 cases and lost 10 against Shackle. The difference was +2.00 percentage points (95% interval +1.26 to +2.82). Weighting the 119 protein accessions equally gave +1.78 points (+0.12 to +3.95). These results measure geometry within 2 Å. They do not include the 20 physical checks.

We tested two explanations for the gain in a [second run](evidence/latch.csv.gz). With the candidates and 859 other weights fixed, turning on the 48 polar terms gained 59 cases and lost 12 (+2.94 points, 95% interval +1.91 to +3.82). This measures how much the fitted equation relies on those terms. The comparison with Shackle measures what happens when the other weights can adapt to their absence.

Latch limits polar contacts independently at each end of a bond. Clasp assigns both ends the same share. They recovered 724 and 726 cases respectively, with nine gains and seven losses for Clasp (+0.13 points, −0.36 to +0.66). Both rules helped. These data give little reason to prefer one way of sharing contact strength.

### Fitting the contact score before or after movement

We repeated the contact experiment with Cove’s solvent and surface measurements. These [1,600 validation cases](evidence/taffrail.csv.gz) use the same two searches as Jib. The original pool contained a good pose in exactly the same 1,348 cases. All new equations trained on the same 6,017 examples drawn from the first 10,000 entries in the roster. Each targets the pose after two force updates. The distinction is where we measure the contacts when fitting the weights.

At prediction time every row below uses contacts measured at the original coordinates. The mechanical terms describe resistance to motion at the updated coordinates. All poses receive the same two force updates and final local average.

| Equation | Contacts used in fitting | Cross-docking out of 1,173 | Redocking out of 427 | Total |
|---|---|---:|---:|---:|
| Cove control | Original | 477 | 218 | 695 |
| Spar | Average | 475 | 223 | 698 |
| Taffrail | Average | 469 | 219 | 688 |
| Taffrail | Original | 492 | 220 | **712** |
| Stays | Original | 480 | 220 | 700 |
| Vang | Original | 481 | 218 | 699 |

Taffrail adds 15 mechanical terms to Spar. Stays removes the 46 pose-agreement terms from Taffrail, and Vang adds 42 torsion terms to Stays. Fitting Taffrail on the original contacts gained 39 cases and lost 15 compared with fitting it on the average. The net gain was 1.50 percentage points (95% interval +0.63 to +2.45). The 119 protein accessions vary in size. Giving each equal weight changed the difference to −0.12 points (−2.24 to +1.42). Against Cove the pooled advantage was smaller, 17 cases (+1.06 points, −0.33 to +2.49).

### Do changes in surface area help?

The Stays equation recovered 700 first poses out of 1,600. We added 48 terms to measure how the contact and solvent-exposed areas vary, then refitted each equation on the same training lists. [Surge](../../docking/plumbline/seiche.py) compares each pose before and after a force update. Seiche compares neighboring poses before the update. Ripple compares them after it. These calculations run on the 128 nominees.

Surge and Seiche each recovered 710 poses. Ripple recovered 707. Seiche [gained 18 cases and lost eight](evidence/seiche.csv.gz) compared with Stays, a difference of +0.63 points (95% interval +0.08 to +1.25). With equal weight per protein the difference was +0.71 points (−0.13 to +1.68). All three gains were small compared with the gain from adding polar terms to Shackle.

### Does fitting at several distances sharpen the first pose?

Vernier fits the same equation as Taffrail and uses the same training candidates. It assigns part of the training loss to pairs of poses on opposite sides of 1 and 1.5 Å, in addition to the usual 2 Å comparisons. Both runs use the original contacts. The [1,600 paired validation cases](evidence/vernier.bins.csv.gz) reproduced all the earlier Cove and Taffrail decisions at 2 Å.

| Training objective | Within 0.5 Å | Within 1 Å | Within 1.5 Å | Within 2 Å |
|---|---:|---:|---:|---:|
| Taffrail | 17 | 227 | 516 | 712 |
| Vernier | 18 | 228 | 510 | 709 |

At 1 Å, Vernier gained three cases and lost two. At 2 Å it gained six and lost nine (−0.19 percentage points, 95% interval −0.88 to +0.37). Changing the training tolerances did little for precision. Changing how we move the winning pose had a larger effect in the [motion study](#can-we-improve-placement-without-changing-the-selected-pose).

## What happens when we generate more poses?

We tried two ways of increasing the number of candidates in the same box. One adds local changes to the ligand’s torsion angles. The other repeats the search with fresh initial conformers. Both use the same 1,600 validation cases. Each experiment has its own scoring equation, so compare rows within a table.

### Flexible proposals

With the Cove score, extra proposals helped the search reach finer detail. Combining the two local changes and a third grid produced a pose within 1 Å in 866 cases. The third grid alone did so in 688. At 2 Å the larger pool lost much of its advantage during ranking.

| Search | Pool within 2 Å | Best 128 before voting | Top nine | First pose | First pose within 1 Å |
|---|---:|---:|---:|---:|---:|
| Two grids | 1,348 | 1,268 | 943 | 695 | 219 |
| Add a third grid | 1,387 | 1,276 | 952 | 715 | 217 |
| Add torsion scans | 1,392 | 1,103 | 910 | 714 | 247 |
| Add branches from other poses | 1,395 | 1,109 | 896 | 704 | 235 |
| Three grids and both local changes | 1,424 | 1,080 | 912 | 704 | 243 |

Comparing the last row with the third grid alone, the [extra proposals](evidence/marlinspike.bins.csv.gz) improved first-pose recovery at 1 Å by 1.63 percentage points (95% interval +0.34 to +3.13). At 2 Å the difference was −0.69 points (−2.82 to +1.73). Changing [how nearby poses vote](evidence/outrigger.bins.csv.gz) on the original three-grid candidates produced 707 to 716 first-pose hits at 2 Å. The original rule recovered 715.

### Choosing distinct alternatives

On the [same 1,600 validation cases](evidence/weir-lanyard.bins.csv.gz), Lanyard’s original shortlist often repeated one binding mode. Compass Rose kept the first pose and used the other slots to cover as many high-scoring alternatives as possible. The number of cases with a pose within 2 Å in the top nine rose from 958 to 1,120. The change helped 177 cases and hurt 15, a gain of 10.13 percentage points (95% interval +8.23 to +12.04 across 119 protein groups). At 1 Å the count fell from 461 to 447.

| Candidates and voting rule | Pool | Voters | First | Top three | Top five | Top nine |
|---|---:|---:|---:|---:|---:|---:|
| Three grids, original vote | 1,387 | 1,279 | 725 | 838 | 898 | 958 |
| Same vote, Compass Rose | 1,387 | 1,279 | 725 | 948 | 1,041 | 1,120 |
| Three grids, defer near-duplicates, Compass Rose | 1,387 | 1,313 | 726 | 959 | 1,042 | 1,123 |
| Add flexible proposals, original vote, Compass Rose | 1,425 | 1,122 | 746 | 954 | 1,037 | 1,094 |
| Add flexible proposals, defer near-duplicates, Compass Rose | 1,425 | 1,255 | 755 | 970 | 1,045 | 1,113 |

All columns count cases within 2 Å. The pool and the 128 voters use uncorrected coordinates. The remaining columns include coordinate updates and local averaging. This study measures geometry only.

The flexible proposals and the change in voting together gained 84 first poses and lost 54 relative to the first row (+1.88 points, 95% interval +0.25 to +3.67). Among 254 ligands with at least eight rotatable bonds, first-pose recovery rose from 69 to 88. The [per-case rotor counts](evidence/archipelago.work.csv.gz) come from the same query graphs in the same order. This subgroup analysis was exploratory.

### Independent rounds of docking

[Archipelago](../../docking/plumbline/archipelago.py) repeats three-grid docking with a new random seed and fresh conformers. The Nacre score chooses 128 candidates per round. Each round contributes equal total weight in the vote. The [full pools](evidence/archipelago.bins.csv.gz) contained a candidate within 2 Å for 1,387 cases in one round and 1,468 cases in three. A suitable candidate reached the vote in 1,265 and 1,351 cases, respectively.

| Search | Cross-docking out of 1,173 | Redocking out of 427 | First pose within 2 Å | First pose within 1 Å |
|---|---:|---:|---:|---:|
| One round | 479 | 214 | 693 | 225 |
| Two rounds | 491 | 224 | 715 | 234 |
| Three rounds | 506 | 222 | 728 | 233 |
| Three rounds with extra credit for agreement | 504 | 222 | 726 | 234 |
| Stop early on agreement or strong support | 494 | 225 | 719 | 238 |

Three rounds gained 81 cases and lost 46 relative to one round. The difference was +2.19 percentage points (+1.03 to +3.46). Giving every accession equal weight produced a wider interval (+3.04 points, −0.16 to +6.38). The [early stopping rule](evidence/archipelago.work.csv.gz) took one round on 297 cases, two on 684 and three on 619, averaging 2.20 rounds. Its gain over one round was +1.63 points (+0.52 to +2.80).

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
python -m benchmarks.plumbline.validation backstay
python -m benchmarks.plumbline.validation rigging
python -m benchmarks.plumbline.validation clasp
python -m benchmarks.plumbline.validation latch
python -m benchmarks.plumbline.validation taffrail
python -m benchmarks.plumbline.validation seiche
python -m benchmarks.plumbline.validation nominations
python -m benchmarks.plumbline.validation direct
python -m benchmarks.plumbline.validation surface
python -m benchmarks.plumbline.validation water
python -m benchmarks.plumbline.validation compact
python -m benchmarks.plumbline.validation coverage
python -m benchmarks.plumbline.validation contour
python -m benchmarks.plumbline.validation volume
python -m benchmarks.plumbline.validation substitutions
python -m benchmarks.plumbline.validation small
python -m benchmarks.plumbline.validation balance
python -m benchmarks.plumbline.resolution sandbar --cutoff 1 --against mode/bend1
python -m benchmarks.plumbline.resolution sandbar --cutoff 2 --against mode/bend1
python -m benchmarks.plumbline.resolution precision --cutoff 1 --against leeway/2/average
python -m benchmarks.plumbline.resolution precision --cutoff 2 --against leeway/2/average
python -m benchmarks.plumbline.resolution vernier --cutoff 1 --against taffrailstart/start/mode
python -m benchmarks.plumbline.resolution vernier --cutoff 2 --against taffrailstart/start/mode
python -m benchmarks.plumbline.resolution marlinspike --against third/first
python -m benchmarks.plumbline.resolution outrigger --against vote/mode
python -m benchmarks.plumbline.resolution archipelago --against original
```

The [reader](validation.py) verifies each ordered pair against the registered external validation split. The first cohort contains the validation rows from the first 10,000 entries. The second contains the next 1,600 validation rows. Each column records whether that method met the 2 Å criterion. The pool and top-k columns record whether any candidate in the specified set met it. Those columns are diagnostics and never enter the score. Each interval uses 10,000 paired bootstrap samples over accessions. They describe these data and do not adjust for the number of alternatives tried.
