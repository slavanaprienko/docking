# Which designs went to validation?

We chose one configuration per engine using the five training folds. We ranked designs by cross-docking success averaged over protein groups. The [study plan](STUDY.md) predates the first search. The individual experiments below were exploratory. Their intervals describe variation across groups and do not correct for trying several designs.

All numbers on this page refer to **training data**. Each prediction came from a round that excluded the example’s entire protein group and any additional purged cases. We never put an excluded example into a round by taking the complement of its check list.

## What worked

The biggest improvement came from **which pose we put first**. Rill had a candidate within 2 Å in 2,937 of 3,521 cross-docks. It put one first in 1,408. Holding that pool fixed, Flint’s linear score gained 502 cases and lost 230. Its group-average improvement was 14.0 percentage points. The paired 95% interval was +9.0 to +19.6 points.

The table measures geometry before physical checks. The count columns give cumulative hits, including all cases within the tighter cutoff.

| Method | Cross-docking, mean over 92 groups | Cross ≤2 Å | Cross ≤1 Å | Redocking, mean over 145 groups | Redock ≤2 Å |
|---|---:|---:|---:|---:|---:|
| Rill | 36.79% | 1,408 | 583 | 42.14% | 434 |
| Flint ranking | 50.80% | 1,680 | 711 | 55.73% | 570 |
| Canopy ranking | 52.75% | 1,710 | 720 | 60.55% | 609 |
| Flint with Eddy | 53.50% | 1,721 | 775 | 57.45% | 584 |
| Canopy with Eddy | 54.01% | 1,744 | 794 | 62.53% | 626 |

Eddy moved the already selected pose. With Flint, it gained 50 and lost nine cross-docks at 2 Å. The closer cutoff showed a larger change, with 83 gains and 19 losses at 1 Å. We chose a single full step with ridge 0.02. Half a step, two steps, and stronger regularization gave no clear reason to add complexity. A corrected pose can cross the threshold even when all uncorrected candidates miss.

## Why these settings?

**Rill.** We compared 3,432,192 search attempts with an adaptive schedule that made 6,662,016. The adaptive search kept up to 128 poses for five to eight free torsions and up to 144 for nine or more. In 2,166 cases with fewer than five torsions it reproduced all the original distances exactly. The larger pool had at least one geometric hit on 3,063 cross-docks. This raised the group-average coverage from 80.2% to 84.6%.

**The extra search did help some groups.** With Eddy, adaptive Flint gained 221 cross-docks and lost 157. Adaptive Canopy gained 252 and lost 173. Both improved the pooled counts and redocking results. But the average change across protein groups was −0.15 points for Flint and −0.12 for Canopy. The paired 95% intervals were −3.93 to +3.71 and −3.69 to +3.13 points. We kept the smaller search for all three engines. The adaptive schedule remains a training comparison.

**Flint.** We tested three feature sets, three ridge penalties, and three weights for a vote among nearby poses. The selected score has 628 terms and ridge 0.03. Using a vote of 0.5 yielded 50.94% instead of 50.80%, but it cost 23 cross-docking hits and 1.8 points on the group-average redocking control. We dropped the vote. Explicit residue-name channels, a listwise likelihood fit, and the additional cost of a 60-term solvent-accessible surface calculation did not justify changing this score. With ridge held at 0.03, surface features added 0.23 points.

**Canopy.** We tried 48, 128, and 256 trees and four mixing weights. On the standard search, the 256-tree model did best at equal weight with Flint. The tree score on its own was weaker. The training-fold advantage of the mixed model over Flint after Eddy was only 0.51 points. We sent both to validation to test whether the extra model helped.

## What do the coefficients capture?

Each row below is a fresh fit on the same five training folds. We removed a block of measurements from Flint while leaving candidate generation unchanged. This isolates their incremental value **in the ranker**. It cannot tell us how well search would work without those physical interactions.

| Linear fit before Eddy | Coefficients | Group-average cross-docking ≤2 Å |
|---|---:|---:|
| Full score | 628 | 50.80% |
| Remove explicit box-position terms | 621 | 47.30% |
| Remove internal geometry and strain terms | 593 | 48.12% |
| Remove radial atom-pair terms | 265 | 49.49% |
| Remove two aggregate energy terms | 626 | 50.89% |
| Use only box-position terms | 7 | 19.83% |
| Use only atom-environment terms | 132 | 42.74% |

Removing the two aggregate energy values had little effect. Many detailed features contain related information, and the energy still drives search. The explicit box measurements and internal geometry contributed more. Correlated measurements can substitute for one another. Adding the differences would overstate their combined effect.

**Training volume mattered.** Fitting on a quarter, half, or three quarters of the eligible protein groups gave mean success of 41.6%, 45.2%, and 49.5% across three nested random draws at each size. Using all groups gave 50.8%. Training on new PDB cases alone gave 50.9%. The full training roster also includes 33 historical additions assigned to training by Headwaters. These observations do not establish how the method would scale beyond this dataset.

**Negative control.** We permuted the pose labels within each training case and refit Flint ten times. Group-average cross-docking recovery fell to 4.0–9.1%, compared with an expected 7.8% for uniform random selection. This supports an association between the measurements and pose quality. It cannot rule out every source of leakage.

## Why the two RMSD counts differ

The fast training calculation compares the poses on a graph with aromatic bonds. Headwaters 1.0.0 uses the pinned PoseBusters loader, which reads explicit alternating single and double bonds without reassigning aromaticity. Two geometrically equivalent placements of an aromatic ring can then admit different atom correspondences. This affects distance even before the 20 physical checks.

We found the difference **after freezing the models** and tested the explanation on training cases only. Holding the coordinates fixed, we repeated just the distance calculation on copies with aromaticity assigned. Across 17,876 comparisons (four variants on 4,469 cases), the registered and training calculations disagreed at 2 Å on 243 predictions from 110 distinct cases. On the aromatic copies all 243 disagreements disappeared. The largest remaining RMSD difference was below 0.000032 Å.

For example, the fast calculation put 1,408 Rill cross-docks within 2 Å. The registered calculation counted 1,367, of which 1,350 passed the physical checks. It would be incorrect to attribute all 58 lost hits to physical failures. All validation results use the registered procedure unchanged. See the [correspondence check](correspondence.py) and [counts by method](evidence/correspondence.json).

## Which gains survived the physical checks?

We applied the Headwaters distance calculation and all 20 checks to the first pose on each training fold. The controls below use exactly the same candidate pools. The first two rows isolate the contribution of Flint’s 628 ranking coefficients. The next two are the fitted engines we froze for validation.

| Method | Cross-docking, mean over 92 groups | Cross within 2 Å | Valid cross ≤2 Å | Valid cross ≤1 Å | Redocking, mean over 145 groups | Valid redock ≤2 Å |
|---|---:|---:|---:|---:|---:|---:|
| Rill | 34.34% | 1,367 | 1,350 | 500 | 39.77% | 416 |
| Flint ranking alone | 47.18% | 1,635 | 1,604 | 602 | 53.62% | 551 |
| Flint with Eddy | 47.12% | 1,673 | 1,582 | 642 | 51.94% | 531 |
| Canopy with Eddy | 47.69% | 1,692 | 1,603 | 658 | 55.90% | 567 |

**The linear ranker accounted for most of the gain.** Among 3,521 cross-docks, replacing Rill’s energy ranking with the linear score rescued 489 cases and lost 235. The group-average improvement was 12.84 percentage points, with a paired 95% interval of +7.99 to +18.11. With the same correction on both engines, Canopy gained 192 cases and lost 171 against Flint. Its advantage of 0.57 points has an interval of −1.53 to +2.88.

**Eddy moved more poses close to the target but often moved them too close to the protein.** With Flint it raised the valid 1 Å count by 40. At 2 Å it gained 48 valid hits and lost 70, a group-average change of −0.06 points (−3.45 to +3.30). Of the poses within 2 Å, 84 failed the protein distance check after correction, up from 24. We finished the physical audit after freezing the designs. The ranking-only configuration remains a training control. To test a change to the correction, we would start with the training folds again.

## Validation decision

Use the first full training fit, standard search, fixed seed 17, and one top prediction per case. Rill uses no fitted coefficients. Flint uses its linear score and one Eddy step. Canopy uses the equal mixture of Flint and the 256-tree model with the same Eddy step. No shared postprocessing or rescoring follows. Each engine sees one case at a time.

Report all three results on the complete validation roster. Use physically valid recovery at 2 Å averaged over cross-docking protein groups as the primary comparison. Use the highest observed rate, breaking ties in favor of the simpler model. Report paired uncertainty even if it leaves the ordering unresolved. Keep the release test and external benchmarks outside this study.

[Standard search trials](evidence/folds/first.csv) · [Adaptive search trials](evidence/folds/adapt.csv) · [Paired changes and physical checks](evidence/folds/audit.json) · [Component fits](evidence/effects.csv) · [Exact training recipe](evidence/training.json)
