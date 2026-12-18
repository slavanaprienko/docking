# Pose selection and selectivity experiments

Two questions guide this work. Can a compound's scores on other proteins help rank it on the intended target? Can a learned selector recover a useful pose that the engine already generated? Both experiments leave default rankings unchanged.

## Selecting compounds

The [earlier PKIS2 result](../comparison/selectivity.json) gave the model two compounds already known to prefer opposite targets. In a screening campaign we have to find those compounds in a library. We therefore rank every compound before reading the activity labels.

The [screening protocol](screen-protocol.json) compares four native rankings on the same five receptors. In each target column, convert the energy to a percentile, where lower is better. Subtract the best percentile on the other four targets. A compound in the 2nd percentile on its target and the 70th or worse everywhere else scores −68 percentage points. A compound in the 2nd percentile everywhere scores zero. Sort from low to high.

This rule favors selectivity. It can discard real binders that act on several targets. Its control panel also matters. An off-target with an unsuitable receptor state could make a compound look more selective than it is. Report retrieval of selective compounds separately from retrieval of all actives.

### Screening results

The [PKIS2 test](screen-results.json) retained 628 of 645 samples. Deduplication left 637 parent compounds. Eight matched Davis or KiRHub parents and one more failed preparation. Of the 628, 33 shared a scaffold or had Morgan fingerprint similarity of at least 0.50 with a prior compound. Only 24 met the strict selectivity rule across the five targets. BRAF had none, so the average precision column covers four targets. Each target received seven slots at 1% and 32 at 5%.

| Ranking | Mean average precision | Hits in 35 slots | Hits in 160 slots |
| --- | ---: | ---: | ---: |
| Raw native energy | 0.0208 | 0 | 1 |
| Best off-target percentile correction | 0.0160 | 0 | 1 |
| Mean off-target energy correction | 0.0105 | 0 | 0 |
| Median off-target energy correction | 0.0111 | 0 | 0 |
| Archived Davis-trained ligand model | 0.1723 | 2 | 11 |

The simple correction failed to improve retrieval. The earlier two-compound test measured a different task. With the looser off-target cutoff, the ligand model still found 28 selective compounds in 160 slots, compared with five each for raw energy and the percentile rule. The next model should test whether pocket geometry adds predictive value to the ligand baseline.

## Choosing poses

The [pose protocol](pose-protocol.json) freezes the nine candidate poses before training. It tests whether contact geometry, energy components and agreement among poses improve first-pose recovery. We group receptors before splitting and learn only from within-complex pose comparisons in the training groups. The evaluation credits a gain only when the selected pose crosses below 2 Å and the original first pose did not. It counts losses symmetrically.

The [held-out predictions](pose-results.json) recovered 61 first poses across 115 complexes, up from 55. The selector moved 16 cases below 2 Å and lost ten native hits. Five folds held out entire receptor groups. The 95% interval for the paired gain ran from −2.7 to +13.6 percentage points across 102 receptor groups. Related proteins can still occur in different folds.

The best possible selector on this panel could recover 93 of 115 complexes. The native first pose already recovers 55. For the remaining 22 complexes, the search must generate better candidates.

### Transfer to Astex

We fitted the [frozen selector](frozen-pose-selector.json) on all 115 cases and excluded 12 of 44 human Astex complexes linked to training by accession or exact sequence. On the remaining 32, first-pose hits increased from 15 to 18. Five improved and two regressed. The 95% interval for the paired gain spans −6.25 to +25 percentage points. At most 23 cases had a hit in the candidate pool. This [transfer test](astex-results.json) leaves possible family and ligand similarity across datasets. Both searches used known sites. [Protocol](astex-protocol.json)

## Before changing the default

These small panels guide development. A release decision needs a locked model on unseen receptor families and chemical series. Compare against the original engine, a ligand-only model and a model given shuffled receptors. Require gains in early retrieval on measured inactives and physically valid first-pose recovery. Include preparation failures, report differences by target with uncertainty, and keep the cost of scoring off-targets in the runtime budget.

## Transfer baseline

The [BayesBind v1.5 pilot](bayesbind.md) compared strong positives to unlabeled random background. The default engine scored all 2,702 compounds in ten evaluable human test pockets. ESR1 reached the preparation timeout while RDKit embedded a 19-membered macrocycle, before docking began. Macro AUROC was 0.480, mean recall in the first 5% was 4.34%, and mean raw enrichment was 0.84. These [per-pocket results](bayesbind.json) use a subsample and a study-specific metric. They cannot be compared directly with an official benchmark score.

## Reproduce the four native rankings

Use a tab-separated matrix with one row per unique compound. The first column holds the compound ID. Give each remaining column a unique target name and supply a finite energy for every cell. Lower energies rank first. For a quick check from the repository root, run

```sh
printf 'compound\tX\tY\tZ\nA\t-8\t-4\t-5\nB\t-7\t-8\t-9\nC\t-6\t-7\t-6\n' > build/matrix.tsv
python benchmarks/selectivity.py build/matrix.tsv --output build/ranks.csv
```

The CSV lists each target, method, rank and compound ID. The four rankings reproduced all 12,560 positions in the archived five-kinase experiment. This tool does not infer missing scores or use activity labels.

## Decoy panels

The default engine ranked every ID in three [DUD-E panels](dude.json) and three [DEKOIS 2.0 panels](dekois2.json) at the crystal pocket. Multiple states of an ID contribute its best score. These panels use presumed inactive decoys. Their enrichment does not estimate the yield on an experimental library.

| Panel | IDs | Actives in top 1% / slots | EF1 | AUROC |
| --- | ---: | ---: | ---: | ---: |
| DUD-E FABP4 | 2,796 | 3 / 28 | 6.37 | 0.662 |
| DUD-E ESR1 | 21,046 | 69 / 211 | 17.97 | 0.750 |
| DUD-E PPARG | 25,740 | 59 / 258 | 12.16 | 0.776 |
| DEKOIS PARP1 | 1,205 | 1 / 13 | 2.32 | 0.739 |
| DEKOIS HSP90α | 1,214 | 0 / 13 | 0.00 | 0.454 |
| DEKOIS AR | 644 | 3 / 7 | 6.90 | 0.712 |

DUD-E had 28 preparation failures and one docking failure across 49,649 records. An invalid rotatable bond interrupted PPARG. Recovery retained 9,856 scores, checked eight overlapping scores byte for byte and resumed after the failed decoy. DEKOIS had two preparation failures. IDs with no successful score stayed at the bottom.
