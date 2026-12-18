# Fixed-frame refinement on human PoseX

The combined `choice_shift` refinement recovered **278 of 638 cross-docking cases** at rank one, compared with **227** for the frozen full-pool ranker. The prespecified joint endpoint required a symmetry-aware heavy-atom RMSD strictly below 2 Å in the supplied frame and all 26 conditioned PoseBusters checks on the same pose. The paired gain was **8.0 percentage points** by case weighting (95% interval **4.9 to 10.9**) and **6.6 points** by equal reference-receptor-group weighting (**2.8 to 10.8**). There were 63 gains and 12 losses.

## Comparison

The retrospective assessment kept all 638 intended human cross-docks and 222 human redocks. Each case used the supplied receptor frame, known pocket, independent starting ligand and frozen prediction pools. Symmetry-aware heavy-atom RMSD was evaluated against all admissible reference ligand copies. The threshold was strict, with neither prediction-dependent alignment nor a change to the registered reference set. Preparation and prediction failures counted as misses.

| Arm | Cross, 638 | Redock, 222 | Original matched cross, 612 |
| --- | ---: | ---: | ---: |
| Vina 1.2.7, exhaustiveness 8 | 159 / 263 | 102 / 151 | 159 / 263 |
| Frozen full-pool ranker | 227 / 405 | 118 / 187 | 222 / 394 |
| Atom choice alone | 261 / 423 | 128 / 190 | 256 / 413 |
| Rigid shift of the frozen ranker order | 242 / 413 | 119 / 189 | 237 / 402 |
| **Atom choice plus guarded rigid shift** | **278 / 425** | **128 / 191** | **273 / 414** |
| Frozen ranker with earlier ligands | 270 / 431 | 140 / 191 | 262 / 421 |
| Rigid shift of the frozen earlier-ligand order | 282 / 436 | 140 / 193 | 274 / 425 |

Each cell gives first / top-nine joint26 hits. The 612 matched cross-docks are the original cohort in which Vina and all four original Fixed Dock controls succeeded. The three frozen control outcomes used here agree case by case with their entries in the original published fixed-frame table. The original matched redock cohort has 204 cases. Its combined-arm and Vina results are 120 / 181 and 102 / 151, respectively.

On the 612 matched cross-docks, the combined arm versus Vina gained **18.6 points** at rank one (95% interval **8.6 to 29.2**) and **24.7 points** across the top nine (**14.8 to 36.1**). The corresponding equal-group gains were **13.3 points** (**1.4 to 25.4**) and **17.7 points** (**7.1 to 28.6**). The rank-one comparison had 140 gains and 26 losses, and the top-nine comparison had 170 gains and 19 losses.

The [stage-by-stage analysis](CEILING.md#where-did-the-339-first-pose-misses-happen) shows how many hits each step added and lost. For a different endpoint, see [first-pose geometry after alignment](aligned/README.md) and the [model input audit](../posex-inputs/README.md). The [separate potency study](potency/README.md) tested whether polar contacts help order compounds by measured binding strength.

## Frozen methods and physical checks

The atom-choice and rigid models used frozen five-fold ensembles trained on the 905-case development set. The registered overlap audit excluded exact entry, receptor accession and canonical sequence, CCD code, and element-labelled heavy-atom graph overlaps. The baseline comparison and four implementation fixtures were already disclosed. This assessment is a retrospective addendum.

Atom choice reranked distinct native-pool poses from the union of the top 248 evidence and top 128 preference entries. Ties used the archived stable order. The short-pool rule retained the frozen cold ranking when fewer than 24 modes were available. The rigid step adjusted each selected pose at the same rank, with a maximum 0.85 Å heavy-atom RMS movement and an 18° rotation bound when identifiable. The three cold interventions used query and receptor inputs. The `history_shift` intervention applied the rigid step to the frozen historical ranking, which used earlier co-crystals.

The evaluator recorded PoseBusters 0.6.5, RDKit 2026.9.3, NumPy 2.5.5 and Gemmi 0.7.5. Geometry, physical validity alone and their intersection are separate endpoints. The short UFF energy sensitivity used the initial eight-second limit. The long sensitivity used one 120-second retry when the short result was unavailable. Failed or unavailable required checks counted as misses. Under the long UFF requirement the main cross-dock counts remained 278 / 425 for the combined arm and 227 / 405 for the ranker. With the short limit they were 276 / 422 and 227 / 404. The 612-case Vina contrast in the table also has the same hit counts under the long UFF requirement.

## Uncertainty and sensitivity

The paired 95% intervals use 10,000 resamples of whole dependency clusters with replacement, seed 6206. Each draw retains both methods for every sampled case. Equal-group weighting averages outcomes within each reference-receptor group before averaging those group means. The all-intended cross panel has 43 reference groups in 42 dependency clusters. The matched cross subset has 41 groups in 40 clusters. Intervals are descriptive and unadjusted for multiple comparisons.

- Excluding the two cross-docking fixtures gave 276 versus 225 first-pose joint26 hits in 636 cases. Excluding receptor overlap with the earlier 115-case PoseBusters study gave 113 versus 92 in 244 cases, a gain of 8.6 points by case weighting (3.2 to 14.6) and 7.2 points by equal-group weighting (2.0 to 13.3).
- The combined arm improved top-nine joint26 recovery over the frozen ranker by 3.1 points on all 638 cross-docks (1.1 to 5.1). Its first-pose difference against atom choice alone was 2.7 points by case weighting (0.3 to 5.0) and 0.4 by equal-group weighting (−2.7 to 2.7).
- On all 222 redocks, the combined arm versus the frozen ranker gained 4.5 points by case weighting at rank one (0.0 to 9.2) and 2.8 by equal-group weighting (−2.5 to 8.1).
- Shifting the historical ranking yielded 282 versus 270 cross-dock first-pose hits. The difference was 1.9 points by case weighting (−0.5 to 3.9) and −0.4 by equal-group weighting (−3.4 to 1.7). This contrast uses the earlier-ligand inputs of the historical control.

## Recompute

[refinement.csv.gz](refinement.csv.gz) contains one row per public case and arm. Its fields contain public identifiers, group and dependency-cluster labels, registered strata, status codes and binary endpoint outcomes. `geom`, `valid`, `joint26`, `joint8` and `joint120` each have first-pose and top-nine columns. The additional original `default`, `thorough_fitted` and `raw_native` controls preserve the exact matched-cohort definition. [receipt.json](receipt.json) gives source fingerprints, verification counts and the checked contrasts.

Run with Python 3.11 or later and NumPy.

```sh
python analyze.py check
python analyze.py compare choice_shift pool_ranker --panel cross --metric joint26
python analyze.py compare choice_shift vina --panel cross --subset frozen_primary_common_vina --metric joint120
python analyze.py compare choice_shift pool_ranker --panel cross --subset no_pb115_receptor_overlap --metric joint26
python -m unittest test_analyze.py
```

The checker verifies the table digest, outcome hierarchy, status and cohort consistency, and the stored comparisons. It uses the same whole-cluster method for new selections. The benchmark evaluates fixed-frame pose recovery at known pockets on the registered human PoseX panel. [PoseX dataset](https://huggingface.co/datasets/CataAI/PoseX)
