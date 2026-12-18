# How much does docking add?

We refitted the interaction coefficients that guide native pose search. For screening we supplied a native energy alongside the molecular fingerprint and trained on measured labels from the same assay. Both models are optional.

## Pose recovery with refitted weights

We fitted [one set of coefficients](../../weights/pb-pairwise.fdweights) on 115 human PoseBusters complexes. Within each complex, a pose below 2 Å should outrank a pose at or above 2 Å. The 91 complexes with both kinds supplied 1,424 comparisons. Each informative complex contributed equal weight. The fit kept internal ligand terms fixed and penalized departure from the [CASF starting weights](../../weights/casf-two-range.fdweights). The accession field in the [training table](training.json) identifies each receptor group by a representative complex ID.

The table reports first / top-nine hits after repeating the whole search with `--thorough`. The original and refitted searches used the same starts policy, seed and mode limits. The first three rows use symmetry-aware heavy-atom RMSD below 2 Å. The last row also requires the physical checks to pass.

| Panel | CASF weights | Refit | Vina 1.2.7 |
| --- | ---: | ---: | ---: |
| [32 Astex human complexes](refit-astex.json) | 15 / 23 | 20 / 24 | 15 / 24 |
| [21 unbound receptors, supplied site](refit-apo.json) | 3 / 7 | 3 / 7 | 3 / 5 |
| Same 21, predicted site | 2 / 5 | 2 / 4 | 3 / 6 |
| [24 predicted-site cases, physical checks](predicted-physical.jsonl) | 4 / 8 | 4 / 8 | 4 / 9 |

All 20 first-pose hits from the refit passed the [physical audit](astex-physical.json), as did all 15 first-pose hits for each comparator. Astex excluded the 12 human cases linked to PoseBusters training by accession or exact sequence. Against Vina, the refit gained nine first poses and lost four. The two-sided exact paired p-value is 0.267. The earlier CASF prior, related families and previous work on these datasets limit independence. The benchmark uses Vina's [repaired inputs](../comparison/astex.json).

The two unbound conditions share receptors. Twelve of the 21 accessions occurred in training. On the remaining nine, the refit placed one correct pose first in each condition versus two for Vina. A missing predicted site counts as a miss. The [separate learned selector](selector-apo.json) changed first-pose hits from three to two on the supplied sites and left the predicted-site count at two. The [24-case audit](../deep-search/README.md) searches up to three predicted pockets. It uses a different protocol and excludes poses that fail or lack physical checks.

The [five-fold redocking test](refit-folds.json) refitted the coefficients without any member of the held-out receptor groups. All 115 cases completed. Geometric first hits rose from 55 to 57 and top-nine hits from 93 to 95. Resampling the 102 receptor groups gave a 95% interval of −6.4 to +9.7 percentage points for rank one. All 230 first poses passed the [26 physical checks and separate energy test](refit-folds-physical.json). [Redocking protocol](refit-folds-protocol.json)

## Screening with known assay labels

A fingerprint model can learn which chemical series tend to work in a given assay. We measured what a single Fixed Dock energy adds. For each assay, five folds kept each connectivity parent and achiral Murcko scaffold together. Every prediction came from a model trained on the other four folds. Missing energies fall back to the ligand prediction. The [screen protocol](screen-protocol.json) defines training, ties and score matching.

Each cell counts actives in the first 1% of the pooled held-out rankings. The final two columns use [published scores](https://doi.org/10.1208/s12248-026-01328-6) on matching compound IDs. They received no extra assay training in this table. The public receptor choices differ from ours in several assays. These numbers compare workflows with different information available to them.

| Assay | Slots | Native energy | Fingerprints | Fingerprints + native | AutoDock-GPU | GPU + GNINA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ESR1 antagonist | 40 | 0 | 8 | 10 | 1 | 5 |
| ESR1 agonist | 44 | 0 | 1 | 1 | 0 | 1 |
| PPARG | 42 | 0 | 2 | 3 | 1 | 1 |
| TP53 | 35 | 2 | 9 | 10 | 1 | 1 |
| [Four-assay total](screen-results.json) | 161 | 2 | 20 | 24 | 3 | 8 |
| [Additional MTORC1 assay](screen-mtorc1-results.json) | 331 | 0 | 15 | 16 | 1 | 0 |

Across the first four assays, choosing the top 1% separately inside each validation fold gave 19 hybrid hits versus 18 fingerprint hits in 167 slots. Rounding the cutoff inside each fold creates extra slots. Every assay's paired scaffold-bootstrap interval for the early-hit difference included zero. For the [MTORC1 follow-up](screen-mtorc1-protocol.json), the hybrid gained one early hit but average precision fell from 0.02481 to 0.02448. A single early hit can change the apparent ordering of methods.

[Fold-level results and uncertainty](sensitivity-results.json) · [Sensitivity protocol](sensitivity-protocol.json) · [Shuffled energies](shuffled-native-results.json)

### Comparing scores with equal access to labels

We trained the same classifier on exactly the same 48,866 measured compound–assay rows, retained the original folds and changed only the score column. There were 270 active rows across five assays on four targets. The top 1% of each assay gave 492 slots in total. Average precision (AP) gives each assay equal weight.

| Classifier input | Actives in 492 slots | Mean AP |
| --- | ---: | ---: |
| Fingerprints | 35 | 0.05245 |
| Fingerprints + Fixed Dock | 40 | 0.05896 |
| Fingerprints + AutoDock-GPU | 39 | 0.05914 |
| Fingerprints + AutoDock-GPU and GNINA | 41 | 0.05897 |

The apparent gap between workflows mostly disappeared when all models received the same labels. The [score comparison](score-swap-results.json) used external scores only as independent controls. No published scores enter Fixed Dock inference. Different receptor inputs still limit the comparison. [Protocol](score-swap-protocol.json)

### Can a better ligand model explain the gain?

The strongest shortlist so far used three independent ligand predictors. A [fixed blend](ensemble-protocol.json) combined fingerprint logistic regression, similarity to a known active and gradient boosting. It recovered **48 of 270 active rows in 492 slots**, compared with 35 for fingerprint logistic regression and 40 for that regression with native energy. The blended model's mean assay AP reached 0.1054. Gradient boosting alone had slightly higher AP (0.1084) and recovered 36 actives.

Adding 20% native rank to the blend reduced early hits from 48 to 40. PPARG gained three and ESR1 antagonism lost seven. Scoring each fold separately also favored the ligand blend, 45 hits versus 33. These [exploratory results](ensemble-results.json) reuse the earlier panels. The first ensemble has no structural inputs. Its advantage cannot establish better pose prediction or better docking physics. [Original classifier replay](screen-replay.json)



### Official validation partition

We also evaluated six human assays on the [official LIT-PCBA AVE split](https://lab.drugdesign.unistra.fr/datasets/lit-pcba/). We trained from the T partition after removing duplicate parents and any parent in V. We kept all 27,002 V entries, including 151 active rows and 25 docking failures. Scaffolds can overlap across the official partitions. Earlier screening work used some of these compounds, so this is a retrospective check.

Across 274 slots in the first 1% of each assay, the ligand ensemble found **10 actives**, the fixed blend found **7**, and raw docking found **2**. Requiring an exact match on chemistry, substance ID, measured activity and score availability across methods leaves 19,434 entries and 116 actives. This table sums hits and averages AP and enrichment (EF1) equally across five proteins, combining the two ESR1 assays first.

| Ranking on the matched partition | Hits in 197 slots | AP | EF1 |
| --- | ---: | ---: | ---: |
| Native energy | 2 | 0.0277 | 1.65 |
| Ligand ensemble | 8 | 0.0313 | 7.37 |
| Ensemble with 20% native rank | 6 | 0.0486 | 6.72 |
| Published AutoDock-GPU | 1 | 0.0241 | 3.17 |
| Published AutoDock-GPU plus GNINA | 2 | 0.0278 | 3.49 |

The blend improved average precision over the ligand ensemble by 0.0173 but lost two early hits. The paired 95% interval for the AP gain was −0.0022 to +0.0549 when resampling scaffolds and +0.0013 to +0.0452 when resampling proteins. A small number of proteins and actives limits both estimates. [Protocol](ave-protocol.json) · [Results](ave-results.json) · [Uncertainty](ave-uncertainty.json)

### Individual energy components

We replayed 15,837 leading poses in the four smaller assays. Every score matched the original native output. Adding 16 interaction components to the classifier raised mean AP from 0.0675 to 0.0708 but reduced top-1% recovery from 24 to 23 actives. This experiment used the first pose only. [Design](component-protocol.md) · [Score verification](component-extraction.json) · [Panel results](component-results.json)

## Can the model distinguish receptors?

The [kinase experiment](kinase-protocol.md) held out 122 chemistry groups across 596 compounds and five human kinases. We compared a calibrated model of ligand scores and size with the same model given ten docking energies, two structures per kinase. The [predictions](kinase-results.json) raised mean average precision for activity from 0.327 to 0.356 and recovered 56 versus 54 hits in 150 slots. The paired group-bootstrap interval for the difference in average precision was −0.030 to +0.069. All 31 randomized receptor assignments scored below the correctly assigned model on average precision.

Strict selectivity remained difficult. The hybrid found one selective hit and the original frozen Davis ligand model found four. [Data receipt](kinase-registration.json) · [Prediction receipt](kinase-predictions-receipt.json)

## Reproduce the coefficient fit

Run from the checkout root with the benchmark Python dependencies. Choose a new output filename for each fit.

```sh
python benchmarks/fit_pose_weights.py \
  --data benchmarks/results/transfer/training.json \
  --refit-prior benchmarks/weights/casf-two-range.fdweights \
  --output build/refit.fdweights
cmp build/refit.fdweights benchmarks/weights/pb-pairwise.fdweights
```

Use `--thorough --score-weights build/refit.fdweights` for a fresh search. The [refit protocol](refit-protocol.md) gives the coefficient bounds. The alternate pose selector consumes poses produced with the original CASF weights. Run it separately to reproduce its training conditions.

```sh
cmake --build build --target fixed-dock-pose-terms
build/fixed-dock --receptor benchmarks/structures/3PTB.cif --chain A \
  --ligand benchmarks/components/BEN.cif --center -1.7591 14.4610 16.9158 \
  --size 20 20 20 --threads 4 --seed 1 --modes 9 --thorough \
  --score-weights benchmarks/weights/casf-two-range.fdweights --out build/poses.cif
python benchmarks/pose_selector.py --receptor benchmarks/structures/3PTB.cif \
  --chain A --ligand benchmarks/components/BEN.cif --poses build/poses.cif
```

The JSON reports the selected model and whether the native terms executable matches the training binary byte for byte. A different compiler or target CPU can change that hash.

## Evaluate a labeled assay

Supply a TSV with unique `id`, connected `smiles`, measured `active` (0 or 1) and `native_energy` (lower is better, blank or NA for missing). Use a single assay and consistent receptor preparation. The command writes two held-out scores per compound. Higher scores rank first.

```sh
python benchmarks/pocket_screen.py assay.tsv build/held-out.tsv
```

For a separate unlabeled library, call `fit_screen(smiles, labels, native_energy)` from `benchmarks.pocket_screen`, then call the returned model's `predict(query_smiles, query_energy)`. It returns ligand and hybrid margins in query order. Check ranking quality on held-out controls before using either output.
