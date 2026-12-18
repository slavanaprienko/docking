# PoseX with known pockets

**On 612 matched cross-docking cases, Fixed Dock recovered a physically valid pose in the first nine for 394 cases (64.4%). Vina recovered 263 (43.0%).** The difference was 21.4 percentage points, with a paired 95% interval of +11.6 to +32.4 points. A user taking only the first pose would have recovered 222 with Fixed Dock and 159 with Vina. That first-pose advantage disappears on the subset without receptor overlap with the earlier human PoseBusters study.

This is a local comparison on human complexes from [PoseX](https://huggingface.co/datasets/CataAI/PoseX). It tests recovery at a known pocket. Activity prediction, blind pocket finding and library enrichment require other tests. The local evaluation uses the supplied coordinate frame. The [official implementation](https://github.com/CataAI/PoseX/tree/3d563881f9744e480e26799bbd9ebf88be1ff435) uses local alignment and a different aggregation. See the [matched comparison with 24 published methods](ALIGNED.md) for the separate aligned results.

## Fixed Dock and Vina with the same starting ligand

A hit requires a symmetry-aware heavy-atom RMSD **below 2 Å** and all physical checks on the same pose. Each cell gives **first / top nine**. The first pair of columns counts failures as misses. The last two require successful predictions from all five methods.

| Method | Redock, 222 | Cross, 638 | Redock, 204 shared | Cross, 612 shared |
| --- | ---: | ---: | ---: | ---: |
| Fixed Dock 0.6 default | 69 / 139 | 116 / 282 | 65 / 131 | 114 / 274 |
| Fixed Dock 0.6 thorough, fitted energy | 97 / 162 | 149 / 303 | 90 / 153 | 145 / 295 |
| Vina 1.2.7, exhaustiveness 8 | 102 / 151 | 159 / 263 | 102 / 151 | 159 / 263 |
| Fixed Dock thorough, native energy | 75 / 141 | 102 / 258 | 71 / 132 | 98 / 248 |
| **Fixed Dock with the full-pool ranker** | **118 / 187** | **227 / 405** | **111 / 178** | **222 / 394** |

The last two rows use identical candidates. Ranking alone rescued 145 first poses and lost 20 across all 638 cross-docking cases. The full pool contained a pose below 2 Å in 526 cases before checking physical validity. Of the 222 redocking cases, 212 had such a candidate. These counts measure geometric coverage before selection and physical checks.

The Fixed Dock methods shared preparation failures on 4 redocks and 14 cross-docks. Vina had 15 preparation failures and 3 timeouts on redocking, plus 26 preparation failures on cross-docking. The Vina command limit was 180 seconds. The matched comparison removes failures for every member of the comparison.

### How much does the result depend on the receptor?

We used 10,000 paired bootstrap samples of entire dependency clusters, with seed 6206. The same draw contains every method for a case. Case weighting gives each complex one vote. Equal-group weighting first averages within the reference-receptor group. A cluster may contain several linked groups. The matched redocking set has 144 groups in 140 clusters. The matched cross-docking set has 41 groups in 40 clusters. Intervals below are percentage points for the full-pool ranker minus Vina.

| Matched comparison | Gains / losses by case | Case-weighted difference (95% interval) | Equal-group difference (95% interval) |
| --- | ---: | ---: | ---: |
| Redock first | 37 / 28 | +4.4 (−3.6 to +12.5) | +3.0 (−5.1 to +11.1) |
| Redock top nine | 38 / 11 | +13.2 (+6.8 to +19.5) | +10.7 (+3.6 to +17.9) |
| Cross first | 102 / 39 | +10.3 (+1.3 to +20.6) | +6.3 (−4.7 to +17.6) |
| Cross top nine | 165 / 34 | +21.4 (+11.6 to +32.4) | +15.1 (+4.7 to +25.8) |

The 905-complex training set for the full-pool ranker shares no exact entry, mapped protein accession, canonical sequence, CCD code or heavy-element graph with the 860 test entries in the [overlap audit](posex-overlap.csv). Related folds and related compounds can still occur. The **separate 115-case human PoseBusters panel** used in earlier work overlaps 103 redocking and 394 cross-docking cases by receptor accession or exact sequence. The full-pool ranker uses the native potential. Only the 0.6 fitted-energy arm uses the PoseBusters energy coefficients.

| Matched sensitivity | Cases | Fixed Dock first / top nine | Vina first / top nine |
| --- | ---: | ---: | ---: |
| Redock, omit the two disclosed fixtures | 202 | 110 / 177 | 102 / 151 |
| Cross, omit the two disclosed fixtures | 610 | 220 / 392 | 159 / 263 |
| Redock, omit earlier PoseBusters receptors | 105 | 54 / 91 | 54 / 79 |
| Cross, omit earlier PoseBusters receptors | 236 | 87 / 163 | 88 / 119 |

In the last row, top-nine recovery improved by 18.6 points per case (+6.2 to +28.5). The 21 remaining receptor groups yield a wider equal-group interval of −5.3 to +33.7 points. These sensitivities limit claims about transfer to unrelated targets.

## When earlier co-crystals are available

These methods receive extra experimental information. The relevant control is the same Fixed Dock ranker with no historical ligands. The historical comparisons retain the 218 redocks and 624 cross-docks with common preparation, including cases without a usable earlier ligand. Historical data contributed to 158 and 478 of those cases respectively. Other cases keep their original ranking.

| Historical information and search | CSV arm | Redock first / top nine | Cross first / top nine |
| --- | --- | ---: | ---: |
| No history | `pool_ranker` | 118 / 187 | 227 / 405 |
| Earlier ligand alignment alone | `aligned_only` | 93 / 153 | 194 / 345 |
| Full-pool ranker and earlier ligands | `with_history` | **140 / 191** | 270 / 431 |
| Also match contacts to earlier residues | `prior_contacts` | 137 / 191 | **288 / 441** |
| Add freely minimized starts | `free_history` | 139 / 188 | 272 / 426 |
| Add guided starts | `guided_history` | 129 / 185 | 272 / 412 |
| Free starts and contacts | `free_contacts` | 135 / 191 | 282 / 431 |
| Guided starts and contacts | `guided_contacts` | 131 / 186 | 285 / 434 |
| Switch by donor similarity | `guided_switch` | 130 / 186 | 277 / 426 |

On cross-docking, the simple contact prior rescued 77 first poses and lost 16 against the no-history ranker. The difference was +9.8 points by case (+5.8 to +14.5) and +12.5 by group (+6.3 to +19.6). Top-nine recovery improved by 5.8 points by case (+2.3 to +9.5). This comparison is supplementary. The prespecified guided-contact comparisons were less conclusive. The gain at rank one against ordinary history was +2.4 points (−0.9 to +5.8), and against freely minimized starts with contacts it was +0.5 points (−1.3 to +2.4). The simplest way to try the contact prior is [the history workflow](../../../docs/preparation.md#prepare-a-reusable-pocket) with `--contact-prior` and no guided search.

We drew at most six overlays from the earlier verified human-complex library. The procedure excludes both test entries, later releases, donors outside the pre-2021 cutoff, identical CCDs and identical heavy-element graphs. It scores mapped cores, shape and chemistry. The contact option rewards reproduction of the donor's mapped residue interactions. The guided arms start from shared chemical cores, relax positional restraints and return to the original potential. The free controls have the same starting cores and minimization budget.

**Water sites.** In a further registered test, 448 cross cases had 6,164 recurrent sites from earlier crystal structures. Adding the water score to guided contacts changed first-pose recovery from 285 to 283 across all 638 cases. The comparison of 6,001 sites with synthetic matched controls gave 283 for observed locations and 278 for controls. Both paired intervals include zero. On redocking the corresponding counts were 131 to 132, and 132 versus 135. The CSV retains the bridge-only and displacement-only controls.

## What went into the test

We screened the [PoseX collection](https://arxiv.org/abs/2505.01700) of 718 redocking and 1,312 cross-docking cases. Every polypeptide in both source structures had to be human and mapped to a protein accession. We excluded explicit receptor mutations, cholinesterases and covalently linked reference ligands. Cross pairs needed different entries and a shared canonical human accession. Four cases were disclosed as implementation fixtures. Every intended prediction and failure was recorded before opening the corresponding evaluation set.

Both engines received the supplied receptor and independent `_ligand_start_conf.sdf` geometry. We retained polypeptides and supported deposited metals and omitted organic cofactors. Vina used its own PDBQT preparation, typing and hydrogen handling. The known reference-ligand bounding box specifies the center. Each side is the larger of 20 Å and the reference extent plus 8 Å. Reference coordinates used to define the box do not supply docking starts. Cross-docking uses the supplied group frame and all complete, graph-matching official ligand copies. There is no prediction-dependent alignment.

Vina 1.2.7 used four threads, seed 1, exhaustiveness 8, at most nine modes and an energy range of 3 kcal/mol. The Fixed Dock full-pool run used one thread, seed 1, 120 conformers, 128 orientations, 768 primary starts, 256 relaxed-box starts, 128 restarts, 64 optimization steps and at most 0.375 Å grid spacing. The [independent fit](../../pose_ranking/README.md) used 106,033 sampled rows from 1,023,813 development placements. No Vina poses, outputs or models enter Fixed Dock.

The joint endpoint requires all 26 conditioned PoseBusters 0.6.5 checks and a UFF energy ratio pass. The 8-second initial conformer-generation limit has one 120-second retry for inconclusive results. An unavailable required check counts as a miss. Reuse requires identical coordinates and case inputs. Geometry alone gives 227 / 406 versus 162 / 268 on the 638 cross cases and 118 / 187 versus 104 / 153 on the 222 redocks. The CSV separates geometry, physical validity alone, their intersection and the two energy limits.

## Recompute a comparison

Run from the checkout root with Python and NumPy. The [case-by-method table](posex.csv) contains 18 rows per case. The [case table](posex-cases.csv) gives history, group identifiers, support and exclusions. The [receipt](posex-receipt.json) records prediction hashes, evaluation versions and reconciliation checks. These tables support independent statistical reanalysis. The complete historical search inputs, original structures and pose archives are separate from this release.

```sh
data=benchmarks/results/external07/posex.csv
audit=benchmarks/pose_ranking/external.py
python "$audit" "$data" pool_ranker vina --panel cross --common default thorough_fitted raw_native
python "$audit" "$data" pool_ranker vina --panel self --common default thorough_fitted raw_native
python "$audit" "$data" pool_ranker vina --panel cross --subset no-pb115 --common default thorough_fitted raw_native
python "$audit" "$data" pool_ranker vina --panel cross --metric geom
python "$audit" "$data" prior_contacts pool_ranker --panel cross --common with_history free_history guided_history free_contacts guided_contacts guided_switch
python "$audit" "$data" water_matched water_null --panel cross
```

Omit `--common` to keep failed predictions. With it, both named methods and all additional listed methods must succeed. Use `--metric joint26` to omit the energy check or `--metric joint8` for the shorter limit. All intervals are descriptive and unadjusted for the number of comparisons.
