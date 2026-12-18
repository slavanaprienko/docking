# How large is the gap to other docking methods?

On **638 human PoseX cross-docking cases**, the full-pool Fixed Dock ranker recovered **205** first poses within 2 Å after local alignment. Fixed Dock with earlier ligands and guided contacts recovered **279**. The published columns give **298** for GNINA, **440** for AlphaFold 3 and **487** for SurfDock. This comparison uses first-pose geometry. SurfDock remains well ahead when each reference-receptor group receives equal weight.

These are matched case identifiers with different inputs, training data and preparation protocols. Some methods can change the receptor or use protein sequences, some have access to the pocket, and the two history arms use earlier co-crystals. Relaxation uses additional computation. The [local head-to-head comparison](README.md) controls the starting ligand, receptor frame and pocket definition for Fixed Dock and Vina. It answers a different question.

## How to read the counts

Each cell shows **geometric hits / geometric hits also passing the physical filter**. Both counts use only the top pose. Compare the first number across methods. For the second, the published columns use a reported validity ratio of exactly 1. The local columns require all 20 non-RMSD flags from the pinned PoseX evaluation code. The paper describes 18 checks. The physical filters can differ in coverage, definition and rounding, so the second number is a sensitivity check. It differs from the 26 checks and separate energy test in the fixed-frame evaluation.

| Local method | Redock, 221 | Cross, 638 |
| --- | ---: | ---: |
| Fixed Dock 0.6 default | 70 / 68 | 107 / 103 |
| Fixed Dock 0.6 refitted weights | 94 / 91 | 139 / 137 |
| Vina 1.2.7, exhaustiveness 8 | 102 / 94 | 152 / 147 |
| Fixed Dock native energy | 72 / 69 | 95 / 91 |
| Fixed Dock full-pool ranker | 115 / 106 | 205 / 200 |
| Ranker with earlier ligands | 135 / 126 | 256 / 248 |
| Guided search with earlier ligands and contacts | 130 / 119 | 279 / 263 |

The next table contains all 24 methods in the external archive. Each method's original and relaxed values come from separate published columns. No per-case selection was made between the two.

| Published method | Redock | Cross | Redock after relaxation | Cross after relaxation |
| --- | ---: | ---: | ---: | ---: |
| AlphaFold 3 | 150 / 115 | 440 / 361 | 151 / 135 | 436 / 403 |
| AutoDock Vina | 97 / 90 | 163 / 155 | 97 / 94 | 165 / 164 |
| Boltz | 137 / 107 | 406 / 297 | 138 / 125 | 402 / 365 |
| Boltz-1x | 134 / 131 | 405 / 399 | 135 / 133 | 403 / 398 |
| Chai | 145 / 120 | 437 / 368 | 145 / 135 | 438 / 406 |
| DeepDock | 40 / 18 | 127 / 51 | 44 / 37 | 137 / 123 |
| DiffDock | 111 / 71 | 330 / 186 | 113 / 109 | 331 / 322 |
| DiffDock-L | 130 / 86 | 333 / 199 | 129 / 125 | 332 / 322 |
| DiffDock-Pocket | 135 / 81 | 369 / 232 | 134 / 131 | 364 / 353 |
| Discovery Studio | 130 / 130 | 205 / 205 | 128 / 124 | 205 / 205 |
| DynamicBind | 77 / 31 | 257 / 77 | 79 / 77 | 256 / 248 |
| EquiBind | 15 / 2 | 35 / 5 | 22 / 22 | 46 / 46 |
| FABind | 50 / 7 | 203 / 53 | 58 / 46 | 232 / 205 |
| Glide | 123 / 123 | 182 / 182 | 122 / 122 | 186 / 186 |
| GNINA | 157 / 152 | 298 / 281 | 163 / 159 | 303 / 302 |
| IFD | 120 / 120 | 216 / 216 | 119 / 119 | 220 / 219 |
| Interformer | 155 / 113 | 369 / 247 | 154 / 152 | 373 / 372 |
| MOE | 111 / 111 | 165 / 165 | 110 / 108 | 168 / 168 |
| NeuralPLexer | 24 / 4 | 99 / 25 | 32 / 28 | 123 / 105 |
| Protenix | 138 / 117 | 397 / 330 | 135 / 119 | 397 / 360 |
| RFAA | 62 / 17 | 148 / 52 | 64 / 54 | 151 / 135 |
| SurfDock | 182 / 112 | 487 / 251 | 183 / 179 | 484 / 460 |
| TankBind | 54 / 18 | 128 / 45 | 62 / 48 | 161 / 141 |
| Uni-Mol | 173 / 153 | 429 / 377 | 172 / 150 | 427 / 388 |

### Paired cross-docking differences

The first named method is the candidate. Differences and 95% intervals below are in percentage points on geometric recovery. We drew 10,000 paired resamples of the 42 whole dependency clusters, preserving the 43 reference-receptor groups, with seed 6206. These are descriptive intervals without adjustment for multiple comparisons.

| Candidate minus reference | Case weighting | Equal receptor-group weighting |
| --- | ---: | ---: |
| Full-pool ranker minus local Vina | +8.3 (−0.6 to +18.7) | +4.1 (−7.3 to +15.7) |
| GNINA minus full-pool ranker | +14.6 (+8.7 to +20.7) | +18.1 (+8.9 to +27.7) |
| GNINA minus guided contacts | +3.0 (−6.8 to +12.1) | +0.3 (−9.2 to +9.3) |
| SurfDock minus full-pool ranker | +44.2 (+36.5 to +50.7) | +41.9 (+31.8 to +52.1) |

After excluding earlier human PoseBusters receptors, 244 cross cases remained. The geometric counts were 83 for the full-pool ranker, 82 for local Vina, 105 for guided contacts, 117 for published GNINA and 182 for published SurfDock. The [receipt](aligned-receipt.json) also covers redocking and exclusion of the disclosed fixtures.

## Evaluation and reproducibility

The local ranking methods were fixed before opening the published score columns. After the original fixed-frame comparison, we evaluated the saved first poses using the pocket alignment and ligand-copy selection in the [PoseX implementation](https://github.com/CataAI/PoseX/tree/3d563881f9744e480e26799bbd9ebf88be1ff435). Versions were PyMOL 3.0.0, PoseBusters 0.4.4, RDKit 2024.09.1, NumPy 1.26.4 and pandas 2.2.3. A parity check reproduced the original evaluation on 24 unique predicted structures from the four disclosed fixtures. The local evaluation covered all 860 cases and 5,021 distinct successful predicted structures before matching. Identical predictions within a case shared an evaluation.

This comparison uses **RMSD at most 2 Å after local alignment**. On cross-docking the change of evaluation added one geometric hit and removed 23 for the full-pool ranker. The fixed-frame result was 227, and the aligned result was 205. The [PoseX paper, Appendix B](https://arxiv.org/pdf/2505.01700#page=19) describes Vina 1.2.6 with different preparation and a larger box. Its published `autodock` column and our local Vina run should be kept separate.

The archive matched all 638 cross cases and 221 of the 222 redocks. It omitted `8UCC_WFQ`. For that redock the two local history methods passed both filters and the other five local methods missed. We matched by case identifier within each panel, counted missing, negative or nonfinite RMSDs as misses, and retained local failures. Numeric placeholders in published results may be indistinguishable from measurements. The analysis covers this human subset and uses its own aggregation.

The [compressed table](aligned.csv.gz) holds 47,245 binary outcome rows. Use the following commands from the checkout root. Under `paired`, the outer key is the reference and the next key is the candidate. Add `_relaxation` to a published method name for its relaxed results.

```sh
data=benchmarks/results/external07/aligned.csv.gz
audit=benchmarks/pose_ranking/aligned.py
python "$audit" "$data" --panel cross --reference pool_ranker --reference vina --reference guided_contacts
python "$audit" "$data" --panel self --reference pool_ranker --reference published_gnina
```

**External data credit.** The published columns are adapted from [Molecular Embedding–Based Algorithm Selection in Protein–Ligand Docking](https://doi.org/10.5281/zenodo.17760688) by Yiliang Yuan, Jiabao Brad Wang, Siyuan Cao, Hongxuan Wu and Mustafa MISIR, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected matched human cases, prefixed the published method names, converted RMSD and validity ratios to binary outcomes and added local predictions and grouping information. The receipt records the source hashes. See also the [MolAS paper](https://link.springer.com/article/10.1186/s13321-026-01168-8) and the [PoseX dataset](https://huggingface.co/datasets/CataAI/PoseX).
