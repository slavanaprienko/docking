# Aligned first-pose recovery on human PoseX

On 638 human cross-docks, Fixed Dock 0.9 with earlier co-crystals recovered 301 first poses at aligned RMSD ≤2 Å. Fixed Dock 0.8 with the same history input recovered 274. The paired change was +4.23 percentage points (95% interval +1.17 to +6.97), with 63 gains and 36 losses. Giving each of the 43 reference-receptor groups equal weight gave +3.30 points (−1.26 to +8.17). Without earlier ligands, the change from 0.8 to 0.9 was −0.31 points (−2.60 to +1.89).

| First-pose method | Cross, 638 geometry / joint | Redock, 221 geometry / joint |
| --- | ---: | ---: |
| Frozen full-pool ranker | 205 / 200 | 115 / 106 |
| Frozen ranker with earlier ligands | 256 / 248 | 135 / 126 |
| Fixed Dock 0.8 without earlier ligands | 260 / 254 | 126 / 119 |
| Fixed Dock 0.9 without earlier ligands | 258 / 251 | 130 / 125 |
| Fixed Dock 0.8 with earlier ligands | 274 / 262 | 137 / 130 |
| Earlier guided search with contacts | 279 / 263 | 130 / 119 |
| Fixed Dock 0.9 with earlier ligands | **301 / 282** | **148 / 142** |
| Published GNINA | 298 / 281 | 157 / 152 |
| Published GNINA after relaxation | 303 / 302 | 163 / 159 |
| Published SurfDock | 487 / 251 | 182 / 112 |
| Published SurfDock after relaxation | 484 / 460 | 183 / 179 |
| Published AlphaFold 3 | 440 / 361 | 150 / 115 |
| Published AlphaFold 3 after relaxation | 436 / 403 | 151 / 135 |

Each method uses the same case IDs. The physical filter reduced the 0.9 assisted gain over 0.8 to +3.13 points (−0.53 to +6.42). On the 244 cross-docks outside the prior PoseBusters receptor panel, assisted 0.9 and 0.8 recovered 106 and 103 geometrically, with 99 joint hits each. The geometric differences for assisted 0.9 versus original GNINA, SurfDock and AlphaFold 3 were +0.47 (−6.13 to +6.97), −29.15 (−35.95 to −21.10) and −21.79 (−34.97 to −7.25) points by case weighting. The receipt includes both weightings and endpoints for the original and relaxed columns.

## Evaluation and inputs

The geometry endpoint uses symmetry-corrected heavy-atom RMSD after PoseX local protein alignment and ligand-copy selection. The local joint endpoint also requires all 20 non-RMSD flags from the pinned legacy evaluation code. Published joint values use the reported validity ratio of exactly 1. Differences in coverage, definitions and rounding make those joint values descriptive. The separate primary fixed-frame evaluation uses RMSD strictly below 2 Å and 26 physical checks. [Legacy aligned protocol](../../external07/ALIGNED.md) · [Fixed-frame case evidence](../summary.json)

The local runs retained all 860 planned cases, including failures. The public columns omit `self-8UCC_WFQ`, where all four local 0.8 and 0.9 refinement arms passed both filters. That case is recorded separately. The matched analysis retains 14 cross-dock and four redock preparation failures as misses for each new arm. Intervals use 10,000 paired resamples of intact dependency clusters with seed 6206. They are descriptive and unadjusted. The legacy environment used PyMOL 3.0.0, PoseBusters 0.4.4, RDKit 2024.09.1, NumPy 1.26.4 and pandas 2.2.3. [0.8 comparison and evaluation](../../refinement08/aligned/README.md)

This is a retrospective comparison of archived predictions with unequal inputs, preparation, training data and computation. The local box and GNINA box use the deposited query ligand to locate the site. The public SurfDock workflow also uses that ligand to select residues and surface regions. The public AlphaFold 3 workflow receives protein sequences and a ligand SMILES and can change the receptor. Earlier co-crystals are additional inputs to the assisted arms. Published relaxation uses additional computation and has its own column. [Audit of published inputs](../../posex-inputs/README.md)

## Reproduce the paired counts

Run from the checkout root with Python 3.11 or later and NumPy.

```sh
python -B benchmarks/results/precision09/aligned/check.py check
python -B benchmarks/results/precision09/aligned/check.py compare assisted_adjusted published_gnina --panel cross
python -B benchmarks/results/precision09/aligned/check.py compare assisted_adjusted history_shift --panel cross --subset novel_receptors
```

The compressed delta contains 1,718 outcomes for the two 0.9 arms. The checker verifies both public predecessor tables and their digests, reproduces the 0.8 receipt comparisons, and joins exact case, panel, receptor group and dependency-cluster identities before analysis. The receipt records the new prediction and measurement seals, the pinned legacy metric, preparation failures and the unmatched local case. [0.9 delta](aligned-delta.csv.gz) · [Verification receipt](receipt.json)

Published method outcomes are adapted from the MolAS result archive by Yiliang Yuan, Jiabao Brad Wang, Siyuan Cao, Hongxuan Wu and Mustafa MISIR under CC BY 4.0. The existing public aligned table selects the matched human cases and derives binary geometry and joint outcomes. [MolAS result archive](https://doi.org/10.5281/zenodo.17760688) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [PoseX dataset](https://huggingface.co/datasets/CataAI/PoseX)
