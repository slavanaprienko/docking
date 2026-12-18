# Aligned first-pose refinement on human PoseX

After PoseX local alignment, `choice_shift` recovered **260 of 638** first cross-docking poses at RMSD ≤2 Å. The frozen full-pool ranker recovered **205**. The difference was **+8.62 percentage points** by case weighting (95% interval **+4.89 to +12.31**) and **+7.93 points** by equal reference-receptor-group weighting (**+4.01 to +12.40**). There were 64 gains and 9 losses. Both arms used the query ligand and receptor, with no earlier ligand input.

| First-pose arm | Cross, 638 geometry / joint | Redock, 221 geometry / joint |
| --- | ---: | ---: |
| Frozen full-pool ranker | 205 / 200 | 115 / 106 |
| **Atom choice plus guarded rigid shift** | **260 / 254** | **126 / 119** |
| Frozen ranker with earlier ligands | 256 / 248 | 135 / 126 |
| Rigid shift of the earlier-ligand order | 274 / 262 | 137 / 130 |
| Guided search with earlier ligands and contacts | 279 / 263 | 130 / 119 |
| Published GNINA | 298 / 281 | 157 / 152 |
| Published GNINA after relaxation | 303 / 302 | 163 / 159 |
| Published SurfDock | 487 / 251 | 182 / 112 |
| Published SurfDock after relaxation | 484 / 460 | 183 / 179 |

Shifting the historical ranking changed cross-docking geometry from 256 to 274. This is **+2.82 points** by case (**+0.54 to +5.18**) and **+0.65** by equal group (**−2.55 to +3.18**). Guided contacts recovered 279 poses and had higher equal-group recovery. On the matched cross cases, the geometric differences for `choice_shift` versus original GNINA and SurfDock were **−5.96 points** (**−12.65 to +0.33**) and **−35.58 points** (**−42.69 to −27.41**) by case weighting. Published methods differ in inputs, preparation, training data and computation, including the additional resources used for relaxation.

## Evaluation

This retrospective evaluation used the frozen first-pose predictions and the archived PoseX local-pocket alignment and reference-copy selection procedure. The legacy environment recorded PyMOL 3.0.0, PoseBusters 0.4.4, RDKit 2024.09.1, NumPy 1.26.4 and pandas 2.2.3. Geometry uses the aligned RMSD threshold of at most 2 Å. The separate supplied-frame study uses a strict below-2 Å threshold and its own 26 physical checks and UFF sensitivities.

Local joint recovery requires aligned geometry and all 20 non-RMSD flags from the pinned legacy code. Published joint recovery uses aligned geometry and a reported validity ratio of exactly 1. The joint columns support descriptive sensitivity analysis under these different filters. Each published original and relaxed method is a separate arm.

The matched cohort intersects the assessed cases with the original public 0.7 table. Failures count as misses. The public table omits `self-8UCC_WFQ`; both new arms passed geometry and the local joint filter there, and the receipt records that unmatched case separately. The intervals use 10,000 paired draws of whole dependency clusters, seed 6206, with 43 receptor groups in 42 clusters for the full cross panel. Equal-group weighting averages within the reference-receptor group first. These intervals are descriptive and unadjusted. In the 244-case prior-PoseBusters receptor exclusion, the primary geometric counts were 104 versus 83, a gain of 8.61 points by case weighting (1.96 to 15.31). The output also supports excluding the disclosed fixtures.

## Reproduce the comparison

[refinement-aligned.csv.gz](refinement-aligned.csv.gz) holds only the 1,718 new outcome rows. [receipt.json](receipt.json) gives the frozen public base digest, matched case counts, source fingerprints and checked comparisons. The analyzer locates the public `benchmarks/results/external07/aligned.csv.gz` in an enclosing checkout, or accepts `--base` with a copy of that file. It checks both file digests and joins exact case, panel, group and dependency-cluster identities before analysis. Run with Python 3.11 or later and NumPy.

```sh
python -B analyze.py check
python -B analyze.py compare choice_shift pool_ranker --panel cross
python -B analyze.py compare history_shift with_history --panel cross --subset novel_receptors
python -B analyze.py compare choice_shift published_gnina_relaxation --panel cross --base "$BASE_TABLE"
python -B -m unittest test_analyze.py
```

Read the [input audit](../../posex-inputs/README.md) before interpreting the gaps. The public SurfDock path uses the experimental query ligand to crop the receptor surface. AlphaFold 3 receives sequences and a SMILES string and predicts a new complex. The audit checks repeated inputs, training-entry overlap and how much information a crop can carry. Its diagnostic uses experimental answers and is excluded from these comparisons.

Published outcome columns are credited in the public base table's documentation. [MolAS result archive](https://doi.org/10.5281/zenodo.17760688) · [PoseX dataset](https://huggingface.co/datasets/CataAI/PoseX)
