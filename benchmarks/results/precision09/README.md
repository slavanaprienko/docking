# What changed the first answer in Fixed Dock 0.9?

Fixed Dock 0.9 recovered a physically valid first pose in **312 of 638** human PoseX cross-docks with the earlier-ligand workflow. The 0.8 comparison recovered **282**. Of the 63 cases that changed from a miss to a hit, **62 already had a valid answer somewhere in the previous nine**. This is the main reason to revisit the ranking of a known set of poses.

These are retrospective results. We used this benchmark during earlier work and registered the comparison before evaluating the new predictions. It is a test of placement in a known pocket. A [separate study](../transfer/README.md#screening-with-known-assay-labels) evaluates selection of active compounds.

## Which result applies to my inputs?

| Workflow | Cross-docking, first | Cross-docking, any of nine | Redocking, first | Redocking, any of nine |
| --- | ---: | ---: | ---: | ---: |
| 0.8 without earlier ligands | 278 / 638 | 425 / 638 | 128 / 222 | 191 / 222 |
| 0.9 without earlier ligands | 283 / 638 | 432 / 638 | 134 / 222 | 194 / 222 |
| 0.8 earlier-ligand comparison | 282 / 638 | 436 / 638 | 140 / 222 | 193 / 222 |
| 0.9 with pocket calibration | **312 / 638** | **455 / 638** | **152 / 222** | **198 / 222** |

The two 0.8 controls differ. The command `--method both` reproduces the unassisted *procedure* of 0.8, which applies the atom score and then adjusts each selection. The [earlier-ligand comparison](../refinement08/README.md) adjusted the historical ranking directly. We kept this second arm as the primary control so both methods could use the same earlier co-crystals.

All four methods use the same starting molecule and Fixed Dock candidate pool for each case. Cross-docking uses a protein structure solved with a different ligand. Redocking uses the ligand's own receptor structure. The primary outcome requires a symmetry-aware heavy-atom RMSD **below 2 Å** in the supplied frame and all 26 conditioned PoseBusters checks passing on that **same pose**. There is no alignment of the prediction to the answer. A top-nine hit can come from any one of the nine. An unavailable input or failed run counts as a miss. Fourteen cross-docks and four redocks failed shared preparation.

### Paired differences

All changes and intervals are in percentage points. We sampled whole dependency clusters 10,000 times with replacement, keeping each case paired between methods. The cross-docking panel has 43 reference receptor groups in 42 dependency clusters.

| Comparison on the full cross-docking panel | Gains / losses | Change by case, 95% interval | Change with equal receptor-group weights, 95% interval |
| --- | ---: | ---: | ---: |
| 0.9 vs 0.8, earlier ligands, first | 63 / 33 | +4.70 (+0.79 to +8.14) | +4.64 (−0.41 to +9.90) |
| 0.9 vs 0.8, earlier ligands, nine | 26 / 7 | +2.98 (+0.96 to +5.51) | +2.86 (+0.63 to +5.71) |
| 0.9 vs 0.8, no earlier ligands, first | 31 / 26 | +0.78 (−0.86 to +2.52) | +1.04 (−2.60 to +4.72) |
| 0.9 vs 0.8, no earlier ligands, nine | 14 / 7 | +1.10 (−0.27 to +2.62) | +2.91 (+0.18 to +6.68) |
| 0.9 with vs without earlier ligands, first | 60 / 31 | +4.55 (+0.20 to +9.06) | +5.34 (−1.73 to +13.23) |
| 0.9 with vs without earlier ligands, nine | 30 / 7 | +3.61 (+0.68 to +6.71) | +3.85 (+1.25 to +7.04) |

The first-pose gain with earlier ligands was concentrated in some pockets. Seventeen receptor groups improved, six lost hits and twenty were unchanged. Removing any one dependency cluster leaves a net gain of 21 to 34 cases. The interval with equal receptor-group weights includes zero. The data give stronger evidence for a better shortlist than for a consistent first-pose gain across targets.

### How much depended on the available history?

Of the 624 prepared cross-docks, 478 had qualifying earlier ligands. The assisted procedure improved from 203 to 221 first-pose hits on these cases, a change of +3.77 points (−0.74 to +8.25). It also gained 12 hits on the 146 cases without qualifying history, where 0.9 fell back to the improved unassisted procedure. The full 30-case difference therefore includes the effect of changing this fallback.

After excluding receptor overlap with the earlier 115-case PoseBusters study, the assisted comparison improved from 110 to 115 first poses on 244 cross-docks, +2.05 points (−3.41 to +6.94), and from 173 to 179 within nine. The unassisted 0.9 workflow recovered 118 first poses and 173 shortlists on these cases. When setting up a new target, measure performance with and without the earlier ligands.

## What did the new ranking learn?

A prepared pocket can supply up to six eligible earlier ligands. The historical benchmark used pre-2021 structures and the original saved mappings. Earlier observed poses provide examples of the shape, atom types and direction of contacts near each protein atom. Fixed Dock redocks each earlier ligand in its own receptor, then compares its observed contacts with those from up to nine alternative placements. The resulting small regression is specific to the pocket and the selected templates. The new query never supplies an observed pose for that fit.

The score combines the inherited atom model, the [fitted geometry terms](../../pose_refinement/physics/README.md), a partial chemical assignment and the earlier contact information. For the first selection, it uses an average of observed environments. For the rest, it uses the fitted contrast to cover other plausible placements. A learned translation and rotation can move the selected molecule by at most 0.85 Å RMSD. The ligand's internal geometry stays fixed during that last step.

| Stage on the 638 cross-docks | First | Any of nine |
| --- | ---: | ---: |
| Historical ranking before coordinate adjustment | 270 | 431 |
| Add the atom score | 288 | 443 |
| Add fitted physics and typed matching | 307 | 449 |
| Use earlier environments for the first choice and a fitted contrast for alternatives | 304 | 448 |
| Apply the bounded rigid adjustment | **312** | **455** |

These are conditional comparisons. The earlier-environment step lost three first-pose hits before adjustment. Scrambling the typed information gave 306 instead of 307 first-pose hits. The results leave the separate contribution of typed matching and the pocket-specific regression uncertain. Among the 63 first-pose gains over the adjusted 0.8 control, 26 promoted a member of its nine and 37 chose another candidate from the pool. A different valid pose could already have been in those nine.

## How an earlier ligand changed the ranking

For case `cross-7BCD_SWT`, we used [NOTUM structure 7BCD](https://www.rcsb.org/structure/7BCD) as the receptor. The [PoseX dataset](https://huggingface.co/datasets/CataAI/PoseX) supplies the experimental position of SWT from [7B4X](https://www.rcsb.org/structure/7B4X) in the receptor's frame. The search generated 1,133 candidates. Without co-crystals the first choice was candidate 813, 4.24 Å from the reference. Candidate 750 ranked eighth. With six earlier structures, candidate 750 ranked first. Its final coordinates were identical in the two runs.

![SWT first predictions overlaid on the experimental pose](notum.svg)

The drawing shows heavy-atom bonds in the same orthographic projection at the same scale. All RMSDs use the three-dimensional coordinates. The [case table](paired_cases.csv) gives the ranks, candidate IDs and all nine measurements for each method. This example illustrates a gain. Adding history also cost 31 first-pose hits on the full panel.

To inspect any case with Python alone, change the ID below and run from the checkout root.

```sh
python - <<'PY'
import csv

case = "cross-7BCD_SWT"
with open("benchmarks/results/precision09/paired_cases.csv", newline="") as stream:
    row = next(r for r in csv.DictReader(stream) if r["id"] == case)
for arm in ("cold_adjusted", "assisted_adjusted", "vina"):
    ids = row[arm + "_candidate_ids"].split()
    distances = row[arm + "_rmsd_A"].split()
    passed = row[arm + "_pb26_by_rank"]
    print(arm, row[arm + "_status"])
    for k, (pose, rmsd, valid) in enumerate(zip(ids, distances, passed), 1):
        print(k, pose, round(float(rmsd), 2), "pass" if valid == "1" else "fail")
PY
```

Candidate IDs are shared across the Fixed Dock arms for a given case. Vina has its own numbering. A pass in the last column means the pose cleared the physical checks. It still needs RMSD below 2 Å to count as a hit.

## Comparison with other engines

On the 612 cross-docks completed by all original methods, Vina 1.2.7 at exhaustiveness 8 recovered 159 first poses and 263 shortlists. Fixed Dock 0.9 without history recovered 276 and 421. Both received the same independent starting ligand geometry and a pocket box derived from the experimental ligand. The assisted 0.9 workflow had additional information and recovered 302 and 444. The [original protocol](../external07/README.md) describes search settings and preparation differences.

The following paired comparison uses no earlier ligands. Among the 612 matched cases, there were 41 receptor groups and 40 dependency clusters. Intervals use the same paired bootstrap as above.

| Endpoint | Fixed Dock alone succeeded | Vina alone succeeded | Gain by case, percentage points (95% interval) | Gain with equal receptor-group weights |
| --- | ---: | ---: | ---: | ---: |
| First | 144 | 27 | +19.12 (+9.78 to +29.01) | +13.32 (+1.83 to +24.71) |
| Any of nine | 175 | 17 | +25.82 (+15.53 to +38.03) | +20.82 (+10.49 to +31.37) |

These comparisons use archived Vina predictions. The [timing study](../refinement08/timing/README.md) reran Vina on the same 612 inputs and reports its own successes and failures. See [0.9 command timings](speed/README.md) for the cost of the current workflow.

The [aligned comparison](aligned/README.md) uses archived predictions from GNINA, SurfDock, AlphaFold 3 and other methods. It changes the coordinate convention, threshold and physical filters. Use that table for comparisons to those predictions. The [input audit](../posex-inputs/README.md) documents differences in information available to each method.

## Does the release reproduce the study?

We replayed all 860 cases through the release predictor using one native thread, the original prepared receptors, independent ligand inputs and saved search pools. The assisted runs also used the original template order, atom mappings and aligned redock coordinates. We compared both workflows with their saved predictions.

| Panel | Exact matches without history | Exact matches with history | Shared preparation failures |
| --- | ---: | ---: | ---: |
| Cross-docking | 624 / 624 | 624 / 624 | 14 |
| Redocking | 218 / 218 | 218 / 218 | 4 |

The selected candidate IDs, input energies, input coordinates and final heavy-atom coordinates matched exactly on every prepared case. We retained all 18 original failures. The replay verifies placement on the historical search pools. Those pools and the experimental structures are outside the release.

We corrected a validation script to accept a one-character ligand ID and verified all 673 earlier records by SHA-256 before resuming. The prediction code and weights stayed fixed. The [replay table](replay.csv) reports template counts, coordinate differences and a checksum for each case. The checker reconstructs the completion checksum from that list.

## Recalculate the results

From the source root, run the first command with Python alone. The second requires NumPy and reproduces the paired bootstrap intervals, including the subgroup comparisons.

```sh
python benchmarks/results/precision09/check.py
python benchmarks/results/precision09/intervals.py
```

The [case table](paired_cases.csv) contains all 860 intended cases, grouping keys, statuses, candidate IDs, per-rank RMSDs and validity bits. The [summary](summary.json) records the sealed source hashes, sample sizes, arm definitions, point estimates and intervals. `joint_first` and `joint_nine` are the two endpoints in the tables above. `assisted_adjusted` and `history_shift` are the two historical workflows. `cold_adjusted` and `choice_shift` use no earlier ligands. The files let you recompute the scores from per-pose measurements. A fresh docking experiment requires the inputs, search archives and historical mappings, which are outside the release.
