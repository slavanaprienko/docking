# Which pose does a physical measurement favor?

Truss missed 137 training cross-docks that Jade recovered. An older three-search method, Optic, had saved both a good pose and a clear miss among its first five candidates on 102 of those cases. This lets us ask what distinguished two placements of the same molecule in the same receptor.

The **score of the single candidate** favored the good pose 64.6% of the time on that subset. **Support from nearby high-scoring poses** favored it 77.6% of the time. These are comparisons between pairs, averaged across 29 protein groups. We used the experimental answers to construct the pairs. No new model was trained.

[Analysis plan](VERNIER.md) · [Calculation](vernier.py) · [Anonymous group counts](../evidence/vernier.json.gz) · [What the fitted models recovered](README.md)

## Can we isolate the effect of turning the ligand?

Each pair has one physically valid pose within 2 Å of the experimental position and one over 3 Å away. Both come from the same excluded-fold list. We ignore candidates near the 2 Å cutoff on the losing side. To focus on orientation, we further require the two predictions to meet three conditions.

- Their heavy-atom centers lie within 1 Å of each other.
- The heavy atoms are at least 2 Å RMSD apart in the receptor frame.
- After translation and rotation, the two predicted shapes agree within 1 Å RMSD.

We keep the original atom order when comparing predictions and forbid reflections. The experimental distance calculation accounts for symmetry. The filter can retain some internal differences. It can also miss equivalent shapes with a different atom order.

This left **626 orientation pairs across 410 cross-docks and 34 protein groups**. All pairs within a case share one vote. Cases count equally within each protein group. Groups count equally in the final average. The table gives half credit for a tie, defined by absolute differences up to 0.000001. The 95% intervals resample groups in pairs 10,000 times with seed 17.

| Measurement | Favors the valid orientation | 95% interval | Ties |
|---|---:|---:|---:|
| Support from score-weighted neighbors | **86.1%** | 77.4–93.5% | 0.0% |
| Individual candidate score | 73.4% | 61.7–84.0% | 0.0% |
| Total surface contact | 66.3% | 53.9–77.5% | 0.0% |
| Best partner for each ligand atom | 64.8% | 53.5–75.6% | 0.0% |
| Lower ligand polar deficit | 63.2% | 50.6–75.3% | 0.0% |
| Apolar surface contact | 63.1% | 51.0–74.9% | 1.0% |
| Polar replacement of a water site | 61.9% | 51.1–72.2% | 19.0% |
| One-to-one site assignment | 61.3% | 49.7–72.4% | 0.0% |
| Directional hydrogen bonds | 60.6% | 47.0–73.5% | 0.0% |
| Compatible polar contacts by distance | 54.5% | 41.2–67.7% | 0.0% |
| Predicted water bridges | 50.7% | 42.6–58.9% | 65.2% |

We planned four paired comparisons. Directional geometry improved on compatible distance alone by 6.0 points [−3.6, +15.6]. Apolar area trailed total contact area by 3.2 [−14.9, +7.7 for the difference]. Requiring unique contact partners changed agreement by −3.5 [−11.6, +3.4]. Water replacement beat bridge formation by 11.2 [−3.2, +25.8]. **All four intervals include zero.** A sparse term can still be helpful in a larger score. The bridge term tied in nearly two thirds of the comparisons.

## Why compare neighboring poses?

[Optic](../../../docking/keystone/dovetail.py) starts with up to 48 of the highest-scoring raw candidates. For each candidate, it sums the weight of nearby poses, including itself. Better scores receive greater weight. A Gaussian with width 1.05 Å discounts distant candidates using symmetry-aware RMSD. The individual score and this support measure both refer to the candidates before coordinate correction. The other contact measurements describe the resulting refined poses.

The distinction between one low energy and a range of favorable positions has a long history in docking. [Ruvinsky and Kozintsev](https://doi.org/10.1002/jcc.20246) studied how clusters span translations and rotations. [Chang and colleagues](https://doi.org/10.1002/jcc.20936) compared cluster sizes and local sampling on one enzyme. [ConsDock](https://doi.org/10.1002/prot.10119) compared pose families across different programs. Here, every pose came from one program. The search repeatedly optimizes a score, so the frequency of visits does not estimate a thermodynamic population.

Optic already uses support to construct its shortlist. This conditions the sample and can favor that measurement. We examined additional controls after seeing the first table.

| Comparison on the 410 cross-docks | Agreement | Difference from the second measure in points, 95% interval |
|---|---:|---:|
| Weighted neighbors vs single score | 86.1% vs 73.4% | +12.7 [+0.5, +25.9] |
| Weighted neighbors vs equally weighted neighbors | 86.1% vs 73.8% | +12.4 [+3.8, +22.1] |
| Weighted neighbors vs individual score updated after refinement | 86.1% vs 71.9% | +14.2 [+5.0, +25.6] |
| Mean support per search, weighted vs unweighted | 77.6% vs 67.3% | +10.3 [+1.3, +20.2] |

The unweighted controls keep the same candidates and distance kernel, giving each neighbor equal initial weight. The [per-search check](../../../docking/keystone/tandem.py) uses up to 24 candidates from each of three searches and a wider 1.4 Å kernel around the refined pose. It averages log support over these searches. The pooled and per-search estimates differ in more than how the searches are weighted.

## When did the advantage disappear?

The comparison weakens for small ligands and for redocking. It also weakens when we require the two poses to have both similar centers and shapes on cases Truss missed. These limitations matter for choosing what to build next.

| Qualifying Optic pairs | Cases | Groups | Single score | Weighted neighbors | Paired difference in points, 95% interval |
|---|---:|---:|---:|---:|---:|
| All training cross-docks with a clear pair | 2,204 | 75 | 81.0% | 87.5% | +6.5 [+4.1, +8.8] |
| Truss missed | 601 | 45 | 49.2% | 61.3% | +12.1 [+6.2, +18.7] |
| Jade succeeded and Truss missed | 102 | 29 | 64.6% | 77.6% | +13.0 [+3.8, +23.1] |
| Similar shape and center | 410 | 34 | 73.4% | 86.1% | +12.7 [+0.5, +25.9] |
| Similar shape and center, Truss missed | 134 | 16 | 52.9% | 55.9% | +3.0 [−17.4, +22.8] |
| Similar shape and center, at most 17 heavy atoms | 166 | 13 | 71.4% | 70.6% | −0.8 [−20.8, +13.6] |
| Redocking, similar shape and center | 131 | 50 | 84.9% | 86.3% | +1.4 [−0.7, +4.1] |

The first three rows allow different centers and shapes. Rows overlap. The tighter filter leaves only 16 regressions across six groups, and only three groups contribute positive ligands. A few examples can move those estimates substantially.

**Implication for the next model.** Retain the weighted vote. Test whether the same protein contacts recur across starts when spatial agreement is ambiguous. Define donor, acceptor, ionic and apolar sites from the protein alone. For each, count independent searches that support the same contact and measure the score gap to the best pose that makes a different contact. Compare against the existing spatial vote on identical candidate lists, then measure physically valid first poses for every case. [Interaction fingerprints](https://doi.org/10.1021/jm030331x) and [fragment hotspots](https://doi.org/10.1021/acs.jmedchem.5b01980) suggest how to define the sites. A second set of co-located poses can make the same mistake, so test duplication controls and require a gain over both the existing score and an equal-budget search.

There is no corresponding list of all six-search Truss alternatives here. This audit cannot establish the accuracy of such a change or identify which Truss step lost each particular case. The unit of analysis for release decisions remains the first pose of every registered case.

## Recount all subsets

The public command uses only Python and NumPy. It returns the agreement, tie frequency and group interval for all 21 measurements and all 10 differences. The [interactive reader](../REPRODUCE.md#check-the-results-from-group-counts) displays the same results under **Pose pairs**.

```sh
python3 -B -m research.keystone.rivet.vernier recount > vernier-contrasts.json
```

To reconstruct the public counts from private training records, first follow [the two measurement runs](README.md#reproduce-these-checks). Supply their common output directory as `OUT`.

```sh
python3 -B -m research.keystone.rivet.vernier aggregate "$KIT" "$TRAIN" "$OUT" vernier.json.gz
```

We checked that adding the exploratory controls reproduced every preceding comparison. Changes to the original study records, archived features, assessment or plan cause the recount or reconstruction to fail. Raw features and per-case choices stay private.
