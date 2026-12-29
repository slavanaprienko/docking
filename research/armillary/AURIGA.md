# Auriga · how much does a second set of conformers add?

[Gemini](GEMINI.md) compared twelve searches with the same six original starts. In the other six, using new low-energy conformers instead of repeating the original ones increased the number of first poses within 2 Å by 20 to 36 across eight fixed scoring rules. All eight comparisons used the same new random seeds. This observation concerns geometric recovery on the training folds. It motivates one last sampling comparison.

## Control the second six starts

Keep the original six searches and the two Gemini blocks. Generate a second independent set of up to 24 conformers of the isolated ligand with RDKit, seed 46091. Use the same graph, stereochemistry checks, force-field optimization and five-unit energy window as before. Select at most six structures far from both the original starting shapes and the first set of selected conformers. Use the same fixed-fragment distance criterion, symmetry-aware shape comparison and energy penalty as Gemini. No protein coordinate or docking score can affect the choice.

The new block uses the same six search seeds and roles as the two alternatives in Gemini. Reuse the repeat if no new shape exists. Collapse duplicate blocks, including both fallbacks. Verify that the first alternative still has the same shape count and that the score and search implementations are unchanged. Record the extra search and embedding costs separately.

## Compare three fixed combinations

1. Use the second alternative in place of the first, giving up to twelve searches.
2. Replace the repeated starts in the three-block run with the new conformers, giving up to eighteen searches.
3. Keep all four blocks, giving up to twenty-four searches.

Pool placements before identifying orientations. Compare the original agreement, smooth and majority scores, plus the two-list residual vote and the joint probability score from [Twilight](TWILIGHT.md). The corresponding Gemini and Moonbow three-block pools are the five controls. Reproduce every control prediction before scoring. These comparisons keep the orientation score, final displacement and all fitted coefficients unchanged. Include no late combination, fitted router or additional tuning. The most expensive score uses 4,094 fitted values.

Use only the same five purged training folds. Advance the case and group leaders improving both geometric measures over each control and every additional candidate able to pass the numerical minima. The [release criteria](RELEASE.md) apply to the same first pose after physical checks. Select once across the completed studies.

## How much extra sampling did each comparison buy?

The second conformer generation supplied six starting shapes for 2,832 of the 4,469 queries. For 270 queries it gave no new shape. In that case the second set uses the original conformers with the repeat seeds. If the pool already contains that search, the selector sees it once.

| Searches pooled before scoring | Code | Queries with 12 searches | With 18 | With 24 | Total placements |
|---|---|---:|---:|---:|---:|
| Original, repeat and first set | `orc` | 252 | 4,217 | 0 | 12,132,818 |
| Original and second set | `od` | 4,469 | 0 | 0 | 8,245,122 |
| Original and both sets | `ocd` | 204 | 4,265 | 0 | 12,175,009 |
| Original, repeat and both sets | `orcd` | 204 | 114 | 4,151 | 16,001,320 |

The last row added 3,868,502 placements to the first. The middle comparison, `ocd` against `orc`, tests whether replacing the repeat with new shapes helps at the same nominal search budget. The two conformer sets and the repeat use the same six random seeds. [Counting code](odometer.py)

## Which search budget won?

Adding all six searches from the second set reduced the total number of cross-docks within 2 Å under every scoring rule. The smallest loss was one case for the joint score. The largest was 19 for the majority vote. At 1 Å, all five rules gained cases. The [paired comparisons](evidence/odometer.json) include the number of gains and losses before physical checks.

| Physically checked decision | Maximum searches | Valid ≤2 Å / 3,521 | Valid ≤1 Å | Group mean | Redocks / 948 |
|---|---:|---:|---:|---:|---:|
| Truss | 6 | 2,134 | 972 | 63.25% | 706 |
| Smooth selector, repeated control | 18 | 2,234 | 1,055 | 68.91% | 711 |
| Majority vote, repeated control | 18 | 2,243 | 1,067 | 68.21% | 719 |
| Joint score, repeated control | 18 | 2,268 | 1,054 | 67.66% | 743 |
| Joint score, both conformer sets | 24 | 2,266 | 1,076 | 67.73% | 751 |
| Residual vote, both conformer sets | 24 | 2,243 | 1,061 | 67.61% | 746 |

The joint score gained 22 valid hits at 1 Å, lost two at 2 Å and gained eight redocks relative to the same score with 18 searches. The 24-search variants qualified, but the 18-search majority retained the highest cross-docking group average among the qualifying methods. The smooth selector missed the required hit count by six. We held the criteria fixed.

The evaluator made 13,107 distinct physical checks. The three controls in this table reproduced their original physical and distance counts by protein group. The [decision file](evidence/selection.json) contains six qualifying rows for four recipes. It lists `hairspring-auriga / majority` first because the tie between identical results is resolved by name. That row repeats `hairspring-gemini / majority.orc`. The two joint controls similarly describe one recipe. No 24-search score or second set of new shapes enters Saros.
