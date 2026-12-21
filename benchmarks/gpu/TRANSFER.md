# Does a contact model trained on redocks help with cross-docking?

On 409 previously generated human cross-docks, the original contact
table promoted 33 first poses into the correct geometry range and displaced
13. It improved the first-pose count on 13 proteins, tied on 12 and
lost on one. Each query used the same 24 candidate poses in every arm.

| Ranking | First below 2 Å | Any of nine below 2 Å |
|---|---:|---:|
| Original archive order | 152 | 251 |
| Add radial terms | 160 | 257 |
| Add radial, directional and burial terms | 172 | 264 |
| Refit all terms with additional cross-docks | 179 | 270 |

Every learned arm adds its contact score to −0.5 times the natural
logarithm of the one-based archive rank. Without this prior the original
full table had 270/513 first hits in its earlier redocking test. The
scores should be used in combination with other information.

For the original full model, first-pose recovery improved by 4.9
percentage points over archive order. The 95% interval was +2.6 to +13.5
points, resampling 26 accessions in pairs 10,000 times with seed 711.
Giving each protein equal weight produced a mean gain of 10.2 points.
The improvement over radial terms alone was 2.9 points (+1.4 to +9.1).

## What the test measures

This is an internal transfer study of the [shell table](HYBRID.md).
The earlier archive supplied a cross-dock for 409 of the 513 reserved
redocking queries. Each used an earlier receptor structure from the
same accession. We verified the pair identities, chronology and archive
digests. Neither the deposited coordinates nor the correct pose index
enter the ranking. The held-out queries share no accession, exact query
graph, component code or nonempty Murcko scaffold with the 1,075 training
complexes for the shell table. These exclusions apply to this fitted
table only. Earlier work used this archive. Homologous proteins can
remain. The endpoint is symmetry-aware geometry alone, with no check
of physical validity, activity or the cost of generating candidates.

The exploratory refit added 621 training cross-docks to the 1,075
redocks, excluding pairs whose donor component, graph or nonempty
scaffold overlapped a held-out query. Optimization and regularization
were unchanged. Only two proteins accounted for the additional top-one
hits. The paired interval against the original full model included zero
(0.0 to +2.4 points). The new coefficients remain experimental.

Run `python -m benchmarks.gpu.check_transfer` for paired effects from
the [case table](shell_transfer.csv). The table uses full for the original
model and refit for the expanded fit.

On the separate [hybrid pilot](HYBRID.md), replacing the original table
with the [refit](../weights/shells-cross.npy) changed one unassisted
fixed-frame first-pose miss into a hit (cross-7B8M_SWT), from 57 to 58
of 86. All other first and top-nine hit flags across both conditions
and panels were unchanged. This is a post hoc replay of existing pose
audits. We retain the original table for the primary hybrid comparison.
