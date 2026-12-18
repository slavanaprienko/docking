# Fixed-budget start allocation

This experiment tested allocation of the same native proposals across 133 retrospective cases in six human cohorts. Every arm executed 23,904 starts across 311 lanes. Centroid coverage spread those starts and produced no new physically valid top-nine hits against native allocation. It lost two on the separate 15-structure set and two physically valid raw recoveries across the two recent cohorts. The energy-only control also lost one physically valid top-nine hit on the local set and one on human CASF.

Each cell gives physically valid first / top nine / anywhere in the raw pool. A hit has symmetry-aware heavy-atom RMSD below 2 Å and passes all applicable PoseBusters checks. An inconclusive check does not count as a hit.

| Panel | Cases | Native | Energy control | Centroid coverage |
| --- | ---: | ---: | ---: | ---: |
| Dated human | 24 | 4 / 7 / 13 | 4 / 7 / 13 | 4 / 7 / 12 |
| Separate local human | 15 | 1 / 6 / 8 | 1 / 5 / 8 | 1 / 4 / 7 |
| Later stripped holo | 23 | 17 / 22 / 23 | 17 / 22 / 23 | 17 / 22 / 23 |
| Human CASF | 47 | 18 / 29 / 34 | 18 / 28 / 34 | 18 / 29 / 34 |
| Predicted apo | 21 | 0 / 3 / 6 | 0 / 3 / 6 | 0 / 3 / 6 |
| Hard apo | 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The two recent cohorts used 384 starts split across two seeds and up to three prepared boxes. The four historical cohorts each used a single 96-start search. The predicted-apo denominator includes a missing predicted site. The geometric, top-nine and bootstrap records are available below. This is an allocation test on a fixed proposal pool.

The 218 recent native lanes reproduced their archived raw poses and energies within 0.0000005 Å and 0.0000005 score units. The three arms shared a proposal fingerprint, and the reserved prefix reproduced its start coordinates, initial energies, and valid refinements exactly. During the physical audit, a trajectory identifier was scoped to its own arm so that the same numbered replacement slot can hold three different poses. The final audit matched the prior native physical endpoints on both recent cohorts.

[Registered protocol](protocol.md) · [Geometric results](results.json) · [Physical results](physical-results.json) · [Verification](independent-audit.json)
