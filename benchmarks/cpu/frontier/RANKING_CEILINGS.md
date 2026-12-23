# Candidate coverage across CPU benchmarks

We evaluated all 14,652 saved poses from the four cross-docking and redocking runs in the published CPU comparison. The same pinned PoseBusters evaluator defines a physically valid recovery at RMSD ≤2 Å plus all 20 physical checks. The numbers below measure whether a correct pose exists in a ranked shortlist. An oracle selector would need the experimental reference to choose the correct pose, so these figures are upper bounds for candidate selection and ranking.

| Benchmark | Cases | Valid top-1 | Valid within 3 | Valid within 5 | Valid within 9 | Geometric within 9 |
|---|---:|---:|---:|---:|---:|---:|
| Astex Non-native | 1,112 | 343 | 460 | 498 | 540 | 548 |
| PoseBusters v2 | 308 | 183 | 231 | 238 | 249 | 266 |
| Wierbowski | 178 | 35 | 53 | 61 | 70 | 72 |
| Tide 2026 | 33 | 11 | 20 | 20 | 23 | 23 |

The existing lists contain enough valid candidates to attain 40% on Astex, 75% on PoseBusters and 35% on Wierbowski through candidate selection alone. This sets a concrete target for learned pose ranking on training data from other complexes.

The site-guided search prototype also produced nine poses for every case in the 463-case PoseX-CD independent-pocket panel. We evaluated all 4,167 poses with the pinned protein-aligned RMSD and physical checks. Its valid top-1, top-3, top-5 and top-9 counts are 210, 256, 270 and 280, respectively. A total of 284 cases contain a geometrically near-native pose within the nine. The 55% target therefore lies within the existing shortlist coverage.

The unfiltered native archives from a deterministic pilot show additional geometric headroom, including poses discarded before detailed feature-based ranking.

| Benchmark | Pilot cases | Any native candidate | Retained for detailed scoring | Native top 24 | Native top 9 |
|---|---:|---:|---:|---:|---:|
| Astex Non-native | 100 | 78 | 65 | 52 | 45 |
| PoseBusters v2 | 60 | 58 | 58 | 55 | 54 |
| Wierbowski | 60 | 47 | 37 | 31 | 26 |
| Tide 2026 | 33 | 28 | 25 | 21 | 15 |

The pilot measures symmetry-aware geometric coverage before the final learned rigid adjustment. It does not establish physical validity of the entire raw archive. It identifies early candidate pruning and ranking as separate places to improve.

[Aggregate counts](oracle-summary.csv) · [Astex per-pose results](astex-oracle.csv) · [PoseBusters per-pose results](posebusters-oracle.csv) · [Wierbowski per-pose results](wierbowski-oracle.csv) · [Tide per-pose results](tide-oracle.csv)
