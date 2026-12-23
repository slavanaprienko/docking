# Astex Non-native — saved candidate ceiling

The released Trim workflow requests nine ranked poses. We evaluated the saved pose lists from all 1,112 cross-docks against the exact pinned CPU benchmark endpoint (RMSD ≤2 Å and all 20 PoseBusters 0.4.4 checks on the same pose). The three failed docking attempts count as misses. No candidate generation, optimization or relaxation was performed for this diagnostic.

| Receptor subset | Valid first pose | Valid in first 3 | Valid in first 5 | Valid in first 9 |
|---|---:|---:|---:|---:|
| All (1,112) | 343 (30.8%) | 460 (41.4%) | 498 (44.8%) | 540 (48.6%) |
| Occupied (877) | 300 (34.2%) | 399 (45.5%) | 430 (49.0%) | 464 (52.9%) |
| Apo (235) | 43 (18.3%) | 61 (26.0%) | 68 (28.9%) | 76 (32.3%) |

The geometric endpoint identifies 352 first poses and 548 cases with a near-native pose among the nine. There are 197 additional cases in which the first pose fails but an alternative pose passes the joint endpoint. A perfect selector of the existing candidates could reach 48.6%. Achieving 40% requires 445 valid first poses, or 102 of the 197 additional cases if the current 343 correct choices are preserved.

The remaining 572 cases have no physically valid near-native pose in the saved nine, so ranking alone cannot recover them. Searching for additional configurations remains essential for accuracy above the existing shortlist ceiling.

The diagnostic evaluates the exact PoseBusters RMSD module using the original verifier's serialization, molecule loading and configuration. First-pose RMSDs match the original archived results for every successful case. All 9,981 saved poses received the same RMSD test, and 1,349 near-native alternatives received the full physical verifier. The final evaluation completed with zero evaluation errors. [Per-pose results](astex-oracle.csv). A pose outside the RMSD threshold is a joint miss regardless of its physical flags. The three missing pose lists count as failed attempts. The crystal references are used exclusively for this post-prediction diagnostic and are excluded from new ranker training.

Run from the checkout root with the original CPU comparison's pinned evaluator environment and its extracted inputs, answers and outputs:

```sh
python benchmarks/cpu/oracle.py build/frontier astex --workers 3
```
