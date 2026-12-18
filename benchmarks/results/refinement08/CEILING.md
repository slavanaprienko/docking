# Full-pool capacity on the human PoseX cross set

The 0.7 native candidate pool contained a pose with fixed-frame, symmetry-aware heavy-atom RMSD below 2 Å and all 26 PoseBusters checks passing in **514 of 638** intended cross-docking cases. The stricter endpoint, which also requires a UFF energy-ratio pass with a 120-second retry for an inconclusive initial check, reached the same 514 cases.

| Cohort | Intended cases | Usable pools | Geometry hits | PB26 hits | PB26 + UFF120 hits |
|---|---:|---:|---:|---:|---:|
| All cross cases | 638 | 624 | 526 | 514 | 514 |
| Matched public controls | 612 | 612 | 514 | 503 | 503 |
| Without PB115 receptor overlap | 244 | 244 | 209 | 200 | 200 |
| Matched and without PB115 overlap | 236 | 236 | 201 | 193 | 193 |

The matched cohort comprises cases in which public default, thorough fitted, Vina, raw native, and pool ranker all succeeded. The overlap flag comes from the public PoseX roster. PB26 and UFF120 are tabulated separately because a pose passing the geometry and 26 checks may fail the energy requirement.

The full-bank analysis used the observed target structure to locate successful poses anywhere in the sealed pool. This is a retrospective ceiling for ranking those poses. A docking prediction selects from the pool before examining target pose labels. The first-pose and top-nine outcomes below describe released prediction orders, with the full 638 cases as denominator.

| Public control | Successful runs | First PB26 | Top-nine PB26 | First PB26 + UFF120 | Top-nine PB26 + UFF120 |
|---|---:|---:|---:|---:|---:|
| Default | 624 | 116 | 282 | 116 | 282 |
| Thorough fitted | 624 | 149 | 303 | 149 | 303 |
| Vina | 612 | 159 | 263 | 159 | 263 |
| Raw native | 624 | 102 | 258 | 102 | 258 |
| Pool ranker | 624 | 227 | 405 | 227 | 405 |
| With history | 624 | 270 | 431 | 270 | 431 |

The full pool contained all 405 successful pool-ranker top-nine cases and 109 additional cases. In the matched set the counts were 394 selected and 503 available. Without PB115 overlap they were 170 selected and 200 available.

## How many good poses survive the first cut?

The atom model scores the union of the 248 highest evidence scores and the 128 highest preference scores. The two lists overlap. On the 638 cross-docks this step kept **159,044 of 702,576 candidates** (22.6%). It retained a valid near-native pose in **500 of the 514** cases where one existed (97.3%).

| Cases | Valid pose anywhere | Valid pose after the cut | Atom model first | Atom model top nine |
|---|---:|---:|---:|---:|
| All 638 | 514 | 500 | 261 | 423 |
| Matched 612 | 503 | 489 | 256 | 413 |

These counts use the original coordinates before any rigid adjustment. A separate scan recovered the same full-pool results case by case. It checked candidates within 2 Å in the reduced set first. When none passed all 26 checks, it checked the remaining geometric hits until one passed or the list was exhausted. The observed pose is needed to identify a hit. The 500 cases measure what an ideal selector could do on the reduced set.

The [selection table](selection.csv) gives the reduced counts and a passing pose identifier, RMSD and coordinate digest for each success. Its two final columns count geometric hits among the original 24 ranked outputs with and without earlier ligands. Those two columns do not require physical validity. The script checks the [input hashes](selection-provenance.json), matches both other tables by case and recounts the results. It does not rerun docking or physical checks.

```sh
python3 selection_summary.py
```

## Audit and verification

The audit used the original sealed 0.7 pools, prepared receptors, CCD atom order, and graph-compatible experimental references in the supplied receptor frame. The symmetry-aware RMSD was evaluated in that frame. Archived pool-ranker, raw-native, with-history and unshifted choice audits could provide witnesses only when the candidate ID, pose coordinates, reference input and validation settings agreed exactly. With no sufficient archived witness, the audit recomputed the geometric screen and checked remaining near-native candidates in increasing RMSD order, stopping when every requested endpoint had a witness or all qualifying candidates were exhausted.

Across 702,576 original candidates, 18,674 were within the strict geometric cutoff. The audit rescanned geometry in 171 cases and inspected 2,523 near-native physical records, including 123 fresh physical checks. Of the 638 intended cases, 110 had usable pools and lacked a qualifying witness for either endpoint. Each such case exhausted the strict geometric shortlist. Fourteen cases with unavailable shared preparation stayed in the intended denominator. No case remained indeterminate from a physical audit failure. Four inspected candidate records had an unavailable UFF120 result. Both endpoints nevertheless reached the same set of cases.

`ceiling-cases.csv` records per-case cohort flags, pool and audit counts, both endpoint statuses, and the six released controls. Each positive endpoint includes a zero-based native pool slot, fixed-frame RMSD, source and the 26-check pass count. The UFF120 witness also has a pass flag. Slots refer to original pool positions. They are distinct from predicted ranks, and the recorded witness is one validated pose for its endpoint. Blank witness fields mark cases without a witness. `checked_near_native` counts inspected records even when a witness allowed early termination. `unavailable_checks` and `uff120_unavailable` count inspected candidates with the corresponding unavailable result.

## Where did the 339 first-pose misses happen?

Here each of the 612 matched cases appears once. We first check the output after adjustment. Only when all nine miss do we inspect the unchanged candidates. A correct pose must satisfy the 2 Å and 26-check criteria together.

| First stage where a correct pose is found | Cases |
| --- | ---: |
| Final first pose | 273 |
| Final ranks 2 through 9 only | 141 |
| Among candidates the atom model saw but left off the final shortlist | 75 |
| Elsewhere in the original search pool | 14 |
| Nowhere in the original pool | 109 |

In **216 of the 339** first-pose misses, the selector had already seen a valid alternative. This suggests that choosing among candidates is a larger opportunity here than extending the search. It does not tell us how many of those decisions can be learned from the available inputs. The atom model receives the union of the top 248 by evidence and the top 128 by preference. All cases with an adjusted top-nine hit also contained a valid unchanged candidate in that union.

| Change on the matched cases | First gained | First lost | Shortlists gained | Shortlists lost |
| --- | ---: | ---: | ---: | ---: |
| Native energy to the 0.7 ranker | 144 | 20 | 161 | 15 |
| Add atom-level selection | 46 | 12 | 23 | 4 |
| Adjust the selected poses | 22 | 5 | 6 | 5 |

Giving equal weight to each receptor group changes the first-pose gains to 15.2, 6.7 and 0.4 percentage points respectively. The small average contribution from adjustment varies by group. [driver_summary.py](driver_summary.py) checks the identities and counts using the three released outcome tables. It includes the full panel, receptor exclusions, earlier-ligand strata and unavailable pools.

## Recompute

Verify the summary with a standard Python 3 installation.

```sh
python3 ceiling_summary.py ceiling-cases.csv --compare ceiling-summary.json
python3 driver_summary.py
python3 -m unittest test_driver_summary.py
```

Add `--public-cases posex-cases.csv --public-accuracy posex.csv` to check the roster and copied controls against the public PoseX tables. `ceiling-provenance.json` records SHA-256 digests of the source audit, frozen inputs and export files.
