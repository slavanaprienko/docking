# CPU accuracy research

Local research configuration following Docking 0.13.0. This directory preserves the experimental training, inference and evaluation commands. The released benchmark tables refer to the v0.13.0 methods.

## Candidate selection

[Astex shortlist diagnostic](ASTEX_ORACLE.md) and [coverage across the four CPU benchmarks](RANKING_CEILINGS.md) establish the attainable ceiling for ranking the existing nine-pose lists.

Meridian learns a nonlinear ranking from the native 890-dimensional interaction basis and energy. Its training archive excludes the PDB endpoints of the benchmark panels. Sextant constructs pairs of distinct ligands from the same non-benchmark protein accession, aligns their local protein structures and learns how much template overlap and chemical interaction scores should influence the pose ranking. Quay extends this approach by generating new cross-docking candidate pools against the alternative experimental receptor and training on the resulting candidate scores and interaction features.

The first Quay training corpus contains 2,807 external cross-docks. The expanded corpus contains 11,725 prepared experimental complexes and a manifest of 30,131 aligned cross-docking pairs. The training and validation partitions are grouped by protein accession. Ballast learns per-atom receptor-facing interactions, comparisons of the same ligand atom across poses, molecular graph relationships and shortlist context. Its marker-free branch also accepts independently generated redocking examples. Draft uses the cheap geometric and native-score features to preserve additional candidates before detailed scoring.

| Benchmark | Released valid top-1 | Site-guided search and Quay | Broad candidate scoring |
|---|---:|---:|---:|
| Astex Non-native | 343/1,112 | 365/1,112 | 353/1,112 |
| PoseX-CD Human 463 | 200/463 | 221/463 | 212/463 |
| PoseBusters v2 | 183/308 | 183/308 | 184/308 |
| Wierbowski | 35/178 | 44/178 | 44/178 |
| Tide 2026 | 11/33 | 16/33 | 16/33 |

These local prototype results use the existing independent-pocket inputs and the same pinned physical-validity endpoints. PoseBusters takes the marker-free path. All failures count as misses. [Per-case scores](prototype-results.csv) include both prototype configurations. Timings at matched resources remain to be measured.

## Candidate generation

Site-guided search builds an element-sensitive spatial attraction field around the separately bound template molecule. The `--site-extra` configuration preserves the ordinary search and adds a half-budget guided search. The independent shape-alignment experiment adds RDKit conformers aligned to the template and optimizes them with the native engine. Arclight generates additional low-strain geometry for flexible ligands and rings from the query chemistry alone.

The atom-cloud shape experiment constructs an unbonded reference from the permitted site coordinates and elements, aligns independent query conformers, and refines the resulting rigid placements with chemical-environment matching. Fender tests bounded repulsive rigid adjustments and constrained internal strain optimization inside the docking workflow. Both methods use the prepared receptor and query independently of the experimental answer.

Fender was applied to every first pose from Quay (the broad candidate scorer was used for PoseBusters). It recovered 35 additional physically valid first poses without losing an existing valid recovery. Geometric top-1 counts were unchanged. The 299 modified predictions were rechecked with the pinned verifier. Identical predictions retain their previous verifier results.

| Benchmark | Prior valid top-1 | Rigid correction | Rigid and internal correction |
|---|---:|---:|---:|
| Astex Non-native | 365 | 382 | 385/1,112 |
| PoseX-CD | 221 | 225 | 229/463 |
| PoseBusters v2 | 184 | 185 | 189/308 |
| Wierbowski | 44 | 45 | 45/178 |
| Tide 2026 | 16 | 17 | 17/33 |

[Per-case verification results and correction times](physical-refinement-results.csv). These are integrated, bounded docking refinement experiments, using the original receptor geometry. The timing receipts measure the correction on stored predictions during concurrent CPU workloads.

## Learned selection after Quay

The first expanded Ballast model uses 31,850 external docking archives, including both cross-docks and independently generated redocks. Training and validation use 23,224 and 8,626 examples from disjoint protein accessions. On the validation set the site head increased geometric first-pose recovery from 2,570 to 2,862 of 5,404 cases. The box head increased recovery from 3,995 to 4,406 of 8,626.

The model was applied to the nine poses returned by the existing Quay model trained on 2,807 external cross-docks. Fender corrected the selected pose. All variants below share the same saved native candidate pools and pinned evaluation. The original full panels supply the denominators; three missing Astex pools count as misses.

| Benchmark | Quay + Fender | Quay + Ballast + Fender | Gained | Lost |
|---|---:|---:|---:|---:|
| Astex Non-native | 385/1,112 | 403/1,112 | 38 | 20 |
| PoseX-CD | 229/463 | 233/463 | 10 | 6 |
| PoseBusters v2 | 189/308 | 190/308 | 11 | 10 |
| Wierbowski | 45/178 | 47/178 | 8 | 6 |
| Tide 2026 | 17/33 | 17/33 | 1 | 1 |

The additional atom-context selection took an average of 0.24–0.52 seconds per case across the panels during the shared Linux CPU run. [Per-case results](ballast-secondary-results.csv). These are replay results from saved pools, whereas the 0.14 release reports fresh end-to-end invocations.

Shoal uses the expanded cross-docking archives to measure spatial agreement between poses and their chemistry and search scores. Its training excludes the 2,807 examples used by its fixed Quay teacher. Its validation partition also excludes the teacher's protein accessions.

The expanded Quay model uses 32,903 external cross-docking archives. The expanded Ballast model uses 41,808 cross-docking and redocking examples, with 30,502 training and 11,306 validation cases from disjoint protein accessions. The full combination improves PoseX, PoseBusters and Wierbowski relative to the earlier Ballast configuration. The earlier configuration gives the higher Astex count.

| Benchmark | Initial Quay + Fender | Initial Quay + expanded Ballast (first checkpoint) + Fender | Full Quay + full Ballast + Fender | Initial Quay + Shoal + Fender |
|---|---:|---:|---:|---:|
| Astex Non-native | 385 | **403** | 360 | 385 |
| PoseX-CD | 229 | 233 | **244** | 231 |
| PoseBusters v2 | 189 | 190 | **196** | 189 |
| Wierbowski | 45 | 47 | **53** | 46 |
| Tide 2026 | 17 | 17 | 16 | 15 |

All 2,091 available cases were evaluated on each variant. The three unavailable Astex cases count as misses against the 1,112-case denominator. [Per-case expanded results](expanded-ranking-results.csv). These are research replays, using the same native pose archives as the prior experiment. The counts describe different model combinations.

Shoal increased geometric first-pose recovery from 3,740 to 3,839 of 7,547 external validation cross-docks. A second confidence model trained to decide whether to replace Quay's first pose increased the held-out count from 1,490 to 1,493 in 3,379 cases and decreased the calibration count from 1,291 to 1,289 in 2,113 cases. The confidence model was left out of the benchmark experiment.

## Experiment environment

Run from the checkout root. The training scripts use the extracted inputs, answers, and prior outputs under `build/frontier`, and the independent training corpus under `../sol_corpus/full`. The full score scripts require the pinned PoseBusters 0.4.4/RDKit 2024.09.1 evaluator. Python ranking experiments require LightGBM 4.6.0 in the development environment. The shape generator uses RDKit 2024.09.1. The candidate generation and model training environment uses the repository's standard RDKit version.

The experimental models and benchmark runs are local artifacts.
