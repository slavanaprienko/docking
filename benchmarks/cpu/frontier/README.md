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

## Experiment environment

Run from the checkout root. The training scripts use the extracted inputs, answers, and prior outputs under `build/frontier`, and the independent training corpus under `../sol_corpus/full`. The full score scripts require the pinned PoseBusters 0.4.4/RDKit 2024.09.1 evaluator. Python ranking experiments require LightGBM 4.6.0 in the development environment. The shape generator uses RDKit 2024.09.1. The candidate generation and model training environment uses the repository's standard RDKit version.

The experimental models and benchmark runs are local artifacts.
