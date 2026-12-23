# Trim 0.14 CPU evaluation

Trim combines ordinary native search with an additional half-budget search guided by the site molecule's heavy-atom positions and elements. The Quay scorer ranks the combined candidate pool using native search evidence, receptor interaction features and agreement with the site. Fender applies bounded rigid contact correction and constrained ligand strain optimization to the ranked poses. Box-only workflows use the receptor and supplied box, with Fender at the final stage. PoseBusters v2 uses the broad candidate-scoring option.

## Training

Quay uses 2,807 cross-docking pairs assembled from experimentally determined protein–ligand complexes. Each query ligand is independently embedded with ETKDG and optimized before docking into a different structure of the same protein. Local protein alignment determines the experimental reference for training labels. The query reference coordinates enter the training labels after candidate generation and feature extraction. Candidate features include native energy and ranking signals, site overlap, the chemical environments of site atoms, and aggregated receptor interaction terms.

The 2,152 training and 655 validation pairs are grouped by UniProt accession. On the validation pairs, the learned candidate scorer recovers a geometrically near-native first pose for 262 cases, compared with 227 using the original ranking. The final LightGBM ranker refits 120 trees on all the external pairs. The [training manifest](quay-training.json) records the pair identifiers, fitting parameters and model checksum. The [exclusion list](excluded-pdb-ids.txt) contains 2,444 benchmark structure identifiers. Neither endpoint of any training pair appears in that list.

## Evaluation

The input protocol is the same as the established [CPU benchmarks](../README.md) and the [PoseX-CD Human independent-pocket protocol](../../independent/README.md). The valid top-1 endpoint requires RMSD ≤2 Å and all 20 physical checks on the first output pose. PoseX uses the pinned protein-aligned verifier. Failed executions count as misses. Fender runs inside the engine's docking workflow, using the input receptor and ligand to correct severe contacts and excessive conformational strain.

The packaged 0.14 engine ran every case in a fresh Linux process on an AMD EPYC 7713 host. The replay used seed 17, one thread per invocation, nine output modes and the full search budget. Each invocation had a distinct pinned logical CPU, with up to 16 invocations running concurrently. Wall times include native search, Python startup, preparation, ranking, physical correction and output. The time limit was 300 seconds. The `--wide-rank` option was used for PoseBusters v2. All other cases used the ordinary default for the supplied site or box.

| Benchmark | Cases | Within 2 Å | Valid top-1 | Failed | Mean s/ligand |
|---|---:|---:|---:|---:|---:|
| Astex Non-native | 1,112 | 380 | 378 | 3 | 4.94 |
| PoseX-CD Human | 463 | 226 | 224 | 0 | 4.97 |
| PoseBusters v2 | 308 | 198 | 184 | 0 | 5.38 |
| Wierbowski | 178 | 48 | 48 | 0 | 5.25 |
| Tide 2026 | 33 | 13 | 12 | 0 | 5.02 |

The pinned verifiers evaluated every successful execution without an evaluator error. [Per-case outcomes](outcomes.csv) include all 2,094 attempts.

## Paired CPU timing

The timing study selects ten cases from each of six benchmark strata by a hash of the case identifier. Both released engines run sequentially on the same pinned logical CPU on the EPYC 7713 host, with the order alternating between versions. All 120 invocations completed.

| Stratum | Cases | 0.13 mean s/ligand | 0.14 mean s/ligand |
|---|---:|---:|---:|
| Astex occupied | 10 | 2.30 | 3.49 |
| Astex apo | 10 | 2.12 | 2.38 |
| PoseX-CD | 10 | 2.31 | 3.64 |
| PoseBusters v2 | 10 | 2.54 | 3.48 |
| Wierbowski | 10 | 2.29 | 3.60 |
| Tide 2026 | 10 | 2.05 | 3.12 |
| All | 60 | 2.27 | 3.28 |

The median paired runtime ratio is 1.51. [Per-case paired timing receipts](paired-timing.csv) record both durations and the logical CPU used.

## Platform replay

The initial evaluation on stored M2 candidate pools gave 865 valid first poses, including 35 recoveries from Fender that had previously failed a physical check. The packaged Linux run gave 846. Native candidate generation varies with floating-point behavior across platforms. For the five Tide cases recovered on the M2 and missed on Linux, fresh invocations of the 0.14 macOS build reproduced the M2 first-pose coordinates exactly.

To replay the CPU benchmarks, use [prepare_replay.py](../prepare_replay.py) to archive the permitted prepared inputs and [replay.py](../replay.py) to run the packaged CLI. The replay process uses independent inputs. Experimental reference files enter only the pinned evaluation.
