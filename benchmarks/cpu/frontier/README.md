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

## Combine independent ranking checkpoints

Both Quay checkpoints were crossed with the 31,850-example and 41,808-example Ballast checkpoints. The two-model ensemble averages their standardized scores after applying each model's rank cost. A candidate must exceed the incumbent by at least 0.15 standardized score units to replace it. All variants apply Fender after selection. Six of the 4,182 individual-model selections differed from the original runs when recomputed from saved SDF coordinates.

| Quay training pairs | Ballast | Astex | PoseX-CD | PoseBusters | Wierbowski | Tide | Total |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2,807 | Ensemble | 397 | 242 | 194 | 50 | 16 | **899** |
| 32,903 | Ensemble | 393 | 242 | 194 | 54 | 15 | 898 |
| 2,807 | 31,850 examples | 403 | 233 | 191 | 47 | 17 | 891 |
| 32,903 | 31,850 examples | 398 | 230 | 191 | 52 | 16 | 887 |
| 2,807 | 41,808 examples | 364 | 242 | 196 | 51 | 17 | 870 |
| 32,903 | 41,808 examples | 360 | 242 | 196 | 53 | 16 | 867 |

The single highest aggregate configuration recovered 899 valid first poses on the 2,094-case roster, including the three unavailable Astex cases as misses. [Per-case results](recombined-results.csv).

## Receptor-only fields and flexible search

Beacon learned typed ligand occupancy from 1,554,434 sampled points in external experimental complexes and validated on 581,721 sampled points from held-out protein accessions. Its occupancy average precision was 0.816 against a positive-class prevalence of 0.354. The initial sampling method adds a half-budget search biased toward predicted hotspots. On the 308-case PoseBusters panel, the control with Ballast and Fender recovered 190 valid first poses and the Beacon arm recovered 187. On 235 Astex apo cases the counts were 38 and 39. The model's field prediction took a mean 1.9 seconds per case during the shared Linux run.

Scoring all nine uncorrected poses found valid recoveries for 245 control and 243 Beacon PoseBusters cases, and 78 control and 79 Beacon Astex apo cases. The additional sampling did not materially increase shortlist coverage.

Keel grows ligands through a receptor-conditioned fragment beam with the same native refinement budget as the control. The 256-case subset comprises query molecules with at least nine RDKit rotatable bonds. Of its 165 Astex cases, 134 cross-dock the same HIV protease query into different receptors.

| Panel | Cases | Control + Fender | Keel + Fender | Control valid top-nine | Keel valid top-nine |
|---|---:|---:|---:|---:|---:|
| Astex | 165 | 8 | 11 | 20 | 21 |
| PoseBusters | 44 | 13 | 12 | 18 | 19 |
| PoseX-CD | 6 | 3 | 3 | 4 | 4 |
| Wierbowski | 38 | 4 | 5 | 6 | 6 |
| Tide | 3 | 0 | 1 | 2 | 2 |

The top-nine endpoint uses the nine raw ranked poses, before Fender. The first-pose endpoint uses the corrected pose. [Per-case search results](search-results.csv). The two methods were evaluated on identical permitted inputs and the same receptor structures.

Grapnel adds partial scaffold anchors using the coordinates and inferred connectivity of the site marker. On the 210 occupied high-flexibility cases, the Ballast and Fender control recovered 16 valid first poses, and adding Grapnel also recovered 16. This sampling strategy is retained for research.

Weft uses the same allowed partial scaffold correspondences to condition independent ETKDG conformer generation, followed by tethered force-field optimization and stereochemical checks. It passes up to four locally optimized alternate conformers to native search while preserving the native search budget. It generated alternate conformers in 185 of the 210 occupied, high-flexibility cases. All 210 cases completed. The fresh ordinary Quay and Ballast ensemble search provides the matched control.

| Panel | Cases | Ordinary first pose | Weft first pose | Ordinary valid top-nine | Weft valid top-nine |
|---|---:|---:|---:|---:|---:|
| Astex | 163 | 8 | 41 | 20 | 74 |
| PoseX-CD | 6 | 3 | 4 | 4 | 4 |
| Wierbowski | 38 | 4 | 2 | 6 | 5 |
| Tide | 3 | 1 | 2 | 2 | 2 |

Of the 163 Astex cases, 133 use the same flexible HIV protease query, and recovery for that query increases from 3 to 33. Mean conformer generation took 4.90 seconds and the complete prepared-input Weft experiment took 8.50 seconds per eligible case during the shared CPU run. [Per-case results](weft-results.csv).

A deterministic research configuration applies Weft to occupied pockets with at least nine RDKit rotatable bonds and uses fresh Spinnaker with the Ballast ensemble elsewhere. Composing the fresh outputs under this rule gives 413 Astex, 239 PoseX, 192 PoseBusters, 51 Wierbowski and 19 Tide recoveries, for 914/2,094 overall. Its integrated execution and matched latency remain to be measured.

We extended the same conditioning method to the 831 occupied-pocket cases with four to eight rotatable bonds. Both arms used the same native binary, starting inputs, search budget and CPU worker. The ordinary arm used the wider Spinnaker selector with the two-model Ballast ensemble.

| Panel | Cases | Ordinary first pose | Weft first pose | Ordinary valid top-nine | Weft valid top-nine |
|---|---:|---:|---:|---:|---:|
| Astex | 463 | 253 | 264 | 332 | 335 |
| PoseX-CD | 280 | 136 | 138 | 167 | 165 |
| Wierbowski | 68 | 17 | 15 | 23 | 26 |
| Tide | 20 | 12 | 10 | 14 | 13 |

The original Quay and Ballast control raw top-nine counts come from the earlier matched native search oracle. The first-pose control uses Spinnaker. The broader conditioning rule adds nine valid first poses over the high-flexibility-only adaptive workflow across the full roster. [Weft predictions](weft-moderate-results.csv) · [Matched control](weft-moderate-control-results.csv) · [Weft shortlist oracle](weft-moderate-oracle.csv).

Loom explores compatible simultaneous scaffold mappings on disconnected rigid parts of a flexible ligand. It uses the same six-map embedding budget as Weft and the same native search budget. In the 210 eligible high-flexibility cases it recovered 32 Astex, two PoseX, six Wierbowski and one Tide valid first poses, compared with Weft's 41, four, two and two, respectively. It yields complementary Wierbowski conformations at the cost of reduced aggregate recovery and increased conformer generation time. [Per-case Loom results](loom-results.csv).

The nine-pose lists from Weft and Loom contain a valid pose in 91/163 eligible Astex cases when combined. The individual coverage counts are 74 and 72. Loom contributes 17 Astex recoveries unavailable in the Weft shortlist, as well as two additional recoverable Wierbowski cases. [Loom per-pose oracle](loom-oracle.csv).

## Wider atom-context learning

Spinnaker learns to select from the 24 candidates retained by Quay before the final nine-pose shortlist. Training uses 22,012 external cross-docks and validation uses 7,547 cross-docks disjoint from the fixed Quay teacher's protein accessions. The site head recovered 4,043 geometric first poses out of 7,547 validation cases, compared with 3,740 from the teacher and an oracle of 5,656.

| Benchmark | Quay + Spinnaker + Fender |
|---|---:|
| Astex Non-native | 401/1,112 |
| PoseX-CD | 236/463 |
| PoseBusters v2 | 189/308 |
| Wierbowski | 52/178 |
| Tide 2026 | 16/33 |

The box-only path uses the existing wide ranker. This experiment recovers 894 valid first poses across 2,094 cases, compared with 899 in the earlier two-model ensemble.

Applying the two Ballast checkpoints to the Spinnaker shortlist produces the following replay results.

| Ballast combination | Astex | PoseX-CD | PoseBusters | Wierbowski | Tide | Total |
|---|---:|---:|---:|---:|---:|---:|
| 31,850 examples | **406** | 234 | 191 | 49 | 16 | 896 |
| 41,808 examples | 368 | **244** | **196** | 51 | 16 | 875 |
| Equal-weight ensemble | 401 | 242 | 194 | 52 | 15 | **904** |

[Per-case ensemble results](spinnaker-ensemble-results.csv). These variants share stored native search pools. The equal-weight ensemble is the strongest single configuration in this replay study.

A fresh Linux native-search replay of the equal-weight ensemble recovered 380 Astex, 238 PoseX, 192 PoseBusters, 53 Wierbowski and 18 Tide first poses, for 881 valid recoveries on the full 2,094-case roster. This is 35 more than the 0.14 release and five more than the matched fresh ordinary Quay and Ballast ensemble search. [Per-case fresh results](spinnaker-fresh-results.csv). The prepared-input experimental runner includes the learned selection and Fender correction. Its concurrent wall times do not establish a matched complete-CLI speed comparison.

## Learnable native interaction fields

Tessera fits a sparse differentiable residual potential to the native chemical interaction grid. The basis covers 33 ligand types, 33 receptor types, three residue roles, two radial and directional channels, and 13 distance knots from 2 to 6.8 Å. The model trained on sampled docking candidates from 22,012 external cross-docks. Its 8,084 held-out cross-docks contain 6,405 candidate sets with a pose within 2 Å. Native energy chooses a near-native pose in 1,234 sets. The learned residual chooses one in 3,438 sets at the selected strength of 1.5. These numbers measure selection on sampled training-style candidate pools.

Compass conditions a mixture of four interaction fields on ligand chemistry and pocket geometry. Each query's mixture compiles into a single native-grid residual. The best checkpoint selects 3,614 geometric recoveries using a permitted reference marker and 3,609 using box-only context, out of the same 8,084 external validation sets. Actual end-to-end tests use the same prepared inputs and physical checks as the ordinary Trim configuration.

The fresh native search comparison gives the following physically valid first-pose counts. Both arms use the same native refinement budget and the same initial Quay, two-model Ballast ensemble and Fender correction.

| Benchmark | Ordinary search | Tessera field search | Either first pose (oracle) |
|---|---:|---:|---:|
| Astex Non-native | 377/1,112 | 342/1,112 | 426/1,112 |
| PoseX-CD | 238/463 | 227/463 | 252/463 |
| PoseBusters v2 | 192/308 | 96/308 | 197/308 |
| Wierbowski | 52/178 | 47/178 | 60/178 |
| Tide 2026 | 17/33 | 13/33 | 18/33 |
| **Total** | **876/2,094** | **725/2,094** | **953/2,094** |

The full-strength residual degrades search, especially in the box-only redocking panel. It nevertheless finds 77 successful first poses on cases missed by the ordinary search. Selecting either successful first pose using the experimental answer is an oracle diagnostic. It motivates training a selector on multiple independent sampling hypotheses. [Per-case field results](tessera-results.csv) include the pure field and mixed-score ablations. The ordinary arm is a fresh Linux replay, whereas the 899 recoveries above came from stored search pools. The remaining verification was moved to an isolated Linux CPU worker after reproducing 320 existing pose classifications with the pinned RDKit, PoseBusters and PyMOL versions.

We also verified all 37,638 raw poses in the two nine-pose shortlists, before Fender. These counts measure whether at least one candidate passes the joint RMSD and physical-validity endpoint.

| Benchmark | Ordinary top-nine | Tessera top-nine | Combined shortlist |
|---|---:|---:|---:|
| Astex Non-native | 575/1,112 | 500/1,112 | 607/1,112 |
| PoseX-CD | 284/463 | 280/463 | 295/463 |
| PoseBusters v2 | 249/308 | 131/308 | 250/308 |
| Wierbowski | 77/178 | 74/178 | 83/178 |
| Tide 2026 | 22/33 | 23/33 | 24/33 |

The ordinary shortlist alone contains enough valid poses to attain each of the current research targets with a sufficiently accurate selector. The combined pools add 52 recoverable cases. [Per-pose oracle results](tessera-oracle.csv). Benchmark poses and oracle labels enter only the isolated verification pipeline.

The Compass experiment reduces the learned field strength during native optimization to 0.5, retaining its externally selected score strength for the scoring ablation. It uses the same ordinary control, Quay and Ballast checkpoints.

| Benchmark | Ordinary first pose | Compass first pose | Either first pose (oracle) |
|---|---:|---:|---:|
| Astex Non-native | 377 | 387 | 424 |
| PoseX-CD | 238 | 241 | 253 |
| PoseBusters v2 | 192 | 170 | 209 |
| Wierbowski | 52 | 46 | 58 |
| Tide 2026 | 17 | 17 | 18 |
| **Total** | **876** | **861** | **962** |

Compass generates 86 successful first poses on cases missed by the ordinary search. Its net result remains weaker across the five panels, reflecting a 22-pose loss on PoseBusters. [Per-case results](compass-results.csv).

Breakwater adds local energy supervision to the decoy-ranking loss. It uses 11,721 permitted external crystals, generating 433,677 examples including their original poses and symmetric rigid perturbations at 0.5, 1 and 2 Å. The selected field ranks 95.2% of the held-out perturbations above their crystal structure's energy at the selected strength, compared with 89.4% for the initial Tessera coefficients at the same strength. Its sampled decoy-list recovery is 3,503/8,084.

| Benchmark | Ordinary search | Tessera | Breakwater |
|---|---:|---:|---:|
| Astex Non-native | 377 | 342 | 365 |
| PoseX-CD | 238 | 227 | 236 |
| PoseBusters v2 | 192 | 96 | 140 |
| Wierbowski | 52 | 47 | 49 |
| Tide 2026 | 17 | 13 | 15 |
| **Total** | **876** | **725** | **805** |

Local physical supervision improves the learned field's actual search relative to the initial Tessera model. The ordinary search remains the stronger configuration. [Per-case results](breakwater-results.csv).

The Compass and Breakwater shortlists contribute 37,638 additional raw predictions. Verifying them with the same physical endpoint raises the observed four-search candidate ceiling. Adding the eligible Weft shortlists further increases that ceiling.

| Benchmark | Ordinary top-nine | Four field/search pools | Four pools and eligible Weft |
|---|---:|---:|---:|
| Astex Non-native | 575 | 643 | 682 |
| PoseX-CD | 284 | 299 | 299 |
| PoseBusters v2 | 249 | 256 | 256 |
| Wierbowski | 77 | 92 | 94 |
| Tide 2026 | 22 | 25 | 25 |

These are oracle counts. The expanded pool supplies new viable poses, with selection from that pool remaining the principal accuracy problem. [Per-pose Compass and Breakwater verification](newfield-oracle.csv).

Flotilla describes a pose using 586 rank-independent atom environment and optional marker geometry features. It uses 71,367 candidate lists from the external training corpus, containing 1,085,688 poses. The accession-held-out validation comprises 18,853 lists, with 52,514 used for fitting. The selected 120-tree checkpoint recovers 7,790 geometric first poses from 15,631 site-aware lists compared with 7,579 from their original ranking. With the marker withheld, it recovers 7,332 out of 18,853, compared with 9,004 from the original ranking. A further calibration and test split of external held-out accessions found that preserving Ballast's incumbent gave the higher accuracy. The field combination experiment therefore reports the unguarded Flotilla choices explicitly.

| Flotilla candidate pool | Astex | PoseX-CD | PoseBusters | Wierbowski | Tide | Total |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 342 | 218 | 157 | 49 | 17 | 783 |
| Tessera | 318 | 208 | 78 | 42 | 13 | 659 |
| Compass | 349 | 206 | 140 | 50 | 16 | 761 |
| Ordinary and Tessera | 334 | 217 | 150 | 50 | 15 | 766 |
| Ordinary and Compass | 339 | 210 | 148 | 52 | 17 | 766 |
| All three | 333 | 210 | 143 | 52 | 16 | 754 |

All 2,091 available cases were scored with the pinned joint endpoint. No confidence-gated choice replaced the Ballast incumbent. Its replay yielded 877 valid first poses, including one additional PoseBusters case after recomputing Fender from serialized shortlist coordinates. This change is unrelated to pose selection. [Per-case results](flotilla-results.csv). The research continues with a ranker that can preserve the native ranking evidence while comparing alternative atom environments.

Rigging learns four atom-level prototypes across the corresponding atoms of candidates in a shortlist, two molecular graph message layers and a pooled pose-context encoder. Its 96-channel version contains 212,364 neural parameters. Training uses all 71,367 eligible external lists and 1,085,688 candidate poses. The selected checkpoint is epoch three, based on held-out accession validation. Training was stopped after epoch six when validation accuracy had declined for three consecutive full passes through the corpus.

| Selector on the Spinnaker shortlist | Astex | PoseX-CD | PoseBusters | Wierbowski | Tide | Total |
|---|---:|---:|---:|---:|---:|---:|
| Ballast ensemble | 401 | 242 | 194 | 52 | 15 | 904 |
| Rigging epoch one | 414 | 235 | 181 | 50 | 17 | 897 |
| Three-model ensemble, epoch one | 409 | 240 | 195 | 53 | 17 | 914 |
| Rigging epoch three | 408 | 239 | 182 | 50 | 18 | 897 |
| Three-model ensemble, epoch three | 409 | 241 | 198 | 52 | 17 | 917 |

These are same-pool replays on saved Spinnaker shortlists. The external validation-selected checkpoint gives the higher three-model ensemble count. [First checkpoint](rigging-first-results.csv) · [Selected checkpoint](rigging-best-results.csv).

## Fresh Weft and Rigging integration

The complete 2,094-case evaluation uses Weft for occupied pockets with at least four rotatable bonds, Spinnaker for the other occupied pockets, and the existing broad ranking path for box-only cases. All 2,091 available cases completed fresh native search. Three unavailable Astex inputs count as misses. Rigging and Ballast select poses from the same shortlist, followed by Fender. The ensemble uses the frozen external validation-selected Rigging checkpoint.

| Selector | Astex (1,112) | PoseX-CD (463) | PoseBusters (308) | Wierbowski (178) | Tide (33) | Total (2,094) |
|---|---:|---:|---:|---:|---:|---:|
| Ballast ensemble | 424 | 241 | 192 | 49 | 17 | 923 |
| Rigging | 427 | 233 | 176 | 47 | 17 | 900 |
| Three-model ensemble | 431 | 240 | 194 | 49 | 17 | **931** |
| Released Trim 0.14 | 378 | 224 | 184 | 48 | 12 | 846 |

These are fresh prepared-input research runs using the identical physical endpoint as the release. A matched cold-start CLI timing study remains separate. [Per-case measurements](rigging-weft-fresh-results.csv).

The paired-search model was fitted on 2,500 external ordinary and Weft search pairs from disjoint training, calibration and test protein accessions. The validation-selected replacement gate improved geometric recovery from 116 to 119 out of 222 held-out cases. On benchmark poses, the paired selector did not exceed independent Weft and Ballast ranking.

| Cohort | Cases | Ordinary + Ballast | Weft + Ballast | Paired selector | Paired gate |
|---|---:|---:|---:|---:|---:|
| Occupied moderate flexibility | 831 | 410 | 428 | 397 | 402 |
| Occupied high flexibility | 210 | 16 | 49 | 40 | 30 |

All cells use the joint valid top-1 endpoint after Fender. The first cohort replays the matched stored shortlists and the second uses fresh paired native search. [Moderate results](weft-paired-moderate-results.csv) · [High-flexibility results](weft-paired-highflex-results.csv).

Knot adds 52 descriptors of cooperative ligand–receptor interactions, including capacity-aware hydrogen bonds, polar and hydrophobic contact networks, charge competition and local strain. The matched external ablation increased held-out geometric recovery from 115 to 118/222 before gating, and 115 to 117 after the calibration-selected gate. On the 210 high-flexibility benchmark cases it recovered 46 valid first poses, compared with 40 for the matched paired ranker without Knot and 49 for independently selected Weft poses. On the moderate-flexibility cohort the corresponding counts were 398, 397 and 428. [High-flexibility ablation](knot-highflex-results.csv) · [Moderate-flexibility ablation](knot-moderate-results.csv).

## Geometric coverage before candidate pruning

We investigated the complete saved ordinary native archives using the pinned symmetry-aware RMSD implementation. Element-distance bounds safely reject far-away poses before exact mapping. These counts indicate whether any pose within each stage has RMSD ≤2 Å. They do not measure the 20 physical checks or predict achievable first-pose accuracy.

| Panel | Available archives | Native 9 | Native 24 | Retained for learned scoring | Entire archive |
|---|---:|---:|---:|---:|---:|
| Astex Non-native | 1,109 | 514 | 601 | 740 | 935 (84.3%) |
| PoseBusters v2 | 308 | 260 | 272 | 283 | 286 (92.9%) |
| Wierbowski | 178 | 78 | 88 | 102 | 134 (75.3%) |
| Tide | 33 | 23 | 23 | 24 | 29 (87.9%) |
| PoseX-CD | 463 | 278 | 292 | ≥307 | ≥372 (80.3%) |

The four non-PoseX cohorts have an exact threshold-existence result for every available archive. PoseX native nine and 24 are also exact. The larger PoseX stages report verified lower bounds after screening with a fixed protein transform and checking promising candidates with the official per-pose alignment. The largest proven pruning loss is in Astex, where 195 geometrically recoverable cases have no near-native candidate among the retained poses. [Per-case coverage](raw-archive-coverage.csv) · [Diagnostic implementation](score_raw_archive_oracle.py).

The subsequent physical witness audit checks the unique near-native witnesses from each stage against the same joint endpoint before any physical correction. These are lower bounds on candidate-pool coverage because other near-native poses may also pass the checks.

| Panel | Available archives | Native 9 | Native 24 | Retained | Entire archive |
|---|---:|---:|---:|---:|---:|
| Astex Non-native | 1,109 | 487 | 565 | 670 | ≥822 (74.1%) |
| PoseX-CD | 463 | 274 | 288 | 301 | ≥357 (77.1%) |
| PoseBusters v2 | 308 | 238 | 245 | 249 | ≥250 (81.2%) |
| Wierbowski | 178 | 73 | 83 | 94 | ≥117 (65.7%) |
| Tide | 33 | 22 | 22 | 23 | ≥26 (78.8%) |

All 2,091 available archives completed the audit. The entire ordinary native archive contains verified physically valid poses in at least 1,572 of these cases. The lower bounds establish substantial room for candidate preservation and pose selection. [Per-case bounds](raw-joint-coverage.csv) · [Physical witness evaluator](score_raw_joint_oracle.py).

## Experiment environment

Run from the checkout root. The training scripts use the extracted inputs, answers, and prior outputs under `build/frontier`, and the independent training corpus under `../sol_corpus/full`. The full score scripts require the pinned PoseBusters 0.4.4/RDKit 2024.09.1 evaluator. Python ranking experiments require LightGBM 4.6.0 in the development environment. The shape generator uses RDKit 2024.09.1. The candidate generation and model training environment uses the repository's standard RDKit version.

The experimental models and benchmark runs are local artifacts.
