# Historical benchmark results

For the current CPU and GPU comparison, see [PoseX-CD Human 463 — Independent Pocket](../independent/README.md). The studies below use earlier workflows and scoring rules.

The [0.9 known-pocket study](precision09/README.md) compares workflows with and without earlier ligands. On 638 human PoseX cross-docks, the number of physically valid first poses within 2 Å rose from 282 to **312** when both procedures could use earlier complexes. The [case-level evidence](precision09/paired_cases.csv) and [paired intervals](precision09/intervals.py) cover all 860 cross-docks and redocks. A separate [aligned comparison](precision09/aligned/README.md) includes GNINA, AlphaFold 3 and SurfDock under their published input conditions.

The [refinement study](refinement08/README.md) reuses the original candidate sets. It raised the number of physically valid first poses from 222 to **273 of 612** matched human cross-docks. The [full search audit](refinement08/CEILING.md) found a correct candidate in 503 of them. The [aligned comparison](refinement08/aligned/README.md) reports first-pose accuracy alongside published neural methods under a separate scoring protocol.

The [input audit](posex-inputs/README.md) compares what each method sees, counts repeated sequence and ligand inputs, and measures how much orientation information a reference-shaped pocket can contain. The [five-pocket potency study](refinement08/potency/README.md) tests a different question about ranking compounds by binding strength.

The [original human PoseX comparison](external07/README.md) covers 222 redocking and 638 cross-docking cases. On the 612 cross cases that all five methods finished, Fixed Dock recovered a physically valid first pose for 222, versus 159 for Vina. The counts within nine were 394 and 263. The advantage at rank one disappeared after excluding receptors shared with an earlier PoseBusters panel. The [comparison script](../pose_ranking/external.py) reproduces the matched and all-case statistics.

The [0.7 development report](preparation/README.md) compares full-pool pose ranking, earlier co-crystals, residue contacts, conserved waters, protonation and OpenMM. It includes binary outcomes and paired uncertainty for 905 redocks, the overlapping 455 earlier-receptor requests and two preparation studies.

See the [0.6 pose and screening comparisons](transfer/README.md) for refitted interaction weights, ligand ensembles, official validation splits and matched controls. The [selectivity report](selectivity/README.md) covers alternate pose ranking, kinase selectivity and additional decoy panels. The [0.5 report](comparison/README.md) records comparisons with Vina, DOCK and published neural rescoring. The earlier experiments below use different protocols.

An earlier prepared-pocket comparison favored Fixed Dock on 13 new ligand scaffolds. A broader predicted-pocket comparison favored Vina on physically valid top-nine recovery. Separately, a target-specific ligand model improved early recovery of measured actives across eight human targets.

The protocol files preserve their original text and checksums. Three references in those files point outside this snapshot. The orientation archive in `proposal-replay/protocol.md` and the mask and cohort files in `single-auxiliary-assay/protocol.md` are unavailable here.

## Pose accuracy

| Evaluation | Fixed Dock first / top nine | Comparator first / top nine | Endpoint |
| --- | ---: | ---: | --- |
| 13 held-out scaffolds across FABP4, PARP1 and PPARγ, two seeds each | **7/26 · 13/26** | Vina receptor ensemble **0/26 · 4/26** | Geometric |
| 24 dated human targets, up to three protein-predicted sites | **5/24 · 7/24** | Vina multisite **4/24 · 9/24** | Physically valid |

A geometric hit uses symmetry-aware heavy-atom RMSD below 2 Å in the receptor frame. A physical hit must also pass the recorded PoseBusters checks. The prepared-pocket policy chose among native restart schedules using tuning ligands. Compared with ordinary box restarts it recovered 13 versus 10 top-nine hits on the new scaffolds and 41 versus 42 on the original cohort. The largest schedule benefit came from FABP4. Vina used the corresponding input structures, ligands, boxes and seeds, with engine-specific parameterization. Meeko omitted two residues in one FABP4 structure and four in one PARP1 structure. [Native schedule protocol](prepared-pockets/policy-protocol.md) · [Per-query native predictions](prepared-pockets/native-predictions.json) · [Vina protocol](prepared-pockets/vina-protocol.md) · [Vina results](prepared-pockets/vina.json)

The dated comparison used stripped holo proteins and the same predicted sites and boxes for both engines. The engines used their respective preparation and search budgets. The multisite comparison was a retrospective follow-up to the first-site run. [Native checks](predicted-sites/native.json) · [Vina protocol](predicted-sites/vina-protocol.md) · [Vina checks](predicted-sites/vina.json)

## Activity screening

The chronological holdout used 5,850 measured compounds in nine endpoint cohorts across eight human targets. Training excluded held-out parents, Murcko scaffolds, and Morgan neighbors with similarity of 0.50 or higher. Each method used the same per-cohort nomination budgets.

| Ligand ranking model | Measured actives in 298 picks | Equal-target AUROC |
| --- | ---: | ---: |
| Six-kernel binary | **282** | 0.803 |
| Exact affinity | 274 | 0.800 |
| Equal-rank blend | 281 | 0.809 |
| Nearest known active by Morgan similarity | 260 | 0.760 |
| Expected random picks | 216.7 | 0.5 |

These retrospective panels are rich in active compounds. The result measures prioritization among compounds already assayed in the literature. The binary model supplies the best hit count here. The blend's paired scaffold interval for the change in hit count spans −8.6 to +6.4. [Protocol](activity-ranking/protocol.md) · [Target-level metrics and intervals](activity-ranking/results.json)

## Closed experiments

- **Refinement had headroom when it received a good pose.** Starting from the deposited geometry, refinement recovered a physically valid pose in **38/39** cases, including **17/18** cases where the blind search had no physically valid pose anywhere. This diagnostic uses the answer as its starting point. [Protocol](crystal-start/protocol.md) · [Per-case results](crystal-start/results.json)
- **Predicted-apo placement lacked correct geometry.** Of 45 missed runs, **39** had a coarse proposal with a centroid within 2 Å but no sub-2 Å pose in the full proposal bank. Three more had no close centroid and three had no predicted site. The replay reproduced all 1,860,864 archived coarse scores and all 21,696 selected starts. [Replay protocol](proposal-replay/protocol.md) · [Stage-by-stage records](proposal-replay/stages.tsv) · [Verification](proposal-replay/verification.log)
- **Redistributing starts did not solve placement.** At the same search budget across **133 cases and 311 lanes**, centroid coverage produced no new physically valid top-nine hits and lost two on the 15-case local panel. The native start selector remains the default. [Matched allocation report](start-allocation/README.md)
- **Neural pose ranking helped in one bounded setting.** A single GNINA checkpoint applied to the first 36 native poses moved dated physical top-nine recovery from **7/24 to 9/24**, with first-pose recovery **5/24** in both arms and local top-nine recovery **6/15** in both. Unrestricted rescoring yielded eight and five top-nine hits on the two panels. Checkpoint training overlap is unresolved. [Protocol](pose-reranking/protocol.md) · [Per-case results](pose-reranking/by-case.tsv)
- **One auxiliary assay did not improve selectivity ranking.** For CA IX over CA II, chemistry plus the auxiliary measurement returned **1/20** selective hits and chemistry alone returned **1/20**. For A3 over A1, the counts were **20/39 and 24/39**. All 1,169 rankings and the provenance of 9,282 activity records passed independent replay. [Protocol](single-auxiliary-assay/protocol.md) · [Paired intervals](single-auxiliary-assay/intervals.tsv) · [Audit](single-auxiliary-assay/audit.json)

The placement diagnostics motivate a future test of receptor-derived orientation proposals from compatible typed contact triplets, followed by the same native refinement. That proposal generator remains a research hypothesis. A useful test would hold receptor families and ligand series out, preserve the start budget, and measure physically valid first poses, top-nine recovery, and candidate-pool headroom.

## Inspect and reproduce

Use the [benchmark commands](../README.md) for runs on bundled fixtures. The records here support checking the reported counts and the comparison protocols. `provenance.json` maps each included record to its original workspace path and digest. Where a record contained an absolute workspace prefix, the included copy uses a relative path. Full raw prediction banks, external checkpoints, and experimental harnesses remain in the original workspace archives.

From the repository root, check the included result files with `shasum -a 256 -c benchmarks/results/SHA256SUMS`.
