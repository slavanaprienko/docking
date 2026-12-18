# What changed the selected pose?

Selecting from the whole refinement pool gave the largest gain. On **905 human complexes**, energy ordering found **235** physically valid first poses within 2 Å of the reference. The learned selector found **466** in the same searches. Adding earlier structures raised that count to **510**. On **455 earlier-receptor tests**, the combination of guided search and mapped contacts recovered **159** first poses, compared with **63** for energy ordering.

These are **development results**. The 455 cases are a subset of the 905. The choices of method and feature set reflect repeated experiments on these data. The comparisons below use Fixed Dock throughout. They cannot establish superiority to another engine, generalization to a new target family or enrichment of active compounds.

## How to read the counts

Each number counts complexes with at least one qualifying placement at rank one or in ranks one through nine. A hit needs symmetry-corrected heavy-atom RMSD **strictly below 2 Å** in the receptor frame, all 26 geometric and chemical validity checks and the UFF energy check. The evaluation used PoseBusters 0.6.5, allowing up to 120 seconds for the conformer-generation retry. Checks can stop after the first valid near-native candidate. This protocol measures successful pose recovery. It cannot estimate the proportion of all generated poses that are valid.

- The [development manifest](../../pose_ranking/development.json) records the 905 complexes and five folds. Connected receptor groups stay together. A training fold also excludes matching ligand identifiers and heavy-atom graphs from its held-out cases. Close analogues can remain.
- Every learned result uses the corresponding fold-specific model. The [distributed model](../../weights/pose-pool.fdpose) uses all 905 cases. Using it on these same structures would contaminate the test. See [training instructions](../../pose_ranking/README.md).
- The searches start with independent ideal ligand coordinates, seed 1 and a 20 Å cube around a known site. The measurements say nothing about finding an unknown binding pocket.
- Intervals are paired 95% percentile intervals from 10,000 draws of whole receptor groups with replacement, seed 6206. Percentage-point changes use all cases in the sampled groups. The report also includes equal-group estimates. Treat intervals as descriptive because multiple methods were explored.

## Can the input reproduce the reference stereochemistry?

We checked [1,730 complete ligand copies](stereo.csv) in the 905 development cases. The prepared ligand and primary reference agreed at all assessed tetrahedral centers in 398 cases. Ten primary references had an opposite orientation at one or more centers, 11 were ambiguous and 486 had no assessable center. **All 905 cases remain in the results.** A flipped center can invalidate a pose even when most heavy atoms are close to the reference.

The [checker](../../reference_stereo.py) compares the signed volumes of named heavy-atom bonds. It checks graph compatibility before using atom names. When names differ it considers alternative graph mappings. The survey used RDKit 2023.09.5. A flag identifies a geometric disagreement to investigate. It cannot determine which assignment is chemically correct. This check does not cover double-bond or axial stereochemistry, and it can miss centers that depend on remote stereochemistry.

In the table, `copy` is the one-based index in the prepared reference set. The `primary` column identifies the original choice. The last four columns count centers in each category. [Run a check on the bundled BRD4 example](../../../docs/command-reference.md#evaluate-poses-and-benchmarks).

## Redocking

A redock uses the receptor from the query crystal with its ligand removed. The native search generated **1,023,813** distinct in-box candidates across the 905 requests. The ranker combines nearby pose support with contact geometry. It can select candidates outside the normal energy shortlist.

| Method | First | Top nine |
| --- | ---: | ---: |
| Native energy order | 235 | 515 |
| Learned pose ranker | 466 | 706 |
| Ranker and earlier structures where available | 510 | 728 |

The ranker rescued 242 first poses and lost 11. The net change was **+25.5 percentage points** with a paired interval of +22.5 to +28.5. Earlier structures helped in 52 cases and hurt in eight. Of 279 receptor groups, 99 supplied eligible earlier examples for 455 cases. The system retains the ordinary ranking when no template qualifies. [Case outcomes](redocking.csv)

## Cross-docking

For each of those 455 later ligands, use a different, earlier structure of the same human target. Eligible sources predate the query and have a different CCD identifier and heavy-element graph. The known site and a protein alignment with the later target were used to establish eligibility. The earlier receptor was chosen using ligand fingerprint similarity, with a small penalty for annotated mutations. Its own ligand defines the box and is removed for the search. The later ligand coordinates enter evaluation only.

| Method | First | Top nine |
| --- | ---: | ---: |
| Native order on the earlier receptor | 63 | 172 |
| Learned selector | 102 | 206 |
| Earlier ligands, aligned shape and chemical groups | 138 | 225 |
| Add directional residue contacts | 150 | 240 |
| Extra search from shared cores, no restraints, plus contacts | 147 | 238 |
| Same starts, temporary restraints, plus contacts | 159 | 249 |
| Temporary restraints without the residue profile | 147 | 241 |

The contact profile maps residue interactions from up to six earlier complexes. It tracks proximity, hydrophobic and aromatic contacts, opposite charges and the direction of hydrogen bonds to backbone and side chains. Adding it to the template score rescued 17 first poses and lost five. Temporary restraints pull a shared ligand core toward an earlier placement, then release it for unconstrained minimization. Against the same additional starts with no restraint, this recovered 22 first poses and lost ten, a gain of **2.6 points** with an interval of +0.2 to +5.3. Against the simpler 150-hit contact method, the interval includes zero. A similarity switch (`guided_switch`) gave 162 first hits and 242 top-nine hits. Its advantage over the 159-hit method is uncertain.

**Multiple receptors.** Consensus across up to three earlier receptors recovered 147 first poses and 249 top-nine poses when checked in each generating receptor. The same search count on one receptor gave 141 and 243. The paired first-pose interval spans −1.0 to +3.7 points. Evaluating all poses against a single common receptor reduced the ensemble counts to 125 and 224. Preserve the correct receptor when exporting poses.

**Recurrent water sites.** An experimental prior used sites occupied in at least two earlier crystal entries. It combined possible bridges, polar replacement and uncompensated displacement. The 330 supported requests contained 4,066 sites, 3,934 with a matched synthetic control. The all-site method recovered 168 first poses and 256 top-nine poses across all 455 requests. The starting method had 159 and 249. On the same set of matched locations the observed and synthetic variants recovered 167 and 163 first poses, respectively. The paired difference spans −0.5 to +2.3 points. This control leaves the specific contribution of measured water locations uncertain. These water arms are research diagnostics. [All cross-docking outcomes](cross-docking.csv)

## What did the controls rule out?

**Choosing positions for individual atoms.** A second model learned to score competing positions of the same ligand atom. It used the original receptor folds and chemical exclusions. One control reassigned supervision among atoms within a molecule while preserving similar chemistry when possible. Another omitted local competition for protein contacts.

| Pose pool and starting ranker | Unchanged | Learned atom positions | Shuffled assignments |
| --- | ---: | ---: | ---: |
| Redock, 905 cases | 466 / 706 | 500 / 734 | 491 / 731 |
| Earlier receptor, 455 cases | 102 / 206 | 111 / 222 | 109 / 212 |
| Earlier receptor with history, 455 cases | 138 / 225 | 143 / 240 | 144 / 230 |

The columns give first and top-nine hits. On redocking the difference in first hits against the starting ranker was +3.8 percentage points. Against shuffled assignments it fell to +1.0 point with an interval of −0.7 to +2.7. The earlier-receptor tests showed some improvement at nine, but neither first-pose result separated clearly from the shuffled control. These data do not establish that the model learned the correct local chemistry.

**Flexible residues.** We allowed up to five nearby side chains to rotate around the Cα–Cβ bond. The model considered up to 3,125 joint receptor states per pose and discounted states that disrupted protein contacts. It reranked the guided pool while holding ligand coordinates fixed. The previous 159 / 249 fell to 155 / 247. Allowing each ligand atom to use a different receptor state gave 156 / 246. The shared-state model gained nine first hits and lost 13. Its paired difference was −0.9 percentage points with an interval from −3.1 to +1.2. This experiment leaves open whether moving side chains during search can uncover new poses.

## Ligand states

The 881-case follow-up excludes 24 pilot compounds. It retains other members of pilot receptor groups, flagged in the data. The control round-trips the original chemistry through RDKit and explicitly supplies the hydrogens and charges. Each alternative uses the same heavy-atom coordinates. The order comes from the same held-out ranker.

| Input or comparison | First | Top nine |
| --- | ---: | ---: |
| Original CCD and inferred roles | 456 | 691 |
| Explicit RDKit control | 437 | 690 |
| Open Babel at pH 7 | 445 | 700 |
| Dimorphite-DL at pH 7 | 445 | 699 |
| Two-state consensus | 446 | 700 |
| Matched two-seed control | 441 | 700 |

Each provider yielded a mapped state for 877 of 881 ligands. Four unreadable structures from Open Babel and four failed atom mappings from Dimorphite-DL used the original input for the affected method. Open Babel changed 457 inputs relative to the explicit control. Rechecking the changed ligand graphs left the aggregate joint hit counts unchanged. Relative to the original CCD, Open Babel gained 24 first poses and lost 35. The top-nine gain was nine cases. Both paired intervals include zero. The two-state comparison changes the search only when a distinct state exists and uses matched repeat searches as its control. [Ligand-state outcomes and availability flags](ligand-states.csv)

### Does moving a ring hydrogen improve docking?

**Both searches found 50 valid first poses in 95 cases.** Repeating the supplied ligand found three more cases within nine poses. The [case table](ring-states.csv) and [paired intervals](paired.json) use 47 receptor groups.

| Search | First | Top nine |
| --- | ---: | ---: |
| Supplied form, one seed | 50 | 79 |
| First alternative only | 44 | 73 |
| Supplied form, repeated seeds | 50 | 81 |
| Supplied and alternative forms | 50 | 78 |
| Same forms with a learned donor preference | 50 | 80 |

The test allowed one hydrogen to move between neutral aromatic nitrogens in a single ring system. It held net charge, heavy-atom positions and stereo fixed. Of the 905 prepared ligands, 95 yielded 105 additional forms. Fourteen inputs retained explicit hydrogens and received no alternatives. One enumeration stopped at its search limit. The candidates are hypotheses. This test cannot identify the tautomer present in a crystal.

Each eligible ligand received one search per form and the same number of searches of its supplied form using different seeds. The two arms shared the initial run. That took 305 independent native searches. For consensus, the first nine poses from each run voted for nearby orientations with a 1.32 Å Gaussian width. The ranker suppressed near-duplicates within 1.65 Å. It chose an alternative state first in 54 cases, gained three first hits and lost three. The paired first-hit difference was 0.0 percentage points with a 95% interval from −4.9 to +5.7.

The main checks use the same supplied graph for every arm. Checking each pose with the graph that generated it gave the same binary outcomes. In the table, `first_state` is zero for the supplied graph. Each positive value indexes one of its alternatives. The `declared_` fields give the second graph check.

`states_consensus` and `repeats_consensus` are the matched comparisons. The `roundrobin` rows interleave ranks. The `energy` rows use native energy. In the exploratory `chemical` arm, a small model trained on the other folds weighted votes by the predicted fit of the donor and acceptor positions, after subtracting a geometry-only prediction. The `mixed`, `geometry`, `reverse` and `random` arms test the full model, geometry alone, reversed preference and randomized training labels.

## Histidine assignments

The original 24-case pilot included few nearby histidines. A separate [64-case panel](histidines.csv) took one complex per receptor group with a complete histidine ring within 7 Å of the box center, measured at the nearer ring nitrogen. Protein-only PROPKA at pH 7 and the original assignments both recovered 28 first poses and 47 top-nine poses. PROPKA rescued three first poses and lost three. PDB2PQR with PROPKA recovered 27 and 47, including one fallback to the original. Reduce without flips recovered 26 and 46.

The histidine consensus combined the original assignments, PROPKA and the alternative neutral ring assignments. It recovered 28 and 48. Three independent searches of the original recovered 31 and 47. The experiment changes local histidine assignments only. It says little about other ionizable groups.

## Receptor relaxation

A follow-up on 38 eligible single-chain receptors used one example per receptor group outside the pilot and earlier repair study. PDBFixer completed missing side-chain or terminal atoms. Restrained OpenMM minimization used AMBER ff14SB with implicit solvent. Each pose was checked against its own receptor variant.

| Receptor | First | Top nine |
| --- | ---: | ---: |
| Deposited | 24 | 32 |
| Repaired | 20 | 33 |
| Repaired and minimized | 21 | 31 |

Repair introduced six heavy-atom overlaps below 1.6 Å across five structures. Minimization cleared all six. It rescued one first pose and lost four relative to the deposited receptor. A cleaner receptor can still produce a worse pose. The [BRD4 example](../../receptor_relaxation/README.md#reproduce-a-brd4-comparison) shows the preparation and quality checks. [Receptor outcomes](relaxation.csv)

## Is short explicit-solvent relaxation practical?

Yes for a small receptor panel on this Apple M2. OpenMM 8.6.1 ran 24 restrained, ligand-free trajectories at 300 K with the OpenCL backend. A 100 ps trajectory took a median 162 seconds after setup. Median setup took 13 seconds. The median rate was 53.4 ns/day. The median final local heavy-atom displacement was 0.42 Å. These are [observed pilot timings](timings.csv). A short relaxation does not establish equilibrium.

The pilot used an earlier development build, the held-out pose selector, a fixed pocket and the same deposited receptor for all physical checks. Compare arms **within this pilot**. The 24 complexes overlap the development corpus.

| Receptor or combination | First | Top nine |
| --- | ---: | ---: |
| Original, one search | 9 | 15 |
| After 100 ps | 6 | 15 |
| After 100 ps with a hydration score | 4 | 15 |
| Original plus 20, 60 and 100 ps snapshots | 10 | 16 |
| Four searches of the original | 8 | 18 |

The snapshot ensemble recovered two more first poses and two fewer top-nine poses than its equal-search control. The data do not justify routine equilibration before docking. [All snapshot comparisons](snapshots.csv)

## How much do interaction profilers agree?

We compared the first pose with the deposited ligand in the same 24-case pilot. Each profiler generated its own reference contacts. The score is the mean across complexes of twice the size of the intersection divided by the sum of both set sizes. A residue can count once per interaction type in a typed comparison.

| Comparison against the deposited ligand | Energy order | Learned selector |
| --- | ---: | ---: |
| Residues with heavy atoms within 4 Å | 0.708 | 0.832 |
| PLIP residue and interaction type | 0.503 | 0.637 |
| ProLIF residue and interaction type | 0.512 | 0.601 |

Even on the deposited ligand, the two profilers agreed more on residues (mean F1 of 0.680) than on matched interaction types (0.525). PLIP assigned its own polar hydrogens. ProLIF used PDB2PQR and RDKit. This comparison includes preparation and contact-definition differences. In the [per-case contact counts](profiles.csv), `agreement_*` rows compare PLIP as set A and ProLIF as set B. Other rows compare the deposited ligand as A with the named first pose as B. Blank precision or recall means the denominator was zero.

## Can contacts be traced back to the original receptor?

We docked JQ1 against six BRD4 states from 3MXF. These included the original receptor, its minimized variant and four restrained solvent snapshots. We retained nine poses from each state and combined the runs by consensus and round robin. For each of the 18 selected ranks we looked up the original receptor, model and atom names and compared its contacts with a separate analysis of the source run.

All **191 distance records, 183 PLIP events and 1,412 ProLIF events** matched, including repeated events. Reported distances matched to four decimal places. We also recomputed all 420 frequency rows using the number of successful poses from each receptor. This verifies the [file and coordinate handling](../../../docs/preparation.md#trace-an-interaction-to-the-receptor-that-generated-the-pose). Multiple events can describe the same residue, and these counts do not measure the accuracy of the assigned interactions.

The [per-rank table](brd4-contacts.csv) counts missing plus extra events under `unmatched`. The run used PLIP 3.0.2 and ProLIF 2.2.3 with PDB2PQR 3.8.0, PROPKA 3.5.1 at pH 7 and RDKit 2026.9.3.

## Recalculate paired results

The six pose CSV files retain one row per case and method, including zeroes. `group` abbreviates the registered receptor component hash. `first` and `top9` are the joint endpoints. The two `geometry_` columns ignore physical checks. The fold is zero-based. The [paired statistics](paired.json) include file digests, counts and both case-weighted and group-weighted changes.

```sh
python benchmarks/pose_ranking/compare.py benchmarks/results/preparation/redocking.csv --baseline native
python benchmarks/pose_ranking/compare.py benchmarks/results/preparation/cross-docking.csv --baseline free_contacts
python benchmarks/pose_ranking/compare.py benchmarks/results/preparation/ligand-states.csv --baseline original
python benchmarks/pose_ranking/compare.py benchmarks/results/preparation/relaxation.csv --baseline original
python benchmarks/pose_ranking/compare.py benchmarks/results/preparation/histidines.csv --baseline original
python benchmarks/pose_ranking/compare.py benchmarks/results/preparation/snapshots.csv --baseline original
```

These commands recalculate outcome statistics. Rebuilding the pose model is a separate [training workflow](../../pose_ranking/README.md#rebuild-the-model). The release omits raw experimental pose banks and downloaded source structures. The supplied [pocket examples](../../../docs/preparation.md) accept your own earlier structures and record their alignments and residue evidence.
