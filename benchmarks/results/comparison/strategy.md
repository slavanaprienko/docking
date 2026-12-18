# Research direction for the independent engine

**Train on selectivity and pose geometry together.** A candidate can fit a pocket well and still have poor activity in an assay. A model needs examples that distinguish these outcomes. The following design is a research proposal. None of its proposed performance gains are counted as results.

## What current results tell us

On the [30-complex redocking panels](../deep-search/README.md), the fitted thorough search found a sub-2 Å pose in the first 36 on 86 of 90 displaced runs and put it first on 58. Exhaustively filling the remaining four pools could recover at most four additional cases at that budget. Selecting the best existing candidate could recover up to 28 more first poses.

On [four activity assays](lit-pcba-shortlist.json), the first pass retained just 21 of 173 actives in the best 5% of the library. In the ESR1 agonist assay, no active survived. Any method restricted to that shortlist inherits this miss. Test changes on the whole library before spending more compute on the finalists.

These are different datasets. The gap between redocking and screening is a reason to measure both, not an estimate of how pose errors affect activity.

## 1. Teach the model to distinguish specific binding from generic good scores

Start with a matrix of compounds tested against several human targets under comparable conditions. For a pair of compounds A and B and a pair of targets X and Y, train on the difference between the A–B preference at X and the A–B preference at Y. A pure ligand-size advantage or a target-wide offset cancels in this contrast. Use only measured pairs. Do not assume that an untested pair is inactive. Use separate losses for censored potency, binary activity, and pose labels.

Use one small, rotation-invariant model of atom neighborhoods shared between pose selection and activity prediction. Inputs include distances, donor and acceptor directions, ring normals, exposed polar surface, local packing, and native energy terms. Predict which poses reproduce experimental interactions and which compounds are active with separate outputs. A measured inactive labels the compound–target pair. It does not supply an experimental pose.

The key test is whether the geometry model has information beyond a ligand-only predictor and the mean score of the same compound on other targets. Swap proteins between compatible examples without changing the ligand. A genuine interaction advantage should shrink. Compare on both held-out chemical series and held-out protein families. [DrugCLIP](https://arxiv.org/abs/2310.06367) motivates learning protein–molecule compatibility. [BayesBind](https://github.com/molecularmodelinglab/bigbind) provides a separate test of transfer to unfamiliar targets.

## 2. Preserve alternate binding hypotheses through the first screen

Cluster similar poses before pooling evidence. Keep different pocket locations and receptor states distinct. Learn the weights of distinct pose clusters using training structures and assay measurements. Include a possible no-binding outcome. Normalize receptor-state weights so duplicating a receptor or pose does not increase a compound's apparent affinity. Check this invariance explicitly.

Train the ranker using the engine's own high-scoring mistakes. Freeze it, dock a new training fold, and add wrong poses and experimentally inactive compounds that it scores highly. Leave the evaluation folds untouched. An updated ranker will change which errors survive search, so also run it inside candidate selection and compare with reranking alone.

For throughput, send molecules forward using independent evidence from ligand similarity, pocket compatibility and native docking. Evaluate recall at the initial shortlist budget and enrichment at the final purchase budget. A method that only improves rescoring after most actives have disappeared cannot solve the screening problem.

## 3. Spend simulation time where the model is uncertain

Test alternative protonation states, conserved water networks, and a small set of movable side chains when otherwise plausible poses disagree about a polar contact or clash. Charge a preparation cost for rare states and report results against a rigid search using the same time budget. Use apo and cross-docking pairs for this test. [AutoDockFR](https://doi.org/10.1371/journal.pcbi.1004586) provides a precedent for selected side-chain flexibility.

For close chemical series with a reliable bound reference, evaluate relative free energies as a separate late-stage experiment. Do not silently apply them to arbitrary scaffold changes. The [binding-affinity benchmark guidelines](https://pmc.ncbi.nlm.nih.gov/articles/PMC9662604/) describe sampling and transformation challenges.

## Evidence needed for a broad claim

Freeze one default before evaluation. Use a fresh target-family and scaffold split, publish every preparation failure and compare methods on identical eligible inputs. Keep unbound, cross-docking, redocking and blind protocols separate. Use physically valid top-one recovery and early enrichment on measured inactives as primary endpoints. Report paired uncertainty by target, median and lower-quartile performance, and leave-one-family-out sensitivity. A pooled average that counts the same proteins in several benchmarks cannot establish generalization.
