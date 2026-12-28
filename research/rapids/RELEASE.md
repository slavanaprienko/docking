# Decision to evaluate the frozen Jade 1.0.0 model

**Decision made before the test packet was issued.** This is a version of the research model. The public docking software has a separate version number.

The [training requirement](PLAN.md) was a five-point improvement over the original 47.18% group average on the five purged cross-docking folds. Jade gained 9.58 points. We froze one [source and weight archive](evidence/freeze.json) and evaluated it on the entire validation split. Its cross-docking mean of 62.34% clears the 55% target. It improved on all three controls at 2 Å and 1 Å and recovered 180 of 241 redocks. All 607 calls produced output. We will submit this exact artifact once to the release test.

## What the release measures

The primary outcome is the mean over 33 protein groups of the fraction of cross-docks with a valid first pose within 2 Å. Report the case-weighted rate too. One group accounts for 424 of 600 cases. The 385 redocks are a separate control. Count failed commands and failed evaluations as misses. Report the 1 Å counts, the judge’s 95% group-bootstrap intervals and end-to-end wall time per invocation.

Use [the same procedure](evidence/release/procedure.json) as validation on a fresh host. Seed 17 starts the first search. The second has its own fixed seed, 71. Both settings are inside the artifact. Each invocation gets a receptor, query conformer and box. Use one numerical thread per invocation, twelve concurrent cases, a 300-second timeout, one output pose and no additional relaxation. Do not select another model, seed or pose using the release results.

## Audit and custody

[Six historical inventories](evidence/release/exposure.json) contain 30,280 unique structures with 911 exact matches in training, 225 in validation and zero in the release test. The check covers recorded PDB identifiers. It cannot exclude unrecorded prior exposure. No historical weights, templates, training examples from outside Headwaters, or validation labels entered either fit. Earlier aggregate validation results informed the research direction.

The same project operator manages custody and the experiments. Dedicated inference machines receive no training files, labels, benchmark checkout or answer keys. The judge runs separately after the submission is sealed. Keep the private registry, case logs, inputs, predictions and keys off the public branch. Report the aggregate outcome even if it falls short. A future redesign informed by this test would need another panel to support a new held-out claim.

## External comparisons

Evaluate the same archive under [the corrected CPU protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/protocol.md) on the five original panels and the two companion panels. Compare Jade with the archived GNINA default, GNINA fast, AutoDock Vina, QuickVina 2 and smina runs on the same cases. Reuse the published inputs, scoring rules and first-pose endpoint. Report timing separately with each machine and concurrency level. Hardware differences preclude a controlled speedup claim.

Include Astex Non-native (1,112), PoseX-CD human (463), PoseBusters v2 (308), Wierbowski (178), Tide (33), Astex reverse (488) and PoseX-SD (352). Keep these studies separate. The box encodes different amounts of site information on different panels, including native centroids on redocking. Exclude all 678 additions because 33 contribute to training. Preserve every registered denominator. These panels compare products and may reflect earlier familiarity with the benchmarks. The Headwaters release test provides the independent estimate.
