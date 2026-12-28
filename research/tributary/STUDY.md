# Headwaters CPU study

Protocol recorded before the first search run. The question is how much pose recovery comes from search, a fitted physical score, and a nonlinear ranker, given only a protein, a query conformer and a search box.

## Boundary

Use the [Headwaters 1.0.0 development kit](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/headwaters.md). The SHA-256 digest of its allowlist is `44310c6ca79cef0a7c73a13e6ed5e746e983c67399538dca2e5ea87fe6d8b288`. Keep the release inputs, all answer keys and historical research materials off the development worker. Validation scoring belongs on the judge. No test issue, external benchmark, structure lookup or reference ligand during development.

Start from new code. We take the ideas of flexible search, local contact measurements, intraligand strain, pose consensus and distinct binding modes from earlier work. We carry over no fitted coefficients, model predictions, pose pools, empirical tables or training examples outside the kit. Use RDKit for chemical perception, graph operations and file handling. Record other dependencies and any change to this policy.

## Comparisons

* **Rill** is an unfitted flexible docking engine. Hand-set constants describe the energy, geometry and search budget. Disclose that these choices can benefit from development feedback.
* **Flint** chooses a pose with an inspectable linear combination of physical and geometric measurements. Target fewer than 1,000 fitted coefficients. Count learned preprocessing and any supplementary fit separately.
* **Canopy** uses a tree model. Start from the same pose pool and measure whether nonlinear combinations help. The small-equation constraint applies to Flint only.

For a ranking comparison, generate candidates once per input with no access to labels. Count a missing output as a miss. Compare the first pose and a geometric upper bound from any pose in the pool. Separate changes to sampling, ranking, consensus and coordinate refinement. Record the search budget, worker count and scope of timings. Do not compare throughput with archived product timings.

## Decisions before validation

1. Develop and debug on the 4,469 training cases. Use the five supplied folds. Refit each model and every learned transform on that round's fit rows only. Exclude purge rows for that round. A search with no fitted parameters may cache candidates independently of fold membership. Do not mix candidates across inputs.
2. Measure the symmetry-aware heavy-atom RMSD in the fixed receptor frame. Track cross-docking recovery within 2 Å averaged over protein groups first. Report pooled case counts, the 1 Å endpoint and redocking separately. Geometry on training folds is a diagnostic. Only the independent judge can establish physically valid success.
3. Choose model settings using the training folds. Refit on all training rows and freeze the artifacts, inputs, command, seed and code before validation. Score one candidate per family on the complete validation roster. Use the same search budget for the primary comparison. Report all submitted candidates and record any follow-up as exploratory.
4. The official endpoint is the first pose within 2 Å that also passes all 20 physical checks. Use the Headwaters judge and paired protein-group bootstrap. Prefer the highest group-average cross-docking recovery, with the simpler model favored for a tie. Treat wide intervals as uncertainty. Report invalid and missing cases.
5. Reserve release evaluation for a separately authorized freeze. No claim of test performance or superiority over another product follows from a development comparison.
