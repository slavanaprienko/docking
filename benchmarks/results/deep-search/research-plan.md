# How we decide what to improve

Fixed Dock generates and scores its own poses. Other engines can serve as comparators. Their predictions and weights are excluded from the independent search and from training labels.

## Where does recovery fail?

A missed top-nine pose can have several causes. Use the first applicable diagnosis on each complex.

1. **Box placement.** Measure the distance of every reference heavy atom to its nearest point inside the box. Take the root mean square across atoms and the minimum across sites and experimental references. Include the engine's 0.1 Å tolerance on each face. If this lower bound reaches 2 Å, no accepted pose can achieve the strict sub-2 Å endpoint. A smaller bound leaves open whether a connected molecule can fit.
2. **Candidate generation and retention.** If the box allows recovery but the saved modes have no hit, retain the full refinement archive in a second run. Check whether the loss occurred before or during selection of distinct modes.
3. **Ranking.** If a hit survived below rank nine, replay scoring on the same candidate list. Keep the original coordinates for evaluation when a minimization is used only to measure strain.
4. **Physical validity.** For geometric hits, count clashes, molecular geometry failures and inconclusive checks separately. A physically valid hit requires all checks to pass. [PoseBusters](https://doi.org/10.1039/D3SC04185A) motivates keeping this endpoint separate from geometric RMSD.

The reference coordinates enter only the retrospective audit. Candidate generation for predicted sites receives the stripped receptor, the query ligand and protein-only site predictions.

## Experiments

- **More sites.** Compare the three leading predicted pockets with up to six, giving every additional site the same fitted thorough search budget. Report which cases gain candidate coverage and which lose rank because of added competition. A larger pool also costs more.
- **Ligand strain.** Apply one bounded MMFF94s correction to the first 36 fitted modes. Report rank changes and failures to parameterize or converge. Keep the unmodified ranking for a run when any required energy is missing.
- **Activity ranking.** On four archived human LIT-PCBA assays, screen all prepared compounds by default native score. Re-dock only the top 5% with the fitted thorough preset. Compare measured actives in the top 1% of the original library before and after the second pass. Round both budgets up and retain preparation failures at the bottom. Also report how many actives survived the first pass. Measured inactives help control for artificial decoy bias, as discussed in [LIT-PCBA](https://pubmed.ncbi.nlm.nih.gov/32282202/).

## Next validation

Test selective side-chain flexibility on unbound receptors and cross-docking pairs. Pick residues from the input receptor and predicted contacts without access to the target co-crystal. Compare against a rigid search given the same CPU budget. [AutoDockFR](https://doi.org/10.1371/journal.pcbi.1004586) evaluates explicitly selected flexible side chains, while [PoseBench](https://www.nature.com/articles/s42256-025-01160-1) tests blind docking on unbound structures.

These existing panels are exploratory. Freeze search settings, target and scaffold exclusions, pose criteria, activity cutoffs and comparators before running a new external panel. Report paired results by target and separate timing for preparation, search and ranking.
