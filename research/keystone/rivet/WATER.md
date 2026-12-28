# Dewpoint · which water sites can a pose keep?

This follow-up uses the same purged training folds, stored Optic candidates, weights, fixed logistic estimator, five-choice limit and physical checks as [Rivet](PLAN.md). It follows the Truss freeze and the Rivet result. No held-out validation, release test or historical benchmark appears in this experiment.

[Water in GOLD](https://doi.org/10.1021/jm050543p) distinguishes retaining and displacing a water. [WScore](https://doi.org/10.1021/acs.jmedchem.6b00131) derives hydration sites and their thermodynamic properties from simulation. A [3D-RISM study](https://doi.org/10.1002/jcc.26406) related the positions of polar atoms to the hydration of the empty pocket. [Frag2Lead](https://doi.org/10.1021/acs.jcim.5c02352) found that the effect depends on the docking program and protein. We test two inexpensive geometric approximations. Neither estimates the absolute free energy of a water molecule.

1. From the receptor alone, place sterically accessible water probes near polar sites. Reward positions with additional nearby polar partners. Test whether a ligand's compatible polar group occupies the probe location, and how many well-supported water sites the ligand excludes. Keep eight terms.
2. For each surviving water, check the geometry of a ligand–water–protein bridge. A displaced site cannot bridge. Compare matching directly to an atom with bridging through its predicted water. Test a sum of both options and an exclusive choice subject to one-to-one matching. Keep eight more terms.

**Primary comparison.** Replace the same 16 terms in Optic as in Rivet. Use all eight occupancy and eight exclusive interaction terms. Compare with unmodified Optic. The outcome is the group-average change in physically valid first poses within 2 Å on cross-docks.

Report the old selector, removal without replacement, occupancy alone, independent contacts, exclusive contacts and the 1,015-value addition without removal. Record strict hits, all fold changes, subgroup counts and redocking as before. Holding the poses fixed tests a change in ranking only. We will use these results to decide whether the effect justifies an expensive change in the search. Do not tune the placement constants by these results.
