# Can the receptor discriminate between two similar placements?

The pre-search router, the lowest-error choice among the three score variants and the fragment votes each fell short of the pooled target on geometry alone. We have frozen their choices. The independent physical recount is still in progress.

## Sextant

Scan only the empty receptor and the numerical box. Sample candidate locations in contact shells around receptor heavy atoms. Penalize clashes. Estimate enclosure from local packing and directional imbalance. Use direction estimates from nearby bonded atoms to score hydrogen bonds. Suppress multiple maxima of the same type within a local neighborhood. Keep a volume control and separate probe types for nonpolar and aromatic interactions, donors, acceptors, cations, anions and metal coordination.

At each location, ask which query atom in the current pose is closest and which chemically compatible atom is closest. Subtracting their smoothed occupancies gives a local penalty for filling the right volume with the wrong group. Cap the credit at one atom per site. Also let each alternative score supply a single vote per location. The map cannot see the candidates and can be reused across different queries. The site strength and distances are empirical descriptors, with no unit of free energy. The fixed 32-direction shell is a discretization and can depend on receptor orientation.

Compare a shape-only control, site occupancy with all atom types interchangeable, chemical complementarity, and cross-score agreement. Test an 83-term orientation baseline alone and with these extra terms on the same five refined poses. Also test selecting among all three lists with the same cross-score margins. No fit can inspect check outcomes. Maintain the release criteria in [PLAN.md](PLAN.md).

## A different loss

A high opportunity for rescue and little gain from routing first poses suggest that a better loss may be more useful than extra coefficients. Test fitting the whole conditional choice once per query. Use normalized probability targets for the near-native alternatives. Compare with directing probability mass to *any* correct pose, with a cost that saturates once the best correct orientation wins. Include a comparator using the original logistic contrast. Test how much reliability increases when the probability reflects the score gap, the chemical checks and repeated support for the winning location. Restrict nonlinear interactions to explainable terms and retain a compact comparison.

All development uses the five purged training folds. These are follow-up experiments after examining earlier training results. An improvement on these folds can qualify for a frozen validation run. It cannot establish independent generalization.
