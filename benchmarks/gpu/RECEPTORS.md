# Can other receptor structures help choose a pose?

On the [157 extension cross-docks](EXTENSION.md), predictions from
other receptor structures helped recover eight valid first poses and
cost four. The difference of +2.5 percentage points had a paired 95%
interval of −1.0 to +11.0 across seven dependency groups. This result
is exploratory. It uses more receptor inputs and the same retrospective
panel used to diagnose earlier failures.

| Fixed-frame joint recovery | First | Nine |
|---|---:|---:|
| [Mixed ranker](CONTRAST.md) | 65 | 102 |
| Add aligned poses from other receptors | 69 | 103 |
| Add only the centroids of those poses | 63 | 102 |

The full rule gained eight first poses and lost two against the centroid
control. The paired interval was +1.1 to +9.9 points over 10,000 draws.
The control tests whether placement of individual atoms adds information
beyond locating the ligand center.

## How the votes work

For each local list of 27 candidates, we found other cross-docks with
the same ligand file in the same dependency group. We excluded the
local and query reference PDB entries as sources of extra votes.
Matching alpha carbons by chain, residue identifier and amino acid
provided a global rigid alignment. We iteratively removed deviations
over 2.5 Å, requiring at least 20 matches and half of all original
matches to survive. This produced 658 directed pairs across 151 cases.
The remaining six kept their original predictions.

The existing rank and logit weights give half the voting mass to local
poses. Other receptors share the remaining half equally. Greedy coverage
selects only local coordinates. The alignment uses no ligand coordinates,
but the underlying docking runs used boxes derived from experimental
ligands. These cases share reference structures and should not be
treated as independent observations. No timing advantage is implied.

Run `python -m benchmarks.gpu.receptors` to check [votes](receptors.csv)
against [validity flags](partial.csv). The experimental endpoint requires
symmetry-aware RMSD below 2 Å and all 26 conditioned checks on the same
pose. To regenerate votes from private inputs append
`--predict RECEPTOR_INPUTS CANDIDATE_DIRECTORY`, then run the check.
