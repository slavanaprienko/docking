# Does ligand flexibility improve early enrichment?

The flexible energy blend gained 16 actives and lost 17 in the first
1% compared with the same blend using rigid docking. The net change
of −1 had a paired 95% interval of −6 to +4. The contact blend lost
five net hits (−9 to −1). We retained the existing default.

| Ranking within the 5% prefix | Rigid hits at 1% | Flexible hits at 1% | Flexible hits at 0.1% | Flexible protein-mean AP |
|---|---:|---:|---:|---:|
| Ligand rank | 171 | 171 | 25 | 0.05561 |
| Ligand plus energy | 173 | 172 | 26 | 0.05468 |
| Ligand plus contacts | 177 | 172 | 24 | 0.05455 |
| Ligand plus both | 175 | 171 | 24 | 0.05536 |
| Energy alone | 107 | 96 | 10 | 0.04464 |
| Contacts alone | 107 | 98 | 17 | 0.04533 |
| Both docking signals alone | 103 | 93 | 13 | 0.04218 |

These nine assays span eight proteins and 180,041 validation entries.
The primary comparison was the first 1% for the energy blend, with
1,806 slots across assays. The top 5% stayed unchanged at 478 hits.
All other comparisons are exploratory. The 10,000 paired bootstrap
draws kept both ESR1 assays together. The assays have informed prior
development. We froze the new orders before joining activity labels.

## Matched search

We used the same prepared ligands, receptors, 256 initial translations
and rotations per compound, 48 optimization steps, grids, and ranking
rules as the [rigid screening test](RIGID_SCREEN.md). Of 8,997 prepared
entries, 8,830 had at least one rotatable bond. Nine failed preparations
stayed in their original ligand ranking slots.

The flexible search uses the existing fragment tree, including locks on
amide and related resonance-stabilized bonds. Half the starts retained
the supplied angles and half received independent normally distributed
offsets with a standard deviation of one radian. All angles could move
during optimization. For atom pairs more than three bonds apart we added
the existing quadratic penalty for separations below 80% of the summed
radii. This does not include a torsional strain potential or receptor
movement. The energy blend therefore changes both the accessible
geometries and the internal clash term.

The GPU applies rotations from the leaves inward so each axis stays in
the input frame until its turn. In the backward pass it sums forces and
moments over each bond's moving atoms and projects torque onto the final
bond axis. This computes all torsion derivatives together without storing
an intermediate conformation for every rotation. A double-precision test
compares both positions and gradients to the single-ligand implementation.

## What moved?

After optimal rigid alignment to the starting conformation, the median
heavy-atom displacement RMSD was 0.86 Å across entries with rotors.
In 3,633 it exceeded 1 Å. Of those 8,830 entries, 7,881 reached lower
minimum energy than rigid search after adding the same clash penalty
to the rigid poses. These are search diagnostics. They do not measure
distance to an experimental pose.

One H100 SXM processed the prepared bank in 78.539 seconds, about
115 entries per second, versus 39.254 seconds for rigid placement on
another H100 SXM. These are single runs. The timers include grid
construction for the physical terms, search, contact scoring and
reading and writing prepared arrays. They exclude preparing molecules
and contact grids, VM startup, network transfer, reranking and validation.

## Checks and replay

On all 8,997 saved best poses, distances between atoms one or two
bonds apart changed by less than 0.00001 Å. Recomputing energies with
a CPU grid, SciPy interpolation and double-precision clash distances
gave a maximum absolute difference under 0.0003 score units.
These checks do not establish physical validity or binding affinity.

Run `python -m benchmarks.gpu.check_flex_screen` to audit the
[assay counts](flex_screen.csv) and reproduce the intervals.
The added and lost columns use each corresponding rigid ranking
as the reference. To regenerate predictions from private inputs,
use the [rigid protocol](RIGID_SCREEN.md) with `--flexible` on the
search and CPU check commands. Add the arrays returned by
`benchmarks.gpu.flex_topology.topology` to each ligand bank using
heavy-atom molecules in the same order as their coordinates. The
original rigid bank and all other scoring inputs remain unchanged.

The local prediction manifest had SHA-256
`a19271974e0e1a05b7e2b57147edb77a9771239cb1d4dc3a52992e02172bcedb`.
