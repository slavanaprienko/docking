# Does GPU docking improve a ligand-based shortlist?

The primary energy blend gained 17 actives and lost 15 in the first
1% of the library. Its net gain of two had a paired 95% interval of
−4 to +11. Adding the contact score instead gained six hits at 1%
(interval 0 to +13) and lost two at 0.1%. Neither result establishes
a reliable improvement. We kept the existing ranking.

| Ranking within the prefix | Hits at 0.1% | Hits at 1% | Protein-mean AP |
|---|---:|---:|---:|
| Ligand rank | 25 | 171 | 0.05561 |
| Ligand plus energy | 25 | 173 | 0.05556 |
| Ligand plus contacts | 23 | 177 | 0.05539 |
| Ligand plus both | 24 | 175 | 0.05564 |
| Energy alone | 9 | 107 | 0.04341 |
| Contacts alone | 15 | 107 | 0.04636 |
| Both docking signals alone | 13 | 103 | 0.04626 |

The 1% cutoff retained 1,806 entries across assays. Contacts alone
brought in 77 actives outside the ligand model's first 1% but displaced
141. The smaller contact adjustment gained 24 and lost 18. ALDH1
accounted for three net gains, MAPK1 two, PPARG and VDR one each,
and PKM2 lost one. These assays have been studied before. Intervals
use 10,000 paired resamples by protein, keeping both ESR1 assays
together. We froze the rankings before joining the validation labels
for this experiment. This is a development result.

## Matched screening test

The [ligand models](RETRIEVAL.md) ordered 180,041 validation records
across nine LIT-PCBA AVE assays covering eight human proteins. We
selected the first 5% of each assay by geometric mean of the linear
and tree ensemble rank and the neural rank. Of those 9,006 records,
4,605 had been outside the earlier docking shortlist.

We reused cached starting geometries where available and generated
missing geometries from SMILES with the project's ligand preparation
code. The shortlist contained 8,878 distinct SMILES. Nine VDR entries
failed preparation. They stayed at their original ranks. The other
8,997 entries were docked to one registered receptor chain per assay.
Only the prepared slots inside the original prefix could change.
This design fixes the 5% yield at 478 and tests earlier retrieval.

## What the GPU does

Each ligand has one fixed internal geometry. We initialized 256
independent rigid placements per entry with random rotations and
Gaussian translations (3 Å standard deviation, clipped at ±8 Å).
We optimized translation and quaternion rotation for 48 Adam steps
in a 20 Å cube, reusing the flexible engine's physical energy grid
and quadratic boundary penalty. This screen omits torsion search,
receptor movement, neural pose selection and post-docking relaxation.

The new implementation packs the atom-type grids along the depth
axis. Each atom samples its own 33³ field by trilinear interpolation.
Clamping the local coordinate before indexing prevents out-of-box
atoms from reading a different field. We grouped ligands by atom count
in batches of at most 64 and kept the best placement of every start.

The primary score averages negative energy over the eight lowest-energy
starts. A secondary score averages the directional [contact potential](HYBRID.md)
at those placements. For each signal we fit an unlabeled ridge regression
within each assay on atom count and sums of radius, hydrophobicity,
donor, acceptor and charge channels. We standardized the residual
and clipped it to ±3. The primary ranking adds half the residual
to the negative logarithm of the one-based ligand rank. We also
tested the contact residual, the mean of the two, and ordering the
prefix by each residual alone.

## Timing

The sum of the nine assay timers on one H100 SXM was 39.254 seconds
for 2,303,232 starts, or 229 prepared entries per second. This includes
reading the prepared data, building the physical grids, search, scoring
and saving the results. It excludes ligand and receptor preparation,
contact grid construction, transfers to and from the VM, Python startup,
ranking and validation. This is a single run with no matched competitor
timing. It does not measure end-to-end campaign speed.

## Verification and replay

We aligned every saved best pose to the corresponding input with
a proper rotation and translation. The maximum atom deviation was
below 0.000007 Å. Rebuilding the physical grid on CPU and interpolating
with SciPy reproduced all best energies within 0.0017 score units.
These checks measure numerical consistency and rigidity. We did
not measure pose recovery on these assay compounds.

Run `python -m benchmarks.gpu.check_rigid_screen` to verify the
[assay results](rigid_screen.csv) against the earlier geometric order
and recompute paired changes. The search and reranking commands
require the private prepared arrays and original ligand rankings.

```sh
python -m benchmarks.gpu.batch_rigid BANK RESULTS
python -m benchmarks.gpu.check_rigid BANK RESULTS
python -m benchmarks.gpu.rigid_order FUSION.npz BANK RESULTS ORDERS.npz
```

BANK contains a NAME_receptor.npz for each assay with protein, p_types,
center and shell arrays. NAME.npz contains centered xyz coordinates,
atom mask, contact roles, unique physical types, per-atom type indices
idx and zero-based prefix slots ids. RESULTS must be a new directory.
The local manifest covering the orders and inputs had SHA-256
`c17a5e602fbdb3dd7e07a193942f17abb4828cc034fdc47607e18b673c35ac73`.
