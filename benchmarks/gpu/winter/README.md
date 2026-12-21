# Winter 2026 temporal panel

**Unscored.** This is a local registration for a future comparison on
recent human co-crystals. We froze the cases before generating any docking
predictions. The files contain no predicted poses or performance claims.

| Panel | Cases | Accessions | Independent resampling groups | Cases on accessions outside GPU training |
|---|---:|---:|---:|---:|
| Cross-docking | 70 | 18 | 16 | 21 |
| Redocking | 87 | 31 | 28 | 31 |

The first column of counts includes one representative per accession
and distinct heavy-atom connectivity. Cross-docking uses a subset of
the redocking queries. Combining the counts would double-count ligands.
Fourteen cross-docks use one protein. The 21 cross-docks outside the
two GPU training accession lists represent eight proteins. Only two
cross-docks are on accessions absent from the broader earlier inventory.
Sequence relatives and related scaffolds may remain.

## Registration

We used a local inventory built from [PDBe](https://www.ebi.ac.uk/pdbe/api/v2/doc/search/),
[SIFTS](https://www.ebi.ac.uk/pdbe/docs/sifts/) and [RCSB](https://www.rcsb.org/).
It covers human X-ray structures with a single protein polymer entity,
resolution at most 2.5 Å, R-free from 0.05 to 0.30 and medicinal
chemistry or therapeutic target annotations. The date window starts
September 3, 2026, after the earlier structure collection, and ends
December 16. The first revision date matched the inventory for each entry.

The [roster](roster.csv) lists all 178 candidate pairs remaining after
removing prior PDB entries and known component codes. Source hashes
identify 145 compressed structure CIFs and 136 CCD files. A subsequent
graph check removed four additional pairs matching earlier connectivity,
ignoring bond order, charge and stereochemistry. We screened against the
9,353-case prior inventory, earlier development graph list, PoseX and
readable NextTopDocker test graphs. The accession flags have different
scopes. `unseen_gpu` checks the Contest training split and directional
contact training set. `unseen_accession` checks the wider inventory and
earlier benchmark accession lists. Neither flag describes exposure of
external models.

We required a ring, 12–50 heavy atoms, at most 12 rotatable bonds, a
complete noncovalent ligand copy with occupancy at least 0.95 and no
alternate locations, and at least five protein residues within 4 Å.
We excluded adjacent organic co-ligands with at least eight heavy atoms
within 5 Å. The first rejection reason is recorded. Among valid copies
we selected most contacts then lexical asym ID. We retained the earliest
release per accession and ligand graph, breaking ties by case ID. Seven
repeats remain eligible only as alternative receptors. These filters do
not establish local electron-density quality.

Cross-docking requires a distinct entry and graph at the same accession.
The deposited protein chains remain in the receptor. We aligned the
closest alpha-carbon chain in each structure using a sequence match
and robust fit around the donor pocket, requiring at least eight stable
pocket alpha carbons and at most 1.5 Å fitted RMSD. We required aligned
ligand centroids within 5 Å to identify the same site. We preferred a
strictly earlier donor, then better resolution, earlier release and
lexical case ID. Some donors are contemporary or later. This panel
tests temporal separation from model development, not prospective
availability of every donor at query release.

## Evaluation contract

Use the same 20 Å cube and independent CCD ideal ligand geometry across
methods. For cross-docking the donor ligand defines the box center.
For redocking the deposited ligand centroid defines it. No experimental
query positions enter the cross-docking search. The private input index
has SHA-256 `d80088e0ba1320fe47462074b736ce2971135c8227eeba8117b4c1e7646510cf`.

Freeze the method versions, model weights, preprocessing, seeds,
comparators and compute limits before the first evaluation. Count every
registered case, including failures. The primary endpoint is cross-dock
first-pose symmetry-aware heavy-atom RMSD below 2 Å in the supplied
frame and all 26 conditioned physical checks on that pose. Report
redocking, top nine, equal-accession averages and the GPU-unseen subset
separately. Compare matched methods using 10,000 paired resamples of
connected components sharing an accession or query ligand graph, seed
711. Report end-to-end wall time, hardware, preparation, search and
relaxation separately. This panel does not test virtual screening.

Run `python -m benchmarks.gpu.winter.check` from the repository root
to verify the roster checksum, metadata constraints and panel counts.
The checker does not repeat the private structural preparation.
