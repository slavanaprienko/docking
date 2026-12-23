# Tide 2026 · Human temporal cross-docking

Can a CPU engine place a different ligand in a human protein structure released the previous year? The primary endpoint is physically valid top-1 recovery before relaxation. This is a new retrospective panel constructed here. It measures transfer across structures and ligands. Protein families and chemical series can recur in training.

## Population and freeze

Use the archived PDBe/SIFTS human X-ray inventory (resolution ≤2.5 Å, R-free 0.05–0.30, one protein entity, selected organic ligand components). Its SHA-256 is a4837237c3c5bc11c174aec18088042f37dc397622e3e182e082dcd498264706. The candidate CSV SHA-256 is 675cf142abfae7c19ad564dd415a7473f496d00e3fbc43f645984f8d1bed8e71.

Use chain A, one candidate component per entry, the same UniProt accession, different CCD codes and different canonical isomeric heavy-atom graphs. Select one 2025 receptor A and one 2026 reference B per accession. Sort eligible CCD-code pairs by A resolution, R-free and entry ID, then the same keys for B. Take the first. Never replace rejected pairs.

Keep the first model, chain A, standard protein residues, blank or A alternate locations and positive occupancy. Remove waters, ions and other components. Require a complete heavy-atom copy of each ligand in chain A, taking the first complete copy. Use CCD atom names. Require readable ideal graphs, matching elements, and a connected query. Exclude PDB IDs in Trim's ranker or physics training manifests or the PoseX independent panel. Require at least eight shared C-alpha atoms with matching author number, insertion code and residue type within 10 Å of any A ligand atom in A. Least-squares fit B onto A using those C-alpha atoms. Require local fit RMSD ≤2 Å and transformed ligand centroids within 6 Å. These checks establish the same site before any predictions. Save the complete exclusion ledger and hashes before running engines.

## Information boundary

Supply A protein, the heavy positions and elements of A's site marker, and B chemistry with ideal CCD geometry. No B protein, observed B coordinates, B-dependent box, similarity-selected templates, external histories or fitted test weights. Trim uses the site coordinates directly. Box engines use the midpoint of A's axis-aligned ligand bounds and widths max(20 Å, span + 8 Å) per axis. Use identical query stereochemistry and protonation inputs before format conversion. No post-docking relaxation or manual pose selection.

## CPU measurements

Primary engine is Trim 0.12.0 (0d2a4cd), full Rosette. Compare AutoDock Vina 1.2.7, QuickVina 2.1 (0d064d4) and GNINA 1.3.3 with --cnn fast --cnn_scoring rescore --no_gpu. Use exhaustiveness 8 for the three comparators, nine requested modes, seed 17, one CPU thread and no accelerator. Record additional variants separately. Limit each invocation to 300 seconds.

Run serially, with the same CPU allocation and thread environment. Rotate engine order by accession index. Start a fresh process per query. Time wall seconds from prepared per-engine input through process exit including model loading and pose output. Report mean per attempt, coverage and common-success mean. Separately identify conversions outside this clock. Trim includes its own CLI preparation. Separate hardware or translation layers get separate tables. Never combine a timing from one host with an accuracy from another.

## Scoring

Reconstruct the first returned pose in query atom order. Compare to the transformed B ligand without any ligand fit, using symmetry-aware heavy-atom RMSD ≤2 Å and the same 20 PoseBusters checks as the PoseX comparison against receptor A. Report geometry alone as secondary. Count all failures on the frozen roster as misses. Pair by target and bootstrap 20,000 target resamples with seed 17 for differences. No stopping early, removing losses, or changing defaults after scoring. Report this cohort independently of PoseX.
