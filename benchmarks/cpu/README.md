# CPU docking benchmarks

Docking 0.13.0 includes six-engine comparisons on four additional cohorts and two CPU GNINA configurations on the original PoseX independent-pocket panel. The underlying Trim calculations used v0.12.0 (commit `0d2a4cd95cb3e9c806f94625575e0279cb9f4364`) with its bundled weights. The current release changes the package and native command names and publishes these measurements.

The [README tables](../../README.md#cpu-benchmarks) are generated from the recorded outcomes. Each row of [outcomes.csv](outcomes.csv) contains an engine attempt, exit status, wall time, aligned heavy-atom RMSD, joint success and all 20 individual physical flags when available. [cohorts.csv](cohorts.csv) identifies the cases and their source batches. [summary.csv](summary.csv) also gives mean runtime on the common set of successful calls. [archives.json](archives.json) records the hashes of the private output archives, which contain the prepared inputs, predicted poses and evaluation records. Licensed external structures are omitted from the public repository.

Recompute the summaries using ordinary Python.

```sh
python benchmarks/cpu/report.py
```

## Datasets and pocket information

| Cohort | Cases | Pocket definition | Trim workflow |
|---|---:|---|---|
| Astex Non-native, occupied | 877 | Deposited site ligand in alternate receptor | Rosette full |
| Astex Non-native, apo | 235 | Protein-residue-defined box | Box-only full |
| PoseBusters v2 | 308 | Native ligand centroid, 24 Å box | Box-only full |
| Wierbowski | 178 | Site molecule from receptor entry | Rosette full |
| Tide 2026 | 33 | 2025 structure and its site molecule | Rosette full |
| PoseX-CD Human | 463 | Different bound molecule in receptor frame | Existing Rosette results |

Every workflow has the same receptor, query chemistry, starting conformer and source of pocket information. When a receptor contains a site molecule, Rosette uses its heavy-atom positions and elements, and box-based engines use the bounds computed from those positions. The engine-specific input forms follow their supported docking interfaces. The receptor-bound marker may be chemically identical or related to the query in Astex. We retain every eligible original Astex pair regardless of ligand similarity. The observed query pose is reserved for evaluation.

### Astex Non-native

Use the [CCDC Astex Diverse and Non-native sets](https://www.ccdc.cam.ac.uk/support-and-resources/downloads/) under their download terms. The 1,112 non-native structures and corresponding 65 native query complexes are listed in [astex.csv](astex.csv). The archived versions have these SHA-256 digests.

| Archive | SHA-256 |
|---|---|
| astex_diverse_set.tar.gz | `e3cff1519d717bde4c3f92412ad5e63db7d09457de93da75d69a691d27c5b20a` |
| astex_non_native_set.tar.gz | `5d1c5949a12c69931c8cb36567cb1c5ff6c23702caea6100d5edfa591b7b3eb9` |

Convert each protein MOL2 to a standard-residue heavy-atom PDB with sequential residue identifiers from the MOL2 substructures. Normalize the native ligand MOL record terminator, assign formal +1 charge to neutral nitrogen atoms with total bond order four, sanitize and remove hydrogen atoms. Twenty-four native ligands needed charge normalization. Regenerate the query conformer from canonical isomeric SMILES using ETKDGv3 and seed 17, with a random-coordinate retry. Verify canonical isomeric SMILES after writing the SDF.

For local alignment, select native C-alpha atoms within 10 Å of the native ligand. Match C-alpha atoms of the same residue type by reciprocal nearest neighbors within 3.5 Å. Require at least six matches and a local protein-only alignment RMSD ≤2 Å. Rigidly transform the native reference into the alternate receptor frame for scoring. All 1,112 pairs passed. Use the site-marker bounds as described below for occupied receptors. For apo receptors use a 24 Å cube centered on the mean of the matched protein positions after alignment. The reference ligand is used to define the native pocket residue set and for scoring. The query's reference coordinates are never supplied as its starting conformer.

### Wierbowski

The [GNINA 1.0 pair list](https://github.com/gnina/models/blob/master/data/Gnina1.0/ds_cd_input_pairs.txt) and [aligned structures](https://bits.csb.pitt.edu/files/gnina1.0_paper/crossdocked_ds_data.tar.gz) contain 7,970 pairs across 92 pockets. Evaluate the complete 178-case [published generalization subset](https://github.com/gnina/models/blob/master/data/Gnina1.0/cd_not_training.txt), recorded in [subset.csv](subset.csv). No PDB entry occurs in either of the two examined Trim ranker and physics training manifests for these 178 pairs. This is an exact entry check. Homologs, shared chemistry and training data for later GNINA versions may overlap.

The authors' aligned SDF supplies the reference geometry and query chemistry. Delete the coordinates, canonicalize isomeric SMILES and embed via ETKDGv3 with seed 17, one thread and at most 250 iterations, with a deterministic random-coordinate retry. Use the receptor entry's deposited ligand as the independent site marker. The remaining 7,792 pairs were outside this experiment.

### PoseBusters v2, Tide and PoseX

PoseBusters v2 uses the 308 identifiers in [the supplied roster](../datasets/posebusters-v2-ids.txt), the benchmark's receptor and ligand files and its supplied independent ligand starting conformers. This is native-receptor redocking and uses a crystal-centered box. Earlier PoseBusters-derived data informed Trim's development.

The [Tide protocol](../tide/PROTOCOL.md) and [exclusion ledger](../tide/ledger.csv) specify the temporal eligibility checks, fixed selection and protein alignment. Each included target has one selected pair. The ideal CCD conformer supplies query chemistry and coordinates.

For PoseX-CD Human 463, the [independent-pocket protocol](../independent/README.md) fixes the 463 cases, source receptor, starting conformer and site marker. Both GNINA CPU configurations use those inputs and the same alignment and physical-check implementation as the earlier PoseX comparison. The 7 failures in the default configuration count as misses. Current results and timings for Trim on Apple M2 remain in [the Trim study](../independent/trim/README.md).

## Engines, timing and scoring

Use AutoDock Vina 1.2.7, QuickVina 2.1 (upstream revision `0d064d4`), smina 2020.12.10 (conda-forge build), and GNINA 1.3.3 (release `6fe1ce2`). Set seed 17, one CPU thread, exhaustiveness 8 where supported and nine requested modes. GNINA runs with `--no_gpu --cnn_scoring rescore`, adding `--cnn fast` for the fast configuration. Trim uses the full search budget. The timeout is 300 seconds. The box for occupied sites is centered on the midpoint of the marker bounds with widths max(20 Å, span + 8 Å). For the four additional studies, Open Babel supplied the receptor PDBQT and Meeko 0.6.1 the ligand PDBQT with an atom map for Vina and QuickVina 2. GNINA and smina used the PDB and SDF inputs directly. Preparation differences and native atom-type errors contribute to the reported failures.

CPU processes run on pinned logical CPUs with no accelerators, with the same CPU host for each case's engines. Tide and Wierbowski used AMD EPYC 9655P processors. Astex used 7702P and 7713 hosts, PoseBusters used 7713, and the new PoseX runs used 7763. Worker counts and sharing may vary. Mean wall seconds include process startup, internal preparation, inference and output for every attempt, including failed or timed-out attempts. Separate PDBQT generation and physical evaluation are excluded. The common-success subset includes cases where all measured engines returned evaluable predictions.

Physical recovery requires the first pose to satisfy both symmetry-aware RMSD ≤2 Å and all 20 PoseBusters v0.4.4 redock checks under the pinned evaluator. All execution failures count as misses. For the four new cohorts the reference and receptor are prepared in an aligned frame before scoring. PoseX uses its established PyMOL alignment implementation. There is no separate relaxation. These are retrospective development benchmarks. A one-case lead on Astex should be read as comparable recovery, and the other panels show GNINA's remaining advantage in some regimes.

See [the registered comparison](PROTOCOL.md) for the initial plan.

For prepared cohort directories, `launch.py` runs the documented controls and `evaluate.py` scores the four new cohorts. Place the receptor PDB, query SDF, box JSON and optional site SDF in `inputs/CASE/`, and the evaluation ligand in `answers/CASE/truth.sdf`. The roster supplies `target` and `status` columns. The following command assumes the comparator executables are named `vina`, `qvina2`, `smina` and `gnina` in the specified tools directory, and Open Babel is on the path. The measured Trim version is available at the v0.12.0 tag.

```sh
python benchmarks/cpu/launch.py /path/to/cohort ledger.csv trim vina qvina2 smina gnina ensemble \
  --tools /path/to/comparators --release /path/to/built-checkout
python benchmarks/cpu/evaluate.py /path/to/cohort /path/to/cohort/answers .
```

Install Meeko 0.6.1 in the inference environment and PoseBusters 0.4.4 in the evaluation environment. The evaluator checks the digest of its full configuration before scoring.
