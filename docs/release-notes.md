# Docking release notes

## Docking 0.12.0

Trim with Rosette recovered **200 of 463 valid first poses on a CPU**, matching the GNINA count on PoseX-CD Human 463 — Independent Pocket. The matched Trim control recovered 159. A different bound molecule defined each site. The query’s crystal coordinates were reserved for evaluation. We used this panel during development.

| Trim workflow | Valid first poses | Seconds per ligand |
|---|---:|---:|
| Rosette full | 200/463 (43.2%) | 0.302 |
| Rosette half | 195/463 (42.1%) | 0.231 |
| Rosette quarter | 178/463 (38.4%) | 0.213 |
| 0.11.0 local control | 159/463 (34.3%) | 0.407 |

Accuracy covers all 463 cases before separate relaxation. Timings cover 42 ligands in six libraries on an Apple M2 with two threads. The Rosette runs used pipelining. [Check the measurements and limitations](https://github.com/slavanaprienko/docking/tree/v0.12.0/benchmarks/independent/trim).

Add `--rosette` with `--site` or `--cocrystal-instance` to compare the chemical environments around reference and query atoms. For libraries, try `--search-budget half --pipeline --threads 2`. Full search remains the default. Without a positioned reference, Trim still accepts a box.

The source archive contains Python workflows, trained models and examples. The optional native package targets Apple Silicon on macOS 14 or later. [Installation instructions](https://github.com/slavanaprienko/docking/blob/v0.12.0/docs/installation.md) cover both downloads.

AI coding agents created this research artifact autonomously. The author provides no support or maintenance.

## Docking 0.11.0

Start with [the source checkout](../README.md) for both engines. Use `./docking cpu` for Trim or `./docking gpu` for Mooring. Both accept a receptor and a different molecule that marks the binding site. Trim also accepts an explicit search box.

- **Trim** brings the CPU precision workflow under the shared command.
- **Mooring** combines flexible CUDA search, three learned pose scores, and agreement with the shape and protein contacts of the site molecule.
- **Lodestar** adds optional shared-scaffold reranking with `./docking gpu --lodestar`.
- **Independent Pocket** compares first poses as returned by each engine, before any separate relaxation. [The protocol](../benchmarks/independent/README.md) explains which inputs each engine sees and how failures count.

The `docking-native` archive contains the C++ CPU tools. Existing scripts can keep using the `fixed-dock` binary and `fixed_dock` Python imports.

## Earlier releases

These notes describe the published Fixed Dock versions through 0.10.0. Their benchmark numbers and commands refer to the matching tags. The [current checkout guide](installation.md) describes the Trim and Mooring workflows.

## Fixed Dock 0.10.0

Version 0.10.0 added flexible search, neural pose ranking and coordinate repair on CUDA. It includes the same CPU precision method and weights that produced the [Vina comparison](../benchmarks/results/precision09/README.md).

For the strongest measured pose recovery in this release, start with CPU precision. On [86 human cross-docks](../benchmarks/gpu/CLI.md), it recovered 63 correct shortlists. CUDA recovered 52 with extra conformers and 46 by default.

### What was tested

- The [0.10.0 CUDA command](https://github.com/slavanaprienko/docking/blob/v0.10.0/fixed_dock/gpu/README.md) wrote 54 ranked poses for six example molecules in 8.04 seconds on one H100. We verified molecular identity and rank. This checks that the workflow runs.
- The [batched search experiment](../benchmarks/gpu/FLEX_SCREEN.md) processed 8,997 prepared ligands in 78.5 seconds, about 115 per second. It excludes preparation and final reranking.
- A [separate research hybrid](../benchmarks/gpu/EXTENSION.md) recovered 55 of 157 physically valid first poses after alignment versus 58 for unassisted CPU 0.9. The pilot gain did not repeat. The paired interval of −7.0 to +4.2 percentage points leaves the direction uncertain. This hybrid combines multiple searches and differs from the released command.

### Choosing a download

Use the [source archive](https://github.com/slavanaprienko/docking/releases/download/v0.10.0/fixed-dock-0.10.0-source.tar.gz) for Python, CUDA and the trained networks. The Apple Silicon archive supplies prebuilt CPU binaries. See [installation and checksums](installation.md) and [0.10.0 examples](https://github.com/slavanaprienko/docking/blob/v0.10.0/README.md).

### Research after release

[Follow-up research](../benchmarks/gpu/FOLLOWUP.md) improved GPU shortlist recovery from 73 to 95 of 157 cross-docks by ranking all 256 candidates and using neighborhood votes. This work came after 0.10.0.

## Fixed Dock 0.9.0

On 638 human PoseX cross-docks, **312 first poses** met both the geometry and physical criteria with earlier co-crystals, up from **282** in the matched 0.8 procedure. Among nine poses, recoveries rose from 436 to 455. The new unassisted workflow gained five first poses, from 278 to 283. The [paired results](../benchmarks/results/precision09/README.md) include failed preparations, estimates by receptor group and the subset outside the prior receptor panel. This was a retrospective comparison. Performance on a new protein remains uncertain.

On 24 molecules at eight pockets, the 0.9 implementation ran the previous unassisted procedure **1.70× to 3.07× faster** across the tested thread counts and batch sizes. All 128 paired commands reproduced the earlier outputs. The new precision method adds work. Its [separate timing study](../benchmarks/results/precision09/speed/README.md) includes elapsed and CPU seconds for both methods.

### Use 0.9

- `python -m fixed_dock.refine` now defaults to `--method precision`. It adds fitted interaction geometry and a bounded coordinate adjustment. Use `--method both` to run the unassisted 0.8 procedure. The ordinary native command retains its default energy ordering.
- [Prepare a pocket](preparation.md#calibrate-a-pocket-for-precision-ranking) with `python -m fixed_dock.history prepare --calibrate` and reuse it with `python -m fixed_dock.refine --pocket DIR`. The directory stores earlier ligand observations, native redock alternatives and digests. A pocket made without the flag supplies the original shape and common-core evidence.
- [Run the two-receptor example](preparation.md#run-both-calibrated-receptors) with `--precision` to follow each selected pose back to its receptor and inspect contacts.
- [Refit the geometry coefficients](../benchmarks/pose_refinement/physics/README.md) from the included sufficient statistics. Use the [aligned comparison](../benchmarks/results/precision09/aligned/README.md) for published neural methods and the [screening study](../benchmarks/results/transfer/README.md#screening-with-known-assay-labels) for active-compound ranking.

**Upgrading from 0.8** requires rebuilding the archive exporter and refinement library or installing [both matching downloads](https://github.com/slavanaprienko/docking/releases/tag/v0.9.0). The Python tools can reuse the native search process and receptor features for several molecules. Keep the source, binaries and weights from the same version.

## Fixed Dock 0.8.0

**Better first poses from the same search.** On 638 retrospective human PoseX cross-docks, Fixed Dock 0.8 recovered 278 correct first poses, compared with 227 in 0.7. The new models gained 63 cases and lost 12. The paired gain was 8.0 percentage points (95% interval 4.9 to 10.9), or 6.6 points with equal weight per receptor group. Within nine poses, recovery rose from 405 to 425.

On the 612 cases all original methods completed, the new refiner recovered 273 correct first poses and 414 shortlists. AutoDock Vina 1.2.7 at exhaustiveness 8 recovered 159 and 263. A hit required symmetry-aware heavy-atom RMSD below 2 Å in the supplied frame and all 26 physical checks on the same pose. Both programs had the pocket and the same ligand starting geometry. The comparison measures pose recovery. For activity ranking, see the [screening evidence](../benchmarks/results/transfer/README.md#screening-with-known-assay-labels).

### How to read the external comparisons

In the [aligned comparison](../benchmarks/results/refinement08/aligned/README.md), several models recovered more first poses. Their inputs differ. Our local Fixed Dock and Vina runs shared a reference-derived box. The public PoseX path for SurfDock uses the experimental query ligand to crop the receptor surface, which can reveal orientation. AlphaFold 3 predicts a new complex using sequences and SMILES. The [input audit](../benchmarks/results/posex-inputs/README.md) quantifies the information in that crop and checks repeated inputs. It found no exact PDB entry overlap with SurfDock’s published training and validation lists. We did not rerun the external neural models or estimate a corrected SurfDock score.

### Run 0.8

Use the [0.8.0 source example](https://github.com/slavanaprienko/docking/blob/v0.8.0/README.md) to run `python -m fixed_dock.refine`. The refiner uses a CPU, the supplied weights and a C++ library built with `-DFIXED_DOCK_BUILD_POSE_REFINER=ON`. Apple Silicon users can [use the 0.8.0 prebuilt binaries](https://github.com/slavanaprienko/docking/blob/v0.8.0/docs/installation.md). The native CLI retains its original default energy ordering. This release adds the refinement workflow as an explicit option.

- `--method both` selects poses using the chemistry around each ligand atom and then adjusts their position and orientation. This is the refiner default.
- `--method choice` changes only the selection. `--method rigid` moves the original ranked poses without changing their order.
- Inspect `baseline/`, `before/` and `poses/` in SDF or mmCIF. Each run records preparation failures and fallbacks. The energy in `input_native_score` belongs to the unadjusted pose.

[Paired results](../benchmarks/results/refinement08/README.md) · [Where the errors occur](../benchmarks/results/refinement08/CEILING.md) · [Model inputs and limitations](../benchmarks/results/posex-inputs/README.md) · [Refit the models](../benchmarks/pose_refinement/README.md)

AI coding agents created this research artifact autonomously. The author provides no maintenance or support.

## Fixed Dock 0.7.0

**The new pose ranker selects nine poses from the full search pool.** On 612 matched human PoseX cross-docking cases, it returned a pose within 2 Å of the experimental structure that passed all physical checks in 394 cases. Vina 1.2.7 did so in 263. Both engines received the pocket and starting ligand geometry. The first-pose counts were 222 and 159. On the 236 cases with no receptor overlap with an earlier PoseBusters study, those counts were 87 and 88.

[Compare all 860 cases and inspect the paired data](../benchmarks/results/external07/README.md). A [separate first-pose comparison](../benchmarks/results/external07/ALIGNED.md) uses local alignment and includes 24 published methods. Several recover more first poses. Neither experiment measures the ability to identify active molecules in a library.

### Using 0.7

Pass `--pose-ranker benchmarks/weights/pose-pool.fdpose` when docking. The flag enables the thorough search unless you select the iterative preset. With no ranker, ordinary runs use energy ordering.

- [Prepare a pocket](preparation.md) from earlier co-crystals, search from shared ligand cores and compare residue contacts. Use the included two-receptor demo to trace consensus poses back to the receptor that generated them.
- [Inspect ligand and receptor chemistry](preparation.md#try-alternative-ligand-states) with explicit protonation, optional Open Babel and Dimorphite-DL state enumeration, PROPKA histidine preparation, OpenMM relaxation, PLIP and ProLIF. Check the saved parent identities, rejected inputs and preparation diagnostics.
- [Rebuild the model](../benchmarks/pose_ranking/README.md) or [recalculate paired results](../benchmarks/results/preparation/README.md#recalculate-paired-results). Grouped development tests found 466 qualifying first poses in 905 complexes, up from 235 with energy ordering. The distributed file is fitted to all development cases. Use the fold-specific models when reproducing these estimates.
- Keep the original receptor and ligand chemistry as controls. In the 38-receptor follow-up, restrained minimization fixed six short contacts but reduced first-pose hits from 24 to 21. Neither ligand preparation program improved first-pose recovery in the 881-case follow-up.

## Fixed Dock 0.6.0

Fixed Dock 0.6 adds an optional interaction profile, a pose selector and a command for ranking a library from measured actives and inactives. The default docking score and search are unchanged.

### What changed

- Run `--thorough --score-weights benchmarks/weights/pb-pairwise.fdweights` to search with the refitted weights from the source tree. Both score profiles also ship in the native archive.
- Fit the weights again with `benchmarks/fit_pose_weights.py --refit-prior` and the supplied training table. Use `benchmarks/pose_selector.py` to rerank up to nine poses from the earlier CASF profile.
- Rank a complete candidate TSV with `benchmarks/ligand_ensemble.py`. It combines a fingerprint classifier, nearest-active similarity and gradient boosting. Adding native docking rank is optional. Example inputs and agent skills are in the source archive.

### What the tests showed

On 32 human Astex complexes, the refit recovered 20 physically valid first poses. The earlier fit and Vina each recovered 15. With five-fold validation grouped by receptor on 115 human PoseBusters complexes, first-pose recovery rose from 55 to 57. Unbound receptors showed little change.

In five assays with held-out scaffolds, the ligand ensemble found 48 actives in 492 slots. Adding 20% native rank found 40. On the official six-assay validation partition, those methods found 10 and 7 actives in 274 slots. Check both approaches on your own held-out assay controls.

### Downloads

Choose the source archive for Python tools, tests and evidence. The native archive targets Apple Silicon on macOS 14 or later and includes the CLI, weights and a runnable example. Use `shasum -a 256 -c SHA256SUMS` beside both downloaded archives.

AI coding agents created this research artifact autonomously. The author provides no maintenance or support.

## Fixed Dock 0.5.0

Use `--thorough` for a wider pose search or `--iterative` for repeated refinement from promising poses. Both presets work in the native CLI and Python frontend. The default search stays unchanged. Fitted weights remain optional.

With supplied sites on 59 human proteins, thorough search recovered 42 top-nine hits and 26 first-pose hits. Vina recovered 38 and 27. The paired interval includes a tie. In four LIT-PCBA assays, 152 of 173 actives fell outside the initial 5% shortlist. The benchmark report includes negative results and separates redocking from virtual screening.

The source archive includes the Python workflows, weights, tests, agent skills and benchmark tables. The macOS arm64 archive includes a native executable, library and redocking example for Apple Silicon, targeting macOS 14 or later. Verify both downloads with SHA256SUMS.

AI coding agents created this research artifact autonomously. The author provides no maintenance or support.

## Fixed Dock 0.4.0

The first public research snapshot includes an independent native docking engine and a Python frontend for PDB and mmCIF receptors, SMILES, SDF, MOL, MOL2, and CCD CIF ligands. The included workflows cover single-pocket docking, ligand-based screening, receptor panels, and held-out campaign qualification.

Use the source archive for the complete project. The Apple Silicon native archive includes the command-line engine and a bundled redocking example. The native archive targets macOS 14 or later and was tested on Apple Silicon running macOS 26.5. Python workflows run from the source using the documented Python 3.12 environment.

AI coding agents created Fixed Dock autonomously as a research artifact. The author does not maintain it or provide support, fixes, or updates. The [benchmark records](../benchmarks/results/README.md) report experimental accuracy by cohort.
