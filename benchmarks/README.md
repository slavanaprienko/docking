# Docking engine studies

This directory holds evaluation code, test fixtures, model inputs and archived studies for the CPU and GPU engines. The independent [docking-benchmarks](https://github.com/slavanaprienko/docking-benchmarks) repository contains the reusable case lists, dataset preparation, scorer and results for the other programs.

| Question | Evidence |
| --- | --- |
| How did Saros perform beyond training? | [Headwaters test and validation](../research/armillary/README.md) and [eight CPU methods on seven historical panels](../research/armillary/external/README.md) |
| Did more starting conformers or better pose selection help more? | [Matched training comparisons](../research/armillary/README.md#what-made-the-biggest-difference) and [how Saros works](../research/armillary/METHODS.md) |
| How much did Truss improve on Jade? | [Headwaters evaluation](../research/keystone/README.md) and [seven external CPU comparisons](../research/keystone/external/README.md) |
| Which changes helped most? | [Scoring, sampling and pose selection](../research/keystone/LITERATURE.md) |
| How well did Jade recover held-out poses? | [Headwaters evaluation](../research/rapids/README.md) and [seven external comparisons](../research/rapids/EXTERNAL.md) |
| Which data were available for training? | [Jade training folds](../research/rapids/TRAINING.md) and [split audit](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/datasets/headwaters/AUDIT.md) |
| How far can a box-only CPU engine go with fewer than 1,000 parameters? | [Plumbline results](plumbline/README.md), [architecture](plumbline/ARCHITECTURE.md) and [experiments](plumbline/VALIDATION.md) |
| How much do partial charges and polar hydrogen positions help? | [Leyden and the matched scoring comparison](plumbline/galvani/README.md) |
| How do I check the release tables? | See the [Saros checks](../research/armillary/REPRODUCE.md), [Truss verification commands](../research/keystone/REPRODUCE.md#check-the-results-from-group-counts) and the [Jade study](../research/rapids/REPRODUCE.md). For [Plumbline and Trim](../docs/cpu-comparison.md) run `python -m benchmarks.plumbline.publication --check`. |
| How does Trim compare with other engines? | [CPU comparison](trim/COMPARISON.md) and [input checks](trim/README.md) |
| Which profile should I choose? | [Profiles and search budgets](trim/COMPARISON.md) · [How Trim ranks poses](../docking/refine/README.md) |
| What did the box-only models learn from? | [Training pairs, exclusions and model checks](box/README.md) |
| How can I verify this checkout? | [Trim tables at the release tag](trim/README.md#verify-the-tables) and [archived results](leaderboard/README.md) |
| How were the CPU and GPU poses selected? | [CPU studies](cpu/README.md), [Mooring and Lodestar](independent/README.md), [AlignDockBench](aligndock/README.md) |
| What were the controls and the evaluation rules? | [Common protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/main/docs/protocol.md), [archived results](https://github.com/slavanaprienko/docking-benchmarks/blob/main/results/ARCHIVE.md), [corrections](https://github.com/slavanaprienko/docking-benchmarks/blob/main/results/CORRECTIONS.md) |

The [release notes](../docs/release-notes.md) summarize the latest measurements. The other engines have separate reports in the [Plumbline comparison](plumbline/RESULTS.md), [Trim CPU comparison](trim/COMPARISON.md) and [Mooring GPU results](independent/README.md). The experiments below document earlier versions and use their own datasets, settings and endpoints.

## Native development harness

The small native harness and its deposited inputs are available in a clean checkout. Earlier studies and model-fit records remain in [research results](results/README.md).

The development panel contains five public RCSB PDB complexes. The separate holdout contains four structures selected from the Astex Diverse Set before running Docking on them. The structures and ligand definitions come directly from RCSB in mmCIF and CCD CIF format. The Astex panel uses the deposited coordinates and CCD ligand geometries with the protocol below. The original Astex publication used its own preparation protocol. [Astex Diverse Set paper](https://doi.org/10.1021/jm061277y), [PoseBench Astex manifest](https://huggingface.co/datasets/BioinfoMachineLearning/astex_diverse_set/blob/main/test.csv).

| Panel | PDB entry | Target | CCD ligand | Ligand label asym ID |
| --- | --- | --- | --- | --- |
| Development | [3PTB](https://www.rcsb.org/structure/3PTB) | Bovine trypsin | BEN | C |
| Development | [1IEP](https://www.rcsb.org/structure/1IEP) | Human Abl kinase | STI | G |
| Development | [3HS4](https://www.rcsb.org/structure/3HS4) | Human carbonic anhydrase II | AZM | D |
| Development | [5WIU](https://www.rcsb.org/structure/5WIU) | Human dopamine D4 receptor | AQD | B |
| Development | [3MXF](https://www.rcsb.org/structure/3MXF) | Human BRD4 bromodomain | JQ1 | B |
| Holdout | [1M2Z](https://www.rcsb.org/structure/1M2Z) | Human glucocorticoid receptor | DEX | H |
| Holdout | [1R1H](https://www.rcsb.org/structure/1R1H) | Human neprilysin | BIR | F |
| Holdout | [1V48](https://www.rcsb.org/structure/1V48) | Bovine purine nucleoside phosphorylase | HA1 | D |
| Holdout | [1V4S](https://www.rcsb.org/structure/1V4S) | Human glucokinase | MRK | D |

The harness uses protein label asym ID A, retains assigned metal ions, and removes water and other nonprotein components. Each 20 Å cube is centered at the deposited ligand’s heavy-atom centroid. Docking starts from the CCD ideal ligand. The deposited coordinates supply the center and the evaluation reference.

RDKit calculates symmetry-corrected heavy-atom RMSD in the original receptor frame. A pose succeeds below 2 Å. The report records RMSD for the first pose and the best of up to nine returned poses. Wall-clock measurements cover the native docking command, including its own grid setup and pose output. Meeko preparation for Vina is timed separately. The report records residues that Meeko could not parameterize. These omissions can change a pocket, so inspect them when interpreting results. [Vina documentation](https://autodock-vina.readthedocs.io/en/stable/docking_basic.html), [Meeko documentation](https://apidocmeeko.readthedocs.io/en/latest/).

Run from the project directory after building the native executable and creating the Python environment in the [quick start](../docs/installation.md#verify). For a Vina comparison, install Meeko in that environment, add `--engine both`, and supply `--vina /path/to/vina`. The local comparator used the official Vina 1.2.7 executable. [Vina 1.2.7 release](https://github.com/forlilab/AutoDock-Vina/releases/tag/v1.2.7)

```sh
build/.venv/bin/python benchmarks/run.py --engine fixed --panel development --threads 4 --seeds 1 2 3
build/.venv/bin/python benchmarks/run.py --engine fixed --panel holdout --threads 4 --seeds 1 2 3 \
  --output build-benchmark/holdout
shasum -a 256 -c benchmarks/SHA256SUMS
```

For a saved Docking mmCIF run, `pose_reference.py` reports in-frame RMSDs to each complete deposited alternative of a specified ligand instance. Supply the deposition with `--structure`, the official CCD file with `--component`, the instance with `--label-asym-id`, and the saved output with `--poses`. Use `--query` if the docking input has independently prepared atom names. The local `docking-pose-rmsd` command uses this evaluator. Example and validation (`build-assembly-orbit-search/README.md`).

The [reference geometry check](../docs/command-reference.md#evaluate-poses-and-benchmarks) runs separately from RMSD scoring. Use it before redocking to identify tetrahedral centers where the input and deposition disagree, or after redocking to check the predicted models too.

## Full Astex panel

The full run uses all 85 PDB–CCD pairs listed by PoseBench. It takes the highest-occupancy instance with a complete set of observed CCD heavy atoms from the first model in each RCSB mmCIF file. Receptors retain all asymmetric-unit protein chains and metal ions. Cases with incomplete references or preparation failures remain in the report and count toward the 85 attempted cases. The four holdout cases above are also part of this larger panel. [PoseBench Astex manifest](https://huggingface.co/datasets/BioinfoMachineLearning/astex_diverse_set/blob/main/test.csv), [RCSB download services](https://www.rcsb.org/docs/programmatic-access/file-download-services).

```sh
build-benchmark/venv/bin/python benchmarks/astex.py --download-only
shasum -a 256 -c benchmarks/astex/SHA256SUMS
build-benchmark/venv/bin/python benchmarks/astex.py --engine fixed --threads 4 --seeds 1
build-benchmark/venv/bin/python benchmarks/astex.py --engine vina --threads 4 --seeds 1 --resume
```

The Astex harness writes a cumulative JSON report after each case for inspection while a long run is in progress. Use the same options and `--resume` to continue an interrupted run.

The archived PoseBusters starting conformers make a separate sensitivity run possible for the three Astex ligands that lack CCD ideal coordinates. The archive’s RDKit starting coordinates replace only the missing ideal positions. The deposited coordinates still define the evaluation reference. [PoseBusters benchmark archive and paper](https://doi.org/10.1039/D3SC04185A).

```sh
build-benchmark/venv/bin/python benchmarks/astex.py --engine fixed --case 1K3U 1S19 1YVF \
  --fallback-start-archive benchmarks/datasets/posebusters_paper_data.zip \
  --output build-benchmark/astex-fallback
```

## PoseBusters v2 subpanel

The 15-case subpanel was registered before docking. The selection uses the v2 identifier list, SHA-256 order, ligand size strata, observed coordinates, organism and UniProt metadata. Each case has a different UniProt target, with no registered identifier or available ligand connectivity overlap with the development and Astex panels. The eligible organisms were human and bovine. The selected cases all happened to have human targets and include several kinases. The panel tests known-pocket redocking on this particular sample. [PoseBusters v2 paper](https://doi.org/10.1039/D3SC04185A), [Dataset archive](https://zenodo.org/records/8278563).

Both engines use the registered single receptor chain, a 20 Å cube around the deposited ligand’s heavy-atom centroid, CCD ideal input coordinates, four threads and seed 1. The Vina comparator uses its default exhaustiveness of 8. The report records up to nine poses per case and marks recovery with symmetry-corrected heavy-atom RMSD below 2 Å in the receptor frame.

```sh
build-benchmark/venv/bin/python benchmarks/posebusters_panel.py --engine fixed \
  --fixed build-experiments/checkpoint-0.2.0/docking
build-benchmark/venv/bin/python benchmarks/posebusters_panel.py --engine vina
```

The manifest at `benchmarks/datasets/posebusters-v2-subpanel.json` records every selected instance, its input checksums and the complete selection rule. Outputs and the comparison JSON are in `build-benchmark/posebusters-v2-subpanel`.

## Box-center restarts

The balanced search assigns up to 72 refinements to the conventional search and up to 24 to rotations around the supplied box center. Both pools compete on the same native score. The results below count hits with a symmetry-aware heavy-atom RMSD below 2 Å at reference-derived pocket centers. The last metric also requires the first pose to pass every check in the PoseBusters redock profile.

| Panel | Conventional first | Split first | Conventional top nine | Split top nine | Valid first, conventional → split |
| --- | ---: | ---: | ---: | ---: | ---: |
| Astex, 85 complexes × 3 seeds | 109/255 | 119/255 | 182/255 | 183/255 | 106/255 → 114/255 |
| PoseBusters v2 subpanel, 15 complexes | 8/15 | 11/15 | 12/15 | 13/15 | 8/15 → 11/15 |

Astex first-pose recovery gained 14 runs and lost four. The three seeds share each complex. Both arms had 12 unsuccessful Astex preparations, covering three CCD files without ideal coordinates and one deposition without a complete reference. The physical check flagged the same nine runs for stereochemistry in each arm. For those three complexes, the predicted geometry retained the tetrahedral stereochemistry of the supplied ideal coordinates, which differed from the deposited geometry.

On the seed-1 cases completed by both engines, the split search and archived Vina 1.2.7 gave first-pose hits of 38 and 40 on 76 Astex complexes, and 11 and nine on the 15-case PoseBusters subpanel. The known-pocket comparison uses each engine’s usual receptor preparation. Protein-predicted apo performance requires a separate benchmark. The earlier fixed-budget human replay (`build-box-restart-release-next/fixed-budget/README.md`) tested supplied and predicted boxes.

From the project directory, build `build/docking` and use a Python environment with Gemmi and RDKit for the searches. The last command also requires PoseBusters and runs the UFF energy check by default. Repeat the search commands without the four `--fixed-arg` arguments and with fresh output directories for the conventional 96-start baseline.

```sh
python benchmarks/astex.py --fixed build/docking --threads 4 --seeds 1 2 3 \
  --fixed-arg=--starts --fixed-arg=72 --fixed-arg=--box-restart --fixed-arg=24 \
  --output build-accuracy/astex-split
python benchmarks/posebusters_panel.py --engine fixed --fixed build/docking \
  --fixed-arg=--starts --fixed-arg=72 --fixed-arg=--box-restart --fixed-arg=24 \
  --output build-accuracy/posebusters-split
python benchmarks/pose_checks.py --report build-accuracy/astex-split/results.json \
  --output build-accuracy/astex-split/physical-checks.json
python benchmarks/pose_checks.py --report build-accuracy/posebusters-split/fixed-results.json \
  --output build-accuracy/posebusters-split/physical-checks.json
```

## Accuracy-first search and reranking

`dock_accuracy.py` searches a supplied pocket using 512 native starts and up to 160 box-center restarts, with 48 conformers, 192 orientations and up to 96 optimization steps. It hands up to 64 distinct modes to the local two-view pose ranker. For each mode it subtracts half the natural logarithm of its one-based native rank from its mean neural logit. The output records the original native score and rank, mean logit and combined ranking score for each selected model.

Run this command with a Python environment containing Gemmi, a local Docking build with `--box-restart`, and a two-view ranker that accepts one JSON request on `--stream` and returns `mean_logits` in native model order. The archived ranker in the example requires a verified human receptor. Its local model and runtime dependencies are described in the ranker documentation (`build-neural-pose-throughput-next/README.md`).

```sh
python benchmarks/dock_accuracy.py --docking build/docking \
  --ranker ./build-neural-pose-throughput-next/rank.sh \
  --receptor receptor.cif --chain A --ligand query.cif \
  --center X Y Z --size 20 20 20 --threads 4 --out poses.cif
```

These local comparisons used seed 1 and symmetry-aware heavy-atom RMSD below 2 Å. The comparator used the 72+24 split from the previous section. The native and reranked deep arms used the same candidate coordinates. The Astex comparison includes the 41 complexes accepted by the human-only ranker. The second 15-complex panel is distinct from the first PoseBusters subpanel. The reranking rule was selected after exploratory results on the first two panels. Performance on the second panel is a transfer check, and overlap with the checkpoint’s training data remains unverified.

| Panel | Split first | Deep native first | Deep reranked first | Valid first, split → reranked | Top nine, split → reranked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human Astex subset | 20/41 | 16/41 | 22/41 | 19/41 → 22/41 | 30/41 → 34/41 |
| PoseBusters v2 subpanel | 11/15 | 8/15 | 12/15 | 11/15 → 12/15 | 13/15 → 15/15 |
| Separate human subpanel | 8/15 | 10/15 | 13/15 | 7/15 → 12/15 | 13/15 → 14/15 |

The deep pool had a sub-2 Å pose on 37/41, 15/15 and 14/15 cases, respectively. Archived Vina reached 11/15 first-pose hits on the separate human panel. On 21 apo complexes, the reranker took first-pose recovery from 2/21 to 1/21 at supplied centers and tied it at 2/21 at protein-predicted centers. One complex had no predicted site and counted as a miss. The apo ranker used the original deposits after verification that the selected chain had the same heavy-atom identities and coordinates as in the stripped search inputs.

## Combining Docking and Vina

Add `--vina build-benchmark/vina` to the accuracy-first command to search with both engines. The Vina path uses Meeko for PDBQT preparation and searches at exhaustiveness 8 for up to nine poses. The ranker applies the same logit and rank formula to both pools, using each pose’s rank in its own engine. It removes modes within 1.5 Å ordered heavy-atom RMSD of a higher-ranked mode. Each output model records its engine, native rank, native score and reranking score. Vina heavy-atom coordinates come directly from its output, and RDKit places the CCD hydrogens.

The local replay paired the deep Docking candidates with archived Vina 1.2.7 searches at the same pocket centers. The three columns in the middle report first-pose hits after the same frozen neural ranker and rank penalty. The final column also requires the combined winner to pass every physical check in the PoseBusters redock profile.

| Human panel | Cases | Docking | Vina | Combined | Combined and physically valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Astex matched subset | 40 | 21 | 26 | 26 | 25 |
| PoseBusters v2 subpanel | 15 | 12 | 9 | 13 | 13 |
| Separate human subpanel | 15 | 13 | 13 | 14 | 14 |
| Apo, supplied site | 21 | 1 | 4 | 4 | 4 |
| Apo, first protein-predicted site | 20 | 2 | 5 | 4 | 3 |

The predicted-site panel had one additional complex with no predicted pocket. On the 20 executed cases, a correct pose was present among the first nine on seven complexes in the combined run, and somewhere in the full pool on eight. Searching two additional predicted pockets raised full-pool coverage to nine and left first-pose recovery at four. The replay used one seed on previously studied panels. Evidence for a general accuracy lead requires independent cases and matched comparisons with more engines.

## Fitted native scoring

The native executable accepts `--score-weights FILE`. Its weighted objective scores coarse placements, guides refinement and orders the output poses. Docking combines the coefficients into one interaction map per ligand atom type. The native C++ command performs the entire search and ranking.

The receptor model separates dispersion, hydrophobic contacts, steric overlap, opposing and like charges, metal coordination, and directional hydrogen bonds. It adds a separate backbone hydrogen-bond term and apolar contacts to aromatic side-chain carbons. Contact density estimates burial, and the strongest compatible polar, ionic or metal interaction offsets the burial penalty. The ligand model can fit nonbonded and torsional costs and a softer repulsion between atoms separated by three bonds. The two-range profile adds short- and long-range attraction and a hydrophobic contact plateau as candidate features. Its fit retained the long-range term and set the short-range and plateau weights to zero. The examples use a rigid protein and implicit solvent.

```sh
build/docking --receptor receptor.cif --chain A --ligand query.cif \
  --center X Y Z --size 20 20 20 --starts 72 --box-restart 24 \
  --score-weights benchmarks/weights/casf-two-range.fdweights --out poses.cif
```

The pairwise fit used 4,916 Docking decoys from 47 CASF complexes spanning ten human accessions. The input included 2,070 additional poses from a development-only search with the first fitted score. The objective compared near-native poses below 2 Å to decoys at or above 2.5 Å, with equal weight per receptor accession and regularization toward the original coefficients. Of the 47 complexes, 46 contributed 33,863 pairs. The test accession lists available in the local structures and manifests had zero overlap with the development accessions.

| First pose below 2 Å | Original score | Fitted strain | Fitted two-range | Archived Vina |
| --- | ---: | ---: | ---: | ---: |
| Astex, 85 complexes × 3 seeds | 119/255 | 132/255 | 128/255 |  |
| Astex, seed 1 matched cases | 38/76 | 41/76 | 40/76 | 40/76 |
| PoseBusters v2 subpanel | 11/15 | 9/15 | 10/15 | 9/15 |
| Separate human subpanel | 8/15 | 7/15 | 11/15 | 11/15 |
| Apo, first protein-predicted site | 2/21 |  | 2/21 | 3/21 |

The strain profile increased physically valid Astex first-pose hits from 114 to 125 across the three seeds. The two-range profile passed the physical checks on every first pose in both 15-complex subpanels. Its top-nine recovery on the predicted apo panel was 3/21, versus 4/21 for the original score. The apo validation kept the missing site in the denominator. Model development used feedback from earlier runs on these retrospective panels. The coefficient files are experimental, and the normal invocation uses the original scoring rules.

On 74 matched Astex cases, each engine’s receptor score also ranked the same frozen pose pools. On the Docking pool the fitted receptor score and Vina scored 39 and 41 first hits. On the Vina pool they scored 45 and 42. Each scorer used its normal receptor preparation. This fixed-pose diagnostic measures intermolecular ranking. The table above measures the whole docking pipeline, with each engine generating and ranking its own poses.

Build `docking-pose-terms` to export native receptor energies, coefficient features and box membership from row-ordered heavy-atom coordinates. The exporter computes nonbonded repulsion, 1–4 repulsion and torsion penalties from coordinates. For docked poses, the pocket fitter recovers the optimizer's torsion penalty from the saved score when the torsion weight is positive. This accounts for alternate ring conformers with different ideal torsions. `fit_pose_weights.py` reads per-case feature arrays, RMSDs, accessions and residual internal offsets and writes a named coefficient file. The global training tables and test reports are in `build-physics-fit`.

## Fit a known pocket

`calibrate_pocket.py` uses Gemmi, RDKit, NumPy and SciPy. It takes one prepared receptor and one or more ligands with measured heavy-atom poses in that receptor's coordinate frame. Each ligand CCD should contain an independently prepared starting geometry. Define the receptor, box and ligand inputs in a JSON manifest.

- `receptor`, optional `chain`, `center` and `size`. The chain is an mmCIF `label_asym_id` and the box values are in ångströms.
- A `ligands` array. Each entry has an `id`, a `ligand` CCD path and a `references` array of complete heavy-atom coordinate maps. In a coordinate map, each key is a CCD atom name and each value is an `[x, y, z]` triple. Include separate maps for complete experimental alternatives.
- An optional `compound_decoys` array of CCD paths within each ligand entry. Supply matched compounds from the same screening task. Relative file paths are resolved from the manifest directory.

```sh
cmake --build build --target docking docking-pose-terms
python benchmarks/calibrate_pocket.py --manifest pocket.json \
  --binary build/docking --pose-terms build/docking-pose-terms \
  --prior benchmarks/weights/casf-two-range.fdweights \
  --output build/pocket-fit --seed-training-poses --holdout ligand-C
```

The command docks the calibration ligands, fits bounded weights around the supplied prior, then docks again to mine new decoys. It compares crystal poses and recovered poses below 2 Å RMSD with docked decoys at or above 2.5 Å. The optional compound comparisons score each decoy over its own poses. When `--seed-training-poses` is enabled, a separate training run estimates each known pose's ligand torsions and refines from that geometry. `--seed-training-poses rigid` fits sampled conformers to the known coordinates. Each held-out ligand and its compound decoys enter only the evaluation runs. Those runs use a separate seed and start from the supplied ideal ligand geometries.

The output contains `pocket.fdweights`, the docking poses and `report.json`. The report includes fresh first-pose and best-of-nine RMSD, the score margin of the experimental pose against the strongest pose decoy, and the fraction of pose decoys it beats. When present, the compound comparisons report the native first-pose scores separately. Use `--score-weights build/pocket-fit/pocket.fdweights` for subsequent docking in that pocket. The resulting command runs native Docking throughout.

### Local calibration results

In nine human pockets, each fit used one fixed receptor structure. Co-crystal poses from other structures were transferred by local protein Cα alignment. The global prior for each pocket excluded its receptor accession. On a fresh seed, first-pose recovery across 42 calibration ligands rose from 13 to 14 and top-nine recovery rose from 23 to 24. For one held-out scaffold per pocket, first-pose recovery was 4/9 in both runs and top-nine recovery rose from 4/9 to 5/9. On a shared pool of 7,085 pose decoys for the 42 calibration ligands, experimental poses outranked 3,870 decoys under the prior and 4,554 after local fitting. Pocket manifests and individual reports (`build-pocket-reference-fit`)

Maximizing the worst experimental-pose margin over that same decoy pool left a negative margin in all nine pockets within the fitter's coefficient bounds. The largest failures coincided with severe steric penalties after transferring bound poses into a different fixed receptor. For example, the 4DJV pose had a steric term of 0.96 in its deposited receptor and 320.39 after transfer to the 3UDH receptor. Splitting the same refinement budget between two training receptor states recovered five of nine held-out ligands in the top nine, matching the single-state result. Taking the lowest raw energy across the two states recovered three first poses, compared with four for one state. Margin optimization (`build-pocket-reference-fit/feasibility-results.json`) · Matched receptor-state scores (`build-pocket-reference-fit/reference-receptor-state.json`) · Two-state replay (`build-pocket-reference-fit/state-holdout-results.json`)

FABP4 calibration used the 2NNQ receptor, the anionic T4B crystal ligand and 16 charge- and size-matched DUDE-Z decoys. The separate screening replay excluded the calibration compounds. It retained 2,277 compound IDs, including 43 actives, and docked each input from its prepared conformer. A stronger prior kept the pose and screening objectives in closer agreement on this pocket. At 512 refinement starts, T4B first-pose recovery across five seeds was 2/5 under the global prior, 2/5 under the screening fit and 4/5 under the stronger prior.

| FABP4 held-out compound ranking | Global prior | Pocket fit | Pocket fit with stronger prior |
| --- | ---: | ---: | ---: |
| AUROC | 0.801 | 0.907 | 0.844 |
| Actives in the top 1% | 7 | 15 | 13 |
| Actives in the top 5% | 15 | 18 | 15 |

The same stronger regularization produced AUROC changes of 0.750 to 0.758 on ABL1, 0.865 to 0.862 on HDAC8 and 0.633 to 0.596 on HSP90α. These comparisons use one co-crystal ligand and 16 matched decoys per pocket, excluding the calibration compounds from the screen. FABP4 score tables (`build-pocket-reference-fit/fabp4/bridge-screen-summary.json`) · Three additional human targets (`build-pocket-reference-fit/dudez-transfer/results.json`)

Some CCD records flag single bonds between aromatic rings as aromatic. Docking now checks graph connectivity before excluding such bonds from the torsion model. T4B gained four rotatable bonds. Starting from its measured torsions, one refinement step reached 0.24 Å RMSD, versus 4.00 Å before the correction. With no pose supplied, the global model's first pose improved from 5.62 Å to 1.79 Å at the same seed and search budget. The broader Astex replay with the same global weights increased first-pose recovery from 128/255 to 130/255 and top-nine recovery from 186/255 to 190/255. Only 36 output files changed. Among those, the number of physically valid first-pose hits rose from 16 to 17, and one fewer first pose passed all physical checks. Astex replay (`build-pocket-reference-fit/astex-bridge/results.json`) · Physical checks on changed cases (`build-pocket-reference-fit/astex-changed-physical.json`)

## Prepare and qualify a target

Start from a UniProt accession and a receptor with the pocket of interest. The evidence command archives the paginated ChEMBL results, the UniProt record and experimental PDB entries associated with the accession. It stores the original measurements, relations, assay and document identifiers, and SMILES. The conservative binding labels use direct single-protein binding assays with comparable Ki, Kd or IC50 measurements. Measurements and unresolved classifications stay in the archive. Assay binding evidence alone does not establish the ligand's binding site. [RCSB Search API](https://search.rcsb.org/) · [ChEMBL web services](https://chembl.gitbook.io/chembl-interface-documentation/web-services/chembl-data-web-services)

```sh
python benchmarks/pocket_evidence.py --accession P15090 \
  --output build/fabp4-evidence --bindingdb --prepare-assays
python benchmarks/pocket_campaign.py catalog \
  --accession P15090 --receptor receptor.cif --chain A --center X Y Z \
  --archive build/fabp4-evidence/structures --output build/fabp4-catalog.json
python benchmarks/pocket_evidence.py --components-from build/fabp4-catalog.json \
  --output build/fabp4-evidence
python benchmarks/pocket_campaign.py review --catalog build/fabp4-catalog.json \
  --components build/fabp4-evidence/components --receptor receptor.cif \
  --chain A --center X Y Z --output build/fabp4-contact-review.json
```

The catalog aligns pocket Cα atoms, groups similar local heavy-atom geometries, and inventories waters, metals, side-chain alternatives, histidines and candidate bound components. Structural grouping keeps ligand-bearing and ligand-free pockets in separate groups. The contact review measures recurring residue and atom contacts across complete co-crystal instances and counts support by distinct ligand connectivity. Optional BindingDB results preserve their own assay provenance and report overlap with ChEMBL. Review the evidence when registering receptor states and calibration cases. The qualification manifest identifies the states to compare and fixes all data partitions before docking. [BindingDB web services](https://w.bindingdb.org/rwd/bind/BindingDBRESTfulAPI.jsp)

- `states` entries specify `id`, `receptor` and the protein `chain`. The first state defines the frame for `center` and `size`. Each optional `pH` runs the existing Docking histidine preparation. Waters and cofactor identities appear in the inventory. Native scoring retains its supported metal assignments.
- `ligands` entries specify `id`, `ligand` and a `split` of `train`, `tune` or `test`. Give either the `state` and coordinate `references`, or an `observation` containing `structure`, protein `chain`, ligand `component` and `ligand_chain`. Optional `auth_seq_id` and `ins_code` select a particular ligand instance. Supply optional `compound_decoys` for training and `required_contacts` as residue-and-contact-kind pairs.
- `controls` entries specify `id`, `ligand`, `split` of `tune` or `test`, and `label` of `active`, `inactive` or `decoy`. The loader checks compound connectivity across partitions and holds active scaffolds together.
- `learn_hotspots: true` adds candidate native score maps centered on ligand atoms making training-supported polar, ionic or metal contacts. The profile records the position, width, strength and supporting crystal ligands of each site.

```sh
cmake --build build --target docking docking-pose-terms
python benchmarks/pocket_campaign.py prepare --manifest pocket.json \
  --binary build/docking --pose-terms build/docking-pose-terms \
  --prior benchmarks/weights/casf-two-range.fdweights \
  --output build/pocket
python benchmarks/pocket_campaign.py screen --bundle build/pocket \
  --library prepared-library.cif --output build/pocket-screen
```

For receptor states with an explicit `pH`, also supply `--protonate` with the path to the histidine preparation executable.

During preparation, the fitter tests fixed receptor states with the global prior, pocket weights and optional learned anchors. It skips training poses with severe transferred steric penalties. The tuning controls put state scores on comparable scales after accounting for ligand size. The selection can keep one state or combine up to three when their joint tuning results improve. The command saves the selected states, scores and native interaction maps in a frozen recipe before it evaluates held-out poses and assay controls.

By default the qualification requires at least half the held-out redocks to recover the first pose within 2 Å, at least 60% of its weighted residue contacts, at least half of its mapped atom-level anchors when present, and zero severe receptor–ligand overlaps. The compound check requires AUROC of at least 0.75 and enrichment of at least 1.5 in the top tenth, with at least three positives and ten negatives. The manifest can declare different `requirements` before tuning. Contact checks use distance and chemistry roles. The coverage of the co-crystal structures, chemotypes and assays determines how broadly a qualification can be interpreted.

The screen command checks the report, the recipe digest, and the native binary, receptor, weight and anchor hashes before opening the library. It emits per-state native scores and a combined score table in input order. It reuses the prepared interaction maps.

The optional manifest field `size_adjustment` controls how much of the relationship between heavy-atom count and score to subtract from compound ranks. The default is 1. Values between 0 and 1 fit a separate normalization for compound ranking using tuning negatives. Pose ranking and receptor selection retain the original normalization. Qualification and library screening both use the frozen compound normalization.

### Compare preparation across targets

The panel command runs the same qualification protocol on each registered target and compares it with the primary single receptor at the same total refinement budget. The control report includes its native raw score and its score normalized with the same tuning controls. Target-level summaries give each target equal weight. Run-level failures remain visible alongside pose and screening outcomes.

```sh
python benchmarks/pocket_campaign_panel.py --panel panel.json \
  --binary build/docking --pose-terms build/docking-pose-terms \
  --prior benchmarks/weights/casf-two-range.fdweights --output build/target-panel
```

Register a `targets` array with an `id`, the campaign `manifest` path and an optional `assay` name for each target. Use `--protonate` to supply the receptor preparation command when the manifests declare receptor pH values. The panel saves the manifest and executable digests, search settings, selected campaign profiles and equal-budget results. It preserves interrupted attempts and reuses completed reports when the registration matches.

### Eight-target benchmark

The panel used one protocol on ABL1, FABP4, HDAC8, HSP90α, PARP1, ESR1, PPARγ and p53. It compared prepared recipes with the primary receptor and global weights at the same total refinement budget. Pose evaluation used 42 held-out crystal ligands and two seeds each. Screening used compound scaffolds outside the tuning set. The five DUDE-Z panels use property-matched presumed-inactive decoys. The three LIT-PCBA panels use recorded assay outcomes. The assays can capture effects beyond binding at the modeled pocket. Registered panel (`build-pocket-uniform/panel.json`)

| Target | First pose passed, primary → prepared | Top nine, primary → prepared | AUROC, primary → prepared | Qualification |
| --- | ---: | ---: | ---: | --- |
| ABL1 | 1/4 → 3/4 | 4/4 → 4/4 | .719 → .764 | Passed |
| FABP4 | 0/16 → 2/16 | 6/16 → 9/16 | .734 → .792 | Pose |
| HDAC8 | 0/4 → 0/4 | 0/4 → 0/4 | .846 → .930 | Pose |
| HSP90α | 1/10 → 0/10 | 2/10 → 2/10 | .320 → .498 | Pose and screening |
| PARP1 | 4/16 → 4/16 | 6/16 → 6/16 | .872 → .924 | Pose |
| ESR1 | 4/6 → 4/6 | 4/6 → 4/6 | .534 → .471 | Screening |
| PPARγ | 0/16 → 0/16 | 2/16 → 3/16 | .849 → .693 | Pose and screening |
| p53 | 1/12 → 2/12 | 4/12 → 5/12 | .640 → .644 | Pose and screening |

First-pose passes count RMSD below 2 Å together with the contact and clash criteria. Top-nine results count RMSD alone. Giving each target equal weight, first-pose recovery rose by 7.6 percentage points and AUROC by 0.025. Both paired target-bootstrap intervals include zero. Top-nine recovery rose on three targets and tied on five. ABL1 passed with two held-out crystal ligands. Per-target and assay-group results (`build-pocket-uniform/run/results.json`)

The primary receptor's raw global scores gave a mean AUROC of 0.717 across the eight targets, compared with 0.715 for the prepared campaign. On an additional split of 70 actives and 672 negatives with previously unused scaffolds, subtracting 25% of the ligand-size effect moved mean AUROC from 0.848 to 0.841 and mean top-decile enrichment from 4.86 to 4.59. The default retains full adjustment. Fresh scaffold split (`build-pocket-uniform/fresh-size-adjustment/results.json`)

#### Vina comparison

All 84 cases used the same ligands, reference poses and seeds. AutoDock Vina 1.2.7 used the primary receptor, the same primary box, exhaustiveness 8 and Meeko input preparation. Meeko omitted between one and eight residues on four targets. The prepared Docking arms could use additional receptor states. The comparison used RMSD below 2 Å for both engines.

| Search | First pose | Top nine |
| --- | ---: | ---: |
| Vina | 13/84 | 34/84 |
| Docking global weights, primary receptor | 16/84 | 28/84 |
| Docking prepared pocket | 18/84 | 33/84 |
| Docking prepared pocket with a shared-core guide when available | 23/84 | 36/84 |
| Docking deeper prepared search | 23/84 | 39/84 |
| Docking deeper prepared search with a shared-core guide when available | 28/84 | 41/84 |

Vina recovered more top-nine poses for HSP90α, PARP1, ESR1 and PPARγ than the standard prepared search. The deeper search used 512 refinements per state and generated near-native poses in 54 cases among all returned modes. It ranked 39 of those in the top nine. At the same refinement budget, the guided deeper search passed 24 runs under the joint contact, clash and pose criteria. Its first pose was within 2 Å on both seeds for 12 of the 42 ligands, versus six for Vina. These results measure pose accuracy on this scaffold split. Per-case comparison (`build-pocket-uniform/vina-comparison.json`) · Deeper guided search (`build-pocket-uniform/deep-guide/results.json`)

On 793 shared held-out DUDE-Z compounds, prepared Docking averaged 0.786 AUROC across five targets versus 0.764 for published DOCK 3.7 scores. DOCK led on HSP90α, 0.862 versus 0.503. On 478 shared held-out LIT-PCBA compounds across three targets, mean AUROC was 0.603 for prepared Docking, 0.666 for published AutoDock-GPU and 0.655 for its GNINA rescore. Docking's raw primary receptor scores averaged 0.690 there. The external scores come from each published workflow's own receptor and ligand preparation. Matched compounds and scores (`build-pocket-uniform/assay-external-comparison.json`) · DOCK scores and methods (`build-dudez-dock-matched-next/README.md`) · AutoDock-GPU and GNINA scores and methods (`build-litpcba-cocrystal-next/README.md#published-scores-on-the-same-compound-ids`)

The optional `--guide-score W` requires an `FDGUIDE1` guide and accepts a weight from 0 through 3. It adds a distance-based shared-core preference after geometry refinement, then applies the usual pose diversity filter. With weight 1 and training co-crystal guides available for 11 of the 42 held-out ligands, it raised the joint first-pose pass count from 15 to 19 in a retrospective replay that also used the guide for initial placement. Guide replay and mappings (`build-pocket-uniform/native-analog/results.json`)

On HDAC8, both held-out crystal poses clashed in all 31 eligible receptor structures. Eight additional Lys33 and Phe152 rotamer models failed to recover these poses within 2 Å. PPARγ recovered a top-nine hit in at least one of 31 states in 10 of 16 runs. A three-state shortlist chosen on tuning ligands recovered four, and a query-specific shortlist based on co-crystal ligand similarity recovered three. Expanded states (`build-pocket-uniform/expanded-states/results.json`) · Side-chain models (`build-pocket-uniform/hdac8-rotamers/results.json`) · Query-specific selection (`build-pocket-uniform/state-routing.json`)

#### Contact density and ligand strain

The native score favored a different pose over each of the six HSP90α and four PPARγ near-native poses generated by Vina. The dispersion and hydrophobic terms contributed much of the difference on both targets. Vina poses were used only to measure these score terms. Per-pose term differences (`build-pocket-uniform/vina-native-mechanism.json`)

`FDWEIGHTS4` adds `dispersion_saturation` and `hydrophobic_saturation` to the `FDWEIGHTS3` coefficients. For a favorable contact magnitude `A` on a ligand atom, each feature adds a penalty proportional to `A² / (0.48 + A)` inside the interaction maps during refinement. Earlier weights use zero for both terms. At half of the corresponding additive weights, the joint first-pose pass count went from 15 to 18 and top-nine recovery from 33 to 31. Selection on tuning data from other targets retained the additive score on all eight. Native matched-budget ablation (`build-pocket-uniform/saturation/results.json`)

A separate fit let the additive and saturation coefficients vary. It fitted each model on the other seven targets and selected regularization on their tuning scaffolds. The refit improved HSP90α from zero to two first-pose passes and reduced PARP1 from four to two. Across the panel it tied the original at 15 first-pose passes and moved top-nine recovery from 33 to 32. On the separate 15-complex PoseBusters redocking panel, partial saturation changed first-pose recovery from 10 to nine and top-nine recovery from 13 to 14. Fitted coefficients and held-out-target results (`build-pocket-uniform/transfer-fit/results.json`) · PoseBusters additive model (`build-pocket-uniform/posebusters-additive/fixed-results.json`) · PoseBusters partial saturation (`build-pocket-uniform/posebusters-saturation/fixed-results.json`)

An MMFF94s strain penalty fit on tuning poses from other targets increased first-pose recovery by RMSD from 18 to 21 in the standard search. On deeper searches it fell from 23 to 20, with top-nine recovery falling from 39 to 37. This penalty remains an experimental rerank. Strain ablation (`build-pocket-uniform/strain/results.json`)

Adding 20 distinct training-side co-crystal ligands with the evaluation partitions frozen raised mean screening AUROC from 0.715 to 0.722. FABP4 rose from 0.792 to 0.861, and HDAC8 rose from 0.930 to 0.961. The first-pose pass count fell from 15 to 14 and top-nine recovery from 33 to 29. The added data did not qualify another target. Using smaller boxes inferred from training co-crystal coordinates reduced both pose endpoints, with first-pose passes falling to 10 and top-nine recovery to 30. Expanded training (`build-pocket-uniform/full-training-distinct/comparison.json`) · Training-derived boxes (`build-pocket-uniform/training-envelope/results.json`)

On a separate 72-human-accession pose panel, smoothing the receptor interaction maps during early refinement raised predicted-apo top-nine recovery from **9/63 to 11/63** against a restart-only control. On stripped holo, the same arm recovered **23/38** first poses versus **26/38** in the control. In a torsion ablation, locking two CCD-flagged aromatic single bonds restored the first pose on all three HSP90α 5J80 runs with the predicted site. The hard lock tied native top-nine accuracy on the broader predicted-apo panel, **10/63** each. The fixed MMFF94s torsion variant recovered **9/63**. Smoothing benchmark (`build-smoothed-field-search-next/README.md`) · Torsion ablation (`build-biaryl-physics-next/README.md`)

A solvent-accessible surface reranker fitted on 38 stripped holo structures rewarded hydrophobic burial and penalized burial of ligand polar groups without nearby compatible contacts. It tied the native ranking on both the 63 predicted-apo and 47 human CASF runs at rank one and within nine. Fitting the same terms on historical human BACE1 cross-docks raised predicted-apo top-nine recovery from **10/63 to 11/63**. The added FABP4 3RZY pose passed all physical checks. The BACE1-disjoint CASF subset tied at **28/42**. Held-out solvent-accessible surface results (`build-lane-calibration-next/surface-results.md`)

#### Receptor hydration during refinement

Use `--water-sites FILE` to add experimentally supported water sites in receptor coordinates. An `FDWATER1` file has one row per site with `x y z occupancy n` and then `n` unit direction vectors pointing from the water to receptor polar atoms. Occupancy must be strictly between zero and one, and a site may supply up to three directions. An occupied water incurs ligand overlap energy and can optionally form a polar contact under `--water-bridge 1`. Refinement combines the occupied and displaced states by their relative statistical weights. The default `--water-bridge 0` uses the displacement cost.

In a pocket manifest, set `water_sites` on a receptor state to offer hydrated versions of that state's score profiles during tuning. The state can also set `water_weight` and `water_bridge`. The underlying interaction coefficients are fitted before adding water terms. If tuning selects a hydrated profile, the recipe seals the site coordinates and scoring applies the same water term during qualification and library screening.

On the eight-target scaffold split, native water refinement raised first-pose recovery from **18/84 to 23/84** and top-nine recovery from **33/84 to 36/84** at the original refinement budget. In the deeper guided search it raised first-pose recovery from **28/84 to 29/84** and top-nine recovery from **41/84 to 45/84**. The largest deeper-search gain came from FABP4. HSP90α lost both of its top-nine hits. Standard search (`build-pocket-water-next/native-pose.json`) · Deeper guided search (`build-pocket-water-next/native-deep.json`)

With water displacement scoring, native docking recovered **42 versus 36 actives** in the top 5% across the eight original assay panels. Mean AUROC rose from 0.715 to 0.731. On a second panel of 736 compounds that excluded source parents already in development or the original test, native recovery rose from **18 to 21** at the same 41 screening slots, and mean AUROC rose from 0.848 to 0.863. These retrospective water studies used structures outside the pose tuning and test scaffold groups to build the hydration evidence. Original assays (`build-pocket-water-next/native-assay.json`) · Source-parent-disjoint replication (`build-pocket-water-next/replication/results.json`)

#### Co-crystal contact triplets

Set `learn_contact_triplets` to true in a pocket manifest to offer contact-guided versions of its profiles during tuning. The preparation keeps groups of three observed ligand features from the same training co-crystal and builds a separate set for each receptor state. The native search matches chemically compatible query atoms by distance and fits the placement as a proper rigid transform. When an outward polar direction is available, it also tests the query's direction. Set `contact_directions` to false to use positions alone. The search replaces up to half of the primary starts and keeps the same number of refinements.

To use a prepared file directly, pass `--contact-triplets FILE`. An `FDTRIPLET1` file has three contact points per record. Each point contains a feature type, receptor-frame position, and unit direction or a zero vector. Accepted types are `donor`, `acceptor`, `positive`, `negative`, and `hydrophobic`. The campaign seals the template file when a profile uses it. Prior pharmacophore docking studies also used typed spatial feature matches to seed atom-based refinement. [PharmDock methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC4012150/)

At the standard refinement budget on eight targets, top-nine recovery rose from **33/84 to 42/84** with directions and to **44/84** using positions alone. On nine previously unused crystal scaffolds from FABP4, PARP1, and PPARγ, recovery rose from **7/18 to 12/18** with either triplet variant. Vina 1.2.7 recovered a top-nine hit in **3/18** runs using the primary receptor. The largest independent gain came from FABP4. Neither triplet variant recovered the new PPARγ pose. Fixed-budget pose benchmark (`build-contact-seeds-next/redock/results.json`) · Unused crystal-scaffold benchmark (`build-contact-seeds-next/fresh-results.json`) · Vina on the same ligands (`build-contact-seeds-next/fresh-vina/results.json`)

Adding triplets to the deeper guided and water-aware search raised top-nine recovery from **45/84 to 48/84**. First-pose recovery fell from **29/84 to 25/84**. The standard and deeper results support using triplets as a candidate-generation option and keeping first-pose accuracy as a separate endpoint. Deeper joint search (`build-contact-seeds-next/deep-combination/results.json`)

In a separate HSP90α test, screening 20 archived receptor conformations on the tuning ligands selected 3T10 and 2YKE. At the same total refinement budget the pair found **2/10** correct first poses and **3/10** top-nine hits, versus **1/10** and **2/10** on the primary receptor. Seven of the ten searches generated a near-native pose before ranking. Frozen receptor selection and holdout results (`build-contact-seeds-next/hsp90-states/test.json`)

An equal-budget test replaced 24 box starts with 24 perturbations of refined native poses. On 13 additional scaffolds and two seeds, raw recovery moved from **13/26 to 15/26**, first poses from **5/26 to 7/26**, and top-nine recovery from **10/26 to 14/26**. FABP4 accounted for all four top-nine gains. On the original eight-target split, top-nine recovery declined from **42/84 to 39/84**, and the nine earlier additional scaffolds tied at **12/18**. Vina recovered **4/26** top-nine hits on the newest cases after pooling the same receptor structure files and boxes, with Meeko preparation. On the 13 newest ligands, refinement preserved an experimental near-native seed on at least one prepared receptor for **10/13**. Those diagnostic poses would have ranked in the top nine for **8/13** using the unassisted score list. Restart comparison (`build-native-basin-restart-next/README.md`) · Vina results (`build-native-basin-restart-next/vina-results.json`) · Crystal-seeded diagnostic (`build-native-basin-restart-next/reference-results.json`)

#### Local screening with known assay compounds

The ligand-only scorer fits a regularized model with six molecular similarity kernels on a campaign's tuning actives and negatives. It emits one score per library compound in input order. Higher values rank compounds for screening. The fitted model has its own held-out assay qualification, and library scoring also checks the parent campaign's successful qualification.

```sh
python benchmarks/pocket_screen_model.py fit --bundle build/pocket --output build/ligand-model.json
python benchmarks/pocket_screen_model.py screen --bundle build/pocket \
  --model build/ligand-model.json --library prepared-library.cif --output build/ligand-scores.tsv
python benchmarks/pocket_screen_model.py shortlist --bundle build/pocket \
  --model build/ligand-model.json --library prepared-library.cif --count 100 --output build/shortlist.tsv
```

On 1,317 compounds across the eight original assay panels, the six-kernel model recovered **60 actives versus 36 for prepared docking** in the top 5% of each target. On the source-parent-disjoint replication, it recovered **26 versus 18**. A secondary mixture with water-refined docking increased mean AUROC, while recovering 55 actives on the original panel and 26 on replication at the same 5% budgets. The two scores remain available as separate ranking signals. Model benchmark and protocol (`build-astra-screening-next/protocol.md`) · Water-mixture analysis (`build-astra-screening-next/water.tsv`)

In an adenosine-receptor validation, 82 publications were held out by deterministic hash along with their ligand parents, scaffolds and close analogs. Six kernels recovered **66/68** hits versus **63/68** for nearest-active Morgan similarity. The shortlist command applies a twice-capacity prefix and keeps each scaffold's highest-scoring compound before filling duplicate slots. On these same predictions it returned **65/68** hits, with **59** active scaffolds versus **37** for ordinary six-kernel ranking and **53** for ordinary Morgan ranking. The measured library has substantial positive prevalence. Score-only output retains the original CCD record order. Publication holdout results (`build-adenosine-transfer-next/README.md`) · Fixed-capacity diversity readout (`build-diverse-shortlist-next/results.json`)

On the same 82-publication holdout, fitting the kernels to measured pKi recovered **68/68** actives and found **64 active scaffolds** with the diverse shortlist. At the same capacity, a registered blend of chemistry scores and ten-pose native scores reached **67/68**. The paired scaffold interval for the quantitative model's two-hit gain over binary training was **0 to 6 hits**. The quantitative fit recovered **12/20** and **6/15** on the five-kinase transfer, versus **13/20** and **7/15** with the full binary training set. Quantitative assay experiments (`build-assay-conditioned-adenosine-next/README.md`) · Native score fusion (`build-native-chemistry-fusion-next/README.md`)

The adenosine preparation audit found five geometries that inverted source-specified stereocenters. The ligand preparation code now checks the generated coordinates at the saved precision and retries an incorrectly assigned embedding. It keeps the original embedded geometry if relaxation flips a source assignment. Coordinate and paired-isomer audit (`build-adenosine-stereo-next/README.md`)

A separate relaxation experiment constrained the signed volumes around specified tetrahedral carbons. The one eligible strained challenge dropped from **450.3 to 84.9 kcal/mol** in MMFF94 energy and retained its specified stereochemistry. Both starting geometries preserved the assignment in 120 native poses each, and the constrained input scored higher in six of twelve matched searches. The shared CCD reader preserves deuterium in full-coordinate graphs and excludes it from heavy-atom matching. Constrained relaxation and isotope audit (`build-stereo-constrained-relax-next/README.md`)

On 5,850 later Ki or Kd measurements across eight human targets, the six-kernel binary fit recovered **282/298** actives versus **274/298** with exact affinity and **281/298** with an equal-rank blend. The blend increased equal-target AUROC from 0.803 to 0.809. The models used earlier publications after excluding held-out ligand parents, scaffolds, and close analogues. Per-target model selection on earlier temporal folds recovered **275/298** actives on those same later measurements. Chronological screening results (`build-multitarget-affinity-next/README.md`) · Score selection audit (`build-multitarget-affinity-next/router-results.json`)

On human kinases measured in two different assays, separately fitted Davis chemistry models recovered **13/20** and **7/15** active receptor–compound pairs on the KiRHub full and strict panels. The corresponding pooled native scores and the directly fit contact correction each recovered **8/20** and **5/15**. The two assays share the five receptors. Frozen cross-assay transfer (`build-drug-preference-next/README.md`)

Across 596 remote PKIS2 compounds and five human kinases, a two-stage model using native docking scores recovered **64/150** assay hits, versus **68/150** from six-kernel chemistry. A one-stage chemistry-plus-docking model reached **70/150**. In a post hoc diagnostic its receptor-shuffled control averaged **70.75/150**. The family-held results support using measured within-compound receptor preferences to test whether residue-specific contacts add target information. Frozen screening comparisons (`build-kinase-hurdle-next/README.md`) · Paired side-chain study protocol (`build-kinase-sidechain-preference-next/protocol.md`)

The subsequent paired fit found **87.77%** equal-pair receptor-order accuracy from variable side-chain contacts versus **88.20%** for chemistry plus native energy on PKIS2. Both selected **71/150** assay hits. On 70 held-out KiRHub compounds, both made the same calls on 112 strong receptor preferences and reached **74.52%** equal-pair accuracy. The positional side-chain shuffles matched the assigned-receptor fit on both endpoints. Calibrated preference and independent transfer (`build-kinase-sidechain-preference-next/README.md`)

A separate assay-conditioned ranking used measured CA XII and CA I values to predict hidden potency and selectivity for human CA IX over CA II. On 1,270 later parents it found **18/64** compounds with CA IX Ki of at most 100 nM and at least tenfold selectivity, compared with **6/64** for the same quantitative chemistry model without the auxiliary assays, **9/64** for binary chemistry, and **16/64** for the auxiliary profile alone. The paired paper interval over quantitative chemistry was +4.41 to +34.38 percentage points. The interval over profiles spanned zero. Both auxiliary measurements were available for roughly half of the eligible later CA IX parents in the source audit. The adenosine transfer found **1/9** versus **4/9** for binary chemistry. This evaluates prioritization of measured profiles across later papers and held chemistries. Conditional screening results (`build-isotype-screen-next/summary.json`) · Leakage audit (`build-isotype-screen-next/leakage-audit.json`)

Against published scores on the exact shared compounds, the ligand-only model recovered **39 versus 33** actives for DOCK 3.7 in the top 5% across five DUDE-Z targets. It recovered **21 versus nine** for the AutoDock-GPU and GNINA pipeline across three LIT-PCBA targets. The ligand model trained on assay controls from each target. The published pipelines used their own structure-based preparation and scoring. Matched screening comparison (`build-pocket-water-next/external-screening.json`)

On 7,010 held-out compounds across four additional human assays, the six-kernel model found **102 actives at 5% versus 91** for the existing four-model-plus-size ensemble. Giving each target equal weight, mean enrichment at 5% fell from 4.14 to 2.69. On VDR, with two tuning actives and three held-out actives, the six-kernel model lost one hit at that cutoff. Additional assay transfer (`build-astra-screening-next/transfer.tsv`)

In a separate four-target AVE study of 101,166 eligible validation compounds, a scaffold-bootstrap shortlist with native tie-breaking raised mean active recovery at 5% from **117.3 to 125.0** across repeated training histories. The equal-target enrichment gain over six kernels was 0.142 with a paired target-bootstrap interval of 0.041 to 0.253. The interval against the four-model-plus-size baseline included zero. On KAT2A, the same rule matched unweighted bootstrap voting, and the single-history OPRK1 sensitivity recovered zero actives at 5% under all tested rules. The six-kernel workflow remains unchanged. Bootstrap protocol and comparison (`build-astra-screening-next/boot/README.md`) · Frozen replication (`build-astra-screening-next/boot/replicate/summary.tsv`)

#### Learning from ten poses

A frozen primary-receptor search generated ten poses per compound for 2,673 assay compounds and 102 co-crystal ligands from the eight targets. The study extracted distance, overlap, and chemically typed contact features. It compared the native first pose, a model-selected pose, confidence-weighted pooling, and activity prediction from all ten poses. Each receiver target was excluded from model fitting. The assay comparison retained previously frozen scaffold and source-parent holdouts. Protocol and results (`build-pose-bag-next/astra/protocol.md`) · Per-target table (`build-pose-bag-next/astra/summary.tsv`)

The intermediate model ranked a near-native first pose for **10/42** crystal ligands versus **7/42** for the native score. Only **13/42** primary-receptor bags contained a pose within 2 Å. On the nine extra crystal scaffolds, native ordering ranked both available near-native poses first and the learned model retained one. In a retrospective replay of deeper receptor ensembles with water and contact triplets, the pose pool contained a near-native candidate for **24/42** of the original crystal ligands. The separate model with a no-near-native-pose option moved **13 to 16** near-native poses to the top of those deeper pools. It requires further transfer validation. Fresh primary-selector test (`build-pose-bag-next/astra/fresh-results.json`) · Depth and state coverage (`build-pose-bag-next/pose-coverage-comparison.json`) · Ensemble selector replay (`build-pose-bag-next/ensemble-pose-replay.json`)

At the 5% assay budget, the full-bag activity model recovered **38 versus 39** actives for raw primary docking on the original split and **14 versus 15** on the source-parent-disjoint replication. The full-bag hybrid and six kernels recovered **57 versus 60** on the original split and **26 versus 26** on replication. A categorical selector trained to reject a bag with no near-native pose also failed to improve screening. The learned pose and activity models are experimental. Full-bag screening comparison (`build-pose-bag-next/astra/results.json`) · No-near-native-pose ablation (`build-pose-bag-next/null-selector-results.json`)

#### Protein embeddings and receptor ensemble follow-up

The prepared receptor ensemble tested two 48-refinement lanes per receptor profile on the same eight targets. One lane used the ordinary search and one added registered water and contact evidence. The ten returned poses contained a near-native pose on **20/42** held-out crystal cases, up from **13/42** in the earlier primary-receptor experiment. The entire new native pool covered **22/42**. The native ordering and learned selector tied at **11/42** first poses. One frozen GNINA checkpoint reached **8/42**, with **6/42** after rotating the ligand and **4/42** with receptor channels absent. The generator comparison also changes the number of starting refinements and the receptor preparation. Native coverage and provenance (`build-ensemble-bag-next/coverage.json`) · Ensemble learning report (`build-ensemble-bag-next/astra/README.md`) · Pretrained checkpoint comparison (`build-ensemble-bag-next/pretrained-pose-results.json`)

On the two assay cohorts, six ligand kernels recovered **60 and 26** hits at 5%. Adding the ensemble's learned pose and rejection features gave **59 and 25**. Frozen ESM-2 8M and 35M embeddings were also tested using contact-weighted residue features from the ten primary-receptor poses. Either checkpoint added one original-panel hit and tied on replication, giving **61 and 26**. Rotated geometry, residue identity and amino acid identity matched those totals, and 28 of 32 and 30 of 32 unconditional residue shuffles matched or exceeded the true embeddings' mean target enrichment on the two panels. These runs used separately fitted assay models for the eight prepared targets. The measured uplift was within the control results. Embedding protocol (`build-pocket-embeddings-next/protocol.md`) · Frozen results (`build-pocket-embeddings-next/results.json`) · Model replay (`build-pocket-embeddings-next/verification.json`)

In a separate crystal experiment, combining native ranks with ESM-2 8M contact similarity to training crystals raised first-pose recovery from **7/42 to 11/42** on the primary-receptor bags. A donor-trained pose selector and a hybrid with amino acid identity both reached **10/42**. The ESM-2 hybrid tied native ranking at **2/9** on the fresh crystal ligands. Transferring it to the stronger ensemble without refitting yielded **10/42** first poses versus **11/42** native, and **18/42** within the first three versus **17/42** native. The comparisons are retrospective and conditioned on known crystal examples from each pocket. Frozen pose-ranking results (`build-pocket-embeddings-next/pose-results.json`) · Transfer to the receptor ensemble (`build-pocket-embeddings-next/ensemble/summary.tsv`)

A frozen atom–residue network trained on 81 donor crystals raised primary first-pose recovery from **7/42 to 10/42**, matching its direction-free control. It recovered **10/42** on the prepared ensemble versus **11/42** for native scoring. At the same 5% shortlist budgets, local chemistry with the learned score found **57 and 28** hits, compared with **58 and 28** for chemistry with pooled native energy. On a separate 60-compound kinase selectivity test, AUROC was **0.506** with the correction, **0.550** with pooled energy and **0.544** after shuffling ligand chemistry. These results support expanding assay supervision for pocket specificity. Model protocol, controls and verification (`build-atom-residue-next/README.md`)

An additional selectivity test compared compounds with opposite measured preferences between the same two human kinase targets. The score difference cancels additive ligand and target offsets when the raw scores share a scale. The physics and co-crystal similarity hybrid fitted on Davis had an in-sample macro AUROC of **0.772**, followed by **0.585** on 70 different KiRHub compounds and **0.519** on the stricter 60-compound subset. Averaging the two physics ranks gave **0.612** and **0.545** on the same transfer panels, respectively. The hybrid advantage over co-crystal similarity on the strict subset had a descriptive scaffold-weighted interval of **−0.136 to +0.216** AUROC. Both studies used the same five kinases for this comparison, with binding in Davis and functional inhibition in KiRHub. Selectivity protocol (`build-binding-specificity-next/crossover-protocol.md`) · Fixed-panel results (`build-binding-specificity-next/crossover-results.json`)

The proposed larger model combines a frozen structure-aware residue encoder with ligand atom features and native physical interaction terms for the residue–atom pairs within contact range. Separate outputs predict pose validity and activity. Pose supervision comes from crystal complexes and hard native alternatives, while activity supervision comes from measured actives, measured inactives and differences in compound preference across pockets. A soft aggregation would combine alternative poses and receptor states, with a separate outcome for an inconclusive pose search. Held-out protein families and ligand series, receptor swaps and fixed early-screening budgets test whether this representation learns transferable pocket interactions. The expanded ChEMBL sample for four human adenosine receptors yielded **11,779** filtered Ki measurements and **59** within-publication opposite-preference comparisons from **14** papers. A2A coverage remains at 1,000 of 6,090 queried records. The inventory measures availability for an additional family. Astra research plan (`build-ensemble-bag-next/astra/breakthrough.md`) · Adenosine receptor evidence inventory (`build-pocket-selectivity-data-next/README.md`)

A frozen recurrence reranker promoted poses supported by nearby candidate geometries in a two-receptor ensemble. On 28 cross-docked ligands outside the ranking experiment's development structures and chemical series, **66/140** runs returned a top-nine pose within 2 Å that passed all 27 PoseBusters plausibility checks, versus **62/140** for native energy. First-pose recovery under the same joint criteria was **40/140 versus 37/140**. Keeping native rank one and filling the other eight slots with the recurrence order preserved all four top-nine gains. The gains came from ESR1 4PPS and PPARγ 2YFE, with a paired ligand-bootstrap interval of 0 to 7.86 percentage points. Six first poses per arm had inconclusive physical checks. The top-nine comparison had no inconclusive hits. In a post-result RMSD-only ablation, retaining just the within-receptor or just the cross-receptor recurrence term recovered 64 top-nine hits each. Removing both returned to 62. Frozen ranking and candidate verification (`build-lane-calibration-next/README.md`) · Physical audit (`build-lane-calibration-next/archive-physical.json`) · Recurrence ablation (`build-lane-calibration-next/archive-ablation.json`)

Fresh searches with the current native source on the first seed pair reproduced the 4PPS improvement. Top-nine recovery was **12/28 versus 11/28** for native energy, and rank-one recovery was **7/28** for both. Sixteen queries retained a near-native pose before merging the two receptor lists. In a separate replay of the same recurrence weights on 100 archived BACE1 lists, first-pose recovery improved from **14 to 15**, and top-nine recovery tied at **24**. The BACE1 archive used historical receptor pairs and a shared diversity filter across both lanes. Current native search (`build-lane-calibration-next/archive-current-results.json`) · Term attribution (`build-lane-calibration-next/archive-terms.json`) · Human BACE1 transfer (`build-bace-lane-replay-next/summary.tsv`)

In the matched two-receptor comparison, Vina 1.2.7 recovered **9/28** first poses and **14/28** top-nine hits versus **7/28** and **12/28** for current Docking with recurrence. Every geometric hit passed the joint physical checks. On the 26 queries with all four Vina searches complete, top-nine recovery was **14/26 versus 11/26**. The engines used their respective ligand and receptor preparations. Matched comparison and physical results (`build-lane-calibration-next/vina-comparison.md`)

### Deeper search and pocket coverage

With 96 refinements, an exhaustive translation lattice increased near-native starting coverage from **10/63 to 19/63** at predicted apo pockets. Raw coverage after refinement rose from 18/63 to 19/63, while top-nine recovery fell from 10/63 to 7/63. Both the lattice and a wider native rotation control recovered two physically valid first poses for the same HSP90α ligand, 5J80. Translation lattice (`build-translation-lattice-next/README.md`)

At 192 starts, appending a fresh search at the first apo pocket returned **13/63** physically valid top-nine hits, versus **9/63** from the first 96 and **8/63** after appending a residue-field pocket. On 37 chemistry-disjoint stripped holo receptors, the residue-field rule returned **19/37** physically valid top-nine hits against **15/37** from the two same-site searches. Searching all available top-ten P2Rank sites in the original apo panel added no raw hit at an ordinal later than three. The count-matched first-site control returned a near-native pose somewhere in **25/63** pools versus **21/63** for the multi-site search. 192-start portfolio (`build-apo-portfolio-next/README.md`) · Apo site ceiling (`build-apo-site-ceiling-next/README.md`)

On 65 additional retrospective holo complexes, appending the residue-field pocket recovered **29** physically valid top-nine poses versus **27** when spending the added 96 starts at the first site and **28** with the first 96 alone. The field recovered two physically valid first poses that none of the other search arms found, CASF 3MYG and 4IVD. The geometric top-nine difference against the matched same-site budget, weighted equally across 22 accessions, was +3.86 percentage points with a paired interval of −0.91 to +10.00 points. Transfer and physical audit (`build-residue-field-transfer-next/README.md`)

An energy-weighted correction for pose agreement across independent searches added one physically valid CASF top-nine hit, with equal first-pose recovery. The apparent extra predicted-apo hit failed PoseBusters. On a separate human CA II selectivity benchmark, the zinc-aware pose model and six-kernel chemistry both recovered **15/16** hits. The zinc-aware shortlist covered ten active scaffolds versus eight and had a higher mean within-paper ordering statistic, with a paired interval spanning zero. Repeated-search support (`build-native-basin-consensus-next/README.md`) · CA II screening (`build-ca2-reliability-next/README.md`)

A penalty for blocking routes from polar groups to bulk water tied native energy at rank one and in the top nine on every held-out case across the later holo, human CASF, and predicted-site apo panels. A separate enclosed-volume term added one physically valid CASF top-nine hit, **32/47 versus 31/47**, and lost the only physically valid predicted-apo first pose. The terms were fitted on 15 earlier holo cases with the archived candidate pools fixed. Frozen solvent study and physical checks (`build-solvent-connectivity-next/README.md`)

On 24 newly registered human accessions, Docking and Vina each reached **4/24** first-pose and **6/24** geometric top-nine hits at the first protein-only predicted site after supplemental Vina preparation retries. Under the joint physical checks, top-nine recovery was **4/24** for Docking and **6/24** for Vina. Retrospective follow-ups split each engine's search budget across the same three predicted sites and reached **7/24** for Docking and **9/24** for Vina. Physically valid first-pose recovery was **5/24** and **4/24**, respectively. Blind benchmark and pocket search (`build-dated-human-pose-next/README.md`)

On 15 other structures covering eight human accessions, the first predicted site recovered **5/15** physically valid top-nine poses and the first three sites recovered **6/15**. Ligand-conditioned box choice tied at six. The fixed-sphere control recovered seven on the local slice and five versus seven for ordinal sites on the earlier dated cohort. All local arms returned zero valid first poses. Pocket selection and diversity controls (`build-pocket-coverage-holdout-next/README.md`)

A constrained rigid correction repaired the same clashing 9I5J pose in both dated searches, moving physically valid top-nine recovery from **4/24 to 5/24** at the first site and **7/24 to 8/24** across three sites. Translation alone gave the same endpoint counts. The 15-structure local slice tied its original valid top-nine results. Rigid clash correction and physical audit (`build-clearance-refinement-next/README.md`)

Across newly captured two-seed pools on the 24 dated and 15 local structures, symmetry-aware raw basin occupancy tied energy at physically valid first and top-nine recovery. Sparse energy-weighted consensus added one dated top-nine hit, **8/24 versus 7/24**. The raw pools contained physically valid sub-2 Å poses on **13/24** dated and **8/15** local structures. On historical CASF, occupancy recovered **30/47** physically valid top-nine hits versus **29/47** for energy. The geometric gain lay within the seed-shuffled results. Raw occupancy, seed controls and missed-pose audit (`build-pose-basin-occupancy-next/README.md`)

Accepting any complete deposited copy of the same ligand in a retrospective sensitivity raised valid top-nine recovery from **7/24 to 9/24** for the two-seed Docking search and from **9/24 to 10/24** for the earlier multi-site Vina search. On the separate local cases the Docking count rose from **6/15 to 8/15**. Additional-copy sensitivity and receipts (`build-pose-basin-occupancy-next/copies-results.json`)

At the same 384-start budget, shifting the second lane toward a near-boundary first-lane pose added one physically valid dated top-nine hit, **8/24 versus 7/24**, and tied the local **6/15**. Widening the second lane from 20 Å to 26 Å increased enclosure from **23/39 to 29/39** and reduced physically valid raw recovery from **21/39 to 16/39**. In a separate diagnostic using the experimental pose as a known start, native refinement recovered a physically valid pose on **38/39** structures, including **17/18** baseline raw misses. Pocket continuation and crystal-start diagnostic (`build-pocket-continuation-next/README.md`)

On the earlier single-seed multi-site pools, a local single-checkpoint GNINA adapter applied to the first 36 native modes recovered **9/24** physically valid top-nine poses versus **7/24** for native scoring. Both recovered five valid first poses. On the separate local panel, the adapter recovered **1/15** physically valid first poses and **6/15** top-nine hits versus **0/15** and **6/15** native. Scoring the unrestricted pool reduced physical top-nine recovery to eight and five on the respective cohorts. Matched GNINA candidate pools and replay (`build-gnina-human-multisite-next/README.md`)

### Full FABP4 preparation

The FABP4 run archived 248 PDB entries, 1,631 ChEMBL activity records for 766 registered compounds, and 880 BindingDB measurements. Six structural clusters covered 251 aligned protein chains. The review identified 255 complete co-crystal instances with 216 distinct ligand connectivities. Arg126 made a polar contact with 185 ligands, and the Tyr128 hydroxyl approached an acceptor on 163. These counts describe observed proximity patterns. The review also groups crystallographic waters across aligned structures and counts supporting ligand-bound and ligand-free depositions. Target evidence (`build-pocket-campaign/fabp4-evidence/evidence.json`) · Structural catalog (`build-pocket-campaign/fabp4-comprehensive-catalog.json`) · Contact and water review (`build-pocket-campaign/fabp4-pocket-review-with-waters.json`)

Seven receptor structures each docked the 216 representative co-crystal ligands, the 765 prepared ChEMBL compound records, and 63 additional BindingDB ligands after deduplicating against the co-crystals and ChEMBL. In the raw global model, apo 3RZY recovered a pose within 2 Å in the top nine for 75 of 216 transferred ligands. The 2NNQ structure recovered 49 of 215 after excluding its own redock. Full cross-docking table (`build-pocket-campaign/fabp4-atlas/cross/results.json`) · Additional BindingDB searches (`build-pocket-campaign/fabp4-atlas/bindingdb-cross/results.json`)

The scaffold-held-out campaign fitted seven receptor states from 22 diverse co-crystal ligands and selected the combination of 7G0Z with learned anchors, 2NNQ with global weights, and 3RZY with fitted weights. On 44 held-out redocks, 11 first poses passed the joint RMSD, contact and clash criteria, compared with 2 for the primary receptor at the same total refinement budget. Top-nine RMSD recovery was 30/44 versus 10/44. The compound test gave 0.558 AUROC and 1.33-fold enrichment in the top tenth, so the campaign stayed unqualified. Frozen strategy and qualification (`build-pocket-campaign/fabp4-atlas-campaign-v2/report.json`) · Equal-budget comparison (`build-pocket-campaign/fabp4-equal-budget/report.json`) · Paired bootstrap over complete ligands (`build-pocket-campaign/fabp4-equal-budget/paired-bootstrap.json`)
