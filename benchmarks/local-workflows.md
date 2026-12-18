# Local development notes

These notes preserve the local experiments and workstation commands. Paths under `build*` refer to the original workspace archives. Several commands use workstation-specific wrappers or external checkpoints. Use the [project README](../README.md) for the source build and the [research report](results/README.md) for benchmark records included in Git.

Fixed Dock searches for small-molecule poses in a specified pocket of a rigid protein. It reads PDB mmCIF receptor structures and Chemical Component Dictionary CIF ligands with ideal coordinates. It writes ranked ligand poses as mmCIF models.

## Build and install

The native executable uses C++20 and Gemmi headers. On this Mac it is installed as `~/.local/bin/fixed-dock`.

```sh
brew install gemmi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build --parallel
cmake --install build
```

Enable the optional source target when building the parallel refinement executable.

```sh
cmake -S . -B build-parallel -DCMAKE_BUILD_TYPE=Release -DFIXED_DOCK_BUILD_PARALLEL_REFINE=ON
cmake --build build-parallel --target fixed-dock-parallel-refine --parallel
```

The optional install component is `ParallelRefine`. The optimized path is enabled on the validated Apple Clang 21 arm64 Release configuration. Other configurations use the standard implementation. A fresh source build uses its own receptor map and score cache identities. [Source build and parity checks](../build-parallel-refine-source-next/README.md)

To redock the bundled benzamidine example from this directory:

```sh
fixed-dock --receptor benchmarks/structures/3PTB.cif --chain A \
  --ligand benchmarks/components/BEN.cif \
  --center -1.7591 14.4610 16.9158 --size 20 20 20 \
  --out benzamidine-poses.cif
```

### Prepare receptor histidines

The optional `fixed-dock-prepare-receptor` command uses the protein structure and requested pH to select histidine states. It writes a new mmCIF that preserves heavy-atom coordinates and records the assignments. Pass that file to the installed `fixed-dock` to use its donor, acceptor and effective charge assignments during pose search. Preparation runs once per receptor and pH. [Validation and local installation](../build-histidine-release-next/README.md)

```sh
fixed-dock-prepare-receptor receptor.cif --chain A --pH 7.4 --out prepared-receptor.cif
fixed-dock --receptor prepared-receptor.cif --chain A --ligand ligand.cif \
  --center X Y Z --size 20 20 20 --out poses.cif
```

### Inspect discrete side-chain repair

`fixed-dock-discrete-repair receptor.cif poses.cif --chain A` tests whether discrete side-chain rotations can clear each fixed ligand pose. It returns one JSON record per model, with proposed heavy-atom coordinates for successful repairs. The geometry filter improved BACE1 cross-docking and had little effect on first-pose accuracy on separate receptors. [Local command and pose benchmarks](../build-discrete-repair-next/README.md)

### Check the receptor construct and pocket

`fixed-dock-receptor-preflight` checks deposited sequences, missing atoms and alternate occupancy around a supplied center, or compares a receptor with a paired validation structure. The paired check can flag construct differences in either structure's contact region and return a distinct exit code before docking. [Local command and human benchmark checks](../build-receptor-preflight-next/README.md)

### Bound ligand conformer preparation

`fixed-dock-shortlist`, `fixed-dock-panel`, and `fixed-dock-screen` accept the optional `--embedding-iterations N`. It caps each of the two deterministic ETKDG attempts. Use it for libraries with costly embedding attempts, then revisit any preparation failures with the usual unrestricted settings. The cap is part of both the geometry-cache key and the screening calibration. On CACHE LRRK2, 48 iterations prepared the same 1,853 compounds and preserved the top 100. A separate 480-compound sample found little timing benefit. [Installed benchmark](../build-embedding-iterations-release-next/README.md)

`fixed-dock-shortlist-cpu` takes the same arguments as `fixed-dock-shortlist`. It defaults OpenBLAS to one thread per preparation worker and respects an explicit `OPENBLAS_NUM_THREADS` setting. This reduces nested CPU work on the tested shortlists and preserves score, failure and cache records. [Local installation and checks](../build-shortlist-cpu-installed-next/README.md)

Repeat `--ligand` and use `--out-dir` to write pose files for multiple ligands. For a large library, put each ligand in its own CCD-style CIF `data_` block and stream the blocks through a single receptor grid.

```sh
fixed-dock --receptor receptor.cif --chain A --ligand-batch library.cif \
  --center X Y Z --size 20 20 20 --threads 8 --scores-out scores.tsv
```

Each library record needs atom elements, ideal Cartesian coordinates, and bond orders. `--ligand-batch -` reads CIF from standard input. `--scores-out` writes the best score per compound in input order, with a one-based index, ligand ID, and heavy-atom count. Use `--scores-out -` for standard output. A ligand with no fitting pose receives `NA` and causes a nonzero exit status after the batch finishes. An invalid CIF record stops processing and preserves rows from earlier completed chunks. Use `--out-dir` with `--ligand-batch` to write indexed pose files instead. `fixed-dock --help` lists search budgets and worker options.

For raw SMILES in a one-pass campaign, `fixed-dock-stream-smiles` prepares and scores without writing a persistent geometry cache. `--read-cache` reuses existing prepared geometry and leaves the source cache unchanged. It accepts files or standard input and bounds the memory used for uniqueness checks by spilling IDs to scratch disk. The installed replay returned all 2,048 selected MAPK1 score rows byte for byte. [Usage and million-ID verification](../build-smiles-stream-release-next/README.md)

For adaptive screening, keep a process open with `--ligand-list - --scores-out -`. Send one CCD CIF path per line and a blank line after each acquisition. Read the returned score rows before selecting the next batch. The worker writes a single header, preserves input order across acquisitions, and keeps the target maps in memory until standard input closes. Use `--ligand-list paths.txt` for a saved path list. When piping a large list from another process, drain its score output while writing new paths.

For SMILES shortlists, `fixed-dock-panel --shortlist-stream` keeps the frontend and preparation pool available between requests. Pass the usual target manifest, library source, cache paths and rescoring budget. Each input line supplies a nonempty `id` and either `shortlist` or `shortlist_panel`. Each output line returns that ID with the ordinary panel result or an error. The local CLI replay completed eight warm rounds in 0.680 seconds versus 1.734 seconds for separate commands and reproduced every result and cache record apart from timing and diagnostic text. [Usage and full benchmark](../build-panel-prep-reuse-next/README.md) · [Installed verification](../build-panel-prep-reuse-next/installed-replay.json).

For cold SMILES panels with two available workers, add `--share-preparation-worker --workers 2 --threads 1`. The caller helps prepare ligands between native scoring batches while one preparation worker runs in the background. On the 512-compound ALDH1A1 and PKM2 replay, paired cold trials reduced median time from 16.33 to 9.71 seconds with exact geometry, scores and ranks. Results against an independently capped two-process setup were mixed, and populated caches had little preparation work to share. [Cold panel timings and installed check](../build-cold-prep-scaling-next/README.md)

Use `--grid-cache DIRECTORY` with Fixed Dock or `dock_shortlist.py` to reuse receptor interaction maps across processes. The cache stores each required ligand atom type separately, so a different shortlist can reuse the overlapping maps. The receptor pocket geometry and native build identify the maps. Fixed Dock verifies the stored data before reuse and rebuilds missing or damaged maps. Keep this cache in a dedicated local directory. Files accumulate for distinct pockets and builds. [Grid reuse and parity benchmark](../build-persistent-grid/per-map/RESULTS.md).

The opt-in `fixed-dock-cold-grid` executable accelerates jobs that build a few missing atom-type maps. Use the usual `fixed-dock` arguments, or pass `--fixed-dock fixed-dock-cold-grid` to `fixed-dock-panel`. Tested maps and scores matched the installed reference. Grid cache files are shared across the two builds, and score-cache entries use the executable identity. [Cold-grid benchmarks and local executable](../build-cascade-exact-speed-next/README.md)

The opt-in `fixed-dock-wide-search` executable adds grouped ARM scoring for orientation counts with remainders and schedules with more than 4,096 conformer–orientation pairs. It accepts the same arguments and reuses the same grid files. Installed 65-orientation batches took about 21% less wall time than `fixed-dock-cold-grid`, with identical scores and poses. Executable-keyed score caches use separate entries. [Wide-search benchmarks and local executable](../build-batch-early-bound-next/README.md)

The opt-in `fixed-dock-parallel-refine` executable adds four-lane ARM scoring across independent refinement trajectories and accepts the usual arguments. Use `fixed-dock-panel --fixed-dock fixed-dock-parallel-refine` for prepared-library screening. Warm tests at 64 orientations reproduced all 23,751 raw pose records across two full libraries. The installed executable reuses the existing compatible grid caches and has a separate score-cache identity. In the installed panel workflow, it reduced warm end-to-end time by 14–15% on the same ALDH1A1 and PKM2 shortlist, including a second stage with 96 starts. [Local executable](../build-exact-refinement-path-next/README.md) · [Panel replay](../build-parallel-refine-workflow-next/README.md)

`--staged` enables an alternate search that gives more starting poses a short refinement and resumes the best distinct candidates. At the default budget it probes up to 256 starts for eight steps and resumes up to 48 through 36 steps. `--starts` and `--steps` scale the budget. At large budgets it replays short refinements for selected poses to bound checkpoint memory. The option is available for direct batches, persistent workers and `dock_shortlist.py`. The conventional search is the default. [Matched-time pose and assay comparisons](../build-staged-search/README.md).

`fixed-dock --starts 72 --box-restart 24` uses up to 24 refinements from independently sampled rotations around the supplied pocket center, for up to 96 total. The option also works with `--ligand-batch` and `--ligand-list`. The split improved first-pose recovery on Astex and on the 15-complex PoseBusters v2 subpanel. Earlier replays found gains on supplied-pocket holo panels and no gains on protein-predicted apo sites. [Reproduce the redocking comparison](README.md#box-center-restarts) · [Earlier holo, apo and screening experiments](../build-box-restart-release-next/README.md)

`--basin-restart N` offers additional native refinements initialized by perturbing distinct in-box results from the primary search. It keeps the same score and can be combined with box restarts. At a fixed budget, replacing 24 box-centered starts with local restarts increased top-nine recovery on a new crystal scaffold panel and reduced recovery on the original eight-target panel. [Local restart benchmark](../build-native-basin-restart-next/README.md)

`--diverse-conformers` selects a more varied set of low-strain ligand shapes at the same search budget. It works with ordinary and staged searches and through `dock_shortlist.py`. On 62 studied human holo complexes initialized from CCD ideal coordinates, first-pose hits increased from 27 to 34 and top-nine hits from 44 to 49, with a 0.9% median paired warm search cost. The results depend on how starting geometries are prepared. [Pose benchmark](../build-conformer-coverage/README.md) · [Prepared assay comparison](../build-conformer-coverage/assays/README.md) · [Preparation interaction](../build-prep-pipeline/combined/README.md).

The installed `fixed-dock-transfer` executable adds an experimental pose-search option. In ordinary unguided search it fits the first input conformer to promising placements found for other conformers and refines those alternatives within the same start budget. It returned the human galectin-3 pose at 1.51 Å in the first position with 96 starts. Across 59 other human complexes, first-pose recovery went from 34 to 33 and top-nine recovery from 48 to 49. Use the same arguments as `fixed-dock`, or give its path to `dock_shortlist.py --fixed-dock` for a geometry shortlist. [Placement-transfer study](../build-anchor-rescue-next/README.md) · [Pose and assay replay](../build-ideal-transfer-validation/README.md).

In a separate test on 12 human targets with large or flexible ligands, transfer raised first-pose recovery in protein-predicted pockets from 1 to 3 at the same 96 starts. Both searches recovered three targets among nine poses. [Prospective human transfer panel](../build-national-transfer-next/comparison.json).

## Screening from 2D to 3D

`fixed-dock-rank-kinase-blocks` ranks a SMILES file for human EGFR, KIT, MET, BRAF and LCK. Use `--cache` to reuse exact scores for blocks of molecules and `--panel-dir` to export the selected SMILES and shortlist manifest for `fixed-dock-panel`. The installed 245,322-compound replay reproduced all 50 initial docking scores and ten refined results, with a 1.25-second populated-cache rerun on this machine. Smaller cold jobs showed mixed timings. [Local command and complete campaign](../build-library-throughput-next/README.md)

`fixed-dock-rank-kinase-catalog` reuses those scores by exact SMILES when lists are edited, reordered, or merged across suppliers. On a 245,322-row library with two new structures, it took 2.07 seconds versus 15.71 seconds for rebuilding the affected ordered blocks. The catalog first fill used 44.32 MB of extra storage and took 1.42 seconds longer. [Local catalog command and cache migration](../build-kinase-cache-reordered-next/README.md)

Build the 2D features once for a new SMILES library. The cache is independent of the target and can be reused across screens.

New caches pack each occupied fingerprint bit and its count together. Existing caches are readable with the same commands. On 296,218 human GBA1 assay records, a packed cache used 29.7 MB versus 57.1 MB and produced identical scores and shortlist order. A fresh scan for the top 20% took 0.51 s versus 0.85 s on the same machine. [Fingerprint cache benchmark](../build-fingerprint-scale/RESULTS.md).

The current scanner defers chemistry imports during count-only ranking and avoids unnecessary sparse work during assay acquisition. On the same existing GBA1 fingerprints, a fresh top-1,000 command took 187 ms versus 335 ms before the optimization. All 2,962,180 checked model scores matched bit for bit. [Exactness and timing](../build-fingerprint-kernel/RESULTS.md).

Long shortlist output uses batched JSON encoding. On that GBA1 library, a two-model command retaining 59,244 rows per model took 405 ms versus 570 ms previously, with 132 MiB versus 164 MiB peak memory. Scores and shortlist order matched exactly. [Output timing and parity](../build-fingerprint-output/RESULTS.md).

For larger model panels, an initial exact scan supplies a score cutoff for each model. A shared sparse matrix pass eliminates compounds whose scores are provably below their model's cutoff. Every candidate that could reach the shortlist is rescored with the original scalar kernel. On the 296,218-entry GBA1 library, a warm 20-model scan fell from 243 to 149 ms with identical shortlist scores and ranks. [Multi-model benchmark and exactness proof](../build-fingerprint-multi/RESULTS.md).

| Available evidence | First pass | Structural follow-up |
| --- | --- | --- |
| Measured actives and inactives | Fit a target-specific Morgan-count ranker | Rerank the shortlist with the 2D ensemble. Dock selected candidates for poses. |
| Known binders with no inactive labels | Nearest-binder Morgan similarity | Keep more than one scaffold when selecting which candidates to dock. |
| A relevant co-crystal ligand with no assay labels | Similarity to its CCD component | Use the bound instance to set the site, then dock independent starting conformers. |
| An apo receptor and no known binders | Sample a diverse first batch | Use annotated site residues or receptor-only pocket predictions and dock the batch. |

The first row can use the commands below. `measured.json` contains a `compounds` array with `id`, `smiles` and a binary `active` field for each measured compound. `candidates.smi` has one SMILES and identifier per line.

```sh
python benchmarks/fingerprint_screen.py fit --known measured.json --weights target.npz
python benchmarks/fingerprint_screen.py build --source candidates.smi --cache fingerprints
python benchmarks/fingerprint_screen.py scan --cache fingerprints --weights target.npz --keep 1000 > shortlist.json
python benchmarks/rerank_shortlist.py --known measured.json --source candidates.smi \
  --shortlist shortlist.json --keep 100 > final-shortlist.json
python benchmarks/dock_shortlist.py --shortlist final-shortlist.json --source candidates.smi \
  --receptor receptor.cif --chain A --center X Y Z --pose-dir final-poses
```

The examples use the Python 3.12 benchmark environment with RDKit, Gemmi, NumPy, SciPy and scikit-learn. A higher 2D score ranks a compound earlier. The sparse model score is a logistic decision value. `--pose-dir` saves the independent starting CCD and ranked pose models together. Without it, the shortlist tool writes only score and preparation status for each compound.

The 2D reranker generates path fingerprints in batches and shares binary Morgan fingerprints between the similarity and tree models. Use `--workers` to set the number of fingerprint workers. Add `--path-cache rerank-paths.sqlite3` to reuse only the path bits, or use `--feature-cache rerank-paths.sqlite3` to also reuse canonical identities and Morgan fingerprints. Both options use exact input SMILES and the fingerprint recipe. The feature option can populate graph records beside existing path records in the same database. Each invocation fits its ensemble from the current measurements. On a 10,000-entry GBA1 shortlist, median command time fell from 11.12 s to 4.18 s after bulk generation. The installed warm-cache command took 2.26 s in a paired replay. [Bulk fingerprint timings](../build-rerank-fingerprints/README.md) · [Full feature cache and parity](../build-rerank-graph-cache/README.md).

Scan the cached library once when several frozen models need independent shortlists.

```sh
python benchmarks/fingerprint_screen.py panel --cache fingerprints \
  --weights target-a.npz --weights target-b.npz --keep 1000 --out-dir panel-shortlists
```

The new directory contains one ordinary shortlist JSON per model, numbered in argument order. Its manifest records the weight path and SHA-256 for each result. Each shortlist can go directly to `rerank_shortlist.py` or `dock_shortlist.py`. The score and tie order match separate scans. Memory for the retained rows scales with the number of models and requested candidates per model.

For ten models over 296,218 cached GBA1 rows, writing 1,000 entries per model took 314 ms in one fresh command, compared with 527 ms for a fresh process that read the library separately for each model and 1,916 ms for ten CLI invocations. These timings include JSON output. The benefit was smaller when output dominated the runtime. [Timing and exactness](../build-fingerprint-panels/RESULTS.md).

For repeated small shortlists from a large library, build a SMILES snapshot once.

```sh
python benchmarks/source_index.py --source candidates.smi --output structures.sqlite
```

Use `--source-index structures.sqlite` in place of `--source candidates.smi` with `rerank_shortlist.py`, `dock_shortlist.py`, or `assay_next.py`. The snapshot stores exact SMILES and must match the source SHA-256 recorded by the fingerprint cache. For 296,218 records it occupied 22.3 MB, and a 24-compound lookup took 0.33 ms versus 64 ms with the original source file. Large selections can favor a sequential source read. [Snapshot benchmark and parity checks](../build-source-index/RESULTS.md).

`dock_shortlist.py` overlaps preparation of the next batch with docking. Add `--prep-cache DIRECTORY` to reuse independently prepared ligand inputs across overlapping shortlists or receptor runs. Docking runs for each candidate. A repeated 160-compound ESR1 shortlist took 0.80 s with the populated cache, versus 2.00 s with the default uncached pipeline. [Preparation benchmark and cache options](../build-shortlist-streaming/RESULTS.md).

Add `--score-cache DIRECTORY` to reuse exact native scores for identical ligand geometry, receptor and search settings. When the preparation and score caches both hit, the shortlist or panel command reads the score without writing a temporary ligand mmCIF. A repeat of the 1,934-request CACHE shortlist took a median 165 ms over nine command pairs, down from 446 ms, with identical results. [Cache benchmark](../build-score-cache-warmpath-next/README.md)

When cached geometries cover every candidate and refinement, the shortlist wrapper skips importing the chemistry preparation stack. In four paired fresh runs with populated grid and geometry caches, the median for 159 ESR1 entries fell from 0.735 to 0.363 s and the median for 256 GBA1 entries fell from 0.943 to 0.606 s. Both workloads used two-pass docking. Scores and ranks matched. [Startup analysis](../build-shortlist-startup/RESULTS.md) · [Installed replay](../build-shortlist-startup/production.json).

For up to 32 candidates, preparation uses threads to avoid starting several Python processes. Multi-worker larger batches use processes. `--embed-only` uses the independent ETKDG geometry without force-field minimization and uses a distinct preparation-cache key. It reduced median preparation by about 40% on the tested CASF and PoseBusters panels, with higher pooled holo top-nine pose recovery. The default continues to apply force-field relaxation. [Cold workflow timings and embedding-only studies](../build-prep-pipeline/README.md).

Use `--starts 48` for a faster structural pass when the shortlist comes from an independent 2D ranker. Relative to 96 starts, it used 66% of warm search time across 68 human pose cases. It was about 1.45× as fast on two prepared assay batches, with two fewer top-5% actives on each. [Pose budget benchmark](../build-adaptive-pose/README.md) · [Assay budget benchmark](../build-budget-screen/README.md).

From cold SMILES, combining embedding-only preparation with 48 starts increased throughput by 12% on ESR1 and 31% on sampled GBA1. At the 1% GBA1 budget, the fast profile found five actives and the full profile found eight, with three shared hits. A second full pass on the top fifth reinstated all eight and took longer than one full pass. [End-to-end assay checkpoint](../build-end-to-end-screen/README.md).

Use `--rescore-top N` to run both stages in one shortlist invocation. The first pass uses embedding-only geometry and 48 starts. It keeps the exact embeddings for the best `N` first-pass scores. The second pass force-field relaxes those saved geometries, then docks them with the requested search options. Both passes share a receptor-map cache.

```sh
python benchmarks/dock_shortlist.py --shortlist shortlist.json --source candidates.smi \
  --receptor receptor.cif --chain A --center X Y Z --rescore-top 100
```

Rows stay in input order. Use `docking_rank` for the combined ranking, which places successful second-pass scores first and orders the remaining successful candidates by their first-pass score. The JSON keeps both values in `screen_score` and `rescore_score`. Add `--pose-dir` to export poses for the selected candidates. An optional `--prep-cache` applies to relaxed second-pass inputs. Existing preparation cache entries incur one refill because this change reorganizes the preparation module.

The shared-embedding command reproduced the archived two-pass ranks on both human assay panels and reduced wall time from 35.63 to 28.79 s on GBA1 and from 61.49 to 53.69 s on ESR1 in the matched command trial. [Integration and exact score checks](../build-cascade-integration/README.md).

Exact SMILES repeats in the first pass can share their embedding and score within a batch or across consecutive batches. Each source ID retains its own rank and can enter the second pass. This reduced complete runtime by 3.5% on a real ranked GBA1 shortlist and by 13.0% on a controlled supplier-overlap fixture. [Repeat reuse and parity](../build-rescore-reuse/RESULTS.md).

Add `--screen-cache DIRECTORY` with `--rescore-top` to reuse exact first-pass ligand geometries across runs, overlapping shortlists, and receptor sites. The cache stores the compressed CCD and full-precision checkpoint. Each receptor still receives a fresh docking calculation. This cache can be combined with `--prep-cache` for relaxed ligand inputs and `--grid-cache` for receptor maps. On the 256-entry ranked GBA1 shortlist, complete warm runtime fell from 5.61 s to 2.38 s with identical scores and ranks. [Cache usage and validation](../build-screen-geometry-cache/RESULTS.md).

Use `benchmarks/dock_panel.py` for the same shortlist against multiple receptor pockets. The panel sends each batch of prepared geometries to all active pockets before advancing. Each pocket keeps its own first-pass scores and refinement choices. For 160 compounds docked to the ESR1 and GBA1 pockets, it took 5.40 s versus 8.77 s for two separate commands sharing their existing caches, with exact per-pocket output. [Panel command and matched benchmark](../build-dock-panel/README.md).

A selective docking replay used 284 of the 1,136 docking calls in a full 20% gate and recovered the same active and scaffold counts at a fixed 5% assay budget. With strict training exclusions, a four-model-plus-size ranking without docking recovered 30 ESR1 and 62 GBA1 actives. Selective docking recovered 30 and 61. [Budget, cutoff and size controls](../build-assay-docking-allocation/README.md).

Use `fixed-dock-screen` to certify the top set for a bounded, fixed 2D–3D score before preparing every molecule. The strict 5% ESR1/GBA1 replay used 424 of 1,136 calls including cold calibration. A calibration result can be reused for the same receptor and pocket. External VDR and MAPK1 results continue to favor the 2D plus size assay order. [Installed command, calibration format and live comparisons](../build-certified-screen/README.md).

Use `fixed-dock-screen-diverse --murcko --cap 1` to certify a fixed-score shortlist with at most one nomination per achiral scaffold. Supply `--groups FILE` instead for a fixed ID-to-group assignment. The command reproduced exhaustive grouped membership in all 88 feasible archive replays and supports an exact ordered result. At cap one, it used 1,164 of 3,019 requests across the feasible fresh-calibration gates with the cutoff priority. The capacity check runs before docking. [Group-capped command and live verification](../build-certified-diversity-next/README.md)

Use `fixed-dock-certify-panel` to certify an ordered, group-capped shortlist for a fixed score across several receptor structures. The native MCHR1 replay returned the same ten compounds and order as the full three-state calculation after 142 of 1,584 candidate score calls. Each receptor and matching score bounds are declared before querying the provider. [Panel manifest, local provider and verification](../build-certified-receptor-panel-next/README.md)

Use `fixed-dock-certify-floor` to require an inclusive panel score cutoff and optionally cap the total nominations. The command certifies the qualifying shortlist, including an empty result, with the same group caps and live provider. [Fixed cutoff and live MCHR1 examples](../build-selective-panel-floor-next/README.md)

Nested 2D calibration tested whether model weights should depend on distance to known chemistry. At a strict 5% budget, varying the weights recovered 512 hits across four human development assays, and fixed weights with a separate proximity term recovered 521. An exploratory rule that retained the original top 1% reached 523 hits versus 494 for equal votes including size, then recovered 12 versus 14 on two separate assays. [Calibration, budget and replication checks](../build-assay-reliability/README.md).

For binders without measured inactive labels, use `fingerprint_screen.py similarity --cache fingerprints --references binders.smi --keep 1000`. A CCD reference can be supplied as `--ccd component.cif`. For a diversity seed without binders, use `fingerprint_screen.py diverse --cache fingerprints --pool-size 20000 --keep 1000`. Candidate conformers are created only when `dock_shortlist.py` receives the shortlist.

Use `similarity-panel` to rank the same library against several reference sets in one pass. Give each target an ID and at least one reference source. File paths are relative to the targets JSON.

```json
{
  "targets": [
    {"id": "ESR1", "ccd": ["86Y.cif"]},
    {"id": "GBA1", "references": ["gba-binders.smi"]}
  ]
}
```

```sh
python benchmarks/fingerprint_screen.py similarity-panel --cache fingerprints \
  --targets references.json --keep 1000 --out-dir reference-shortlists
```

Each target accepts arrays for `references`, `ccd` and inline `smiles`. A `references` file contains SMILES with optional IDs. Set `include_reference_ids` to `true` on an entry to keep library rows with that target's reference IDs. The output manifest maps each target ID to a normal shortlist that can go directly to `dock_shortlist.py`. Twelve single-reference searches over 296,218 entries took 0.160 s in one warm pass versus 0.394 s for separate passes. Scores and ranks matched. [Timing and verification](../build-reference-panel/README.md).

Use `--workers 4` on `similarity` or `similarity-panel` to score several cache segments concurrently. On 296,218 cached compounds, four workers reduced warm time from 0.294 to 0.152 s for 158 references and from 1.141 to 0.691 s for a four-set panel. All shortlist scores and ordering matched, including ties and per-target exclusions. A single-ligand query gained little. [Parallel scoring benchmark](../build-similarity-waves/README.md).

With measured labels for several targets, rerank their shortlists in one process. The panel JSON contains a `targets` array of objects with `id`, `shortlist` and `known` fields. Shortlist and measurement paths are relative to that JSON. Each entry can override the default `keep` count. The command reads the union of candidate structures once, shares label-independent fingerprints, and fits an independent model for each target.

```sh
python benchmarks/rerank_panel.py --panel rerank-jobs.json \
  --source-index structures.sqlite --keep 100 --out-dir ranked-shortlists \
  --feature-cache rerank-features.sqlite3
```

Four human target reranks on 1,000-entry shortlists took 3.60 s with cold features and 2.34 s with warm features. Separate calls using the same cache took 10.14 s and 8.11 s, respectively. All scores and ranks matched. Use `ranked-shortlists/manifest.json` as the docking panel's shortlist manifest. [Panel benchmark and docking handoff](../build-rerank-panel/README.md).

To dock the distinct shortlists in one run, use the same IDs in the receptor JSON and pass the output manifest to the docking panel. The command fetches the union of shortlisted IDs once, shares preparation for identical SMILES, and sends each geometry only to its requested receptor pockets.

```sh
python benchmarks/dock_panel.py --targets receptor-pockets.json \
  --shortlist-panel reference-shortlists/manifest.json --source-index structures.sqlite \
  --rescore-top 100 --grid-cache receptor-maps
```

Separate ESR1 and GBA1 shortlists reproduced all 32 target-specific score rows and six refinements from independent docking calls. Median command time fell from 2.59 to 2.11 s across four runs per arm with warm maps and cold ligand preparation. The lists had distinct candidate IDs, so this measures shared startup and one source lookup without substantial ligand reuse. [Routing and parity checks](../build-target-shortlist-join/README.md) · [Installed replay](../build-target-shortlist-join/production.json).

Nearest-reference search multiplies sparse binary library fingerprints by dense blocks of reference fingerprints to count exact overlaps. On 296,218 cached GBA1 entries, the 160-reference run fell from 1.75 s to 0.51 s with identical maximum similarities and ranks. Active-only assay acquisition uses the same scorer. [Similarity benchmark and verification](../build-tanimoto-kernel/README.md).

The optional native fingerprint scorer packs bits and prunes provably uncompetitive comparisons. On the same library, 158 distinct references took 0.29 s versus 0.47 s for dense blocks. A mixed 992-reference workload took 1.42 s versus 2.11 s. [Native build, benchmark and exactness checks](../build-tanimoto-bounds/README.md).

For large reference sets, the native scorer indexes the rarest bits that any qualifying match must share. This cut the 992-reference warm run from 1.42 to 0.80 s. The installed fresh command took 1.27 s compared with 1.91 s in the paired replay. All shortlisted scores and ranks matched, and full-library score checks covered seven cutoff levels. [Cutoff and timing records](../build-tanimoto-prefix/audit.json) · [Installed replay](../build-tanimoto-prefix/production.json).

On nonchiral Morgan cache builds, a narrowly scoped RDKit parser shortcut reduced four-worker wall time from 7.44 to 6.55 s on the full GBA1 source. All 73 cache segments matched byte for byte. The shortcut applies to ordinary unmarked chemistry in RDKit 2023.09.5 with legacy stereochemistry. [Cold-build timings and chemistry checks](../build-fingerprint-construction/RESULTS.md).

For sequential experimental feedback, append each round's measured results to the known compounds and run `python benchmarks/assay_next.py --source candidates.smi --cache fingerprints --known measured.json --keep 100 --out next.json`. It refits the ranker, excludes previously measured compounds and reserves part of the batch for new scaffolds. The requested batch can also feed the docking worker for structural inspection. [Assay replay](../build-assay-acquisition/README.md), [Verified two-round example](../build-assay-live/verification.json).

`fixed-dock-rank-aldh1a1` ranks SMILES for three human AID 1030 inhibition endpoints. The endpoint-trained order recovered 14 of 20 at AC50 ≤10 µM on the official validation partition, compared with seven for the all-active Morgan baseline. The raw scores are used for ranking. `fixed-dock-selective-release` performs an exact random audit of a frozen qualifying pool and reports a lower bound on confirmed precision among the untested remainder. It releases no candidates when that bound fails the chosen cutoff or the audit is incomplete. [Assay validation](../build-aldh1a1-selective-model-next/README.md) · [Installed workflow and replay](../build-selective-release-demo-next/README.md)

`fixed-dock-selective-prefix` uses a single audit to evaluate several prospectively fixed sizes in a ranked shortlist. It returns the largest passing group's untested nominations using simultaneous precision bounds. Replays on ALDH1A1 and PKM2 abstained throughout at the 80% floor under the tested designs. [Ranked audit and replay](../build-selective-prefix-next/README.md)

`fixed-dock-rank-human-kinases candidates.smi --workers 4 --top 50` runs the fixed Davis-trained ligand ranker for human BRAF, EGFR, KIT, LCK and MET. It found 17 of 25 functional hits on the KiRHub comparison, including 15 hits among training-related chemistry. The four-worker path reproduced the exact shortlists and reduced end-to-end median runtime from 7.47 to 3.04 seconds on 24,000 library structures. The software reports nearest training similarity, related chemistry and exact parent overlap for every returned row. [Parallel command](../build-kinase-parallel-screen-next/README.md) · [Functional transfer](../build-kinase-screen-release-next/README.md)

To start feedback with no labels, pass `{"compounds":[]}` as the measurement file. The command selects a deterministic MaxMin batch from a bounded library sample. Measured inactives can seed this diversity selection. An active-only measurement file uses nearest-active Morgan Tanimoto and the same scaffold reserve as the fitted ranker. As soon as both measured classes are present, the command fits the binary Morgan logistic model. [Empty and single-class CLI verification](../build-assay-feedback-start/RESULTS.md).

For repeated assay batches before the first measured active, build a reusable cold chemistry cache. It stores the leading deterministic sample with canonical SMILES and binary Morgan fingerprints. All assays on the same library can share it. When exclusions require more candidates than the cache supplies, the ordinary library scan fills the request.

```sh
fixed-dock-assay-cache --source-index structures.sqlite --cache fingerprints --out cold-assay.npz
fixed-dock-assay-next --source-index structures.sqlite --cache fingerprints \
  --cold-cache cold-assay.npz --known measured.json --keep 24 --out next.json
```

On two new naturally prevalent human assays, MaxMin followed by the existing logistic model found more measured actives than a new partition-based allocator. At 384 wells, it averaged 41.2 actives on ALDH1A1 and 1.5 on the much rarer PKM2 projection. All policies began with zero known binders. [Paired prospective assessment](../build-assay-pocket-free-batch/README.md) · [Assay provenance and full-catalogue baselines](../build-assay-fresh-next/README.md) · [Cold cache verification](../build-assay-cold-cache/README.md).

Use `fixed-dock-assay-next --stream` to keep the assay worker open across rounds. Send the complete measured `compounds` object as one JSON line each time and read one shortlist object before dispatching the next batch. The worker reuses library fingerprint shards and parsed SMILES while fitting each round from its supplied measurements. The usual source, cache, cold-cache and batch-size options apply. [Installed feedback audit](../build-assay-installed-transfer-next/README.md) · [Streaming parity and timing](../build-assay-stream-next/README.md).

`fixed-dock-assay-next-csr` is an installed alternative with the same arguments and caches. It reuses binary fingerprint features across streamed requests. In 24 paired streams, child CPU time fell from 185.00 to 118.56 seconds with exact parity across 352 responses. The installed command reproduced a standalone batch and four streamed requests. [Paired benchmark](../build-feedback-csr-exact-next/README.md) · [Installation check](../build-feedback-csr-exact-next/installed.json)

Strict and bit-pair streams reuse verified chemistry from the extended source index even before the first measured active. The current installed command replayed 32 indexed ALDH1A1 and PKM2 requests in 14.72 seconds, down from 37.25 seconds, with identical selections and scores. [Installed strict-stream benchmark](../build-assay-strict-release-next/README.md)

Active-only streams also reuse certified nearest-reference scores as confirmed actives accumulate. On 16 installed requests spanning growing and shrinking sets of 32–512 measured actives, the two full-library streams took 7.98 seconds, down from 12.54, with exact response parity. [Installed active-only benchmark](../build-assay-active-reference-release-next/README.md)

For repeated ranked rounds on the same library, extend the existing indexed source with canonical structures and scaffold keys once. Pass the extended file through the ordinary source-index argument. The worker uses the stored chemistry for shortlist assembly after the first measured active. [Index and full-catalogue timings](../build-assay-chemistry-index-next/README.md).

```sh
fixed-dock-assay-index --source-index structures.sqlite --cache fingerprints --out assay-index.sqlite
fixed-dock-assay-next --source-index assay-index.sqlite --cache fingerprints \
  --cold-cache cold-assay.npz --keep 384 --stream < measurement-rounds.ndjson
```

With 16 measured actives and 64 measured inactives on the full ALDH1A1 and PKM2 libraries, the binary-Morgan model recovered an average of 50.0 and 8.2 actives in 384 picks after excluding measured scaffolds and Morgan neighbors at Tanimoto 0.55 or higher. Scaling features by their unlabeled library covariance led to mixed results. In a separate one-reference benchmark, docking on the 2D shortlist added nine ALDH1A1 hits and lost four PKM2 hits at 96 picks. Heavy-atom count and docking at the other enzyme both reproduced the ALDH1A1 gain. [Full-library strict holdout](../build-full-sparse-binder-eval/README.md) · [Matched structural shortlist](../build-fresh-assay-structural-tier/README.md).

Choosing representative compounds for the first batch recovered fewer early hits than MaxMin. At 1% of the four larger human assay libraries it found a hit in 30 of 40 starts, versus 37 for MaxMin. Under the same feedback rule it recovered more mean actives on five of six panels at the 10% budget. VDR tied on active counts and lost scaffold coverage. [Cold-start and feedback replay](../build-assay-coverage/README.md).

Balancing heavy-atom count and lipophilicity while choosing diverse scaffolds found first hits in 32 of 40 starts at 1% on the same four panels. On ESR1 and GBA1 with scaffold and close-neighbor exclusions, a learned docked-contact ranking recovered 31 and 59 actives at the 5% budget. The 2D ensemble with size recovered 30 and 62. A rigid-rotation contact control also recovered 31 and 62. [Stratified start](../build-assay-stratified-start/README.md) · [Held-out contact study](../build-assay-contact-learning/README.md).

Adding a local enrichment vote after the first measured hit roughly doubled early ESR1 recovery at a 5% budget, from 5.7 to 11.5 mean actives across paired starts. By 10% VDR lost 14.1 mean hits and the two smaller replication assays missed their retention criterion. Restricting the vote to one through four positives helped some early starts and remained exploratory. [Paid-budget enrichment replay](../build-assay-local-enrichment/README.md).

The frozen one-to-four-positive rule then reduced mean hits slightly on each of two additional human targets, FEN1 and IDH1, at a 10% budget. The equal-assay recall change was −0.30 percentage points with a paired interval of −1.42 to +0.73. Removing exact structure overlap with the earlier panels gave a similar result. [FEN1 and IDH1 replication](../build-assay-sparse-holdout/README.md).

Sharing Morgan model weights with six auxiliary human assays gave two additional FEN1 hits and lost one IDH1 hit at the 5% budget under strict structural separation. Equal-target recall fell from 38.40% to 37.40%, and real auxiliary labels beat three of eight size-matched shuffles. [Cross-assay model and leakage audit](../build-assay-shared-morgan/README.md).

Learning pairwise ranks from measured negatives that scored highest on withheld scaffolds reduced mean 5% recall by 0.14 points on FEN1 and IDH1 and by 0.57 points on four separate human panels. The paired model beat one of eight size-matched controls in the first cohort and none in the second. [Measured false-positive ranking study](../build-assay-tail-pairs/README.md).

Set the docking site with `--center`, `--site-residues` using mmCIF `label_seq_id` values, `--cocrystal-instance` using a ligand `label_asym_id`, or `--predicted-pockets` using a P2Rank predictions CSV. The native worker builds its interaction maps from receptor atoms. Co-crystal input is used for setting the box if that option is selected. [Screening comparisons](../build-activity-ranking/README.md), [2D throughput and parity](../build-fingerprint-screen/results.json), [Apo benchmark](../build-receptor-only/README.md).

Use `fixed-dock-site` when the pocket must be predicted without a known ligand. It prepares the protein-only biological assembly from the deposited mmCIF, keeps the requested label chain in its deposited coordinate frame, and selects the first P2Rank pocket with at least half its residues on that chain. If the assembly has no such pocket, it predicts on the isolated chain. `--assembly ID` selects a particular deposited assembly. The site is prepared once and reused across shortlists.

```sh
fixed-dock-site --receptor receptor.cif --chain A --out-dir site
python benchmarks/dock_shortlist.py --source candidates.smi --shortlist shortlist.json \
  --site-manifest site/site.json --grid-cache receptor-grids
```

On six human structures evaluated retrospectively, the original single-chain boxes enclosed four crystal ligands and the assembly boxes enclosed six, with first-pose recovery increasing from two to three at 96 starts. First and top-nine recovery were unchanged on five additional structures. The installed helper uses the local P2Rank 2.5.1 launcher and Gemmi Python. [Assembly workflow and verification](../build-assembly-site/README.md) · [Paired Vina and smina comparison](../build-blind-baseline-comparison/README.md).

For apo experiments, the ligand-free side-chain exporter writes a receptor mmCIF for the same docking entry point. Its single side-chain changes and wider-box controls recovered zero near-native poses among nine on seven tested human apo structures at their top protein-predicted sites. A standalone multi-pocket allocator split 96 starts across predicted sites and recovered a 0.923 Å JAK2 pose at rank six. It adds grid setup for each used site. [Receptor exporter](../build-apo-search-next/README.md) · [Matched-grid box experiment](../build-apo-box/README.md) · [Multi-pocket allocator](../build-apo-site-allocation/README.md).

An experimental other-ligand crystal template replaced four of 96 starts using shared scaffold geometry on 11 distinct human holo targets. It raised near-native recovery among nine poses from six to eight. A rotated template control recovered six. Every method recovered four first poses. A search of the other local archives yielded zero independent pairs meeting the frozen scaffold and receptor criteria. [Other-ligand crystal placement](../build-crystal-analog-placement/README.md) · [Independent inventory](../build-crystal-analog-placement/independent-inventory.md).

A new cohort recruited from RCSB independently applied the same fixed template rules. On seven eligible human targets, the template raised top-nine recovery from five to six and first-pose recovery from four to five at the same 96 starts. The rotated control recovered five and four. The benchmark used ligand-bound receptor structures and boxes centered on the other ligand's aligned centroid. Use `fixed-dock --guide FILE` on a single prepared CCD in conventional search to use this method. [Guide preparation and installed replay](../build-guided-dock/README.md) · [External cohort and held-out pose checks](../build-crystal-analog-external/README.md).

An optional `fixed-dock-rank-core POSES.cif GUIDE.txt` command reranks up to nine poses given a prevalidated atom mapping to another ligand's crystal structure. In retrospective replay with guided candidates, it raised first-pose recovery from 9 to 12 of 18 on cognate receptors and from 8 to 11 on cross-docked receptors. All gains came from the earlier 11-target cohort. The independent seven-target cohort stayed at 5/7. [Guide format and replay](../build-flex-shortlist-review/README.md).

Use `fixed-dock-rank-packing --receptor receptor.cif --chain A --ligand ligand.cif --poses poses.cif --limit 9` to inspect an alternate ordering of saved models. It discounts generic attraction from atoms farther from the ligand's central rigid fragment. On 12 fresh supplied pockets it raised native first-pose hits from two to three. Pose effects were mixed in predicted pockets. Across the prepared ESR1 and GBA1 assays the same correction reduced size dependence and decreased active recovery, so the command is a pose-ranking option. [Prospective pose and assay replay](../build-packing-assay-validation/README.md).

The installed `fixed-dock-template` command accepts `--candidates-out` or `--candidates-dir` to save all valid refinements before diversity filtering. The installed `fixed-dock-rank-template prepare` aligns other co-crystals from the same human target. Its `rank` and `stream` subcommands use those cached contacts to order poses, excluding close and same-scaffold co-crystal ligands per query. The live scoring implementation reproduced all 520 archived shape rankings. [Command examples and verification](../build-template-live-next/README.md)

`fixed-dock-rank-template-stream` combines docking and template ranking in one persistent session. Send JSON lines with a ligand path or a list of paths and use the same receptor file supplied during template preparation. The command reuses the receptor grid and routes candidate coordinates directly to the ranker. On 24 paired warm batches across four receptors, the median per-target speedups ranged from 2.87× to 5.15× and all candidate results matched the file workflow. [Usage and paired benchmark](../build-template-pipe-next/README.md)

Two-side-chain search found acceptable receptor states on six of seven human apo structures using protein coordinates alone. The subsequent matched-cost pose comparison recovered zero near-native poses at predicted sites, and a top-nine hit on one known-site case for both rigid and coupled searches. Experimental alternate apo structures improved the closest CK2 pose at a known site from 7.41 to 2.92 Å, while worsening the first-ranked pose. [Coupled receptor test](../build-apo-coupled-pairs/README.md) · [Experimental apo states](../build-apo-ensemble-replay/README.md).

When no binders are known, a fresh four-pocket docking run on the full eligible ESR1 panel and the sampled GBA1 panel tested whether removing generic pocket preference improves the first assay picks. The adjustment gained two ESR1 hits at 1% and lost three relative to cognate docking on GBA1. A matched size-weighted diversity study gained on natural-prevalence MAPK1 and lost on VDR. The default continues to use the existing MaxMin cold start. [Receptor-specific signal study](../build-cold-pocket-residual/README.md) · [Size-weighted diversity](../build-cold-weighted-diversity/README.md).

Joint side-chain and ligand rigid-body refinement cost 2.09 ms for nine precomputed poses. It reduced apo steric overlap and tied the rigid and runtime-matched controls on first and top-nine recovery. At the 5% budget, substituting its score in the existing 2D blend yielded 34 versus 35 actives on ESR1 and 76 versus 77 on GBA1. [Refinement and held-out ranking results](../build-flex-gradient/README.md).

A composite grid used to filter candidates before exact two-state scoring cut median warm seed selection from 2.71 to 2.11 ms compared with two SIMD screening passes. The 12 known-pocket human apo targets had the same score-prefix order under either implementation and the same pose recovery as rigid docking. [Early flexible generation](../build-flex-envelope/README.md) · [Measured side-chain component experiment](../build-flex-generation-review/README.md).

On 21 different human apo targets, the first P2Rank site and up to three sites at the same total search budget both recovered one top-one pose and three top-nine poses below 2 Å. Three sites improved reference-ligand box enclosure from 14 to 17 targets, and median cold docking time increased from 82.7 to 200.5 ms. Using the supplied reference center gave two first-pose hits and eight top-nine hits. [Predicted-site comparison](../build-apo-transfer/dock-transfer/predicted/results-heavy.json) · [Supplied-site diagnostic](../build-apo-transfer/dock-transfer/known/results-heavy.json).

At the supplied centers, the same 21 targets included 12 near-native hits among all refinements before final selection. Increasing refinement starts to 192 raised that count to 14, with two first-pose and eight top-nine hits in both arms. A third typed anchor and a local stability score also failed to improve first-pose recovery. [Search-depth benchmark](../build-apo-search-depth/README.md) · [Three-anchor search](../build-apo-third-anchor/README.md) · [Stability reranking](../build-apo-return/README.md).

A displacement gate that rolled back selected refinements fell from 26 to 23 correct first poses on 38 accession-disjoint human holo targets. Two correct apo poses lost their early first ranks while staying within 2 Å of the reference, when incorrect placements reached lower scores. [Rollback and trajectory study](../build-apo-pose-gate/README.md).

For an optional heavy rescoring stage, `fixed-dock-rank-cnn` ranks saved pose CIFs using one local GNINA model, with receptor and query inputs in mmCIF and CCD format. It recovered 40 first poses versus 34 on 59 reused supplied-site human cases. On six independent protein-predicted boxes both methods recovered two first poses. The bounded native/CNN blend used 71 instead of 531 neural evaluations and tied native accuracy. [CPU command, exact checks and transfer](../build-pose-bounded-cnn/README.md).

On Apple Silicon, `fixed-dock-rank-two-view --receptor PROTEIN.cif --chain A --ligand QUERY.cif --poses POSES.cif` ranks saved models by averaging the frozen GNINA pose logits in two views. The input ligand needs ideal coordinates in CCD mmCIF. The command returns 1-based model IDs and mean logits. With `--stream`, send one JSON object per request with `receptor`, `chain`, `ligand` and `poses` to reuse the model and current receptor. These logits order poses. Assay hit probabilities require a separate endpoint model and validation. [Pose recovery](../build-neural-pose-triage-next/README.md) · [Two-view numerical replay](../build-neural-pose-throughput-next/summary.json)

For accuracy-first known-pocket docking, run `benchmarks/dock_accuracy.py` with the local two-view ranker. It searches up to 64 distinct modes with a larger budget and reranks them using both the neural logits and native ordering. On the separate 15-complex human panel, first-pose hits increased from eight to 13 and physically valid first-pose hits from seven to 12. [Usage and benchmark results](README.md#accuracy-first-search-and-reranking)

The same command accepts `--vina PATH` to add AutoDock Vina candidates before reranking. On the separate human subpanel it recovered 14 of 15 first poses, all with passing physical checks. At protein-predicted apo sites the combined mode recovered four first poses, compared with two for reranked Fixed Dock and five for reranked Vina. [Combined search results and requirements](README.md#combining-fixed-dock-and-vina)

The optional `fixed-dock-rank-backbone --receptor PROTEIN.cif --ligand QUERY.cif --poses POSES.cif` command chooses among up to nine ranked native modes using directional ligand contacts to exposed main-chain amide and carbonyl atoms. Pass `--chain` for the chain used in the original docking. It prints one model number. First-pose recovery rose from 27 to 30 across 59 reused human targets and from 17 to 19 on a separate 47-complex inhibitor panel. Both paired intervals included zero and the gains concentrated in kinases. [Model details, controls and CLI replay](../build-apo-pose-tournament-next/README.md).

The optional `fixed-dock-screen-physical PROTEIN.cif CHAIN X Y Z LIBRARY.cif` command ranks prepared compounds by native and physical scores in the same batch. The physical score uses directional contacts and buried polar/nonpolar groups. It recovered five mTORC1 actives at the first-percent budget on the matched LIT-PCBA ATP-site panel, versus zero for native. Four came from one scaffold. Across four complete DUDE-Z panels the same score lost 21 hits at 5%. The local command now uses a reusable spatial index. Five complete-panel replays reproduced all score rows, with a 4.64× reduction in the rescoring subtotal. [Installed spatial scorer](../build-physical-spatial-next/README.md) · [Assay benchmarks and score controls](../build-receptor-conditioned-rescore-next/README.md).

The experimental `fixed-dock-polar-screen` command scores two-ended polar geometry at supplied receptor positions on the same prepared CCD batch and pose pool. The four-panel LIT-PCBA study tests both co-crystal-derived and protein-derived anchor locations. [Installed usage and full benchmark](../build-polar-geometry-transfer-next/README.md)

The staged screening prototype uses fixed calibration and score bounds to recover exactly the same ordered hybrid shortlist as full docking. It also supplies certified prefixes for adaptive one-per-family assay campaigns. [Staged worker, on-demand conformers and replay](../build-paid-geometry-routing-next/README.md)

The installed `fixed-dock-cascade` command runs exact shortlisting on a custom candidate TSV and supplied pocket. It accepts inline SMILES or prepared CCD, supports family caps and reuses saved calibration. [Usage, live speed and memory checks](../build-cascade-command-next/README.md)

`fixed-dock-rank-physical scores.tsv` is an optional ranking step for a complete table with one row per compound. It keeps the first 1% by mean native and physical ranks, then fills the larger shortlist by native energy. Use `--early-count` to set that initial budget. The six-assay LIT-PCBA replay added five first-percent hits and tied native at 5%. The six-target DUDE-Z replay added ten first-percent hits and lost one at 5%. A later independent test on four sampled human assays lost four early hits and found the same 44 actives at 5%. These are retrospective selections. [Ranking method and installed checks](../build-same-pose-screen-next/README.md) · [Full MAPK1 assay](../build-astra-mapk1-full/README.md) · [Independent screen](../build-astra-nested-screen-transfer-next/README.md).

`fixed-dock-screen-smiles PROTEIN.cif CHAIN X Y Z LIBRARY.smi --cache DIRECTORY` accepts SMILES and compound IDs directly and uses the exact ligand preparation cache across receptors. It emits the physical-score TSV for the same ranker. The shared-cache FEN1 and IDH1 test reduced 1,280 preparation requests to 768 new computations and returned byte-identical scores in about 19 seconds versus about 30 seconds. [Usage and cross-target verification](../build-cross-target-ligand-cache-next/README.md).

Use `fixed-dock-screen-smiles-resilient` with the same arguments to retain one output row per requested compound when a bad input interrupts the prepared library. The native companion `fixed-dock-screen-physical-resilient` writes missing scores for invalid named CCD records and continues with later records. Both ER grids reproduced all 1,527 previously valid scores and now return all 1,536 compound rows without an element prefilter. [Failure handling and installed checks](../build-resilient-physical-stream-next/README.md)

Add `--cache-scores` for repeated screens or overlapping shortlists of the same receptor and pocket. It reuses exact native and physical scores before geometry lookup and keeps outputs in the current request order. [Score cache and verification](../build-cross-target-ligand-cache-next/README.md)

The locally installed `fixed-dock-adaptive` command gives all prepared candidates a 12-start preview and resumes selected candidates to 32 or 96. It needs an unlabeled calibration batch for the same receptor and box. The eight-assay study retained 42 of 45 full-search leaders at the 1% cutoff, compared with 31 at matched CPU for uniform search. Both found five measured actives. The command emits scores and winning pose hashes. [CLI options and limits](../build-astra-ave-effort-next/package/README.md) · [Timing and enrichment benchmark](../build-astra-ave-effort-next/README.md)

The installed adaptive worker now frees transient conformer coordinates after placement. On 8,192 prepared MAPK1 ligands, this reduced peak native-worker memory from 253 to 149 MiB in the paired test and reproduced every output. The command accepts existing calibration files from the audited previous worker. [Memory benchmark and installed replay](../build-adaptive-memory-next/README.md)

The [nine-assay official LIT-PCBA report](../build-ave-vdr-transfer-next/README.md) now covers 180,041 validation compounds. It reports the sampled PKM2 and VDR publication comparisons alongside the earlier [seven-assay exact-chemistry comparison](../build-ave-aldh1-transfer-next/README.md). The [six-assay report](../build-ave-exact-validation-next/README.md) benchmarks a fast shortlist workflow for cases with measured ligand labels.

A directional chemical-support score used the geometry of attractive contacts to estimate resistance to translation and rotation. A fixed blend corrected zero of the 14 cases across the paired apo and holo cohorts where a correct pose was present below an incorrect leader. It lost one apo first-pose hit. [531-pose replay and isotropic control](../build-pose-chemical-stiffness/README.md).

Using the same ligand coordinates on the aligned holo receptor reversed five of twelve comparisons between the wrong apo leader and an archived near-native pose. Seven continued to favor the wrong leader. Five of those seven had no severe atom-pair overlap in either receptor. [Paired apo/holo interaction-grid diagnostic](../build-apo-grid-diagnostic/README.md).

An independent pose-pair diagnostic kept every heavy atom fixed and optimized hydrogens with MMFF94s. Its intramolecular energy favored the near-native pose in all five persistent clash-free ranking failures and four of five same-budget controls, with a tie on the fifth control. This comparison scored selected fixed geometries without fitting a docking score. [Ligand strain diagnostic](../build-apo-mmff-strain/README.md).

Across all nine poses on 38 separate human holo targets, a fixed native-weighted MMFF94s reranker recovered 23 first poses versus 26 under native ordering. All 342 force-field evaluations converged. [Full-pool transfer test](../build-holo-mmff-strain/README.md).

On 12 human targets with a verified second ligand-free apo structure, independently searching both states raised raw near-native pose coverage from 6 to 8 targets at twice the search budget. Both runs recovered one first pose and four top-nine poses. At equal search budget, the two-state split returned fewer near-native poses than searching the primary state alone with the same split. [Independent alternate-state search](../build-apo-alternate-search/README.md).

Transferring measured side-chain torsions onto the primary apo atom set controlled for missing atoms between deposits. With 96 starts split equally across states, the torsion state yielded a near-native candidate on six of 12 targets, versus seven when both halves searched the primary. The best fixed scoring rule recovered one first pose and four top-nine poses in both arms. [Isolated motion scoring](../build-apo-isolated-motion/README.md) · [Fixed-budget side-chain search](../build-apo-chi-search/README.md).

A receptor-hydration penalty used continuous spherical geometry to remove dependence on water-probe orientation. It moved one more near-native pose to first on 21 apo targets and lost one first-pose hit on 38 accession-disjoint holo targets. The apo study still fell short of the prespecified accuracy criterion. [Exact hydration geometry and pose results](../build-apo-polar-burial/continuous/README.md).

A separate paired-apo replay used water oxygens observed at matching sites in two ligand-free deposits. Four of 12 targets had qualifying waters. Water displacement penalties changed some top-nine lists and reproduced the native totals of one correct first pose and four top-nine hits. [Conserved-water comparison](../build-apo-water-replay/README.md).

## Search and score

The chemistry module derives atom types and rotatable bonds from elements, connectivity, and structural geometry. The search builds a diverse set of torsion conformers, adds eligible stereochemistry-preserving ring inversions, and uses chemically typed grid minima to propose placements. It screens complete ligand conformers and refines a limited number of distinct candidates with analytic gradients. Output preparation rotates eligible methyl hydrogens to relieve severe intraligand contacts while preserving the heavy-atom pose.

Native screening caches the deterministic orientation draws across ligands on each worker. Refinement skips the remaining nonnegative penalties or gradient assembly when an objective trial already exceeds its finite incumbent. [Orientation reuse and cutoff tests](../build-native-panel-kernel/RESULTS.md).

The Apple ARM64 build evaluates four starting orientations together. With four workers and warm receptor maps, this cut the full ESR1 48-start screen from 0.825 to 0.674 s and GBA1 from 2.243 to 1.789 s. Other builds and unsupported orientation schedules use the scalar scorer. [Starting-orientation benchmark](../build-native-screen-batches/RESULTS.md).

Refinement now samples grid gradients in groups of four when heavy atoms occupy a contiguous prefix. It keeps the original summation order and skips an internal-clash block only if every pair clears a conservative bound. With four workers and warm maps, the installed 96-start screen took 0.942 s versus 1.070 s on ESR1 and 2.401 s versus 2.806 s on GBA1. All scores, raw coordinates and 129 archived pose files matched. This refinement change reuses the existing grid cache identity. [Refinement benchmark](../build-refine-grid-batches/RESULTS.md) · [Installed replay](../build-refine-grid-batches/production.json).

The installed Apple ARM64 search now vectorizes paired-anchor selection and transposes coordinate batches in registers. At 48 starts on the ESR1 and GBA1 warm-grid panels, the command ran 6.2% and 6.6% faster. Score tables, guide pose files, old receptor-map caches and saved screening calibration checks passed. [Installed verification](../build-cold-native-production/README.md).

For prepared CCDs listed in a regular file, `--ligand-list` uses up to four reader threads and starts larger ligands earlier within each batch. Scores and errors follow source order. An invalid file can be reported after other regular files in its batch have already been read. Standard input and special files use synchronous reads. In the installed replay with 16 starts, four conformers, 16 orientations, 12 refinement steps and warm maps, 879 ESR1 ligands went from 0.111 to 0.081 s and 1,760 GBA1 ligands went from 0.250 to 0.182 s. The full 48- and 96-start trials improved by approximately 3–5%. All score tables matched. [Prepared-file benchmark and stream checks](../build-batch-stage-cost/RESULTS.md) · [Installed replay](../build-batch-stage-cost/production.json).

The default score combines steric overlap, dispersion, directional hydrogen bonds, approximate charge contacts, metal coordination, and internal ligand penalties. Its weights are hand set. Lower scores rank higher. The score is in arbitrary units and can favor ligands with more heavy atoms. Receptor preparation uses the first model, selects alternate locations by occupancy, and retains protein atoms and selected metal ions. Ligand ionization rules and ring coverage are approximate. The search runs inside the supplied or predicted box.

`--score-weights benchmarks/weights/casf-two-range.fdweights` selects an experimental fitted native model. It uses separate contact ranges, residue-aware polar and aromatic terms, a contact-density estimate for buried polar groups, and fitted ligand strain. Fixed Dock combines the receptor fields into one grid per ligand atom type and uses the resulting objective during placement, refinement and ranking. [Training, matched Vina comparisons and usage](README.md#fitted-native-scoring)

For a qualified ligand model, the `shortlist` command offers scaffold-diverse selection at a fixed capacity. It considers the highest-scoring twice-budget compounds, keeps the best per Murcko scaffold, then fills any remaining slots in score order. It retains original library indexes and predicted scores. [Screening commands and holdout results](README.md#local-screening-with-known-assay-compounds)

For a pocket with known ligand poses, `benchmarks/calibrate_pocket.py` fits coefficients to local pose decoys and optional matched compound decoys. Its evaluation redocks independently prepared ligand geometries and can reserve whole ligands for testing. The output weights drive the same native search. [Manifest and calibration command](README.md#fit-a-known-pocket)

For a full target campaign, `benchmarks/pocket_evidence.py` collects public structural and assay evidence. `benchmarks/pocket_campaign.py` inventories pocket conformations, fits and compares the states, and precomputes native maps for a frozen recipe. Its library command requires held-out pose and compound-ranking qualification. [Target campaign workflow](README.md#prepare-and-qualify-a-target)

See the [benchmark protocol](README.md), [measured checkpoint](checkpoint.md), and [downloaded data](datasets/README.md).
