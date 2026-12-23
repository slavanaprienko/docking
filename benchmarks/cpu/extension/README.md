# Expanded CPU cross-docking benchmarks

This expansion adds 678 cases to the five original CPU benchmark cohorts. Existing results for the same engine versions and search settings can be reused. New cases use the original known-pocket protocol with independently prepared query conformers and the pinned reference-alignment and physical-validity checks.

| Dataset | Original | Added | Expanded | Source |
|---|---:|---:|---:|---|
| PoseX-CD human | 463 | 162 | 625 | [PoseX](https://huggingface.co/datasets/CataAI/PoseX) |
| PoseX-CD nonhuman | 0 | 301 | 301 | [PoseX](https://huggingface.co/datasets/CataAI/PoseX) |
| Wierbowski | 178 | 178 | 356 | [Published GNINA cross-docking pairs](https://github.com/gnina/models/blob/master/data/Gnina1.0/ds_cd_input_pairs.txt) |
| Tide 2026 | 33 | 37 | 70 | [Tide protocol](../../tide/PROTOCOL.md), RCSB and PDBe |
| Astex Non-native | 1,112 | 0 | 1,112 | [Original cohort](../README.md#astex-non-native) |
| PoseBusters v2 | 308 | 0 | 308 | [Original cohort](../README.md#posebusters-v2-tide-and-posex) |
| **Total** | **2,094** | **678** | **2,772** | |

The additional PoseX cases are reported by source organism. The broader evaluation includes 926 human and nonhuman PoseX cross-docks. Group-level accuracy is available in the [leaderboard](../../leaderboard/README.md). Receptor group counts and cohort sizes are recorded in the [registry](../../leaderboard/COHORTS.md).

## Frozen selection

**PoseX.** The full published cross-docking set contains 1,312 cases. The expansion screened source taxonomy and shared protein accession, ligand independence, prior protocol exclusions and exact PDB endpoint overlap with the original benchmarks and training corpora. Of 504 metadata-qualified cases, 463 qualified for the prepared roster. The original 463-case human cohort retains its own results. [Candidates](posex/candidates.json) · [Metadata selection ledger](posex/registration-ledger.json) · [Preparation ledger](posex/ledger.json) · [Frozen roster](posex/roster.csv).

**Wierbowski.** From the published 7,970 aligned cross-docks, conservative exact-PDB exclusions left 2,708 eligible additional pairs in 84 pockets. Deterministic pocket interleaving favors new query and receptor structures. The preparation screens out identical ligand graphs and disconnected graphs before accepting the final roster. One included query failed conformer generation and counts as a miss for every engine. [Selection and source hashes](wierbowski/selection.json) · [Ordered candidates](wierbowski/candidates.csv) · [Preparation ledger](wierbowski/ledger.csv) · [Frozen roster](wierbowski/roster.csv).

**Tide.** New human X-ray structures released in 2026 were screened against an earlier independent receptor with a different ligand. The metadata filter uses resolution ≤2.5 Å, R-free 0.05–0.30, ligand RSCC ≥0.80, average occupancy ≥0.90, completeness ≥0.95, a connected organic ligand and matching protein accession. At most eight candidates per accession and three per scaffold enter structural qualification. The final 37 cases passed the original local protein alignment and pocket separation constraints. [Metadata summary](tide/summary.json) · [Candidates](tide/candidate-roster.json) · [Structural ledger](tide/ledger.json) · [Frozen roster](tide/roster.csv).

These criteria precede docking. The rosters and input SHA-256 manifests are committed here. Experimental query coordinates and structural reference files reside in the evaluation tree, separately from the inference inputs.

## Prepare the inputs

Use Linux with RDKit, Gemmi and SciPy. Wierbowski preparation consumes the pinned published aligned archive. Copy its selection files to a working directory before preparation.

```sh
mkdir -p build/expanded/wierbowski
cp benchmarks/cpu/extension/wierbowski/{selection.json,candidates.csv} build/expanded/wierbowski/
python -m benchmarks.cpu.extension.wierbowski prepare \
  --archive crossdocked_ds_data.tar.gz --output build/expanded/wierbowski
```

Prepare PoseX from its published processed and source mmCIF ZIP archives.

```sh
python -m benchmarks.independent.prepare_expansion \
  --candidates benchmarks/cpu/extension/posex/candidates.json \
  --processed posex_set.zip --raw posex_cif.zip \
  --output build/expanded/posex --count 463
```

Tide uses the frozen candidate metadata and fetches the specified RCSB structures and CCD definitions.

```sh
python -m benchmarks.tide.prepare_expansion \
  --roster benchmarks/cpu/extension/tide/candidate-roster.json \
  --data build/tide-raw --output build/expanded/tide \
  --answers build/tide-answers --fetch
```

Run the three preparation steps on an evaluation host. Send only `inputs/` and `roster.csv` to each inference worker. For Wierbowski, keep the generated `answers/` tree and archive on the evaluator. Compare the prepared roster and file hashes against the committed manifests.

## Measure the engines

The [bootstrap script](bootstrap.sh) installs the pinned stable Trim release and CPU comparators on Linux x86-64. Set the number of build jobs to suit the machine.

```sh
bash benchmarks/cpu/extension/bootstrap.sh /opt/docking-bench 8
```

Run all six engines on the same worker per case, one pinned logical CPU per invocation. The runner rotates engine order and records exit status, runtime, input hashes, software versions and CPU identity. It shares the original seed, exhaustiveness, nine-pose limit and 300-second timeout. It preserves the earlier Meeko receptor preparation for PoseX and Open Babel receptor preparation for Wierbowski and Tide.

```sh
/opt/docking-bench/python/bin/python -m benchmarks.cpu.extension.run \
  /path/to/inference/posex --output /path/to/runs/posex \
  --tools /opt/docking-bench/tools --release /opt/docking-bench/release \
  --obabel /opt/docking-bench/tools/obabel --workers 8 --preparation posex
```

Use `--preparation standard` for Wierbowski and Tide. The native runner accepts `--shards` and `--shard-index` for disjoint case subsets. The source input roster remains fixed.

## Verify and report

Evaluate Wierbowski and Tide with the isolated pinned PoseBusters 0.4.4 and RDKit 2024.09.1 environment. Use [the PoseX expansion scorer](../../independent/score_expansion.py) for the official alignment and the same 20 physical flags. The evaluator exports one standardized outcome row for every case and engine, including preparation and execution failures. [Scoring implementation](evaluate.py).

Copy the completed `outcomes.csv` files to the appropriate cohort directories here and regenerate the tables.

```sh
python -m benchmarks.leaderboard
python -m benchmarks.leaderboard --check
```

Wall times are reported by study and CPU hardware. Accuracy uses the same physical endpoint throughout, and pose generation excludes observed query crystal coordinates.
