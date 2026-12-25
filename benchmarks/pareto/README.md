# Archived CPU measurements for Trim 0.16

For the current release, see [Trim CPU results](../trim/COMPARISON.md) and the [reproduction guide](../trim/README.md).

[CPU engines on one host](COMPARISON.md) · [Linux download](LINUX.md) · [Scoring on two platforms](REPLAY.md) · [Download CSV](comparison.csv) · [Single calls and libraries](PROFILES.md) · [What each component changes](COMPONENTS.md)

All workflows start with the same receptor, independently prepared query and pocket source for each case. When the receptor was crystallized with a different ligand, that reference ligand is available to every workflow. All five external configurations use its bounding box. Trim can also use its coordinates and elements. Box controls measure the effect of that choice while keeping the bounds fixed.

The primary endpoint is a **physically valid first pose**. The first record must have a symmetry-aware heavy-atom RMSD of at most 2 Å and pass all 20 PoseBusters 0.4.4 checks. No separate relaxation follows the engine’s own processing. Every registered case stays in the denominator, including preparation failures, timeouts and unreadable outputs.

## Read or verify the tables

For a quick comparison, run `./bin/docking profiles` or `./bin/docking profiles --all`. The [profile selector](../../docs/command-reference.md#compare-cpu-profiles) also shows the observed frontier of the 24 Trim settings. Pass `--panel` to use the same subset for both accuracy and time. For example, `./bin/docking profiles --panel occupied --frontier` restricts the calculation to the 2,229 cross-docks with an independent pocket marker.

Python 3.11 or later suffices for the published numbers. Run these commands at the root of the Docking checkout.

```sh
python3 -m benchmarks.pareto --table nine
python3 -m benchmarks.pareto --table nine --panel posex
python3 -m benchmarks.pareto --table nine --panel all
python3 -m benchmarks.pareto --table nine --panel flexible
python3 -m benchmarks.pareto --table nine --panel unique
python3 -m benchmarks.pareto --table one
python3 -m benchmarks.pareto --table batch
python3 -m benchmarks.pareto --table warm
python3 -m benchmarks.pareto --table summary
python3 -m benchmarks.pareto --check
```

The first five commands print all 35 rows from the bundled CSV. The `summary` command reproduces the two CPU tables in the main README. The local check compares both tables and the [frontier chart](frontier.svg) with the CSV and verifies Trim’s recovery counts against the per-case records. To recompute these rows from individual calls, clone the [independent benchmark project](https://github.com/slavanaprienko/docking-benchmarks) beside this one. The reader checks the registered input hashes, CPU assignments, method order and endpoint before joining the two sources.

```sh
git clone https://github.com/slavanaprienko/docking-benchmarks.git ../docking-benchmarks
git -C ../docking-benchmarks checkout --detach 22d906913bda78f3acb4683bff71ac641838d981
python3 -m benchmarks.pareto --table nine --baselines ../docking-benchmarks
python3 -m benchmarks.pareto --check --baselines ../docking-benchmarks
```

The `flexible` and `less-flexible` views split the 2,229 marked cases by the query’s RDKit rotatable bond count before generation. Four bonds is the cutoff for trying Weft. If generation times out, the query stays in its original group. No score enters this split.

Use `--panel all` to include both companion studies, for 3,612 cases in total. Choose `all-cross` for the 2,952 cross-docks or `all-redocking` for the 660 redocks. Two sensitivity checks, `unique` and `all-unique`, apply the [independent counting rule](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/datasets/metadata/README.md) to the main panels and to all ten panels. The rule sets aside eight cases with retired entries and five repeated inputs. The 16 alternate Astex markers stay separate in every view.

### Inspect an individual case

The [case list](nine/cases.csv) gives the IDs and source panels. The first command shows all 30 local configurations ordered by runtime. The second checks the pinned independent results and adds the other five rows. The third repeats an Astex case with its alternative marker.

```sh
python3 -m benchmarks.pareto.case 5SAK_ZRY
python3 -m benchmarks.pareto.case 5SAK_ZRY --baselines ../docking-benchmarks
python3 -m benchmarks.pareto.case 1OYT_2CN0 --alternate-site
```

The table reports first-pose RMSD, individual failed checks and any execution or evaluation error. A missed launch has no time and still counts as a miss. To inspect the original input bounds and comparator commands, run `python3 -m docking_benchmarks.case 5SAK_ZRY` in the independent checkout.

### Explore the table offline

Run `python3 -m benchmarks.pareto.view build/cpu.html` and open the file in a browser. It reads the published [CSV](comparison.csv) at build time. Use the dataset selector for individual panels, click a column to sort, or select **Frontier only** to find the speed–accuracy tradeoffs. Select **Trim 0.16 settings only** to see the same 24 choices as the command-line selector. Click a point or focus a table row to see the corresponding command flags. The report works offline. Generating it requires only Python 3.11 or later.

The nine-output study crosses all four profiles with the six native search budgets. Five box-only controls keep the bounds and ignore the marker after setting the box. Trim 0.15 and the five independent configurations bring the comparison to 35 rows. The other studies measure selected settings.

### Which times to use

| Question | Table | What the clock covers |
|---|---|---|
| How does Trim compare with other products? | `nine` | A new process per case, nine poses requested from every engine. One pinned CPU per case on the same EPYC 9575F machine |
| How long does one Trim prediction take? | `one` | A new process per query, one pose requested, on an EPYC 7713 |
| What does reusing a receptor save? | `batch` | One complete call per group of queries with the same receptor, box and marker. Divide total time by 935 ligands |
| Where does Trim spend time? | `warm` | A Python process already running, with stage timers and the earlier scoring libraries |

The first three clocks include startup, preparation inside the command and output. P95 is the nearest-rank 95th percentile, as in the independent comparison. The benchmark’s own conversions and scoring run outside all four clocks. Library timing measures pose production. The datasets contain no activity labels for measuring enrichment.

### Linux binaries

The main table and profile selector use source builds compiled for the host processor with CMake `Release` and `DOCKING_NATIVE=ON`. The [Linux check](LINUX.md) repeats four settings with the x86-64 binaries from the release, built with `DOCKING_NATIVE=OFF`. The comparison uses `--profile scout --search-budget sixteenth` for Scout and the shipping defaults for Sprint, Cruise and Deep. The binary hashes in the [Linux manifest](linux/manifest.json) identify the archive exporter and refinement library. We keep these runs separate from the 35 configurations used for the main comparison. To measure how much the predictions moved, the exporter compares the two first poses with PoseBusters 0.4.4 `robust_rmsd` and RDKit 2024.09.1 in the same receptor frame. It uses heavy atoms, accounts for symmetry and leaves alignment off. The experimental ligand plays no part in this comparison.

### What the verifier checks

The [numerical records for the 7713](results/) and [records for the 9575F](nine/) contain one row per case and configuration. See the `flags` array in each manifest for the order of the physical checks. A `1` means pass, `0` means fail and `-` means unavailable. Only twenty passes can qualify. The reader recalculates both endpoints from the stored RMSD and checks. Repeating molecular evaluation requires the source archives and pinned chemistry environment.

Each `pose` field is a SHA-256 digest of the first molecular block with the title normalized and the score fields excluded. One identical block within one case needs one evaluation. The exporter verifies all files against the command receipts before creating the public records. It checks the first record against the complete list in the nine-output study. Scores of alternative rankers are computed after the timing interval.

One PoseX-SD query, `7QD0_ECH`, produced an empty candidate set in six configurations using the 1/16 budget. All six attempts count as failures. The Linux package reproduced this failure with Scout at the same 1/16 budget. All four shipping defaults returned a pose for that query in the main run. The release adds a specific diagnostic, more detailed profile help and additional software and preparation metadata in `run.json`. The search, ranking and exit status are unchanged.

The four defaults come from the 24 settings measured on the primary panel. They lie on its observed time–accuracy frontier. The 1/8 Scout budget recovered 117 more valid first poses than 1/16 for 0.11 extra seconds per command. The earlier library, Linux build and single-pose checks keep their original budgets. Every measurement used an explicit budget.

The codes `s`, `q`, `n` and `w` identify Sprint, Scout, Cruise and Deep. The number is a divisor of the full native search budget. For example, `n16` runs Cruise with `--search-budget sixteenth`. The `-box` suffix disables further use of the marker. `v015` invokes the separate 0.15.0 checkout. The warm tables also replay alternative choices on the same archive or shortlist. These choices have no standalone runtime.

## Repeat the measurements

The comparison checks the lane assignments, common input hashes and marker inventories against the measurement records. The 504 extra benchmark markers come from two Astex source archives. The companion preparation command regenerates their sorted `sha256.json` manifest and checks the box for every marker. The expected manifest digest is in [nine_audit.py](nine_audit.py).

The primary roster has 2,772 cases. The reverse Astex panel adds 488 cross-docks. The separate PoseX-SD panel adds 352 redocks. The 16 alternative Astex markers change the box for 16 existing cases and do not increase the case count. Run the independent project’s [preparation procedure](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docs/suite.md), including `prepare all` and `prepare astex-sites`. The two Astex source archives require access from CCDC. Follow the terms for each source.

Use [the CPU installation](../../docs/installation.md) for Trim. To repeat the old release control, build `v0.15.0` in its own checkout and install its own `benchmarks/requirements-cpu.txt`. Both need `docking-pose-archive` and `docking-rigid`. The default published CLI uses the lightweight environment. The [first in-process study](https://github.com/slavanaprienko/docking/tree/9e2ab20cdeb567e3f2b6d196ccd2b8bc833cfdfe) needs its own checkout and its original requirements, including CPU PyTorch 2.16.0. The [fresh-process study](https://github.com/slavanaprienko/docking/tree/3bc91b3a52c9dca87a05e852fb5a17b678a68730) and [nine-output runner](https://github.com/slavanaprienko/docking/tree/a5fb20e72230f464d471989f53424a4131e10120) record the source versions measured here.

### Stage the permitted information

In the setup below `B` is the pinned benchmark checkout, `R` is a new working directory and `OLD` and `WARM` point to the two earlier builds. Use a local copy of the input bundle for inference. The experimental query structures and source archives stay on the preparation and evaluation side. The processor assignment file contains only a panel name, case ID and CPU number.

```bash
B="$(cd ../docking-benchmarks && pwd)"
R="$PWD/build/measure"
OLD="$(cd ../docking-015 && pwd)"
WARM="$(cd ../docking-warm && pwd)"
mkdir -p "$R"
cp -R "$B/work/inputs" "$R/inputs"
python -m benchmarks.pareto.stage "$B" "$R/markers"
python -m benchmarks.pareto.companion "$B" "$B/sources" "$R/inputs" "$R/extra-markers"
python -m benchmarks.pareto.nine lanes --published "$B" "$R/lanes.csv"
```

### Run the predictions

The timed worker needs the prepared inputs, markers, processor assignments, software and model weights. The benchmark path on that worker needs only the independent runner bundle. Its `timed_command` function enforces the same 300-second limit and records the wall time for all 35 configurations. The published nine-output run took its CPU assignments directly from the external runner’s execution records. To reproduce them on another machine, add `--remap 4` for four available Linux CPUs. Omitting `--remap` requires the original logical CPU numbers. A quick installation test can use `--sample 4 --treatments s32 n4 w1` and a separate output directory.

```bash
legacy=(--legacy-root "$OLD" --legacy-python "$OLD/build/.venv/bin/python")
python -m benchmarks.pareto.nine time "$R/inputs" "$R/markers" "$R/extra-markers" \
  "$R/lanes.csv" "$R/timed" --benchmark "$B" "${legacy[@]}"
```

For the Linux package comparison, unpack the full x86-64 release in another directory, set `PACKAGE` to its absolute path and use the same Python environment. Keep the paths above absolute. This second run uses the same processor assignments and inputs.

```bash
(
  cd "$PACKAGE"
  python -m benchmarks.pareto.nine time "$R/inputs" "$R/markers" "$R/extra-markers" \
    "$R/lanes.csv" "$R/linux" --benchmark "$B" --treatments s32 q16 n4 w1
)
```

Run the three 7713 studies separately. Their timings do not overlap. Keep the same CPU assignment for all calls within a case. The scheduler shuffles configurations deterministically from the panel name, case ID and configuration code.

```bash
(
  cd "$WARM"
  build/.venv/bin/python -m benchmarks.pareto.run "$R/inputs" "$R/markers" "$R/warm" \
    --workers 16 --shadow w1 --treatments q32 q16 q4 n16 n4 w4 w1 q16-box w1-box n1
)
python -m benchmarks.pareto.run "$R/inputs" "$R/markers" "$R/cold" --cold \
  "${legacy[@]}" --workers 16 --treatments s32 s32-box s16 n32 q16 q16-box n16 n16-box n4 n4-box n1 w4 w1 w1-box v015
python -m benchmarks.pareto.library "$R/inputs" "$R/markers" "$R/batch" \
  --workers 16 --treatments s32 s16 n32 q16 n16 n4 n1 w4 w1
python -m benchmarks.pareto.consensus "$R/cold" "$R/consensus.csv"
```

### Verify the first poses

After prediction, transfer the finished results to the scoring environment. Use the independent project’s pinned evaluator for `SCORE`. The same alignment, corrected SDF reader, cutoff and physical checks apply across engines.

We also ran the [aromatic bond check](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/results/GEOMETRY.md) on the same four settings as the Linux check. The [script](symmetry.py) checks that recalculating the original RMSD on each saved first pose agrees with the recorded value within 10⁻⁸ Å. It then changes aromatic bond perception for the RMSD calculation. Both recovery counts use the original physical checks. This analysis has no effect on pose selection or the primary score.

```bash
SCORE="$B/build/tools/evaluator/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$SCORE" -m benchmarks.pareto.score "$B" "$R/inputs" "$R/timed" "$R/nine-scores" \
  --reference "$R/linux" --workers 16 --panels astex posex posebusters wierbowski tide posex-added \
  wierbowski-added tide-added astex-reverse redocking astex-sites
"$SCORE" -m benchmarks.pareto.symmetry "$B" "$R/inputs" "$R/timed" "$R/symmetry.csv.gz" --workers 6
"$SCORE" -m benchmarks.pareto.score "$B" "$R/inputs" "$R/cold" "$R/scored" \
  --reference "$R/warm" --library "$R/batch" --workers 16
```

The [macOS replay](REPLAY.md) checks the RMSDs for all 30 Trim configurations against the original Linux evaluation. It uses the same saved first poses. In the scoring environment on Apple Silicon, with the same package versions, run the following from the source directory.

```bash
"$SCORE" -m benchmarks.pareto.symmetry "$B" "$R/inputs" "$R/timed" "$R/replay.csv.gz" \
  --all-settings --workers 2
```

The strict evidence exporters check the published hardware, full rosters and CPU assignments. For an independent rerun on another machine, read the new score CSVs directly. Use the full deployment settings only to audit these specific runs.

```bash
python -m benchmarks.pareto.export "$B" "$R" --output "$R/exported"
"$SCORE" -m benchmarks.pareto.nine_audit "$B" "$R/timed" "$R/nine-scores" --linux "$R/linux" \
  --symmetry "$R/symmetry.csv.gz" --output "$R/verified/nine"
```
