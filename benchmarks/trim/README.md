# CPU docking benchmarks

[Results](COMPARISON.md) · [CSV](comparison.csv) · [Offline chart](https://github.com/slavanaprienko/docking/releases/download/v0.17.0/docking-0.17.0-cpu.html) · [Evidence](evidence/manifest.json)

We ran Trim 0.17 on the same 2,772 cases as the [independent CPU comparison](https://github.com/slavanaprienko/docking-benchmarks/tree/22d906913bda78f3acb4683bff71ac641838d981). The comparison uses five published settings across four other engines. We reused their individual predictions’ scores and elapsed times after checking the inputs, case identifiers, physical checks and evaluation protocol. A reader can verify the comparison without downloading structures or running any engine.

## What changes between modes?

Every case starts with the same receptor, starting conformer of the query ligand and numerical search box. The structure used to locate the pocket is available when preparing inputs for every program. How the program uses that information depends on its interface.

| Cases | How we defined the box | Information used during docking |
|---|---|---|
| 2,229 cross-docks with a reference ligand | Take the heavy-atom bounds of the co-crystallized ligand along each axis. Add 4 Å on each side, with a minimum width of 20 Å. | In box-only mode, all commands get the center and dimensions. Guided Trim gets the reference ligand, reproduces the box and uses the coordinates and elements of its heavy atoms. |
| 235 Astex apo cross-docks | Locate residues around the experimental query pose, match them to the apo structure and center a 24 Å cube on the matched site. | All commands use the same box. |
| 308 PoseBusters redocks | Center a 24 Å cube on the experimental query’s heavy-atom centroid. | All commands use the same box. |

The reference ligand is a different ligand from the one being docked. We remove it from the receptor before docking. For the 2,229 paired cases its bound pose defines the pocket independently of the experimental query pose. The other 543 cases use the experimental query pose to locate the site during setup. In every case the query enters docking as a separate starting conformer. The experimental query coordinates stay outside search and ranking.

Use the **box-only** rows to compare products that receive just the numerical box as their pocket input. Use the **reference** rows to see what Trim can do when you also have a co-crystal structure. Both Trim policies issue the same command on the 543 cases without a reference. We verify that their first poses agree. A [regression test](../../docking/refine/test_box.py) also checks that an explicit box and a box derived from a ligand produce byte-identical pose files on the bundled example, even if the reference chemistry changes.

[Input specification](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docs/protocol.md) · [External commands](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docking_benchmarks/cpu/launch.py) · [Training and model selection](../box/README.md)

## How we count a hit

Each engine can return up to nine poses. Only its first pose counts. On that pose we require both symmetry-aware heavy-atom RMSD ≤2 Å from the experimental pose in the aligned receptor frame and all [20 physical checks](evidence/manifest.json). We use PoseBusters 0.4.4 under the [pinned Linux environment](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/environments/README.md). There is no separate relaxation step. A failure at any stage counts as a miss. An identical predicted molecular block for the same case needs one physical evaluation, even when several commands returned it.

The original panels contain 2,094 cases. The expanded panels add 463 PoseX-CD, 178 Wierbowski and 37 Tide cross-docks. Every case has equal weight. Receptor groups can contribute more than one case. The [paired comparisons](COMPARISON.md#paired-comparisons) resample these groups within each benchmark. Model development used results on these panels. A different distribution of targets can change the ordering.

## How we measure time

We launch a fresh process for each case and setting, pin it to one logical CPU and request one thread. The clock starts before process creation and stops on exit. It includes model loading, preparation inside the program, docking and writing the output. It excludes file conversion outside the program and subsequent evaluation. A timed-out process counts against the clock at the 300-second limit. Six cases failed preparation for at least one external command before launch. Time comparisons therefore use the same 2,766 cases for every setting.

On the Trim worker, we held the CPU fixed for all settings within a case and varied their order by a deterministic hash of the case and setting. The external programs ran separately. The [run record](evidence/run.json) identifies the processor, logical CPUs, package versions, native binaries, trained models and input digests. The [external records](evidence/controls.csv.gz) retain the original timings. Treat the reported times as measurements on these hosts, especially for close comparisons.

## Verify the tables

From the Docking repository root, use Python 3.11 or later. These commands need only the standard library.

```sh
python3 -m benchmarks.trim --check
python3 -m benchmarks.trim --check --html build-results.html
python3 -m unittest discover -s benchmarks/trim -t .
./bin/docking profiles --panel occupied
./bin/docking profiles --frontier --box-only
./bin/docking profiles --all --panel posex-added
```

The verifier matches each scored pose to the molecular digest from its timed process, checks the shared inputs and recomputes the CSV, figure, report and README results. To verify every external record against its original source, use a checkout at the recorded revision.

```sh
git clone https://github.com/slavanaprienko/docking-benchmarks.git ../docking-benchmarks
git -C ../docking-benchmarks checkout --detach 22d906913bda78f3acb4683bff71ac641838d981
python3 -m benchmarks.trim --check --baselines ../docking-benchmarks
```

The files in [evidence](evidence/) contain measurements and digests. They omit the input structures, experimental poses and predicted coordinates. A fresh run is required to evaluate the coordinates again.

## Repeat the Trim runs

Use Linux x86-64 and the [released CPU binaries](../../docs/installation.md) to match this run. Start from the [independent preparation instructions](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/docs/suite.md). Follow each dataset’s terms. Astex requires the two CCDC archives. Prepare the benchmark on a machine separate from the prediction worker.

```bash
B="$(cd ../docking-benchmarks && pwd)"
R="$PWD/build/repeat"
mkdir -p "$R"
(cd "$B" && bash benchmark.sh prepare all)
cp -R "$B/work/inputs" "$R/inputs"
python -m benchmarks.pareto.stage "$B" "$R/references"
```

Transfer `inputs/` and `references/` to the prediction worker. Keep the source archives and answers on the scoring machine. Activate the [Trim CPU environment](../../docs/installation.md#install-the-python-tools) in a clean copy of this release. Run from the repository root and set `R` to the local copy of the working directory. The command below reads the measured settings from the published run record. We used 16 concurrent single-threaded workers. Set `workers` to the number of logical CPUs available for the comparison.

```bash
R="$PWD/build/repeat"
workers=16
settings=($(python -c 'import json; print(*json.load(open("benchmarks/trim/evidence/run.json"))["arms"])'))
trials=()
for key in "${settings[@]}"; do
  trials+=(--trial "$key=$key=$PWD")
done
python -m benchmarks.box.clock "$R/inputs" "$R/timed" \
  --references "$R/references" --modes 9 --workers "$workers" --timeout 300 "${trials[@]}"
python -m benchmarks.trim.collect --output "$R/evidence" --run "$R/timed" \
  --first-poses "$R/first" --settings "${settings[@]}"
```

Copy `first/` and `evidence/` back to the scoring machine. The first directory contains the molecular blocks extracted from the timed SDF files with checksums for both versions. The second holds the run description and clocks. Keep the full predictions in `timed/` if you need to inspect lower ranks. Use the benchmark project’s scoring environment for the next command. Splitting two expensive cases across workers changes the schedule only.

```bash
B="$(cd ../docking-benchmarks && pwd)"
R="$PWD/build/repeat"
SCORE="$B/build/tools/evaluator/bin/python"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$SCORE" -m benchmarks.box.judge "$B" "$R/inputs" "$R/evidence/verified.csv.gz" \
  "$R"/first/* --workers 16 --ranks 1 \
  --split-case wierbowski-added/w1975 --split-case posebusters/8F4J_PHO
python3 -m benchmarks.trim.collect --output "$R/evidence" --controls "$B"
python3 -m benchmarks.trim.collect --output "$R/evidence" --seal
python3 -m benchmarks.trim --evidence "$R/evidence" --output "$R/results" --html "$R/viewer.html"
```

A new run has its own clocks and can return different poses. Compare the case records before interpreting small changes. The published results stay in this directory.
