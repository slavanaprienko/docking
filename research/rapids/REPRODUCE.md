# Reproduce Jade

The [Headwaters 1.0.0 protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/headwaters.md) defines the data handoffs and the judge. Use the release at commit `0269e26500761a8e5057b8cf3cddfdf4036a3ce3`. Obtain the molecular data separately under the source terms. Keep answer keys and benchmark rosters off the development and inference machines.

## Check the published arithmetic

From the docking checkout, run `python3 -B -m research.rapids.verify` with NumPy installed. This recounts the paired outcomes by protein group, checks the intervals, links the trial records to the selected method and checks the code and weight digests. It needs neither molecular files nor the validation key. Use `--folds research/rapids/evidence/folds.json` to check just the training results.

## Fit from training inputs

Use a fresh Ubuntu 24.04 x86-64 machine with Python 3.12 and its development headers, a C++17 compiler, `uv`, and micromamba. The experiments used GCC 13.3, 16 vCPUs and 32 GB RAM. Allow 56 GB of scratch space for all four search pools. The two pools used in the final fit take less space.

Export training code from this repository on the source host. The archive contains the [selected settings](evidence/selection.json), training programs and search source. It contains no fitted weights or validation outcomes.

```sh
bash research/rapids/export-training.sh fd167d9 training.tar
```

On the benchmark host, export the scorer used to measure distances and run the physical checks on training poses.

```sh
git archive -o scorer.tar headwaters-v1.0.0 \
    docking_benchmarks/__init__.py docking_benchmarks/poses.py \
    docking_benchmarks/protocol.py docking_benchmarks/cpu/__init__.py \
    docking_benchmarks/cpu/pdbqt.py environments/scoring-linux-64.txt
```

Put only `training.zip`, `folds.csv`, `reader.py`, `targets.py` and `allowlist.json` in the training host’s `/work/kit` directory. Copy both archives to `/work`. Run these commands on that machine.

```sh
mkdir /work/code /work/diagnostics
tar -xf /work/training.tar -C /work/code
tar -xf /work/scorer.tar -C /work/diagnostics
cd /work/code
uv venv --python /usr/bin/python3 /opt/model
export PATH=/opt/model/bin:$PATH
uv pip install --python /opt/model/bin/python --only-binary=:all: \
    --require-hashes -r research/rapids/train-linux.lock
export SCORER_SOURCE=/work/diagnostics SCORER_PYTHON=/opt/score/bin/python
micromamba create -y -p /opt/score --file "$SCORER_SOURCE/environments/scoring-linux-64.txt"
export KIT=/work/kit WORK=/work/train
WORKERS=12 bash research/rapids/study.sh sample "$KIT" "$WORK"
WORKERS=5 bash research/rapids/study.sh fit "$KIT" "$WORK"
sha256sum "$WORK/refit/jade.json"
```

The fitter authenticates the kit and checks the ordered coordinate hashes of the untrained searches. A different search terminates the fit. Compare the new weights to [the recorded fit](evidence/training.json). Pass `--model /work/train/refit/jade.json` to `bin/jade` in a full inference checkout to use a rebuild. Changes in architecture, compiler or numerical libraries can affect exact reproducibility.

## Recreate the development comparisons

These optional stages start from `sample`. Each writes new directories. `scores` learns from the supplied fitting rows of each fold and applies the corresponding weights to its check rows. No stage reads the all-training fit. `physical` applies the full endpoint to the selected predictions and controls.

```sh
export WORKERS=6
for stage in more scores parity physical bounds alternatives
do
    bash research/rapids/study.sh "$stage" "$KIT" "$WORK"
done
```

- `more` adds the second seed and the larger search. `alternatives` produces the exploratory geometry and steric tables. Some rows repeat a control. Their simplified screens do not establish physical validity.
- `parity` checks the deployment decision on the stored search results of all 4,469 cases. It also regenerates searches and measurements for every 61st case.
- `physical` reuses a result for a hydrogen correction only after confirming exact equality of the full coordinate arrays for that case. The uncorrected parent is always evaluated first.
- `bounds` deliberately looks up the training target to measure whether any useful candidates were generated. Its output cannot be submitted as a folded prediction.

For the ranking-only and force-only controls, use the [original training procedure](../tributary/REPRODUCE.md#1-rebuild-from-training-data). The [comparison program](compare.py) requires the archived control receipts, the complete per-case results and the matching prediction manifests. Rebuilt logs include timing and machine details, so entire manifests can differ across machines. The [aggregate counts](evidence/folds.json) are sufficient to check every reported paired improvement. Each bit in a group’s frequency table follows the method order in `counts.columns` after `cases`.

The discarded `fixed_hydrogens` control used the version of `docking/rapids/wick.py` from commit `2daca6b` on the single-search predictions. The optional stages above reproduce the replacement calculation. To inspect the earlier result, use a separate checkout of that version for the hydrogen step. It is absent from the packaged engine.

## Reconstruct the inference archive

From the docking checkout, reconstruct the committed artifact. Git must have the recorded revision. The archive includes the two search settings, the entire fitted model, the single-command launcher and the environment lock.

```sh
revision=$(python3 -c 'import json; print(json.load(open("research/rapids/evidence/freeze.json"))["commit"])')
python3 -BS -m research.rapids.validation.freeze frozen --revision "$revision"
cmp frozen/freeze.json research/rapids/evidence/freeze.json
sha256sum frozen/jade.tar
```

## Measure validation

Start a fresh Ubuntu 24.04 x86-64 worker with the system compiler, Python 3.12 and development headers, `uv` and Landlock ABI 3 or newer. Transfer only `jade.tar` and the three kit files `reader.py`, `worker.py` and `validation.zip`. Check the archive digest before extraction. The three kit files go in `/work/inputs`. The worker may read the inputs and has no answer key. The docking subprocess can see only its own case, the frozen runtime and system dependencies. The launcher denies network sockets and checks the isolation before the first invocation.

```sh
mkdir /work/frozen
tar -xf jade.tar -C /work/frozen
cd /work/frozen
chmod 0555 /work/inputs
chmod 0444 /work/inputs/*
bash research/rapids/validation/setup.sh
setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs \
    env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 -B \
    -m research.rapids.validation.runner
```

Transfer the complete `/work/results/jade` directory to the custodian. Seal it before giving the submission and key to the judge. The judge uses the pinned benchmark repository and its scoring environment.

```sh
cd "$HEADWATERS"
P=/work/inputs/validation.zip
O=/work/results/jade
bash headwaters.sh seal "$P" "$O/predictions" "$O/seal.json"
WORKERS=8 HW_PREFIX=/opt bash headwaters.sh score "$P" /work/validation-key.zip \
    "$O/predictions" "$O/seal.json" "$O/scores"
```

The judge’s `result.json` stands alone. To reproduce the paired validation report, put the three original [Tributary submissions](../tributary/REPRODUCE.md) and their judge outputs beside `jade`. From the docking checkout on the custodian host, run

```sh
PYTHONPATH="$HEADWATERS" python3 -BS -m research.rapids.validation.report \
    /work/results research/rapids/evidence/freeze.json > jade-validation.json
```

The comparison checks each baseline against its original receipt. It verifies all 607 logged outcomes and checks the score for every case against the official summary. Keep per-case data private. Reproduction generates new timestamps, runtimes and digests for these records. These instructions issue no release test inputs.
