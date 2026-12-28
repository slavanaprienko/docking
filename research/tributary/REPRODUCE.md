# Reproduce the CPU study

Use [Headwaters 1.0.0](https://github.com/slavanaprienko/docking-benchmarks/tree/headwaters-v1.0.0), commit `0269e26500761a8e5057b8cf3cddfdf4036a3ce3`. Its [handoff instructions](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/headwaters.md) describe how to prepare and verify the development kit. Keep the source data, public rosters, answer keys, and historical engines off the training and inference machines.

The repository contains the model, code, and aggregate evidence. Obtain the molecular data separately under the source terms. A data custodian should handle the keys. No step here issues a test packet.

## 1. Rebuild from training data

On the source host, export a clean training tree. This revision records the software used for the two full fits. The command intentionally omits the fitted models.

```sh
git archive -o training-code.tar d26eb4b \
    bin/docking docking/__init__.py docking/cli.py docking/tributary research/tributary \
    tests/test_tributary.py tests/test_tributary_fit.py
```

Give the training machine that archive and a directory with exactly `training.zip`, `reader.py`, `targets.py`, `folds.csv`, and `allowlist.json`. In the example, the directory is `/work/kit`. Use Linux x86-64, Python 3.12 with development headers, a C++17 compiler, and a fresh environment. The study used Ubuntu 24.04, GCC 13.3, 16 vCPUs, and 32 GB RAM. Leave at least 10 GB of scratch space. The commands assume `uv` is on PATH.

```sh
mkdir -p /work/code
tar -xf training-code.tar -C /work/code
cd /work/code
uv venv --python /usr/bin/python3 /opt/model
export PATH=/opt/model/bin:$PATH
uv pip install --python /opt/model/bin/python --only-binary=:all: \
    --require-hashes -r research/tributary/train-linux.lock
export KIT=/work/kit WORK=/work/train
WORKERS=15 bash research/tributary/train.sh sample "$KIT" "$WORK"
python -B -m unittest discover -s tests -p 'test_tributary*.py'
```

`sample` creates a new work directory. It generates each pool without target coordinates, then computes targets and features separately. `first` is the standard search. `adapt` spends more effort on flexible queries. Each has two companion directories, `-labels` and `-x`. The scripts check the kit hashes, the case roster, candidate order, input hashes, and file checksums. They reject partial pools for training.

To recreate the study design from scratch, run the internal folds, the training diagnostics, and the fit. To reproduce just the candidate package after sampling, go straight to `fit`. It always uses all eligible training cases and the standard search.

```sh
WORKERS=4 bash research/tributary/train.sh folds "$KIT" "$WORK"
bash research/tributary/train.sh fit "$KIT" "$WORK"
```

Each phase writes to new paths and refuses to overwrite previous results. The original development run used separate module invocations, so parallelism varied by stage. We used 15 processes for the standard search and six for the adaptive search. The repeat used 15 for both. Canopy used four threads for standard folds, six for adaptive folds, and four for the full fit. These choices can affect timing and numerical roundoff.

The final package goes to `$WORK/refit/models`. Read `$WORK/refit/training.json` for the exact software, data, recipe, and model fingerprints. Inspect a rebuilt candidate by passing `--models "$WORK/refit/models"` after the engine name. A local rebuild never replaces the distributed files.

### Training diagnostics

Use the numerical evaluator and the scoring environment from the pinned Headwaters repository. To keep the training worker separate, export only the required source files on the data host.

```sh
git archive -o scorer.tar headwaters-v1.0.0 \
    docking_benchmarks/__init__.py docking_benchmarks/poses.py \
    docking_benchmarks/protocol.py docking_benchmarks/cpu/__init__.py \
    docking_benchmarks/cpu/pdbqt.py environments/scoring-linux-64.txt
```

On the training machine, in `/work/code`, use the explicit scoring lock with micromamba. This is a separate environment from the one that fits models. The training diagnostic uses only training targets.

```sh
export SCORER_SOURCE=/work/diagnostics SCORER_PYTHON=/opt/score/bin/python
mkdir "$SCORER_SOURCE"
tar -xf scorer.tar -C "$SCORER_SOURCE"
micromamba create -y -p /opt/score --file "$SCORER_SOURCE/environments/scoring-linux-64.txt"
WORKERS=4 bash research/tributary/train.sh physical "$KIT" "$WORK"
bash research/tributary/train.sh audit "$KIT" "$WORK"
```

The physical evaluation covers Rill, Flint before correction, Flint with Eddy, and Canopy with Eddy, at the selected search budget. The scorer reuses a measurement only for identical molecular records within the same case. We ran the two passes concurrently with eight and four processes. The reproduction script runs them in sequence. Audit recomputes the geometric trial tables and the physical summaries, verifies the fold rosters and selections, and writes `$WORK/audit`. File hashes that include elapsed times will vary.

### Independent rebuild and ablations

Repeat sampling and fitting from the same training archive in an empty environment, without copying the original weights or caches. Keep the experiment programs from the training revision fixed. For the remaining checks use the additional analysis modules in this branch on a host authorized for training data. Set `OTHER` to the second run directory. Use one BLAS thread. Run `mechanisms` on the second worker before transferring results. Only `parity` needs the original pose arrays.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m research.tributary.mechanisms "$KIT" "$OTHER/first" "$OTHER/mechanisms"
python -B -m research.tributary.reproduce "$KIT" "$WORK" "$OTHER" replication.json
python -B -m research.tributary.diagnostics "$KIT" "$WORK" "$OTHER" effects
python -B -m research.tributary.parity "$KIT" "$WORK/first" \
    "$WORK/refit/models" "$OTHER/refit/models" parity --workers 4
```

Compare the coordinate and feature hashes separately from the fitted coefficients. Parity compares the winning index and the serialized molecular record without score metadata. This is a consistency check on training inputs. It never uses RMSD to choose between the two fits.

## 2. Reconstruct the validation artifact

From the docking Git repository, rebuild the exact archive and verify its fingerprint against the [commitment](evidence/freeze.json).

```sh
revision=$(python3 -c 'import json; print(json.load(open("research/tributary/evidence/freeze.json"))["commit"])')
python3 -B -m research.tributary.validation.freeze frozen --revision "$revision"
cmp frozen/freeze.json research/tributary/evidence/freeze.json
```

The artifact contains 28 tracked files. It excludes the trainer, pose caches, earlier engines, benchmark manifests, and all answers. Transfer `frozen/tributary.tar` to a fresh Ubuntu 24.04 x86-64 machine. Put only `validation.zip`, `worker.py`, and `reader.py` from the pinned development kit in `/work/inputs`. Verify the archive digest after transfer. The commands below assume an isolated, disposable Linux worker with `uv`, GCC, Python 3.12 headers, `setpriv`, seccomp, and Landlock ABI 3 or later.

```sh
mkdir /work/frozen
tar -xf tributary.tar -C /work/frozen
cd /work/frozen
bash research/tributary/validation/setup.sh
chmod 0555 /work/inputs
chmod 0444 /work/inputs/*
setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs \
    env -i PATH=/usr/bin:/bin LANG=C.UTF-8 \
    /usr/bin/python3 -B research/tributary/validation/runner.py
```

The runner checks the three input hashes, verifies the process restrictions, and invokes the official worker for each of the three engines. It uses 12 simultaneous single-threaded commands and a 300-second limit per case. A new process receives four absolute paths per case. The [launcher](validation/isolated.c) limits filesystem access to the current case and specified runtime files and blocks new network sockets. The worker owns the input archive and output directory. The prediction process cannot open them. These checks complement a clean machine and a review of the code.

## 3. Seal and judge validation

Return all three run directories under `/work/results` to the data host. From the pinned docking-benchmarks repository, seal every roster before opening the validation key. The seal includes missing predictions.

```sh
R=/work/results
for engine in rill flint canopy
do
    bash headwaters.sh seal /work/inputs/validation.zip \
        "$R/$engine/predictions" "$R/$engine/seal.json"
done
```

On the validation judge use the same repository revision, the validation inputs, the sealed directories, and the separate validation key. The example uses an explicit scoring environment installed at `/opt/score`. The judge needs no engine or fitted weights.

```sh
export HW_PREFIX=/opt WORKERS=8
R=/work/results
for engine in rill flint canopy
do
    bash headwaters.sh score /work/inputs/validation.zip /work/validation-key.zip \
        "$R/$engine/predictions" "$R/$engine/seal.json" "$R/$engine/scores"
done
bash headwaters.sh compare "$R/rill/scores" "$R/flint/scores"
bash headwaters.sh compare "$R/flint/scores" "$R/canopy/scores"
```

Finally, with the judge output on the data host, run the report from the docking repository. Set `HEADWATERS` to the pinned benchmark checkout. The report needs only the standard library and that checkout.

```sh
PYTHONPATH="$HEADWATERS" python3 -BS -m research.tributary.validation.report \
    /work/results research/tributary/evidence/freeze.json > validation.json
```

This checks every command, call status, digest, and first-pose result, recounts the 20 checks and both distance cutoffs, and calls the official paired comparison for all three pairs. Keep the case files and answer key private. Publish only aggregates and fingerprints.

Export a compact validation table by protein group without case identifiers. Each three-bit column counts a joint outcome for Rill, Flint, and Canopy, in that order. For example, `011` means that Flint and Canopy succeeded on a case that Rill missed.

```sh
PYTHONPATH="$HEADWATERS" python3 -BS -m research.tributary.validation.groups \
    /work/results validation-groups.csv
```

## Numerical checks on the training search

On the training host use the current study’s `integrity.py` and `derivatives/` in addition to the training code. These checks examine internal coordinates before writing SDF, plus one finite-difference probe per training input. They require the original pose arrays, with no validation data.

```sh
python -B -m research.tributary.integrity "$KIT" "$WORK/first" "$WORK/integrity" --workers 4
python -B -m research.tributary.derivatives.build
python -B -m research.tributary.derivatives.check "$KIT" "$WORK/integrity" "$WORK/probe" --workers 4
```

The probe compiles into its own extension. It measures how much a two-sided finite difference changes when either endpoint crosses a knot in the radial energy table. It does not change the energy, weights, search, or predictions.

### Check atom correspondence

For this training diagnostic only, add `docking_benchmarks/aromatic.py` from the same Headwaters tag to `$SCORER_SOURCE`. The script checks the module hash and reproduces the registered RMSD calculation before changing the aromatic representation on copies.

```sh
PYTHONPATH="$SCORER_SOURCE" "$SCORER_PYTHON" -B -m research.tributary.correspondence \
    "$KIT" "$WORK" "$WORK/aromatic" --workers 9
```

Compare `$WORK/aromatic/manifest.json` with [the recorded sensitivity analysis](evidence/correspondence.json). The deployment program and validation judge do not import this diagnostic.
