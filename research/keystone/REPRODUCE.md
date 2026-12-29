# Reproducing the Truss study

Run the commands from the docking repository root. The public evidence contains group counts, coefficients, issue receipts and inference source. The development handoff, individual benchmarks, submission directories and answer keys stay with their custodians. No key is needed to run Truss or to check the tables.

## Check the results from group counts

Python 3.12 and NumPy suffice for the public checks and the offline reader.

```sh
python3 -B -m research.keystone.verify
python3 -B -m research.keystone.diagnostics
python3 -B -m research.keystone.rivet.recount
python3 -B -m research.keystone.rivet.vernier recount > vernier-contrasts.json
python3 -B -m research.keystone.audit
python3 -B -m research.keystone.publication --check --csv truss.csv
mkdir -p build
python3 -B -m research.keystone.explorer build/Truss.html
```

[Verify](verify.py) recounts the five training folds, 840 comparisons, paired intervals, component effects and coefficient budget. [Audit](audit.py) rebuilds the inference archive, checks the held-out validation comparison and release chronology, then recounts the seven historical panels. The release test publishes aggregate results only. Audit checks their internal consistency and commitment to the archive. An independent recount of test cases or a paired test interval would require access the release protocol withholds.

The development analysis uses NumPy's generator with seed 17. The two official evaluators use Python's generator with seed 17. Each resamples whole groups 10,000 times. The [external analysis](external/report.py) separately checks the paired differences against the public evaluator's implementation for Jade and GNINA default. Raw case accuracies and equally weighted group means are both available.

## Rebuild the frozen inference package

```sh
python3 -BS -m research.keystone.validation.freeze build/truss-replay \
    --revision 6e3789d55bb894ed250e086295781c35e707b0c3
cmp build/truss-replay/freeze.json research/keystone/evidence/freeze.json
shasum -a 256 build/truss-replay/truss.tar
```

Use a new destination. The archive hash is `a4fa48292606e4670cd335798a28bbed627fdbff63e489e65f1bbd5b9f8b8674`. Rebuilding from the commit requires its Git history. From the release source, run `python3 -BS -m research.tributary.snapshot truss truss-1.0.0.tar` to reproduce it without a Git checkout. This uses the original package version from [the evaluation snapshot](evidence/runtime/docking/__init__.py.txt) and checks that the current initializer differs only by version. It checks the SHA-256 of every evaluation file and the resulting archive.

For a single input, see [the command example](README.md#run-one-prediction). For the registered runs, the worker was an otherwise clean Ubuntu 24.04 x86-64 CPU host with Python 3.12 and development headers, a C++17 compiler, `uv` and Linux Landlock. The archive contains the [pinned inference dependencies](../tributary/validation/infer-linux.lock). Each invocation gets one CPU thread. Twelve independent invocations can run concurrently. The timeout is 300 seconds per case.

## Follow the model back to the training split

The [Headwaters 1.0 protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/headwaters.md) determines membership. [Training](../tributary/kit.py) authenticates the development handoff, including `training.zip`, `reader.py`, `targets.py` and `folds.csv`, against its allowlist. It rejects a different role or roster. The fitted model uses neither a pretrained model nor external structures. The published scores use the full denominators.

1. Build the [Quartz control and nested predictions](../quartz/REPRODUCE.md) and the [training environment](../rapids/train-linux.lock). Keep the scorer in its own environment. An [anchor check](anchor.py) compares the signed Jade training folds to fresh fits before reusing the earlier numerical control.
2. The [query preparation](../../docking/keystone/origami.py) and [search parameters](../../docking/keystone/truss.py) define the six starts. [Rhythm](rhythm.py) supplies three searches, [Canopy](canopy.py) the three additional searches and [Trellis](trellis.py) the candidate contact geometry. The second search on the supplied conformer supplies the training examples for the empirical energy. [Truss](truss.py) projects out 16 redundant or inactive columns and estimates 609 coefficients from regularized pairwise differences. The penalty on the retained member of each dependent pair preserves the penalty in the original basis. The [local movement fit](../tributary/eddy.py) uses the first search and a separate regularized equation.
3. For a selection example from training fold B in a comparison held out on A, the upstream fit uses the intersection of A and B’s permitted fitting sets. See [Lattice](lattice.py), [Tandem](tandem.py) and [Braid](braid.py). The final rule uses the `mixed-duel-5` specification in [Optic](optic.py). It fits logistic contrasts between a challenger and the incumbent when only one meets the distance criterion. It scores up to five refined orientations at inference. The fitted decision is relative. Its output is not a calibrated probability that a pose is correct.
4. [Census](census.py) applies the [training criteria](PLAN.md) to the predictions after the official physical checks. The [decision](evidence/decision.json) records the complete cohort. For the single fit on all training data, [freeze_fit.py](freeze_fit.py) verifies the hashes, checks the five selector refits, computes the local correction and energy on the permitted training examples and fits the final selector on one out-of-fold list per example. The final 999 values are available in [the model file](../../docking/keystone/truss.json).

If the original intermediate training archives are available, `KIT` denotes the five-file handoff and `TRAIN` the directory containing the search, feature, selector and physical evaluation artifacts named in [the lineage record](evidence/training.json). Run the fit with one numerical thread per worker.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m research.keystone.freeze_fit "$KIT" "$TRAIN" \
    --decision research/keystone/evidence/decision.json --out build/repeated-fit --workers 10
cmp build/repeated-fit/truss.json docking/keystone/truss.json
```

This command expects the original pinned caches. It cannot construct those caches from the public aggregate tables. Different compiler or numerical library versions can change low-order digits. Use the frozen archive for the exact inference model.

### Check the saved first poses

The [Gnomon study](LITERATURE.md#how-far-can-a-rigid-move-take-us) ran after the model freeze. It uses only the training handoff. A saved prediction is authenticated against the original manifest before any geometric comparison. Use the pinned training environment, RDKit 2024.09.6 and the native libraries built for inference. Keep the original `decision.json`, `paired-pb` and `truss-pb` score manifests and scores, and the `truss` manifest, job list and per-case coordinate files under `TRAIN`.

```sh
python3 -B -m research.keystone.gnomon "$KIT" "$TRAIN" build/angles.json --workers 13
gzip -dc research/keystone/evidence/gnomon.json.gz | cmp - build/angles.json
```

The byte comparison requires the original build and platform. The public [diagnostic checks](diagnostics.py) verify the partitions and their agreement with the original purged folds, including the numbers of cases gained and lost by protein group. They do not require the individual coordinates. The later [contact and water studies](rivet/README.md) have their own plans, saved predictions and independent recount.

## Validate before release

On a new worker, place the validation packet, `reader.py` and `worker.py` in `/work/inputs`. Copy only `truss.tar` and those three files. Keep the answer key on a different host.

```sh
mkdir /work/frozen
tar xf truss.tar -C /work/frozen
cd /work/frozen
chmod 0555 /work/inputs
chmod 0444 /work/inputs/*
bash research/keystone/validation/setup.sh
setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs \
    env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 -B \
    -m research.keystone.validation.runner
```

Return `/work/results/truss` intact to the custodian. Set `HEADWATERS` to the absolute benchmark checkout path at commit `0269e26500761a8e5057b8cf3cddfdf4036a3ce3`. On the custodian host, `V` is the returned directory, `PACKET` is the validation ZIP, and `KEY` is the corresponding private key archive. The judge used the pinned Linux scoring environment under `/opt/score`. The earlier [Jade validation](../rapids/REPRODUCE.md) and its required control records live under `PREVIOUS`.

```sh
bash "$HEADWATERS/headwaters.sh" seal "$PACKET" "$V/predictions" "$V/seal.json"
WORKERS=14 HW_PREFIX=/opt bash "$HEADWATERS/headwaters.sh" score \
    "$PACKET" "$KEY" "$V/predictions" "$V/seal.json" "$V/scores"
PYTHONPATH="$HEADWATERS" python3 -BS -m research.keystone.validation.report \
    "$V" "$PREVIOUS" research/keystone/evidence/freeze.json > validation-report.json
```

The validation check accepted one frozen candidate. [The acceptance record](evidence/validation.json) preceded the [test issue](evidence/release/issue.json). A second submission against that release ID is disallowed. To verify the original submission, use the custodian's existing release records, permanent registry and frozen artifact.

```sh
PYTHONPATH="$HEADWATERS" python3 -BS -m research.rapids.release \
    "$RECORDS" "$REGISTRY" build/truss-replay/truss.tar checked-release.json
cmp checked-release.json research/keystone/evidence/release/report.json
```

## Check the historical comparison

Use the [benchmark instructions](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/reproduce.md) to prepare the corrected original CPU inputs and both companion panels. All 2,934 cases must pass the [eligibility and fingerprint checks](../rapids/external/pack.py). The packer withholds the case mapping. The inference archive is the same one used for validation and release testing. `W` is a private working directory on the custodian.

```sh
PYTHONPATH="$HEADWATERS" python3 -BS -m research.rapids.external.pack \
    "$HEADWATERS/build/matched/inputs" "$HEADWATERS/build/companion" "$W/staged"
shasum -a 256 "$W/staged/external.zip"
```

The packet digest was `26647d9d5f941522ebdd0b148b58a57cdc66c5453b24e3119d77fea05ef6a6b1`. Set `PACKET_SHA` to that digest. On a fresh worker build `truss.tar` as above, then run the [unchanged external worker](../rapids/external/infer.py) with the packet. Keep `order.json` on the custodian.

```sh
cd /work/frozen
setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs \
    env -i PATH=/usr/bin:/bin LANG=C.UTF-8 /usr/bin/python3 -B \
    /work/infer.py /work/external.zip /work/results/bench "$PACKET_SHA"
```

Return `bench` to the custodian and seal the entire submission. Use a separate judge for the second command. `ANSWERS` must contain the six non-PoseX answer directories and the original `posex_set.zip`. `PREVIOUS_EXTERNAL` points to the original Jade packet, seal, invocation logs and seven score tables. The external report verifies those records and the five published CPU control tables before comparing methods. The controls were not rerun.

```sh
PYTHONPATH="$HEADWATERS" python3 -BS -m research.rapids.external.submission seal \
    "$W/staged" "$W/bench" "$W/seal.json"
WORKERS=14 SCORER_PYTHON=/opt/score/bin/python bash research/keystone/external/judge.sh \
    "$HEADWATERS" "$W" "$ANSWERS" "$W/scores"
PYTHONPATH="$HEADWATERS" python3 -B -m research.keystone.external.report \
    "$W" "$PREVIOUS_EXTERNAL" external-report.json
```

Keep the original private submissions for a bytewise check. New runs have different times and may produce different results on other platforms.
