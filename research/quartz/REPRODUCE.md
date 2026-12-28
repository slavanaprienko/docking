# Reproduce the Quartz study

The public arithmetic check needs only Python 3.12 and NumPy. Run it from the root of the docking checkout.

```sh
python3 -B -m research.quartz.verify
```

It reconstructs recovery rates, paired differences, bootstrap intervals and fold results from the anonymous protein-group counts. It also checks the shortlist totals, timing ratios and decision criteria. It cannot establish whether a molecular pose was correct. That requires the original training kit and the pinned evaluator.

## Inputs

Use the Headwaters 1.0.0 training handoff. Transfer only `training.zip`, `reader.py`, `targets.py`, `folds.csv` and `allowlist.json`. The reader verifies file digests and requires the training role. Each example belongs to exactly one check fold. The fitting side of that fold excludes the protein group and the additional purged compounds. Leave all benchmark inputs, validation files and test files off this machine.

Create the source archives from the docking checkout. Replace `HEAD` with the study commit if you have changed the checkout. The export includes the selected Jade search settings and code. It excludes released model weights.

```sh
bash research/rapids/export-training.sh HEAD training.tar
git archive -o quartz.tar HEAD research/rapids/compare.py research/quartz/'*.py' \
    research/quartz/study.sh research/quartz/chart.html tests/test_quartz.py tests/test_tributary.py
```

From a separate checkout of [docking-benchmarks](https://github.com/slavanaprienko/docking-benchmarks), export the training scorer.

```sh
git archive -o scorer.tar headwaters-v1.0.0 \
    docking_benchmarks/__init__.py docking_benchmarks/poses.py \
    docking_benchmarks/protocol.py docking_benchmarks/cpu/__init__.py \
    docking_benchmarks/cpu/pdbqt.py environments/scoring-linux-64.txt
```

## Compute

Use a Linux x86-64 host with Python 3.12, development headers, a C++17 compiler, `uv` and micromamba. Our machine had 32 vCPUs, 64 GB of RAM and a 64 GB temporary disk. Allow additional scratch space if you keep multiple runs.

Place the three source archives in `/work` and the five training files in `/work/kit`. Keep the modeling and scoring environments separate. Run these commands on the training host.

```sh
mkdir /work/code /work/diagnostics
tar -xf /work/training.tar -C /work/code
tar -xf /work/quartz.tar -C /work/code
tar -xf /work/scorer.tar -C /work/diagnostics
cd /work/code
uv venv --python /usr/bin/python3 /opt/model
export PATH=/opt/model/bin:$PATH
uv pip install --python /opt/model/bin/python --only-binary=:all: \
    --require-hashes -r research/rapids/train-linux.lock
export SCORER_SOURCE=/work/diagnostics SCORER_PYTHON=/opt/score/bin/python
micromamba create -y -p /opt/score --file "$SCORER_SOURCE/environments/scoring-linux-64.txt"
export KIT=/work/kit WORK=/work/train WORKERS=20
set -e
for stage in control raw choices alternatives budgets voices agreement; do
    bash research/quartz/study.sh "$stage"
done
python -B -m unittest discover -s tests -p test_quartz.py
bash research/quartz/study.sh time
bash research/quartz/study.sh report
bash research/quartz/study.sh fan
```

Start with an absent `WORK` directory. Stages refuse to overwrite predictions. The [driver](study.sh) orders the same experiments sequentially. The initial study overlapped independent jobs and used different worker counts for some stages. Run the timing stage alone, with ten concurrent commands and a single numerical thread per command. Wall times and files containing them will differ. The two baseline coordinate hashes are fixed. A different native build, architecture or numerical library may prevent an exact replay.

## What to compare

- **Control.** Refit 373 contact coefficients on Reach and 306 displacement coefficients on First. Reuse each fold's coefficients in every comparison that holds the score constant. Replay all 4,469 decisions, and regenerate both searches for every 61st input. Compare the output against `paired-ring`.
- **Shortlists.** The raw diagnostic checks the nearest pose in each prefix. An earlier successful prefix still counts at longer lengths. Therefore the verified count is a lower bound. The geometry-only count gives an upper bound. The refined diagnostic checks every orientation within 2.001 Å by the distance screen and the first pose on every case. It rejects any discrepancy in the 2 Å cutoff among the checked poses. It also reproduces every first-pose result. Both diagnostics can see training answers and have no prediction role.
- **Nested training.** The orientation selector needs features from a fitted score. To build a training example from fold B for an outer check on fold A, fit both preceding equations on the intersection of A and B's fitting sets. Generate the actual check features from the outer fit alone. The ten intersections and five outer fits have separate roster hashes.
- **Accuracy.** Require one written pose to have symmetry-aware heavy-atom RMSD at most 2 Å and pass all 20 checks. Keep failures in the denominator. Report separate results for cross-docking and redocking. Use unrounded counts for every comparison. The 95% paired intervals resample whole protein groups 10,000 times with seed 17. The intervals omit design selection and refitting uncertainty.
- **Runtime.** The command reads a fold-specific coefficient file, receptor PDB, query SDF and numerical box, prepares the system, searches, scores and writes one SDF. Each invocation starts a fresh Python process. The timer excludes staging inputs and the post-run SDF comparison. The harness rejects any output that differs from the folded prediction. The primary timing sample takes one cross-dock from each of 92 protein groups. The second takes 160 cross-docks by a separate hash ordering. Two cases overlap. We time each unique input once per method, in a deterministic mixed order.

For the matched comparison of three shortlist policies, [Witness](witness.py) checks every list for a successful pose. It can reuse a verified success only if its coordinates exactly match those for the same input. If a list still has no hit, Witness checks the remaining candidates within 2.001 Å, in order of increasing distance, until one passes or none remain. This evaluation order saves work and never changes the list.

The `fan` stage verifies all folded coordinates independently, then repeats the same timing design with the new shortlist command. The three arms return one pose, refine up to nine poses in score order, or refine up to nine distinct orientations. Check `$WORK/fan.json` for the number of SDF matches, first poses preserved and list lengths. The two timing studies run separately.

Keep the work directory private. The `report` stage writes only anonymous aggregates to `$WORK/evidence`. The [verification script](verify.py) checks them without the training kit. The experiment includes several alternative scores screened only by geometry. The corresponding records in `distances.json` cannot be read as physically valid first-pose results.
