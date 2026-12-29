#!/usr/bin/env bash
# Run from the docking source root on a dedicated scoring host.
# Positional arguments: benchmark checkout, packet plus results, references, new scores directory.
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "Usage: bash research/armillary/external/judge.sh CHECKOUT WORK ANSWERS OUTPUT" >&2
    exit 2
fi
export PYTHONPATH="$1"
work=$2
answers=$3
output=$4
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
score=${SCORER_PYTHON:-/opt/score/bin/python}
workers=${WORKERS:-8}
test -e "$work/seal.json"
test -e "$work/bench/manifest.json"
test -e "$answers/posex_set.zip"
test ! -e "$output"
python3 -BS -m research.rapids.external.submission restore \
    "$work/staged" "$work/bench" "$work/seal.json" --dest "$work/prepared"
mkdir "$output"
for panel in posex tide wierbowski posebusters astex astex-reverse redocking
do
    ref="$answers/$panel"
    if [ "$panel" = posex ]; then ref="$answers/posex_set.zip"; fi
    echo "$panel"
    date -u
    "$score" -B -m docking_benchmarks.evaluate "$work/prepared/$panel" \
        --panel "$panel" --answers "$ref" --predictions "$work/prepared/$panel/predictions" \
        --corrected --workers "$workers" --name saros --output "$output/$panel.csv"
done
date -u
echo EXTERNAL_SCORED
