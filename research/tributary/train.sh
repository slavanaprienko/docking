#!/usr/bin/env bash
# Run from the project root with a new output directory. Training files only.
set -euo pipefail
if [ "$#" != 3 ]; then
    echo "Usage: bash research/tributary/train.sh {sample|folds|physical|audit|fit} KIT WORK" >&2
    exit 2
fi
stage=$1
kit=$2
work=$3
workers=${WORKERS:-4}
test "$workers" -gt 0
test -f research/tributary/kit.py
export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

module() {
    local name=$1
    shift
    python -u -m "research.tributary.$name" "$kit" "$@"
}

pool() {
    local name=$1 schedule=$2
    module sample "$work/$name" --schedule "$schedule" --workers "$workers"
    module labels "$work/$name" "$work/$name-labels" --workers "$workers"
    module features "$work/$name" "$work/$name-x" --workers "$workers"
}

folds() {
    local name=$1 prefix=$2 threads=$3
    module compare "$work/$name" "$work/${prefix}linear"
    OMP_NUM_THREADS="$threads" module canopy "$work/$name" "$work/${prefix}canopy" --workers "$threads"
    module eddy "$work/$name" "$work/${prefix}linear" flint_nores_0.03_vote_0 "$work/${prefix}eddy" --workers "$workers"
    module replay "$work/$name" "$work/${prefix}canopy" "$work/${prefix}eddy" "$work/$name-oof" --workers "$workers"
}

checks() {
    local name=$1 prefix=$2
    PYTHONPATH="$SCORER_SOURCE" "$SCORER_PYTHON" -u -m research.tributary.physical \
        "$kit" "$work/$name" "$work/${prefix}linear" "$work/$name-pb" \
        rill flint_nores_0.03_vote_0 --workers "$workers"
    PYTHONPATH="$SCORER_SOURCE" "$SCORER_PYTHON" -u -m research.tributary.check_corrections \
        "$kit" "$work/$name-oof" "$work/${prefix}corrected" --workers "$workers"
}

case "$stage" in
    sample)
        mkdir "$work"
        python -B -m docking.tributary.build
        pool first constant
        pool adapt adaptive
        ;;
    folds)
        folds first "" 4
        module likelihood "$work/first" "$work/likelihood"
        module null "$work/first" "$work/null"
        python -B -m research.tributary.facet.build
        module facet.study "$work/first" "$work/facet" --workers "$workers"
        folds adapt a 6
        ;;
    physical)
        test -x "$SCORER_PYTHON"
        test -f "$SCORER_SOURCE/docking_benchmarks/poses.py"
        checks first ""
        if [ "${BOTH_POOLS:-0}" = 1 ]; then checks adapt a; fi
        ;;
    audit)
        flags=()
        if [ "${BOTH_POOLS:-0}" = 1 ]; then flags+=(--extra-physics); fi
        module audit "$work" "$work/audit" "${flags[@]}"
        ;;
    fit)
        OMP_NUM_THREADS=4 module fit "$work/first" "$work/refit" --workers 4
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
