#!/usr/bin/env bash
# Run at the project root. No training operation accepts a different split.
set -euo pipefail
if [[ $# -ne 1 ]]; then
    echo "Expected one stage. See research/quartz/REPRODUCE.md." >&2
    exit 2
fi
: "${KIT:?Set KIT to the training kit directory}"
: "${WORK:?Set WORK to a new scratch directory}"
: "${SCORER_PYTHON:?Set SCORER_PYTHON to the scoring environment interpreter}"
: "${SCORER_SOURCE:?Set SCORER_SOURCE to the pinned scoring source directory}"
test -f "$KIT/training.zip"
test -f research/quartz/study.sh
test -f "$SCORER_SOURCE/docking_benchmarks/poses.py"
test -x "$SCORER_PYTHON"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
n=${WORKERS:-10}
test "$n" -gt 0
method=reduced-raw-0.03-registered

model() {
    local name=$1
    shift
    python -B -u -m "research.$name" "$KIT" "$@"
}
score() {
    local name=$1
    shift
    PYTHONPATH="$SCORER_SOURCE" "$SCORER_PYTHON" -B -u -m "research.$name" "$KIT" "$@" --workers "$n"
}
sample() {
    local folder="$WORK/$1"
    shift
    model tributary.sample "$folder" --workers "$n" "$@"
    model tributary.features "$folder" "$folder-x" --workers "$n"
}
screen() {
    local folder="$WORK/$1"
    score rapids.channel "$folder" "$folder/channel"
    model quartz.compare "$folder" --report
}
judge() {
    local folder="$WORK/$1"
    shift
    score rapids.physical "$folder" "$folder-pb" "$@"
}

case "$1" in
    control)
        WORKERS="$n" bash research/rapids/study.sh sample "$KIT" "$WORK"
        model tributary.compare "$WORK/first" "$WORK/linear"
        model tributary.eddy "$WORK/first" "$WORK/linear" flint_nores_0.03_vote_0 "$WORK/eddy" --workers "$n"
        model rapids.loom "$WORK" "$WORK/jade" --pools reach --terms "$method"
        model rapids.ford "$WORK" "$WORK/jade" "$WORK/paired" "$method" --workers "$n" --pools first reach
        model rapids.wick "$WORK/paired" local "$WORK/paired-ring" --workers "$n"
        model rapids.parity "$WORK" "$WORK/jade" "$WORK/paired" local "$WORK/paired-parity" \
            --hydrogen-dir "$WORK/paired-ring" --stride 61 --workers "$n"
        score rapids.physical "$WORK/paired-ring" "$WORK/paired-pb" wick
        ;;
    raw)
        python -B -u -m research.quartz.funnel select "$KIT" "$WORK" "$WORK/funnel" --workers "$n"
        PYTHONPATH="$SCORER_SOURCE" "$SCORER_PYTHON" -B -u -m research.quartz.funnel assess \
            "$KIT" "$WORK/funnel" "$WORK/funnel.json" --workers "$n"
        model quartz.bearing "$WORK" "$WORK/bearing.json" --workers "$n"
        ;;
    choices)
        model quartz.nested "$WORK" "$WORK/intersections.json" --workers "$n"
        model quartz.options "$WORK" "$WORK/jasper" --workers "$n"
        score rapids.channel "$WORK/jasper" "$WORK/jasper/channel"
        model quartz.selector "$WORK" "$WORK/jasper" "$WORK/choose"
        screen choose
        judge choose jade support parts movement after jasper shrink
        score quartz.prospect "$WORK" "$WORK/prospect.json"
        model quartz.duel "$WORK" "$WORK/duel"
        screen duel
        judge duel jade tack duel second
        model quartz.shortlist "$WORK" "$WORK/lists" --workers "$n"
        score rapids.channel "$WORK/lists" "$WORK/lists/channel"
        score quartz.witness "$WORK" "$WORK/witness.json"
        ;;
    alternatives)
        model quartz.lode "$WORK" "$WORK/lode" --ridge .01 --workers 5
        model quartz.compare "$WORK/lodecheck" --root "$WORK" --folder "$WORK/lode" --workers "$n"
        screen lodecheck
        python -B -m docking.rapids.build
        for name in reach first; do
            model rapids.grotto "$WORK/$name" "$WORK/$name-atom" --workers "$n"
        done
        model quartz.mica "$WORK" "$WORK/mica.json" --workers "$n"
        model quartz.mineral "$WORK" "$WORK/mineral" --workers "$n"
        screen mineral
        model quartz.prism "$WORK" "$WORK/prism" --workers "$n"
        screen prism
        model quartz.gimbal "$WORK" "$WORK/gimbal.json" --workers "$n"
        model quartz.steer "$WORK" "$WORK/turn" --workers "$n"
        screen turn
        ;;
    budgets)
        sample shoal --seed 37 --breadth 64 --rounds 2 --limit 48 --spacing .68
        sample inlet --seed 71 --breadth 128 --rounds 4 --limit 96 --spacing .49
        model quartz.budgets "$WORK" "$WORK/budgets" --workers "$n"
        screen budgets
        judge budgets shoal first duet reach jade tide relay
        ;;
    voices)
        for seed in 157 313 479 659 839; do
            sample "voice$seed" --seed "$seed" --breadth 256 --rounds 8 --limit 192 --spacing .45
        done
        ;;
    agreement)
        model quartz.chorus "$WORK" "$WORK/chorus" --workers "$n"
        screen chorus
        judge chorus jade trio stack chorus accord soloists
        ;;
    time)
        model quartz.clock "$WORK" "$WORK/run-times.json" --workers 10 --expanded
        ;;
    fan)
        test -d "$WORK/evidence"
        test ! -e "$WORK/evidence/fan.json"
        model quartz.replay "$WORK" "$WORK/fan.json" --workers "$n"
        cp "$WORK/fan.json" "$WORK/evidence/fan.json"
        python -B -m research.quartz.verify "$WORK/evidence"
        ;;
    report)
        model quartz.ledger "$WORK" "$WORK/evidence" --full choose budgets chorus duel \
            --diagnostics lodecheck choose mineral budgets prism turn chorus duel
        model quartz.tally "$WORK" "$WORK/evidence"
        python -B -m research.quartz.verify "$WORK/evidence"
        ;;
    *)
        echo "Unrecognized stage. See research/quartz/REPRODUCE.md." >&2
        exit 2
        ;;
esac
