#!/usr/bin/env bash
# Run at the project root on the training host. No validation or test commands.
set -euo pipefail
if [ "$#" != 3 ]; then
    echo "Usage: bash research/rapids/study.sh STAGE TRAINING_KIT WORK" >&2
    exit 2
fi
stage=$1
kit=$2
work=$3
workers=${WORKERS:-4}
test "$workers" -gt 0
test -f "$kit/training.zip"
test -f research/rapids/fit.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE

train_module() {
    local program=$1
    shift
    python -B -u -m "research.$program" "$kit" "$@"
}

score_module() {
    local program=$1
    shift
    test -f "$SCORER_SOURCE/docking_benchmarks/poses.py"
    PYTHONPATH="$SCORER_SOURCE" "$SCORER_PYTHON" -B -u -m "research.rapids.$program" "$kit" "$@" --workers "$workers"
}

search_training() {
    local name=$1
    shift
    local root="$work/$name" channel="$work/$name-channel"
    if [[ $name == first ]]; then channel="$work/channel"; fi
    train_module tributary.sample "$root" --workers "$workers" "$@"
    train_module tributary.labels "$root" "$root-labels" --workers "$workers"
    train_module tributary.features "$root" "$root-x" --workers "$workers"
    score_module channel "$root" "$channel"
}

distance_screen() {
    score_module channel "$work/$1" "$work/$1/channel"
    train_module rapids.retract "$work" "$work/$1" --report
}

judge_fold() {
    local name=$1
    shift
    score_module physical "$work/$name" "$work/$name-pb" "$@"
}

method=reduced-raw-0.03-registered
run_ford() {
    local model=$1 name=$2
    shift 2
    train_module rapids.ford "$work" "$work/$model" "$work/$name" "$method" --workers "$workers" --pools "$@"
    distance_screen "$name"
}

project_hydrogens() {
    local name=$1 policy=$2
    train_module rapids.wick "$work/$name" "$policy" "$work/$name-ring" --workers "$workers"
}

check_changes() {
    local root="$work/$1"
    score_module delta "$root" "$root-pb" "$root-ring" "$root-ring-pb"
}

case "$stage" in
    sample)
        mkdir "$work"
        python -B -m docking.tributary.build
        search_training first
        search_training reach --seed 71 --breadth 256 --rounds 8 --limit 192 --spacing 0.45
        ;;
    fit)
        train_module rapids.fit "$work" research/rapids/evidence/selection.json "$work/refit" --workers "$workers"
        ;;
    more)
        search_training runoff --seed 157 --breadth 256 --rounds 8 --limit 192 --spacing 0.45
        search_training gorge --seed 277 --breadth 448 --rounds 12 --limit 256 --spacing 0.38
        train_module rapids.coverage "$work" "$work/coverage.json" first reach runoff gorge \
            first+reach first+runoff reach+runoff first+reach+runoff first+gorge first+reach+runoff+gorge
        ;;
    scores)
        train_module tributary.compare "$work/first" "$work/linear"
        train_module tributary.eddy "$work/first" "$work/linear" flint_nores_0.03_vote_0 "$work/eddy" --workers "$workers"
        train_module rapids.loom "$work" "$work/jade" --pools reach --terms \
            "$method" reduced-raw-0.01-registered reduced-raw-0.01-mixed
        train_module rapids.retract "$work" "$work/sluice" --workers "$workers"
        distance_screen sluice
        train_module rapids.course "$work" "$work/jade" "$work/jade-roll" --workers "$workers" --steps initial half shift repeat
        distance_screen jade-roll
        run_ford jade ford reach
        run_ford jade ford-plus first reach
        run_ford jade ford-mix first runoff
        project_hydrogens jade-roll "$method.shift"
        project_hydrogens ford-plus local
        project_hydrogens ford-mix local
        train_module rapids.rotation "$work/ford-plus" "$work/ford-plus-ring" "$work/ford-plus-rotations" --workers "$workers"
        ;;
    parity)
        train_module rapids.parity "$work" "$work/jade" "$work/ford-plus" local \
            "$work/ford-plus-ring-parity" --hydrogen-dir "$work/ford-plus-ring" \
            --workers "$workers" --stride 61
        ;;
    physical)
        judge_fold sluice step80
        judge_fold jade-roll "$method.shift" reduced-raw-0.01-registered.shift reduced-raw-0.01-mixed.shift
        check_changes jade-roll
        train_module rapids.strain "$work/jade-roll" "$work/jade-roll-pb" "$method.shift" "$work/jade-roll/strain.json"
        judge_fold ford strong local
        judge_fold ford-plus local narrow
        check_changes ford-plus
        judge_fold ford-mix-ring wick
        ;;
    bounds)
        python -B -u -m research.rapids.bounds select "$kit" "$work" "$work/oracle"
        PYTHONPATH="$SCORER_SOURCE" "$SCORER_PYTHON" -B -u -m research.rapids.bounds assess \
            "$kit" "$work/oracle" "$work/oracle/assessment.json" --workers "$workers"
        ;;
    alternatives)
        python -B -m docking.rapids.build
        train_module rapids.current "$work/first" "$work/current"
        train_module rapids.current "$work/reach" "$work/r-current" --fast
        for name in first reach; do
            train_module rapids.grotto "$work/$name" "$work/$name-grotto" --workers "$workers"
        done
        train_module rapids.cairn "$work/first" "$work/cairn" --workers "$workers"
        train_module rapids.cairn "$work/reach" "$work/large-cairn" --workers "$workers" --trials reduced peaks profile cluster anchors
        train_module rapids.loom "$work" "$work/loom" --pools reach --terms control-limit-0.1-registered \
            control-rarity-0.03-mixed control-raw-0.01-mixed reduced-rarity-0.03-mixed reduced-raw-0.01-smooth
        train_module rapids.sounding "$work/reach" "$work/sounding"
        train_module rapids.spate "$work" reach "$work/spate"
        train_module rapids.loom "$work" "$work/braid" --pools reach runoff --terms "$method"
        run_ford braid ford-braid first reach
        run_ford jade ford-repeat runoff
        run_ford jade ford-both reach runoff
        run_ford jade ford-three first reach runoff
        run_ford jade ford-deep gorge
        run_ford jade ford-deepplus first gorge
        run_ford jade ford-max first reach runoff gorge
        train_module rapids.cove "$work" "$work/cove" first reach --workers "$workers"
        distance_screen cove
        train_module rapids.cove "$work" "$work/cove-alt" first runoff --workers "$workers"
        distance_screen cove-alt
        train_module rapids.survey "$work" "$work/survey" \
            --ranking current r-current cairn large-cairn loom jade sounding spate braid \
            --screen sluice jade-roll ford ford-plus ford-repeat ford-both ford-mix ford-three ford-braid cove cove-alt ford-deep ford-deepplus ford-max
        ;;
    *)
        echo "Choose sample, fit, more, scores, parity, physical, bounds, or alternatives." >&2
        exit 2
        ;;
esac
