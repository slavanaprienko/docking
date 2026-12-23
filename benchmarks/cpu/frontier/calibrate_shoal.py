"""Learn when replacing the first Quay pose is likely to improve a prediction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from docking.refine import quay, shoal
from train_shoal import ROOT, prepare


def proposal(request):
    path, teacher, model, threshold = request
    row = prepare((path, teacher))
    if row is None:
        return None
    values, rmsd, control = row["features"], row["rmsd"], row["baseline"]
    scores = quay.load(model).predict(values, num_threads=1)
    best = int(np.argmax(scores))
    original = int(rmsd[control] <= 2)
    alternative = int(rmsd[best] <= 2)
    old = alternative if scores[best] - scores[control] >= threshold else original
    return dict(pair=row["pair"], family=row["family"], features=shoal.decision_features(values, scores, control, best),
                target=alternative - original, baseline=original, original=old, alternative=alternative,
                changed=best != control)


def flatten(rows):
    return np.stack([row["features"] for row in rows]), np.array([row["target"] for row in rows])


def summarize(rows, predictions, threshold):
    control = np.array([row["baseline"] for row in rows])
    difference = np.array([row["target"] for row in rows])
    selected = predictions >= threshold
    return dict(cases=len(rows), baseline=int(control.sum()), original=sum(row["original"] for row in rows),
                learned=int((control + selected * difference).sum()),
                changed=int((selected & np.array([row["changed"] for row in rows])).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--shoal", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = json.loads(args.shoal.with_suffix(".json").read_text())
    assert hashlib.sha256(args.teacher.read_bytes()).hexdigest() == report["teacher_sha256"]
    teacher, model = str(args.teacher.resolve()), str(args.shoal.resolve())
    paths = [ROOT / "quay" / f"{pair}.npz" for pair in report["validation"]]
    train, valid, test = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(proposal, [(path, teacher, model, report["threshold"]) for path in paths], chunksize=8):
            if row is None:
                continue
            partition = int(hashlib.sha256(("shoal-gate17" + row["family"]).encode()).hexdigest()[:8], 16) % 5
            (test if partition == 0 else valid if partition == 1 else train).append(row)
    tx, ty = flatten([row for row in train if row["changed"]])
    vx, vy = flatten(valid)
    qx, qy = flatten(test)
    params = dict(objective="regression", metric="l2", num_leaves=15, max_depth=4, min_data_in_leaf=40,
                  learning_rate=.04, feature_fraction=.5, lambda_l2=8., max_bin=31, num_threads=args.workers,
                  seed=17, verbosity=-1)
    a = lgb.Dataset(tx, ty)
    model = lgb.train(params, a, num_boost_round=120)
    options = []
    for trees in (20, 40, 80, 120):
        pred = model.predict(vx, num_iteration=trees, num_threads=args.workers)
        for threshold in (0., .02, .04, .08, .12, .2):
            result = summarize(valid, pred, threshold)
            options.append(dict(**result, trees=trees, threshold=threshold))
    best = max(options, key=lambda option: (option["learned"], -option["changed"], -option["trees"]))
    test_result = summarize(test, model.predict(qx, num_iteration=best["trees"], num_threads=args.workers), best["threshold"])
    model.save_model(str(ROOT / "shoal-gate.txt"), num_iteration=best["trees"])
    receipt = dict(validation=best, test=test_result, threshold=best["threshold"],
                   teacher_sha256=report["teacher_sha256"], shoal_sha256=hashlib.sha256(args.shoal.read_bytes()).hexdigest(),
                   train_pairs=[row["pair"] for row in train], validation_pairs=[row["pair"] for row in valid],
                   test_pairs=[row["pair"] for row in test])
    (ROOT / "shoal-gate.json").write_text(json.dumps(receipt, indent=2))
    print("calibration", best, "held-out families", test_result, flush=True)


if __name__ == "__main__":
    main()
