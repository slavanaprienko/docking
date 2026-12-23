"""Fit a second-stage ranker on unseen archives from a frozen Quay teacher."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from docking.refine import precision, quay, shoal


ROOT = Path("build/frontier")
NATIVE = Path("build/libdocking-rigid.dylib").resolve()


def prepare(request):
    path, teacher = request
    with np.load(path) as data:
        if "archive_xyz" not in data:
            return None
        features, xyz, rmsd = data["features"], data["archive_xyz"], data["rmsd"]
        family = str(data["family"]).split("-")[0]
    if len(xyz) < 24 or len(xyz) > 376:
        return None
    prediction = quay.load(teacher).predict(features, num_threads=1)
    evidence, preference, atom, linear, site = features[:, -10:-5].T
    correction = atom + linear + site + 1.6 * precision._scaled(prediction, .2)
    order = precision.cover(precision.library(NATIVE), xyz,
                            (evidence + correction)[None], (preference + correction)[None])[0]
    candidates, values = shoal.candidate_features(xyz, features, prediction, order)
    return dict(pair=path.stem, family=family, features=values, rmsd=rmsd[candidates],
                baseline=int(np.searchsorted(candidates, order[0])))


def flatten(rows):
    features = np.concatenate([row["features"] for row in rows])
    rmsd = np.concatenate([row["rmsd"] for row in rows])
    labels = np.select([rmsd <= 2, rmsd <= 3, rmsd <= 4, rmsd <= 6], [4, 3, 2, 1], default=0)
    return features, labels, [len(row["rmsd"]) for row in rows]


def calibrate(model, features, rows):
    groups = np.cumsum([0] + [len(row["rmsd"]) for row in rows])
    labels = np.concatenate([row["rmsd"] for row in rows])
    controls = groups[:-1] + np.array([row["baseline"] for row in rows])
    options = []
    for trees in (40, 80, 120, 180, 240):
        scores = model.predict(features, num_iteration=trees, num_threads=2)
        choices = groups[:-1] + np.array([np.argmax(scores[start:end])
                                         for start, end in zip(groups[:-1], groups[1:], strict=True)])
        delta = scores[choices] - scores[controls]
        for threshold in (0., .15, .3, .6, 1., 1.5):
            selected = np.where(delta >= threshold, choices, controls)
            hits = int((labels[selected] <= 2).sum())
            options.append(dict(hits=hits, trees=trees, threshold=threshold,
                                changed=int((selected != controls).sum())))
    return max(options, key=lambda option: (option["hits"], -option["changed"], -option["trees"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--teacher-receipt", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    blocked = set(json.loads((ROOT / "train-excluded.json").read_text()))
    blocked.update((ROOT / "aligndock/exclude.txt").read_text().splitlines())
    receipt = json.loads(args.teacher_receipt.read_text())
    teacher_pairs = set(receipt["training"] + receipt["validation"])
    teacher_families = set()
    for pair in teacher_pairs:
        with np.load(ROOT / "quay" / f"{pair}.npz") as data:
            teacher_families.add(str(data["family"]).split("-")[0])
    paths = []
    for path in (ROOT / "quay").glob("*.npz"):
        if path.name.endswith(".tmp.npz") or path.stem in teacher_pairs:
            continue
        assert all(key[:4] not in blocked for key in path.stem.split("__"))
        paths.append(path)
    paths.sort(key=lambda path: hashlib.sha256(("shoal17" + path.stem).encode()).digest())
    if args.limit:
        paths = paths[:args.limit]
    train, valid = [], []
    teacher = str(args.teacher.resolve())
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(prepare, [(path, teacher) for path in paths], chunksize=8), 1):
            if row is not None:
                family = row["family"]
                partition = int(hashlib.sha256(("quay-family17" + family).encode()).hexdigest()[:8], 16) % 5
                if partition:
                    train.append(row)
                elif family not in teacher_families:
                    valid.append(row)
            if i % 1000 == 0:
                print("prepared", i, "train", len(train), "validation", len(valid), flush=True)
    tx, ty, tg = flatten(train)
    vx, vy, vg = flatten(valid)
    a = lgb.Dataset(tx, ty, group=tg)
    b = lgb.Dataset(vx, vy, group=vg, reference=a)
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 5],
                  label_gain=[0., .12, .35, .65, 1.], learning_rate=.045,
                  num_leaves=31, max_depth=8, min_data_in_leaf=100, feature_fraction=.8,
                  bagging_fraction=.85, bagging_freq=1, lambda_l2=3., max_bin=63,
                  num_threads=args.threads, seed=17, verbosity=-1)
    model = lgb.train(params, a, num_boost_round=240, valid_sets=[b], callbacks=[lgb.log_evaluation(30)])
    result = calibrate(model, vx, valid)
    result.update(baseline=int(sum(row["rmsd"][row["baseline"]] <= 2 for row in valid)),
                  oracle=int(sum(row["rmsd"].min() <= 2 for row in valid)),
                  training=[row["pair"] for row in train], validation=[row["pair"] for row in valid],
                  teacher_sha256=hashlib.sha256(args.teacher.read_bytes()).hexdigest())
    model.save_model(str(ROOT / "shoal.txt"), num_iteration=result["trees"])
    (ROOT / "shoal.json").write_text(json.dumps(result, indent=2))
    print({key: value for key, value in result.items() if key not in ("training", "validation")},
          "train", len(train), "validation", len(valid), flush=True)


if __name__ == "__main__":
    main()
