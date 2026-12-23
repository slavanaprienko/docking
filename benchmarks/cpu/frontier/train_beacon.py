"""Train receptor-only interaction fields from external experimental structures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import gemmi
import lightgbm as lgb
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score

from docking.refine import beacon
from docking.refine.choice._site_inputs import Receptor


ROOT = Path("build/frontier")


def prepare(directory):
    try:
        with np.load(directory / "coordinates.npz") as data:
            reference = data["references_A"][int(data["primary_reference"])]
            elements = np.array([gemmi.Element(element).atomic_number for element in data["ccd_elements"]])
        family = json.loads((directory / "preparation.json").read_text())["accession"].split("-")[0]
        labels = beacon.element_classes(elements)
        if len(reference) < 6 or not np.any(labels):
            return None
        rng = np.random.default_rng(int(hashlib.sha256(directory.name.encode()).hexdigest()[:8], 16))
        low, high = reference.min(0), reference.max(0)
        center, size = (low + high) / 2, np.maximum(20., high - low + 8.)
        points = np.concatenate((reference, reference + rng.normal(0, .36, reference.shape),
                                 reference + rng.normal(0, .85, reference.shape),
                                 reference + rng.normal(0, 1.5, reference.shape),
                                 reference + rng.normal(0, 2.4, reference.shape),
                                 center + rng.uniform(-.5, .5, (2 * len(reference), 3)) * size))
        distance, nearest = cKDTree(reference).query(points)
        target = np.where(distance <= .85, labels[nearest], 0)
        receptor = Receptor.from_cif(directory / "receptor.cif")
        values = beacon.point_features(receptor, points, center, size)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite receptor point features")
        return directory.name, family, values, target
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        return directory.name, "failed", str(error), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    blocked = set(json.loads((ROOT / "train-excluded.json").read_text()))
    blocked.update((ROOT / "aligndock/exclude.txt").read_text().splitlines())
    paths = [path for path in args.corpus.iterdir()
             if (path / "preparation.json").is_file() and path.name[:4] not in blocked]
    paths.sort(key=lambda path: hashlib.sha256(("beacon17" + path.name).encode()).digest())
    if args.limit:
        paths = paths[:args.limit]
    train, valid, failures = [], [], []
    print("external complexes", len(paths), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(prepare, paths, chunksize=8), 1):
            if row is not None and row[1] == "failed":
                failures.append((row[0], row[2]))
            elif row is not None:
                partition = int(hashlib.sha256(("quay-family17" + row[1]).encode()).hexdigest()[:8], 16) % 5
                (valid if partition == 0 else train).append(row)
            if i % 500 == 0:
                print("prepared", i, "train", len(train), "validation", len(valid), "failures", len(failures), flush=True)
    tx, ty = np.concatenate([r[2] for r in train]), np.concatenate([r[3] for r in train])
    vx, vy = np.concatenate([r[2] for r in valid]), np.concatenate([r[3] for r in valid])
    a = lgb.Dataset(tx, ty)
    b = lgb.Dataset(vx, vy, reference=a)
    params = dict(objective="multiclass", num_class=1 + len(beacon.ELEMENT_GROUPS), metric="multi_logloss",
                  num_leaves=31, max_depth=8, min_data_in_leaf=100, learning_rate=.075, max_bin=63,
                  feature_fraction=.85, bagging_fraction=.85, bagging_freq=1, lambda_l2=3.,
                  num_threads=args.threads, seed=17, verbosity=-1)
    print("training points", len(tx), "validation points", len(vx), "features", tx.shape[1], flush=True)
    model = lgb.train(params, a, num_boost_round=120, valid_sets=[b],
                      callbacks=[lgb.log_evaluation(10), lgb.early_stopping(15)])
    model.save_model(str(ROOT / "beacon.txt"), num_iteration=model.best_iteration)
    score = model.predict(vx, num_threads=args.threads)
    receipt = dict(training=[row[0] for row in train], validation=[row[0] for row in valid], failures=failures,
                   training_points=len(tx), validation_points=len(vx), features=tx.shape[1], trees=model.best_iteration,
                   accuracy=float(np.mean(score.argmax(1) == vy)),
                   occupancy_ap=float(average_precision_score(vy != 0, 1. - score[:, 0])),
                   class_ap=[float(average_precision_score(vy == j, score[:, j])) for j in range(1, score.shape[1])],
                   class_base_rate=[float(np.mean(vy == j)) for j in range(score.shape[1])])
    (ROOT / "beacon.json").write_text(json.dumps(receipt, indent=2))
    print({k: v for k, v in receipt.items() if k not in ("training", "validation", "failures")}, flush=True)


if __name__ == "__main__":
    main()
