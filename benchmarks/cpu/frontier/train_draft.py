"""Train the early candidate scorer on external cross-docking archives."""

import argparse
from pathlib import Path
import hashlib
import json

import lightgbm as lgb
import numpy as np

from docking.refine import draft


ROOT = Path("build/frontier")


def load(limit):
    blocked = set(json.loads((ROOT / "train-excluded.json").read_text()))
    blocked.update((ROOT / "aligndock/exclude.txt").read_text().splitlines())
    paths = sorted((ROOT / "quay").glob("*.npz"), key=lambda p: hashlib.sha256(p.stem.encode()).digest())
    train, valid = [], []
    for path in paths:
        if path.name.endswith(".tmp.npz"):
            continue
        assert all(key[:4] not in blocked for key in path.stem.split("__"))
        with np.load(path) as data:
            x = draft.from_quay(data["features"])
            y = data["rmsd"]
            family = str(data["family"]).split("-")[0]
            baseline = int(data["base"])
        rows = valid if int(hashlib.sha256(("quay-family17" + family).encode()).hexdigest()[:8], 16) % 5 == 0 else train
        rows.append((x, y, baseline, path.stem))
        if limit and len(train) + len(valid) >= limit:
            break
    return train, valid


def flatten(rows):
    x = np.concatenate([row[0] for row in rows])
    rmsd = np.concatenate([row[1] for row in rows])
    labels = np.select([rmsd <= 2, rmsd <= 3, rmsd <= 4, rmsd <= 6], [4, 3, 2, 1], default=0)
    return x, labels, [len(row[1]) for row in rows]


def fit(train, valid, args):
    x, y, group = flatten(train)
    vx, vy, groups = flatten(valid)
    dataset = lgb.Dataset(x, y, group=group)
    validation = lgb.Dataset(vx, vy, group=groups, reference=dataset)
    parameters = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 9, 24],
                      label_gain=[0., .12, .35, .65, 1.], lambdarank_truncation_level=30,
                      learning_rate=.045, num_leaves=31, max_depth=8, min_data_in_leaf=100,
                      feature_fraction=.9, bagging_fraction=.85, bagging_freq=1,
                      lambda_l2=3., max_bin=63, num_threads=args.threads, seed=17, verbosity=-1)
    model = lgb.train(parameters, dataset, num_boost_round=240, valid_sets=[validation],
                      callbacks=[lgb.log_evaluation(40)])
    options = []
    for rounds in (40, 80, 120, 180, 240):
        scores = model.predict(vx, num_iteration=rounds, num_threads=args.threads)
        hits = np.zeros(4, dtype=int)
        offset = 0
        for _, rmsd, _, _ in valid:
            selected = np.argsort(-scores[offset:offset + len(rmsd)])
            offset += len(rmsd)
            hits += [int(rmsd[selected[:k]].min() <= 2) for k in (1, 9, 24, 64)]
        options.append((int(hits[2]), int(hits[0]), -rounds, hits.tolist()))
        print("trees", rounds, "valid top1/9/24/64", hits.tolist(), flush=True)
    _, _, negative_rounds, hits = max(options)
    rounds = -negative_rounds
    baseline = sum(row[1][row[2]] <= 2 for row in valid)
    oracle = sum(row[1].min() <= 2 for row in valid)
    print("validation cases", len(valid), "baseline", int(baseline), "oracle", int(oracle),
          "learned", hits, flush=True)
    model.save_model(str(ROOT / f"draft{args.suffix}.txt"), num_iteration=rounds)
    (ROOT / f"draft{args.suffix}.json").write_text(json.dumps(dict(
        training=[row[3] for row in train], validation=[row[3] for row in valid],
        rounds=rounds, hits=hits, baseline=int(baseline), oracle=int(oracle)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--suffix", default="-expanded")
    args = parser.parse_args()
    train, valid = load(args.limit)
    fit(train, valid, args)
