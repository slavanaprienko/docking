"""Fit full-archive Sieve ranking and select its fixed-budget preservation policy."""

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.spatial.distance import cdist

from docking.refine import precision, sieve


ROUNDS = (40, 80, 120, 180, 240)
DIVERSITY = (0., .6, 1.0, 1.4)


def held_out(family):
    return int(hashlib.sha256(("sieve-family-17/" + family).encode()).hexdigest()[:8], 16) % 5 == 0


def load(path):
    with np.load(path) as data:
        if str(data["feature_version"]) != sieve.VERSION:
            raise ValueError(f"Unexpected Sieve feature format: {path}")
        family, pair, arm = (str(data[name]) for name in ("family", "pair", "arm"))
        x, rmsd, xyz, ordinary = (data[name] for name in ("features", "rmsd", "poses_A", "ordinary"))
        if len(x) != len(rmsd) or len(x) != len(xyz) or not all(np.isfinite(a).all() for a in (x, rmsd, xyz)):
            raise ValueError(f"Incomplete full archive: {path}")
        if not np.array_equal(ordinary, precision.candidates(data["evidence"], data["preference"])):
            raise ValueError(f"Ordinary candidate subset differs: {path}")
    return dict(x=x, rmsd=rmsd, xyz=xyz, ordinary=ordinary, family=family, pair=pair, arm=arm)


def read(root, checkpoint):
    plan = json.loads((root / "training-plan.json").read_text())
    if plan["format"] != sieve.VERSION:
        raise ValueError("Incompatible Sieve generation plan")
    blocked = set(plan["blocked"])
    train, valid, missing = [], [], []
    for case in plan["pairs"]:
        pair, family = case["pair"], case["family"]
        if any(endpoint[:4] in blocked for endpoint in pair.split("__")):
            raise ValueError("Benchmark endpoint in Sieve training plan")
        for arm in plan["arms"]:
            path = root / "archives" / (pair + "." + arm + ".npz")
            if not path.is_file():
                missing.append((pair, arm))
                continue
            row = load(path)
            if (row["pair"], row["family"], row["arm"]) != (pair, family, arm):
                raise ValueError("Archive identity differs from generation plan")
            if held_out(family):
                valid.append(row)
            else:
                # Training consumes complete feature and label lists, not
                # raw coordinate geometry, after archive integrity checks.
                del row["xyz"]
                train.append(row)
    if missing and not checkpoint and not (root / "finished").exists():
        raise ValueError("Generation is incomplete; wait or explicitly train a checkpoint")
    if not train or not valid:
        raise ValueError("Sieve requires distinct training and validation accessions")
    return train, valid, missing, plan


def flatten(rows):
    x = np.concatenate([row["x"] for row in rows])
    rmsd = np.concatenate([row["rmsd"] for row in rows])
    labels = np.select([rmsd <= 2., rmsd <= 3., rmsd <= 4., rmsd <= 6.], [4, 3, 2, 1], default=0).astype(np.int8)
    return x, labels, [len(row["rmsd"]) for row in rows]


def validate(model, rows, values, threads, additional):
    """Select by held-out geometric coverage of ordinary plus the fixed extra budget."""
    predictions = {rounds: model.predict(values, num_iteration=rounds, num_threads=threads) for rounds in ROUNDS}
    measures = {(rounds, diversity): defaultdict(Counter) for rounds in ROUNDS for diversity in DIVERSITY}
    begin = 0
    for row in rows:
        rmsd, xyz, ordinary, arm = (row[name] for name in ("rmsd", "xyz", "ordinary", "arm"))
        end = begin + len(rmsd)
        good = rmsd <= 2.
        base = bool(good[ordinary].any())
        oracle = bool(good.any())
        flat = xyz.reshape(len(xyz), -1)
        distances = cdist(flat, flat) / np.sqrt(xyz.shape[1]) if oracle and not base else None
        for rounds in ROUNDS:
            for diversity in DIVERSITY:
                # Success and failure are already fixed when the ordinary
                # subset contains a hit, or the full native archive has none.
                if oracle and not base:
                    retained, _ = sieve.select(xyz, predictions[rounds][begin:end], ordinary,
                                               additional=additional, diversity=diversity, distances=distances)
                    hit = bool(good[retained].any())
                else:
                    hit = base
                for name in (arm, "all"):
                    measures[rounds, diversity][name].update(cases=1, ordinary=int(base), full=int(oracle), retained=int(hit), rescued=int(hit and not base))
        begin = end
    options = []
    for (rounds, diversity), results in measures.items():
        summary = {name: dict(value) for name, value in results.items()}
        options.append(dict(rounds=rounds, diversity=diversity, coverage=summary))
        print("held-out", rounds, diversity, summary, flush=True)
    # The primary optimization target is extra covered cases at exactly the
    # same retained budget. A deterministic tie favors the smaller model.
    chosen = max(options, key=lambda item: (item["coverage"]["all"]["rescued"], -item["rounds"], item["diversity"]))
    return chosen, options


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Full-archive Sieve generation directory")
    parser.add_argument("--model", type=Path, required=True, help="New LightGBM .txt model")
    parser.add_argument("--additional", type=int, default=sieve.ADDITIONAL)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--checkpoint", action="store_true", help="Fit only completed external archives")
    args = parser.parse_args(argv)
    validation_model = args.model.with_name(args.model.stem + "-validation" + args.model.suffix)
    if (not 1 <= args.additional <= 376 or args.threads < 1 or any(path.exists() for path in
            (args.model, args.model.with_suffix(".json"), validation_model, validation_model.with_suffix(".json")))):
        parser.error("Choose a new model path and a valid fixed candidate budget")
    train, valid, missing, plan = read(args.input, args.checkpoint)
    print("training", len(train), "validation", len(valid), "missing or rejected", len(missing), flush=True)
    xt, yt, gt = flatten(train)
    xv, yv, gv = flatten(valid)
    a = lgb.Dataset(xt, yt, group=gt, free_raw_data=True)
    b = lgb.Dataset(xv, yv, group=gv, reference=a, free_raw_data=True)
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[9, 32, 128],
                  label_gain=[0., .06, .2, .5, 1.], lambdarank_truncation_level=args.additional + 20,
                  learning_rate=.045, num_leaves=31, max_depth=8, min_data_in_leaf=100,
                  feature_fraction=.9, bagging_fraction=.85, bagging_freq=1, lambda_l2=3., max_bin=63,
                  num_threads=args.threads, seed=17, deterministic=True, force_col_wise=True, verbosity=-1)
    model = lgb.train(params, a, num_boost_round=max(ROUNDS), valid_sets=[b], callbacks=[lgb.log_evaluation(40)])
    chosen, options = validate(model, valid, xv, args.threads, args.additional)
    print("selected", chosen, flush=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(validation_model), num_iteration=chosen["rounds"])
    receipt = dict(format=sieve.VERSION,
                   plan_sha256=hashlib.sha256((args.input / "training-plan.json").read_bytes()).hexdigest(),
                   native=json.loads((args.input / "native.json").read_text()),
                   feature_width=xt.shape[1], additional=args.additional, diversity=chosen["diversity"],
                   rounds=chosen["rounds"], held_out=chosen["coverage"], options=options,
                   training=[dict(pair=row["pair"], arm=row["arm"], family=row["family"], candidates=len(row["rmsd"])) for row in train],
                   validation=[dict(pair=row["pair"], arm=row["arm"], family=row["family"], candidates=len(row["rmsd"])) for row in valid],
                   missing=missing, parameters=params)
    validation_receipt = dict(receipt, model_sha256=hashlib.sha256(validation_model.read_bytes()).hexdigest(),
                              final_fit="training families only; held-out families used to select rounds and diversity")
    validation_model.with_suffix(".json").write_text(json.dumps(validation_receipt, indent=2) + "\n")
    del model, a, b, xt, yt, gt, xv, yv, gv
    gc.collect()
    x, y, groups = flatten(train + valid)
    final = lgb.train(params, lgb.Dataset(x, y, group=groups), num_boost_round=chosen["rounds"])
    final.save_model(str(args.model))
    receipt.update(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                   final_fit="all available external families after held-out selection",
                   validation_checkpoint_sha256=validation_receipt["model_sha256"])
    args.model.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
