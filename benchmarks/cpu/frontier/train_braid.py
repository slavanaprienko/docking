"""Fit Braid on actual Sieve unions and select a held-out top-pose policy."""

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import tempfile

import lightgbm as lgb
import numpy as np
from scipy.spatial.distance import cdist

from docking.refine import braid
from .train_sieve import held_out


ROUNDS = (40, 80, 120, 180, 240)
WEIGHTS = (1.6, 3.2, 6.4)


def inspect(path, pair, family, arm):
    with np.load(path) as data:
        if (str(data["format"]), str(data["pair"]), str(data["family"]), str(data["arm"])) != (braid.VERSION, pair, family, arm):
            raise ValueError(f"Unexpected Braid archive identity: {path}")
        values, rmsd = data["features"], data["rmsd"]
        indices = data["indices"]
        if (values.ndim != 2 or values.dtype != np.float16 or len(values) != len(rmsd) or len(indices) != len(values)
                or len(np.unique(indices)) != len(indices) or not np.isfinite(values).all() or not np.isfinite(rmsd).all()):
            raise ValueError(f"Incomplete Braid union: {path}")
        return dict(path=path, pair=pair, family=family, arm=arm, count=len(values), width=values.shape[1])


def read(root, checkpoint):
    plan = json.loads((root / "plan.json").read_text())
    if plan["format"] != braid.VERSION or plan["feature_sha256"] != braid.feature_signature():
        raise ValueError("Unexpected Braid feature schema")
    training_families = set(plan["validation_sieve_training_families"])
    selection_families = set(plan["validation_sieve_selection_families"])
    if training_families & selection_families or any(held_out(family) for family in training_families) or any(not held_out(family) for family in selection_families):
        raise ValueError("Sieve checkpoint does not preserve the registered accession split")
    blocked = set(plan["blocked"])
    train, valid, refit, missing = [], [], [], []
    for row in plan["pairs"]:
        pair, family = row["pair"], row["family"]
        if any(key[:4] in blocked for key in pair.split("__")):
            raise ValueError("Inference endpoint present in Braid generation plan")
        for arm in plan["arms"]:
            name = pair + "." + arm + ".npz"
            primary = root / "validation" / name
            if primary.is_file():
                case = inspect(primary, pair, family, arm)
                # Align Braid's split exactly to the Sieve validation split.
                # Additional families absent from the Sieve checkpoint can
                # be used only on their original registered split.
                (valid if held_out(family) else train).append(case)
            else:
                missing.append((pair, arm, "validation"))
            if "refit" in plan["variants"]:
                path = root / "refit" / name
                if path.is_file():
                    refit.append(inspect(path, pair, family, arm))
                else:
                    missing.append((pair, arm, "refit"))
    if missing and not checkpoint and not (root / "finished").exists():
        raise ValueError("Braid generation is incomplete; wait or explicitly train a checkpoint")
    if not train or not valid:
        raise ValueError("Require distinct training and validation accessions")
    if {row["family"] for row in valid} & training_families:
        raise ValueError("Braid validation families were used to fit the frozen Sieve checkpoint")
    return train, valid, refit, missing, plan


def flatten(rows, path):
    """Stream each compact case into one disk-backed LightGBM feature matrix."""
    groups = [row["count"] for row in rows]
    width = rows[0]["width"]
    if any(row["width"] != width for row in rows):
        raise ValueError("Braid cache feature widths disagree")
    matrix = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(sum(groups), width))
    labels = np.empty(len(matrix), dtype=np.int8)
    begin = 0
    for row in rows:
        end = begin + row["count"]
        with np.load(row["path"]) as data:
            matrix[begin:end] = data["features"]
            rmsd = data["rmsd"]
            labels[begin:end] = np.select([rmsd <= 2., rmsd <= 3., rmsd <= 4., rmsd <= 6.], [4, 3, 2, 1], default=0)
        begin = end
    matrix.flush()
    return matrix, labels, groups


def metrics(good, order):
    return dict(top1=int(good[order[:1]].any()), top9=int(good[order[:9]].any()), top24=int(good[order[:24]].any()))


def validate(model, rows, values, threads):
    predictions = {rounds: model.predict(values, num_iteration=rounds, num_threads=threads) for rounds in ROUNDS}
    options = {(rounds, weight, first): defaultdict(Counter) for rounds in ROUNDS for weight in WEIGHTS for first in (False, True)}
    baseline = defaultdict(Counter)
    begin = 0
    for row in rows:
        end = begin + row["count"]
        with np.load(row["path"]) as data:
            xyz, rmsd, evidence, preference, correction = (data[name] for name in ("xyz", "rmsd", "evidence", "preference", "correction"))
            raw_oracle, cold_oracle = bool(data["raw_oracle"]), bool(data["cold_oracle"])
        good, arm = rmsd <= 2., row["arm"]
        oracle = bool(good.any())
        base = dict(cases=1, raw=int(raw_oracle), cold=int(cold_oracle), union=int(oracle))
        if oracle:
            flat = xyz.reshape(len(xyz), -1).astype(float)
            squared = cdist(flat, flat, metric="sqeuclidean") / xyz.shape[1]
            base.update(metrics(good, braid.order(xyz, evidence, preference, correction, np.zeros(len(xyz)), 0., False, squared=squared)))
        else:
            base.update(top1=0, top9=0, top24=0)
        for name in (arm, "all"):
            baseline[name].update(base)
        for (rounds, weight, first), report in options.items():
            result = dict(cases=1, union=int(oracle), top1=0, top9=0, top24=0)
            if oracle:
                order = braid.order(xyz, evidence, preference, correction, predictions[rounds][begin:end], weight, first, squared=squared)
                result.update(metrics(good, order))
            for name in (arm, "all"):
                report[name].update(result)
        begin = end
    results = []
    for (rounds, weight, first), report in options.items():
        item = dict(rounds=rounds, weight=weight, first=first, metrics={arm: dict(counts) for arm, counts in report.items()})
        results.append(item)
        print("held-out", item, flush=True)
    # Actual diverse shortlist performance is the validation endpoint, rather
    # than a raw ranking metric which cannot account for the coverage rule.
    chosen = max(results, key=lambda item: (item["metrics"]["all"]["top1"], item["metrics"]["all"]["top9"],
                                             item["metrics"]["all"]["top24"], -item["rounds"], -item["weight"], not item["first"]))
    return chosen, results, {arm: dict(counts) for arm, counts in baseline.items()}


def row_receipts(rows):
    return [{name: row[name] for name in ("pair", "family", "arm", "count")} for row in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Braid exact-union feature cache")
    parser.add_argument("--model", type=Path, required=True, help="New final Braid LightGBM .txt model")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--scratch", type=Path, help="Disk for temporary float32 memmapped features")
    parser.add_argument("--checkpoint", action="store_true", help="Train on completed cache cases only")
    args = parser.parse_args(argv)
    validation_model = args.model.with_name(args.model.stem + "-validation" + args.model.suffix)
    if args.threads < 1 or any(path.exists() for path in (args.model, args.model.with_suffix(".json"), validation_model, validation_model.with_suffix(".json"))):
        parser.error("Choose new model paths and positive thread count")
    train, valid, refit, missing, plan = read(args.input, args.checkpoint)
    if "refit" in plan["variants"] and not refit:
        parser.error("Deployment refit requested but no refit-union cache exists")
    print("training", len(train), "validation", len(valid), "refit", len(refit), "missing", len(missing), flush=True)
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 9, 24],
                  label_gain=[0., .08, .28, .6, 1.], lambdarank_truncation_level=32,
                  learning_rate=.04, num_leaves=31, max_depth=8, min_data_in_leaf=80,
                  feature_fraction=.75, bagging_fraction=.85, bagging_freq=1, lambda_l2=4., max_bin=63,
                  num_threads=args.threads, seed=17, deterministic=True, force_col_wise=True, verbosity=-1)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        scratch = Path(directory)
        xt, yt, gt = flatten(train, scratch / "train.npy")
        xv, yv, gv = flatten(valid, scratch / "valid.npy")
        a, b = lgb.Dataset(xt, yt, group=gt), lgb.Dataset(xv, yv, group=gv)
        b.set_reference(a)
        model = lgb.train(params, a, num_boost_round=max(ROUNDS), valid_sets=[b], callbacks=[lgb.log_evaluation(40)])
        chosen, options, baseline = validate(model, valid, xv, args.threads)
        print("chosen", chosen, "physical-only", baseline, flush=True)
        model.save_model(str(validation_model), num_iteration=chosen["rounds"])
        receipt = dict(format=braid.VERSION, feature_sha256=braid.feature_signature(),
                       generation_plan_sha256=hashlib.sha256((args.input / "plan.json").read_bytes()).hexdigest(),
                       weights_sha256=plan["weights_sha256"], native_sha256=plan["native_sha256"],
                       feature_width=xt.shape[1], rounds=chosen["rounds"], weight=chosen["weight"], first=chosen["first"],
                       held_out=chosen["metrics"], physical_only=baseline, options=options, parameters=params,
                       training=row_receipts(train), validation=row_receipts(valid), missing=missing,
                       validation_protocol="Braid and Sieve weights exclude validation accessions; Sieve policy was selected on these accessions")
        validation_receipt = dict(receipt, model_sha256=hashlib.sha256(validation_model.read_bytes()).hexdigest(),
                                  sieve_sha256=plan["variants"]["validation"], final_fit="training families only")
        validation_model.with_suffix(".json").write_text(json.dumps(validation_receipt, indent=2) + "\n")
        del model, a, b, xt, yt, gt, xv, yv, gv
        gc.collect()
        (scratch / "train.npy").unlink()
        (scratch / "valid.npy").unlink()
        deployment = refit if refit else train + valid
        variant = "refit" if refit else "validation"
        x, y, groups = flatten(deployment, scratch / "final.npy")
        final = lgb.train(params, lgb.Dataset(x, y, group=groups), num_boost_round=chosen["rounds"])
        final.save_model(str(args.model))
        del final, x, y, groups
    receipt.update(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), sieve_sha256=plan["variants"][variant],
                   validation_model_sha256=validation_receipt["model_sha256"], final_fit=f"all available external {variant} unions",
                   final_rows=row_receipts(deployment))
    args.model.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
