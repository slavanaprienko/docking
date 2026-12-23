"""Train a paired-search union ranker and an out-of-fold incumbent-replacement gate."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from docking.refine import flotilla, weft_rank
from train_flotilla import ROOT, blocked_endpoints, validation_family


def partition(prefix, family, folds):
    return int(hashlib.sha256((prefix + family).encode()).hexdigest()[:8], 16) % folds


def read_rows(root, directory):
    blocked = blocked_endpoints(root)
    roster = json.loads((directory / "roster.json").read_text())
    config = json.loads((directory / "configuration.json").read_text())
    train, calibration, test, missing = [], [], [], []
    seen = set()
    for record in roster:
        key = record["pair"]
        if key in seen or any(endpoint[:4].upper() in blocked for endpoint in key.split("__")) or Path(key).name != key:
            raise ValueError("Invalid or excluded training pair")
        seen.add(key)
        path = directory / (key + ".npz")
        if not path.exists():
            missing.append(key)
            continue
        data = weft_rank.read_pair(path, labels=True)
        family = data["family"]
        if (data["configuration"] != config or family != record["family"] or data["budget"] != record["budget"]
                or data["rotors"] != record["rotors"] or validation_family(family) != record["validation"]):
            raise ValueError(f"Paired archive metadata differs from the external roster: {key}")
        arms = data["arms"]
        labels = [np.asarray(arms[label]["rmsd"], dtype=np.float32) for label in weft_rank.ARMS]
        if any(value.shape != (weft_rank.POSES,) or not np.isfinite(value).all() or (value < 0.).any() for value in labels):
            raise ValueError(f"Invalid external labels for {key}")
        pool = weft_rank.pair_features(arms, data["diagnostics"], data["rotors"], data["budget"])
        rmsd = np.concatenate(labels)[pool.original_indices]
        row = dict(key=key, family=family, pool=pool, rmsd=rmsd,
                   control_oracle=int(labels[0].min() <= 2.), weft_oracle=int(labels[1].min() <= 2.))
        if not record["validation"]:
            train.append(row)
        elif partition("weft-pair-calibration17", family, 2) == 0:
            calibration.append(row)
        else:
            test.append(row)
    families = [{row["family"] for row in group} for group in (train, calibration, test)]
    if any(families[i] & families[j] for i in range(3) for j in range(i)) or not all(families):
        raise ValueError("Training, calibration and test require disjoint nonempty family sets")
    return train, calibration, test, missing, config


def fit_ranker(rows, args):
    values = np.concatenate([row["pool"].values for row in rows])
    rmsd = np.concatenate([row["rmsd"] for row in rows])
    labels = np.select([rmsd <= 2., rmsd <= 3., rmsd <= 4., rmsd <= 6.], [4, 3, 2, 1], default=0)
    groups = [len(row["rmsd"]) for row in rows]
    family = Counter(row["family"] for row in rows)
    weights = np.repeat([1. / np.sqrt(family[row["family"]]) for row in rows], groups).astype(np.float32)
    weights /= weights.mean()
    data = lgb.Dataset(values, labels, group=groups, weight=weights, feature_name=list(weft_rank.FEATURE_NAMES))
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 5], label_gain=[0., .12, .35, .65, 1.],
                  learning_rate=.05, num_leaves=15, max_depth=5, min_data_in_leaf=40,
                  feature_fraction=.7, bagging_fraction=.85, bagging_freq=1, lambda_l2=5., max_bin=63,
                  num_threads=args.threads, deterministic=True, force_col_wise=True, seed=17, verbosity=-1)
    return lgb.train(params, data, num_boost_round=args.rounds)


def predict_rows(model, rows, threads):
    values = np.concatenate([row["pool"].values for row in rows])
    scores = model.predict(values, num_threads=threads)
    result, offset = [], 0
    for row in rows:
        pool = row["pool"]
        local = scores[offset:offset + len(row["rmsd"])]
        candidate = flotilla.choose(pool.values, local, pool.xyz)
        result.append(dict(row=row, scores=local, candidate=candidate,
                           **flotilla.gate_margins(local, pool.incumbent, candidate)))
        offset += len(local)
    return result


def fit_gate(train, args):
    """Gate proposals are produced by rankers that never saw their query family."""
    partitions = [partition("weft-pair-oof17", row["family"], args.folds) for row in train]
    proposals = []
    for fold in sorted(set(partitions)):
        fitted = [row for row, group in zip(train, partitions) if group != fold]
        heldout = [row for row, group in zip(train, partitions) if group == fold]
        if not fitted:
            raise ValueError("Not enough training families for out-of-fold gate proposals")
        model = fit_ranker(fitted, args)
        proposals.extend(predict_rows(model, heldout, args.threads))
        print("gate fold", fold, "fit", len(fitted), "proposals", len(heldout), flush=True)
    rows = [proposal for proposal in proposals if proposal["candidate"] != proposal["row"]["pool"].incumbent]
    if not rows:
        return None, proposals
    features, targets = [], []
    for proposal in rows:
        row, candidate = proposal["row"], proposal["candidate"]
        features.append(weft_rank.gate_features(row["pool"], proposal["scores"], candidate))
        targets.append(int(row["rmsd"][candidate] <= 2.) - int(row["rmsd"][row["pool"].incumbent] <= 2.))
    counts = Counter(proposal["row"]["family"] for proposal in rows)
    weights = np.asarray([1. / np.sqrt(counts[proposal["row"]["family"]]) for proposal in rows], dtype=np.float32)
    weights /= weights.mean()
    data = lgb.Dataset(np.stack(features), np.asarray(targets, dtype=np.float32), weight=weights,
                       feature_name=list(weft_rank.GATE_NAMES))
    params = dict(objective="regression", metric="l2", learning_rate=.04, num_leaves=7, max_depth=3,
                  min_data_in_leaf=20, feature_fraction=.6, lambda_l2=10., max_bin=31,
                  num_threads=args.threads, deterministic=True, force_col_wise=True, seed=17, verbosity=-1)
    gate = lgb.train(params, data, num_boost_round=args.gate_rounds)
    print("gate training changed proposals", len(rows), "gain/loss/neutral", dict(Counter(targets)), flush=True)
    return gate, proposals


def add_gate_scores(proposals, gate, threads):
    if gate is not None:
        values = np.stack([weft_rank.gate_features(proposal["row"]["pool"], proposal["scores"], proposal["candidate"])
                           for proposal in proposals])
        for proposal, score in zip(proposals, gate.predict(values, num_threads=threads), strict=True):
            proposal["gate"] = float(score)


def summarize(proposals, rule):
    counts = Counter(cases=len(proposals))
    local = []
    for proposal in proposals:
        row, candidate = proposal["row"], proposal["candidate"]
        pool, rmsd = row["pool"], row["rmsd"]
        incumbent, alternate = pool.incumbent, pool.weft_incumbent
        replacement = weft_rank.accept(rule, proposal[rule["metric"]], proposal["absolute"], candidate, incumbent)
        selected = candidate if replacement else incumbent
        before, after = rmsd[incumbent] <= 2., rmsd[selected] <= 2.
        counts.update(dict(baseline=int(before), weft=int(rmsd[alternate] <= 2.), oracle=int(rmsd.min() <= 2.),
                           control_oracle=row["control_oracle"], weft_oracle=row["weft_oracle"],
                           complementary_oracle=int(not row["control_oracle"] and row["weft_oracle"]),
                           ranked=int(rmsd[candidate] <= 2.), hits=int(after), changed=int(replacement),
                           gains=int(after and not before), losses=int(before and not after),
                           weft_selected=int(pool.origins[selected] == 1)))
        local.append(float(rmsd[selected]))
    result = dict(counts)
    changes = counts["changed"]
    result.update(mean_rmsd=float(np.mean(local)), p_gain=counts["gains"] / changes if changes else None,
                  p_loss=counts["losses"] / changes if changes else None)
    return result


def tune(proposals, gate):
    trials = []
    metrics = ("absolute", "standardized", "gate") if gate is not None else ("absolute", "standardized")
    for metric in metrics:
        values = [proposal[metric] for proposal in proposals if proposal["candidate"] != proposal["row"]["pool"].incumbent]
        thresholds = {0., .03, .08, .15, .3, .5}
        if values:
            thresholds.update(float(value) for value in np.quantile(values, np.linspace(.1, .9, 9)).round(4) if value >= 0.)
        for threshold in [*sorted(thresholds), None]:
            rule = dict(metric=metric, threshold=threshold)
            trials.append(dict(rule=rule, **summarize(proposals, rule)))
    best = max(trials, key=lambda row: (row["hits"], -row["changed"], row["rule"]["metric"] != "gate", -row["mean_rmsd"]))
    return best["rule"], trials


def save(model, output):
    temporary = output.with_suffix(".tmp")
    model.save_model(str(temporary))
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=140)
    parser.add_argument("--gate-rounds", type=int, default=80)
    parser.add_argument("--folds", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.threads <= 256 or args.rounds < 1 or args.gate_rounds < 1 or not 2 <= args.folds <= 10:
        parser.error("Invalid ranker or gate training options")
    directory = args.data or args.root / "weft-pairs"
    output = args.output or args.root / "weft-pair.txt"
    train, calibration, test, missing, config = read_rows(args.root, directory)
    print("external paired groups", len(train), "train", len(calibration), "calibration", len(test), "test",
          len(missing), "missing", "width", len(weft_rank.FEATURE_NAMES), flush=True)
    gate, oof = fit_gate(train, args)
    model = fit_ranker(train, args)
    fitted = predict_rows(model, calibration, args.threads)
    heldout = predict_rows(model, test, args.threads)
    add_gate_scores(fitted, gate, args.threads)
    add_gate_scores(heldout, gate, args.threads)
    rule, trials = tune(fitted, gate)
    result = summarize(heldout, rule)
    print("selected", rule, "calibration", summarize(fitted, rule), "test", result, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    save(model, output)
    gate_path = output.with_name(output.stem + "-gate.txt")
    if gate is not None:
        save(gate, gate_path)
    def inventory(rows):
        return [(row["key"], row["family"]) for row in rows]
    receipt = dict(version=1, rule=rule, model_sha256=weft_rank.sha256(output),
                   gate_sha256=weft_rank.sha256(gate_path) if gate is not None else None,
                   search_configuration=config, training=inventory(train), calibration=inventory(calibration),
                   test=inventory(test), missing=missing, calibration_results=summarize(fitted, rule), test_results=result,
                   oof_ranker=summarize(oof, {"metric": "absolute", "threshold": 0.}), trials=trials,
                   widths=dict(rank=len(weft_rank.FEATURE_NAMES), gate=len(weft_rank.GATE_NAMES)),
                   family_split="quay-family17", calibration_split="weft-pair-calibration17")
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
