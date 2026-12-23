"""Train an order-independent native-environment shortlist ranker on external archives."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from docking.refine import flotilla


ROOT = Path("build/frontier")
SOURCES = {"spinnaker": 24, "quay": 9, "ballast-redocks": 9}


def validation_family(family):
    return int(hashlib.sha256(("quay-family17" + family).encode()).hexdigest()[:8], 16) % 5 == 0


def marker_dropout(source, key, probability):
    value = int.from_bytes(hashlib.sha256(f"flotilla-marker17/{source}/{key}".encode()).digest()[:8], "big")
    return value / 2**64 < probability


def blocked_endpoints(root):
    blocked = set(json.loads((root / "train-excluded.json").read_text()))
    blocked.update((root / "aligndock/exclude.txt").read_text().splitlines())
    # These exclusions were prepared for the complete endpoint panel. Also
    # account for explicit PDB identifiers in the available benchmark rosters.
    for roster in (root / "roster.json", root / "aligndock-roster.json", root / "allowed/roster.json",
                   root / "tessera-boxes.json"):
        if roster.is_file():
            for row in json.loads(roster.read_text()):
                for endpoint in row["key"].split("__"):
                    prefix = endpoint.split("_")[0]
                    if len(prefix) == 4 and prefix[0].isdigit() and prefix.isalnum():
                        blocked.add(prefix)
    return {key.strip().upper() for key in blocked if key.strip()}


def prepare(request):
    source, path = request
    try:
        with np.load(path, allow_pickle=False) as data:
            if "atom_environment" not in data:
                return source, path.stem, "no atom environment"
            family = str(data["family"]).split("-")[0]
            rmsd = np.asarray(data["shortlist_rmsd"], dtype=np.float32)
            if (not family or rmsd.shape != (SOURCES[source],) or not np.isfinite(rmsd).all()
                    or np.any(rmsd < 0)):
                return source, path.stem, "invalid family or RMSD"
            marker = source != "ballast-redocks"
            geometry = data["shortlist"][:, :flotilla.MARKER_WIDTH] if marker else None
            values = flotilla.summarize(data["atom_environment"], geometry)
        if len(values) != len(rmsd):
            return source, path.stem, "pose count mismatch"
        return source, path.stem, dict(source=source, key=path.stem, family=family, rmsd=rmsd,
                                       values=values, marker=marker)
    except (OSError, ValueError, KeyError, IndexError) as error:
        return source, path.stem, f"{type(error).__name__}: {error}"


def read_rows(args):
    blocked = blocked_endpoints(args.root)
    counts, excluded, failed = Counter(), Counter(), Counter()
    requests = []
    for source in SOURCES:
        directory = args.root / source
        if not directory.is_dir():
            raise ValueError(f"Missing external archives at {directory}")
        for path in directory.glob("*.npz"):
            if path.name.endswith(".tmp.npz"):
                continue
            if any(endpoint[:4].upper() in blocked for endpoint in path.stem.split("__")):
                excluded[source] += 1
                continue
            requests.append((source, path))
    requests.sort(key=lambda item: hashlib.sha256(("flotilla17/" + item[0] + "/" + item[1].stem).encode()).digest())
    if args.limit:
        requests = requests[:args.limit]
    train, valid = [], []
    failures = []
    dropped = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (source, key, row) in enumerate(pool.map(prepare, requests, chunksize=12), 1):
            if isinstance(row, str):
                failed[source] += 1
                failures.append((source, key, row))
            else:
                counts[source] += 1
                if validation_family(row["family"]):
                    valid.append(row)
                else:
                    if row["marker"] and marker_dropout(source, key, args.marker_dropout):
                        row["values"][:, flotilla.MARKER_START:] = 0.
                        dropped += 1
                    train.append(row)
            if i % 2000 == 0:
                print("prepared", i, "of", len(requests), "train", len(train), "validation", len(valid), flush=True)
    print("sources", dict(counts), "excluded", dict(excluded), "skipped", dict(failed),
          "marker dropout groups", dropped, flush=True)
    return train, valid, dict(sources=dict(counts), excluded=dict(excluded), skipped=dict(failed),
                              failures=failures, dropped=dropped, blocked=sorted(blocked))


def flatten(rows):
    values = np.concatenate([row.pop("values") for row in rows], axis=0)
    distance = np.concatenate([row["rmsd"] for row in rows])
    labels = np.select([distance <= 2., distance <= 3., distance <= 4., distance <= 6.],
                       [4, 3, 2, 1], default=0).astype(np.int32)
    groups = np.array([len(row["rmsd"]) for row in rows], dtype=np.int32)
    return values, labels, groups


def validation_metrics(rows, values, predictions, *, site=False):
    counters = {}
    offset = 0
    for row in rows:
        rmsd = row["rmsd"]
        end = offset + len(rmsd)
        if not site or row["marker"]:
            index = flotilla.choose(values[offset:end], predictions[offset:end])
            for key in ("all", row["source"]):
                result = counters.setdefault(key, dict(cases=0, baseline=0, oracle=0, hits=0, rmsd=0.))
                result["cases"] += 1
                result["baseline"] += int(rmsd[0] <= 2.)
                result["oracle"] += int(rmsd.min() <= 2.)
                result["hits"] += int(rmsd[index] <= 2.)
                result["rmsd"] += float(rmsd[index])
        offset = end
    for result in counters.values():
        result["mean_rmsd"] = result.pop("rmsd") / result["cases"]
    return counters


def fit(train, valid, args, preparation):
    import lightgbm as lgb

    if not train or not valid:
        raise ValueError("Both training and held-out families are required")
    train_families = Counter(row["family"] for row in train)
    valid_families = {row["family"] for row in valid}
    if train_families.keys() & valid_families:
        raise ValueError("Training and validation families overlap")
    tx, ty, tg = flatten(train)
    vx, vy, vg = flatten(valid)
    weights = np.repeat([1. / np.sqrt(train_families[row["family"]]) for row in train], tg).astype(np.float32)
    weights /= weights.mean()
    a = lgb.Dataset(tx, ty, group=tg, weight=weights, feature_name=list(flotilla.FEATURE_NAMES))
    b = lgb.Dataset(vx, vy, group=vg, reference=a, feature_name=list(flotilla.FEATURE_NAMES))
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 5],
                  label_gain=[0., .12, .35, .65, 1.], learning_rate=.055, num_leaves=31,
                  max_depth=8, min_data_in_leaf=100, feature_fraction=.7, bagging_fraction=.8,
                  bagging_freq=1, lambda_l2=3., max_bin=63, num_threads=args.threads,
                  deterministic=True, force_col_wise=True, seed=17, verbosity=-1)
    print("train", len(train), len(tx), "validation", len(valid), len(vx), "width", flotilla.WIDTH, flush=True)
    model = lgb.train(params, a, num_boost_round=args.rounds, valid_sets=[b],
                      callbacks=[lgb.log_evaluation(args.check_every)])
    del tx, ty, tg, weights, a, b

    box = vx.copy()
    box[:, flotilla.MARKER_START:] = 0.
    trials, best = [], None
    for trees in sorted(set(range(args.check_every, args.rounds + 1, args.check_every)) | {args.rounds}):
        site_prediction = model.predict(vx, num_iteration=trees, num_threads=args.threads)
        box_prediction = model.predict(box, num_iteration=trees, num_threads=args.threads)
        site = validation_metrics(valid, vx, site_prediction, site=True)
        marker_free = validation_metrics(valid, box, box_prediction)
        heads = [head["all"] for head in (site, marker_free) if head]
        criterion = (sum(head["hits"] / head["cases"] for head in heads) / len(heads),
                     -sum(head["mean_rmsd"] for head in heads), -trees)
        trial = dict(trees=trees, site=site, box=marker_free)
        trials.append(trial)
        print("validation", trees, "site", site.get("all"), "box", marker_free["all"], flush=True)
        if best is None or criterion > best[0]:
            best = criterion, trial
    result = best[1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    target = args.output.with_suffix(".tmp")
    model.save_model(str(target), num_iteration=result["trees"])
    target.replace(args.output)
    receipt = dict(training=[(row["source"], row["key"], row["family"]) for row in train],
                   validation=[(row["source"], row["key"], row["family"]) for row in valid],
                   preparation=preparation, width=flotilla.WIDTH, feature_names=flotilla.FEATURE_NAMES,
                   marker_dropout=args.marker_dropout, family_split="quay-family17",
                   training_families=len(train_families), validation_families=len(valid_families),
                   trees=result["trees"], results=result, trials=trials,
                   model_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    args.output.with_suffix(".json").write_text(json.dumps(receipt, indent=2))
    print("selected", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=180)
    parser.add_argument("--check-every", type=int, default=30)
    parser.add_argument("--marker-dropout", type=float, default=.4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if (not 1 <= args.workers <= 256 or not 1 <= args.threads <= 256 or args.rounds <= 0
            or args.check_every <= 0 or args.limit < 0 or not 0 <= args.marker_dropout <= 1):
        parser.error("Invalid training settings")
    args.output = args.output or args.root / "flotilla.txt"
    train, valid, preparation = read_rows(args)
    fit(train, valid, args, preparation)


if __name__ == "__main__":
    main()
