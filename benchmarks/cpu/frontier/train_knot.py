"""Compare paired Weft ranking with and without Knot interaction networks."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from benchmarks.cpu.frontier.train_flotilla import ROOT, blocked_endpoints, validation_family
from docking.refine import flotilla, knot, weft_rank


def partition(family):
    return int(hashlib.sha256(("weft-pair-calibration17" + family).encode()).hexdigest()[:8], 16) % 2


def prepare(request):
    record, directory, corpus, ligands, cache, config = request
    key = record["pair"]
    path = directory / f"{key}.npz"
    if not path.is_file():
        return dict(key=key, error="missing paired archive")
    try:
        query, donor = key.split("__")
        data = weft_rank.read_pair(path, labels=True)
        family = data["family"]
        if (data["configuration"] != config or family != record["family"] or data["budget"] != record["budget"]
                or data["rotors"] != record["rotors"] or validation_family(family) != record["validation"]):
            raise ValueError("Paired archive metadata differs from external roster")
        for endpoint in (query, donor):
            actual = json.loads((corpus / endpoint / "preparation.json").read_text())["accession"].split("-")[0]
            if actual != family:
                raise ValueError("External endpoint accession differs from roster")
        receptor = corpus / donor / "receptor.cif"
        ligand = ligands / f"{query}.cif"
        labels = [np.asarray(data["arms"][arm]["rmsd"], dtype=np.float32) for arm in weft_rank.ARMS]
        if any(value.shape != (weft_rank.POSES,) or not np.isfinite(value).all() or np.any(value < 0) for value in labels):
            raise ValueError("Invalid external pair labels")
        pool = weft_rank.pair_features(data["arms"], data["diagnostics"], data["rotors"], data["budget"])
        fingerprints = json.dumps(dict(pair=weft_rank.sha256(path), ligand=weft_rank.sha256(ligand),
                                       receptor=weft_rank.sha256(receptor)), sort_keys=True)
        feature_path = cache / f"{key}.npz"
        begin = time.perf_counter()
        cached = feature_path.is_file()
        if cached:
            with np.load(feature_path, allow_pickle=False) as saved:
                if (str(saved["fingerprints"]) != fingerprints
                        or not np.array_equal(saved["original_indices"], pool.original_indices)):
                    raise ValueError("Cached Knot features differ from the exact paired geometry")
                values = saved["features"]
        else:
            values = knot.Network.from_files(receptor, ligand).transform(pool.xyz, names=data["names"])
            temporary = feature_path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, features=values, fingerprints=fingerprints,
                                original_indices=pool.original_indices)
            temporary.replace(feature_path)
        extended = knot.augmented_pool(pool, values)
        return dict(key=key, family=family, validation=record["validation"], pool=pool, extended=extended,
                    rmsd=np.concatenate(labels)[pool.original_indices], control_oracle=int(labels[0].min() <= 2.),
                    weft_oracle=int(labels[1].min() <= 2.), cached=cached, seconds=time.perf_counter() - begin)
    except (OSError, ValueError, KeyError, RuntimeError, IndexError) as error:
        return dict(key=key, error=f"{type(error).__name__}: {error}")


def collect(args):
    directory = args.data or args.root / "weft-pairs"
    corpus = args.corpus or args.root / "combined-corpus"
    ligands = args.ligands or args.root / "quay-ligands"
    cache = args.cache or args.root / "knot-features"
    config_path = directory / "configuration.json"
    roster_path = directory / "roster.json"
    config = json.loads(config_path.read_text())
    records = json.loads(roster_path.read_text())
    blocked = blocked_endpoints(args.root)
    seen = set()
    for record in records:
        key = record["pair"]
        endpoints = key.split("__")
        if (len(endpoints) != 2 or key in seen or any(Path(endpoint).name != endpoint
                or endpoint[:4].upper() in blocked for endpoint in endpoints)
                or validation_family(record["family"]) != record["validation"]):
            raise ValueError(f"Invalid or excluded external paired endpoint: {key}")
        seen.add(key)
    if args.limit:
        records = records[:args.limit]
    cache.mkdir(parents=True, exist_ok=True)
    manifest = dict(version=1, features=list(knot.FEATURE_NAMES), source_sha256=weft_rank.sha256(Path(knot.__file__)),
                    roster_sha256=weft_rank.sha256(roster_path), config_sha256=weft_rank.sha256(config_path),
                    blocked_sha256=hashlib.sha256("\n".join(sorted(blocked)).encode()).hexdigest())
    path = cache / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != manifest:
        raise ValueError("Knot feature cache belongs to different descriptors or external pairs")
    path.write_text(json.dumps(manifest, indent=2))
    rows, failures = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        requests = [(record, directory, corpus, ligands, cache, config) for record in records]
        for i, result in enumerate(pool.map(prepare, requests, chunksize=2), 1):
            if "error" in result:
                failures.append(result)
                print("failed", result["key"], result["error"], flush=True)
            else:
                rows.append(result)
            if i % 100 == 0:
                print("Knot", i, "of", len(records), "usable", len(rows), flush=True)
    (cache / "receipt.json").write_text(json.dumps(dict(manifest=manifest, requested=len(records),
                                                       accepted=[row["key"] for row in rows], failures=failures), indent=2))
    train, calibration, test = [], [], []
    for row in rows:
        group = train if not row["validation"] else calibration if partition(row["family"]) == 0 else test
        group.append(row)
    families = [{row["family"] for row in group} for group in (train, calibration, test)]
    if not all(families) or any(families[i] & families[j] for i in range(3) for j in range(i)):
        raise ValueError("External training, calibration and test must have disjoint nonempty accessions")
    return train, calibration, test, failures, config, manifest


def fit(rows, feature, names, args):
    import lightgbm as lgb

    values = np.concatenate([row[feature].values for row in rows])
    rmsd = np.concatenate([row["rmsd"] for row in rows])
    labels = np.select([rmsd <= 2., rmsd <= 3., rmsd <= 4., rmsd <= 6.], [4, 3, 2, 1], default=0)
    groups = [len(row["rmsd"]) for row in rows]
    family = Counter(row["family"] for row in rows)
    weights = np.repeat([1. / np.sqrt(family[row["family"]]) for row in rows], groups).astype(np.float32)
    weights /= weights.mean()
    data = lgb.Dataset(values, labels, group=groups, weight=weights, feature_name=list(names))
    # Match the ordinary paired ranker's objective and capacity, so the added
    # descriptors are the controlled difference in the ablation.
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 5], label_gain=[0., .12, .35, .65, 1.],
                  learning_rate=.05, num_leaves=15, max_depth=5, min_data_in_leaf=40,
                  feature_fraction=.7, bagging_fraction=.85, bagging_freq=1, lambda_l2=5., max_bin=63,
                  num_threads=args.threads, deterministic=True, force_col_wise=True, seed=17, verbosity=-1)
    return lgb.train(params, data, num_boost_round=args.rounds)


def proposals(model, rows, feature, threads):
    values = np.concatenate([row[feature].values for row in rows])
    scores = model.predict(values, num_threads=threads)
    result, offset = [], 0
    for row in rows:
        pool = row[feature]
        local = scores[offset:offset + len(pool.xyz)]
        candidate = flotilla.choose(pool.values, local, pool.xyz)
        result.append(dict(row=row, candidate=candidate,
                           **flotilla.gate_margins(local, pool.incumbent, candidate)))
        offset += len(pool.xyz)
    return result


def summary(rows, rule):
    counts = Counter(cases=len(rows))
    distance = []
    for proposal in rows:
        row, candidate = proposal["row"], proposal["candidate"]
        pool, rmsd = row["pool"], row["rmsd"]
        replaced = weft_rank.accept(rule, proposal[rule["metric"]], proposal["absolute"], candidate, pool.incumbent)
        selected = candidate if replaced else pool.incumbent
        before, after = rmsd[pool.incumbent] <= 2., rmsd[selected] <= 2.
        counts.update(dict(baseline=int(before), weft=int(rmsd[pool.weft_incumbent] <= 2.),
                           oracle=int(rmsd.min() <= 2.), ranked=int(rmsd[candidate] <= 2.), hits=int(after),
                           changed=int(replaced), gains=int(after and not before), losses=int(before and not after)))
        distance.append(float(rmsd[selected]))
    return dict(counts, mean_rmsd=float(np.mean(distance)))


def tune(rows):
    trials = []
    for metric in ("absolute", "standardized"):
        candidates = [row[metric] for row in rows if row["candidate"] != row["row"]["pool"].incumbent]
        thresholds = {0., .03, .08, .15, .3, .5}
        if candidates:
            thresholds.update(float(value) for value in np.quantile(candidates, np.linspace(.1, .9, 9)).round(4)
                              if value >= 0.)
        for threshold in [*sorted(thresholds), None]:
            rule = dict(metric=metric, threshold=threshold)
            trials.append(dict(rule=rule, **summary(rows, rule)))
    return max(trials, key=lambda row: (row["hits"], -row["changed"], -row["mean_rmsd"]))["rule"], trials


def save(model, output):
    temporary = output.with_suffix(".tmp")
    model.save_model(str(temporary))
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--ligands", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=140)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if min(args.workers, args.threads, args.rounds) < 1 or args.limit < 0:
        parser.error("Invalid Knot training settings")
    train, calibration, test, failures, config, manifest = collect(args)
    output = args.output or args.root / "knot.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    print("external groups", len(train), "train", len(calibration), "calibration", len(test), "test", flush=True)
    for label, feature, names, destination in (
            ("baseline", "pool", weft_rank.FEATURE_NAMES, output.with_name(output.stem + "-baseline.txt")),
            ("knot", "extended", knot.paired_feature_names(), output)):
        model = fit(train, feature, names, args)
        calibrated = proposals(model, calibration, feature, args.threads)
        heldout = proposals(model, test, feature, args.threads)
        rule, trials = tune(calibrated)
        save(model, destination)
        gain = model.feature_importance(importance_type="gain")
        importance = sorted(zip(names, gain.tolist()), key=lambda item: -item[1])
        results[label] = dict(rule=rule, model_sha256=weft_rank.sha256(destination),
                              calibration=summary(calibrated, rule), test=summary(heldout, rule), trials=trials,
                              top_features=importance[:30], feature_count=len(names))
        if label == "knot":
            additions = [(name, value) for name, value in importance if name.startswith("knot_")]
            results[label]["knot_features"] = additions
            results[label]["knot_gain_fraction"] = sum(value for _, value in additions) / max(float(gain.sum()), 1.e-8)
        print(label, rule, "calibration", results[label]["calibration"], "test", results[label]["test"], flush=True)
    all_rows = train + calibration + test
    receipt = dict(version=1, rule=results["knot"]["rule"], model_sha256=results["knot"]["model_sha256"],
                   search_configuration=config, feature_manifest=manifest, baseline=results["baseline"],
                   knot=results["knot"], failures=failures, family_split="quay-family17",
                   calibration_split="weft-pair-calibration17", rounds=args.rounds,
                   training=[(row["key"], row["family"]) for row in train],
                   calibration=[(row["key"], row["family"]) for row in calibration],
                   test=[(row["key"], row["family"]) for row in test],
                   extraction_seconds=float(sum(row["seconds"] for row in all_rows)),
                   cached=sum(row["cached"] for row in all_rows))
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
