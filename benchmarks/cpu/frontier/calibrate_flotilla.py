"""Calibrate a confidence margin for replacing the Ballast ensemble on held-out external families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from docking.refine import flotilla
from train_flotilla import ROOT, blocked_endpoints, validation_family


METRICS = ("absolute", "standardized")


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibration_family(family):
    return int(hashlib.sha256(("flotilla-gate17" + family).encode()).hexdigest()[:8], 16) % 2 == 0


def initialize(model, checkpoints, threads):
    # Load LightGBM first on hosts where Torch uses a different OpenMP runtime.
    flotilla.load(str(model))
    import torch
    from docking.refine import ballast

    torch.set_num_threads(threads)
    for checkpoint in checkpoints:
        ballast.load(str(checkpoint))


def proposal(request):
    source, path, family, model, checkpoints, threads = request
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["family"]).split("-")[0] != family:
                raise ValueError("Archive family does not match Flotilla's held-out receipt")
            site = source == "quay"
            rmsd = np.asarray(data["shortlist_rmsd"], dtype=np.float32)
            if rmsd.shape != (9,) or not np.isfinite(rmsd).all() or (rmsd < 0).any():
                raise ValueError("Expected a final nine-pose shortlist with finite labels")
            atom, edges = data["atom_environment"], data["edges"]
            context = data["shortlist" if site else "short_box"]
            if context.ndim != 2 or len(context) != len(rmsd) or not np.isfinite(context).all():
                raise ValueError("Invalid Ballast shortlist context")
            values = flotilla.summarize(atom, context[:, :flotilla.MARKER_WIDTH] if site else None)
        if len(values) != len(rmsd):
            raise ValueError("Shortlist features and labels differ in length")
        scores = flotilla.predict(model, values, threads=threads)
        from docking.refine import ballast

        rankings = [ballast.scores(checkpoint, atom, edges, context, site=site) for checkpoint in checkpoints]
        if any(not np.isfinite(values).all() or not np.isfinite(penalty) for values, penalty, _ in rankings):
            raise ValueError("Nonfinite Ballast ensemble score")
        incumbent = ballast.ensemble_choice(rankings)
        candidate = flotilla.choose(values, scores)
        return dict(source=source, key=path.stem, family=family, mode="site" if site else "box",
                    incumbent=float(rmsd[incumbent]), proposed=float(rmsd[candidate]),
                    changed=incumbent != candidate, **flotilla.gate_margins(scores, incumbent, candidate))
    except (OSError, ValueError, KeyError, RuntimeError, IndexError) as error:
        return dict(source=source, key=path.stem, family=family, error=repr(error))


def summarize(rows, rule):
    incumbent = np.asarray([row["incumbent"] for row in rows])
    proposed = np.asarray([row["proposed"] for row in rows])
    selected = np.asarray([row["changed"] and flotilla.gate_accepts(rule, row) for row in rows], dtype=bool)
    original_hit, proposed_hit = incumbent <= 2., proposed <= 2.
    gains = int(np.sum(selected & ~original_hit & proposed_hit))
    losses = int(np.sum(selected & original_hit & ~proposed_hit))
    changed = int(selected.sum())
    return dict(cases=len(rows), baseline=int(original_hit.sum()), ungated=int(proposed_hit.sum()),
                hits=int(np.where(selected, proposed_hit, original_hit).sum()), changed=changed,
                gains=gains, losses=losses, p_gain=gains / changed if changed else None,
                p_loss=losses / changed if changed else None,
                p_neutral=(changed - gains - losses) / changed if changed else None,
                baseline_mean_rmsd=float(incumbent.mean()), mean_rmsd=float(np.where(selected, proposed, incumbent).mean()))


def reliability(rows, metric):
    proposals = [row for row in rows if row["changed"] and row["absolute"] > 0.]
    if not proposals:
        return []
    margins = np.asarray([row[metric] for row in proposals])
    edges = np.unique(np.quantile(margins, [.2, .4, .6, .8]))
    bins = np.searchsorted(edges, margins, side="right")
    result = []
    for bucket in np.unique(bins):
        group = [row for row, index in zip(proposals, bins) if index == bucket]
        statistics = summarize(group, {"metric": metric, "threshold": 0.})
        result.append(dict(minimum=min(row[metric] for row in group), maximum=max(row[metric] for row in group), **statistics))
    return result


def choose_rule(rows):
    trials = []
    for metric in METRICS:
        margins = np.asarray([row[metric] for row in rows if row["changed"] and row["absolute"] > 0.])
        thresholds = sorted({0.} | set(np.quantile(margins, np.linspace(.1, .9, 9)).round(4))) if len(margins) else [0.]
        for threshold in [*thresholds, None]:
            rule = dict(metric=metric, threshold=None if threshold is None else float(threshold))
            trials.append(dict(rule=rule, **summarize(rows, rule)))
    # Prefer the simpler absolute margin and fewer changes on tied hit counts.
    best = max(trials, key=lambda item: (item["hits"], -item["changed"], item["rule"]["metric"] == "absolute"))
    return best["rule"], trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ballast", type=Path, action="append", required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if len(args.ballast) < 2 or len({path.resolve() for path in args.ballast}) != len(args.ballast):
        parser.error("Provide at least two distinct Ballast ensemble checkpoints")
    if not 1 <= args.workers <= 256 or not 1 <= args.threads <= 256:
        parser.error("Invalid worker or thread count")
    model = args.model.resolve()
    checkpoints = tuple(path.resolve() for path in args.ballast)
    report = json.loads(model.with_suffix(".json").read_text())
    digest = checksum(model)
    if report["model_sha256"] != digest or report["family_split"] != "quay-family17":
        raise ValueError("Flotilla model or held-out split differs from its training receipt")
    training_families = {family for _, _, family in report["training"]}
    blocked = blocked_endpoints(args.root)
    requests = []
    seen = set()
    for source, key, family in report["validation"]:
        if source not in ("quay", "ballast-redocks"):
            continue
        if ((source, key) in seen or not validation_family(family) or family in training_families
                or any(endpoint[:4].upper() in blocked for endpoint in key.split("__"))
                or Path(key).name != key):
            raise ValueError("Invalid or excluded held-out archive in the training receipt")
        seen.add((source, key))
        requests.append((source, args.root / source / f"{key}.npz", family, model, checkpoints, args.threads))
    print("held-out final nine archives", len(requests), flush=True)
    calibration, test, failures = [], [], []
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(model, checkpoints, args.threads)) as pool:
        for i, row in enumerate(pool.map(proposal, requests, chunksize=8), 1):
            if "error" in row:
                failures.append(row)
            else:
                (calibration if calibration_family(row["family"]) else test).append(row)
            if i % 500 == 0:
                print("scored", i, "calibration", len(calibration), "test", len(test), "failed", len(failures), flush=True)
    if {row["family"] for row in calibration} & {row["family"] for row in test}:
        raise ValueError("Gate calibration and test families overlap")
    rules, results = {}, {}
    for mode in ("site", "box"):
        fitted = [row for row in calibration if row["mode"] == mode]
        heldout = [row for row in test if row["mode"] == mode]
        if not fitted or not heldout:
            raise ValueError(f"Insufficient disjoint calibration and test families for {mode}")
        rule, trials = choose_rule(fitted)
        rules[mode] = rule
        results[mode] = dict(calibration=summarize(fitted, rule), test=summarize(heldout, rule), trials=trials,
                             reliability={metric: reliability(fitted, metric) for metric in METRICS},
                             test_families=len({row["family"] for row in heldout}))
        print(mode, rule, "calibration", results[mode]["calibration"], "test", results[mode]["test"], flush=True)
    receipt = dict(version=1, model_sha256=digest, ballast_sha256=[checksum(path) for path in checkpoints],
                   family_split="flotilla-gate17", scale_floor=flotilla.GATE_SCALE_FLOOR,
                   rules=rules, results=results, calibration=calibration, test=test, failures=failures)
    output = args.output or model.with_name(model.stem + "-gate.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2))
    temporary.replace(output)


if __name__ == "__main__":
    main()
