#!/usr/bin/env python3
"""Run a registered multi-target pocket campaign and matched-budget controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from pocket_campaign import (
    Contacts, Frame, Profile, State, Structure, align_to_anchor, assay_batch, digest,
    calibrate_compound_ranking, evaluate, load_controls, load_observations, poses_for_split, write_json, xyz,
)


def preserve_incomplete(path):
    if path.exists():
        attempt = 1
        while (backup := path.with_name(f"{path.name}-incomplete-{attempt}")).exists():
            attempt += 1
        path.rename(backup)


def open_states(spec, bundle):
    center, size = (xyz(spec[key], f"Pocket {key}") for key in ("center", "size"))
    states = {}
    for record in spec["states"]:
        name, chain = record["id"], record.get("chain", "")
        receptor = bundle / "states" / name / "receptor.cif"
        structure = Structure.read(receptor, chain)
        trace = structure.trace(record.get("align_chain", chain))
        if states:
            frame = align_to_anchor(anchor, trace, center)
        else:
            anchor = trace
            frame = Frame(np.eye(3), np.zeros(3), len(trace[0]))
        native_center, native_size = frame.from_anchor(center), np.abs(frame.rotation) @ size
        pocket = dict(receptor=str(receptor), chain=chain, center=native_center.tolist(), size=native_size.tolist())
        states[name] = State(name, pocket, structure, frame, Contacts(structure, frame, native_center, native_size))
    return states, anchor, center


def equal_budget_baseline(manifest, bundle, args):
    baseline = bundle / "equal-budget"
    result = baseline / "report.json"
    if result.exists():
        return json.loads(result.read_text())
    preserve_incomplete(baseline)
    baseline.mkdir()
    recipe = json.loads((bundle / "recipe.json").read_text())
    spec = json.loads(manifest.read_text())
    states, anchor, center = open_states(spec, bundle)
    observed = load_observations(spec, manifest.parent, states, anchor, center)
    controls = load_controls(spec, manifest.parent, observed)
    state = next(iter(states.values()))
    name = f"{state.name}-equal-budget"
    profile = Profile(name, state, args.prior)
    count = len(recipe["profiles"])
    budget = argparse.Namespace(binary=args.binary, output=baseline, threads=args.threads,
                                starts=count * recipe["starts"], box_restart=count * recipe["box_restart"],
                                modes=9, seeds=recipe["seeds"], size_adjustment=recipe.get("size_adjustment", 1.))
    tune = assay_batch(budget, profile, controls, "tune")
    calibrate_compound_ranking(profile, tune, controls, budget.size_adjustment)
    scores = {name: assay_batch(budget, profile, controls, "test")}
    poses = {name: poses_for_split(budget, profile, observed, "test")}
    metrics = evaluate((name,), {name: profile}, poses, scores, controls, "test", recipe["requirements"])
    profile.normalizer = None
    profile.compound_normalizer = None
    raw = evaluate((name,), {name: profile}, poses, scores, controls, "test", recipe["requirements"])
    outcome = dict(refinements=budget.starts + budget.box_restart, normalized=metrics, raw=raw)
    write_json(result, outcome)
    return outcome


def summarize_metrics(report):
    poses = report["ranked_poses"]
    return dict(poses=len(poses), first_pose_success=sum(row["pass_pose"] for row in poses),
                first_under_2a=sum(row["first"]["rmsd"] < 2. for row in poses),
                top9_under_2a=sum(row["best9_rmsd"] < 2. for row in poses), actives=report.get("actives"),
                negatives=report.get("negatives"), auroc=report.get("auroc"),
                early_enrichment=report.get("early_enrichment"))


def run_target(args, record, base):
    name = record["id"]
    manifest = (base / record["manifest"]).resolve()
    bundle = args.output / name
    registry = args.output / (name + ".registration.json")
    identity = dict(manifest=str(manifest), manifest_sha256=digest(manifest), binary_sha256=digest(args.binary),
                    prior_sha256=digest(args.prior), pose_terms_sha256=digest(args.pose_terms),
                    starts=args.starts, box_restart=args.box_restart, seeds=args.seeds,
                    threads=args.threads, rounds=args.rounds)
    if args.protonate is not None:
        identity["protonate_sha256"] = digest(args.protonate)
    if registry.exists() and json.loads(registry.read_text()) != identity:
        raise ValueError(f"Registered protocol changed for {name}")
    write_json(registry, identity)
    if not (bundle / "report.json").exists():
        preserve_incomplete(bundle)
        cmd = [sys.executable, str(Path(__file__).with_name("pocket_campaign.py")), "prepare",
               "--manifest", str(manifest), "--binary", str(args.binary), "--pose-terms", str(args.pose_terms),
               "--prior", str(args.prior), "--output", str(bundle), "--threads", str(args.threads),
               "--starts", str(args.starts), "--box-restart", str(args.box_restart),
               "--rounds", str(args.rounds), "--seeds", *map(str, args.seeds)]
        if args.protonate is not None:
            cmd.extend(("--protonate", str(args.protonate)))
        with (args.output / (name + ".log")).open("w") as stream:
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            raise RuntimeError(f"Campaign failed ({args.output / (name + '.log')})")
    report = json.loads((bundle / "report.json").read_text())
    baseline = equal_budget_baseline(manifest, bundle, args)
    recipe = json.loads((bundle / "recipe.json").read_text())
    return dict(id=name, assay=record.get("assay"), qualified=report["qualified"], checks=report["checks"],
                selected=[item["name"] for item in recipe["profiles"]], refinements=baseline["refinements"],
                prepared=summarize_metrics(report["qualification"]),
                equal_budget=summarize_metrics(baseline["normalized"]),
                equal_budget_raw=summarize_metrics(baseline["raw"]),
                report=str(bundle / "report.json"), control_report=str(bundle / "equal-budget/report.json"))


def panel_summary(rows, registered=None, control="equal_budget"):
    valid = [row for row in rows if "error" not in row]
    endpoints = {
        "first_pose_success": lambda entry: entry["first_pose_success"] / entry["poses"] if entry["poses"] else None,
        "top9_pose_success": lambda entry: entry["top9_under_2a"] / entry["poses"] if entry["poses"] else None,
        "auroc": lambda entry: entry["auroc"],
        "early_enrichment": lambda entry: entry["early_enrichment"],
    }
    summary = {}
    random = np.random.default_rng(41)
    for endpoint, measure in endpoints.items():
        pairs = [(measure(row["prepared"]), measure(row[control])) for row in valid]
        values = np.array([(a, b) for a, b in pairs if a is not None and b is not None])
        if not len(values):
            continue
        change = values[:, 0] - values[:, 1]
        samples = random.choice(change, (10000, len(change)), replace=True).mean(axis=1)
        summary[endpoint] = dict(targets=len(change), prepared_mean=float(values[:, 0].mean()),
                                 control_mean=float(values[:, 1].mean()), mean_gain=float(change.mean()),
                                 wins=int(np.sum(change > 1e-9)), losses=int(np.sum(change < -1e-9)),
                                 bootstrap_95=np.quantile(samples, [0.025, 0.975]).tolist())
    return dict(registered=len(rows) if registered is None else registered,
                completed=len(valid), qualified=sum(row["qualified"] for row in valid),
                endpoints=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "binary", "pose-terms", "prior", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protonate", type=Path, help="Receptor preparation command for states that declare a pH")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--starts", type=int, default=72)
    parser.add_argument("--box-restart", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 1730])
    args = parser.parse_args()
    if not (args.workers >= 1 and 1 <= args.threads <= 256 and args.starts >= 1 and args.box_restart >= 0
            and 3 * (args.starts + args.box_restart) <= 100000 and 0 < args.rounds < min(args.seeds)
            and len(set(args.seeds)) == len(args.seeds) and max(args.seeds) < 1 << 64):
        parser.error("Invalid panel search budgets or validation seeds")
    for key in ("panel", "output", "binary", "pose_terms", "prior"):
        setattr(args, key, getattr(args, key).resolve())
    if args.protonate is not None:
        args.protonate = args.protonate.resolve()
    spec = json.loads(args.panel.read_text())
    ids = [target["id"] for target in spec["targets"]]
    if len(set(ids)) != len(ids) or any(not key or Path(key).name != key or key in (".", "..") for key in ids):
        parser.error("Panel target IDs must be unique names")
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []

    def run(record):
        try:
            result = run_target(args, record, args.panel.parent)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            result = dict(id=record["id"], assay=record.get("assay"), error=str(error))
        print(record["id"], result.get("prepared", result.get("error")), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as runner:
        for outcome in runner.map(run, spec["targets"]):
            reports.append(outcome)
            groups = {target.get("assay") for target in spec["targets"] if target.get("assay")}
            by_assay = {
                assay: panel_summary([r for r in reports if r.get("assay") == assay],
                                     sum(target.get("assay") == assay for target in spec["targets"]))
                for assay in sorted(groups)
            }
            write_json(args.output / "results.json", dict(panel_sha256=digest(args.panel), targets=reports,
                                                          summary=panel_summary(reports, len(ids)),
                                                          raw_score_control=panel_summary(reports, len(ids), "equal_budget_raw"),
                                                          by_assay=by_assay))
    if any("error" in item for item in reports):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
