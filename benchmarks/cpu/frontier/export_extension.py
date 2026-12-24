"""Bridge selected research poses to the isolated extension evaluator receipts."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics

from .prepare_extension import PANELS, atomic_json, digest


def selected_cases(root, results, panel):
    all_rows = json.loads((root / "allowed/roster.json").read_text())
    evaluated = {(row["panel"], row["key"]) for row in json.loads((results / "roster.json").read_text())}
    rows = [row for row in all_rows if row["source_panel"] == panel and (row["panel"], row["key"]) in evaluated]
    if not rows:
        raise ValueError(f"No research run rows for {panel}")
    return rows


ENGINE = "research-trim"


def convert(row, result_dir, output, profile, experiment, corrected, configuration, fallback_cpu):
    key = row["key"]
    source = result_dir / row["panel"] / key
    research = json.loads((source / "result.json").read_text())
    hardware = research.get("cpu") or fallback_cpu
    if not hardware:
        raise ValueError(f"Missing CPU model for {key}; supply --cpu-model for historical research runs")
    directory = output / "runs" / key / ENGINE
    status = int(research["status"])
    stage = research.get("stage", "preparation" if row["status"] != "included" else "engine")
    receipt = dict(target=key, engine=ENGINE, cpu=hardware, host=research.get("host"), configuration=configuration,
                   status=status, stage=stage, attempted=stage != "preparation", research_profile=experiment, selected_profile=profile,
                   research_ranker=research.get("ranker", "quay"), research_source_sha256=digest(source / "result.json"),
                   timing_scope="prepared research stage sum", adapter_preparation_seconds=row["preparation_seconds"],
                   prepared_wall_seconds=research.get("prepared_wall_seconds"))
    prediction = None
    if status == 0:
        if profile not in research.get("profiles", {}):
            raise ValueError(f"Research result {key} has no {profile!r} profile")
        details = research["profiles"][profile]
        prediction = source / (profile + ("-fender.sdf" if corrected else ".sdf"))
        if not prediction.is_file() or not prediction.stat().st_size:
            raise ValueError(f"Missing selected SDF for {key}/{profile}")
        elapsed = float(details["stage_sum_seconds"])
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"Invalid research timing for {key}")
        receipt.update(seconds=elapsed, research_stage_sum_seconds=elapsed,
                       end_to_end_seconds=row["preparation_seconds"] + elapsed,
                       rank=details["rank"], corrected=corrected, prediction_sha256=digest(prediction),
                       ready_wall_seconds=details["ready_wall_seconds"])
    else:
        elapsed = None if stage == "preparation" else research.get("seconds")
        receipt.update(seconds=elapsed, research_stage_sum_seconds=None,
                       end_to_end_seconds=row["preparation_seconds"] + elapsed if elapsed is not None else None,
                       error=research.get("error"))
    path = directory / "result.json"
    destination = directory / "out.sdf"
    if path.is_file():
        if json.loads(path.read_text()) != receipt or (prediction is not None and digest(destination) != receipt["prediction_sha256"]):
            raise ValueError(f"Existing converted receipt differs for {key}")
        return
    directory.mkdir(parents=True, exist_ok=True)
    if prediction is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".partial")
        shutil.copyfile(prediction, temporary)
        temporary.replace(destination)
    atomic_json(path, receipt)


def timing(rows, output):
    groups = {}
    for row in rows:
        receipt = json.loads((output / "runs" / row["key"] / ENGINE / "result.json").read_text())
        groups.setdefault(row["panel"], []).append(receipt)
    report = {}
    for panel, receipts in groups.items():
        successes = [row for row in receipts if row["status"] == 0]
        fields = ("adapter_preparation_seconds", "research_stage_sum_seconds", "end_to_end_seconds", "prepared_wall_seconds")
        stats = {}
        for field in fields:
            values = [row[field] for row in successes if row.get(field) is not None]
            if values:
                stats[field] = dict(mean=statistics.mean(values), median=statistics.median(values), total=sum(values))
        report[panel] = dict(requested=len(receipts), successful=len(successes), successful_timing=stats)
    atomic_json(output / "timing.json", dict(groups=report, timing_scope="Sum of independently measured preparation and prepared research stages"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Research root from prepare_extension")
    parser.add_argument("--results", type=Path, required=True, help="Completed evaluate_pareto output")
    parser.add_argument("--output", type=Path, required=True, help="Separate extension evaluator run directory")
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--experiment", required=True, help="Distinct research experiment identity, e.g. weft-rigging-ensemble")
    parser.add_argument("--profile", default="accurate", choices=("fast", "accurate", "rigging", "ensemble"))
    parser.add_argument("--uncorrected", action="store_true", help="Select pre-Fender coordinates")
    parser.add_argument("--cpu-model", help="Actual inference CPU model, required only for old receipts without hardware")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.experiment):
        parser.error("Use a safe research experiment identifier")
    root, results, output = (path.resolve() for path in (args.root, args.results, args.output))
    if any(output == path or output in path.parents or path in output.parents for path in (root, results)):
        parser.error("Choose a separate conversion directory outside research inputs and results")
    if not (results / "finished").is_file():
        parser.error("Wait for the research run to finish before converting receipts")
    rows = selected_cases(root, results, args.panel)
    # A selected roster is explicit, including timing samples and failures.
    # Never turn a missing inference receipt into a completed engine failure.
    for row in rows:
        path = results / row["panel"] / row["key"] / "result.json"
        if not path.is_file():
            parser.error(f"Missing research result {row['panel']}/{row['key']}")
    configuration = dict(research_configuration_sha256=digest(results / "configuration.json"),
                         preparation_plan_sha256=digest(root / "preparation-plan.json"), panel=args.panel,
                         research_profile=args.experiment, selected_profile=args.profile, corrected=not args.uncorrected,
                         targets=[row["key"] for row in rows], cpu_model=args.cpu_model)
    sha = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    plan = output / "conversion.json"
    if plan.is_file() and json.loads(plan.read_text()) != configuration:
        parser.error("Existing conversion belongs to a different research profile")
    if not plan.exists() and any(output.iterdir()):
        parser.error("Choose an empty conversion directory")
    atomic_json(plan, configuration)
    for row in rows:
        convert(row, results, output, args.profile, args.experiment, not args.uncorrected, sha, args.cpu_model)
    original_rows = [row["source_row"] for row in rows]
    with (output / "roster.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(original_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(original_rows)
    timing(rows, output)
    (output / "finished").touch()
    print(f"Converted {len(rows)} research {args.profile} receipts for {args.panel}")


if __name__ == "__main__":
    main()
