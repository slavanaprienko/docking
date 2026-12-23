"""Create release benchmark tables from the completed packaged CLI replay."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics


ROOT = Path("build/frontier")
SOURCE = ROOT / "remote/results/trim014-replay"
VERIFIED = ROOT / "release-replay014"
TIMING = ROOT / "remote/results/trim014-timing"


def accuracy(destination):
    rows = json.loads((SOURCE / "campaign.json").read_text())["roster"]
    summaries = defaultdict(list)
    with (destination / "outcomes.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("benchmark", "case", "occupied", "status", "seconds", "rmsd_angstrom",
                         "within_2_angstrom", "valid_top1", "evaluation_status"))
        for row in rows:
            panel, key = row["panel"], row["key"]
            folder = VERIFIED / panel / key
            result = json.loads((folder / "result.json").read_text())
            path = folder / "scores.json"
            value = json.loads(path.read_text()).get("trim", {}) if path.is_file() else {}
            if result["status"] == 0 and not value:
                raise ValueError(f"Successful packaged run has no verification result: {panel}/{key}")
            geometry = int(value.get("geometry", False))
            joint = int(value.get("joint", False))
            state = "error" if "error" in value else ("ok" if value else "dock_failed")
            writer.writerow((panel, key, int(row["site"]), result["status"], result["seconds"],
                             value.get("rmsd", ""), geometry, joint, state))
            summaries[panel].append((joint, geometry, result["status"], result["seconds"], row["site"], state))
    for panel, values in summaries.items():
        print(panel, "cases", len(values), "valid", sum(v[0] for v in values),
              "geometric", sum(v[1] for v in values), "failed", sum(v[2] != 0 for v in values),
              "evaluation errors", sum(v[5] == "error" for v in values),
              "mean seconds", round(statistics.mean(v[3] for v in values), 3),
              "median seconds", round(statistics.median(v[3] for v in values), 3), flush=True)
        if panel == "astex":
            for site in (True, False):
                subset = [v for v in values if bool(v[4]) == site]
                print("occupied" if site else "apo", len(subset), sum(v[0] for v in subset), flush=True)


def timing(destination):
    rows = json.loads((TIMING / "campaign.json").read_text())["roster"]
    values = defaultdict(list)
    with (destination / "paired-timing.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("benchmark", "case", "occupied", "cpu_id", "trim013_status", "trim013_seconds",
                         "trim014_status", "trim014_seconds"))
        for row in rows:
            folder = TIMING / "runs" / row["panel"] / row["key"]
            old, new = (json.loads((folder / variant / "result.json").read_text()) for variant in ("trim013", "trim014"))
            if old["cpu"] != new["cpu"]:
                raise ValueError("Timing pair used different CPUs")
            writer.writerow((row["panel"], row["key"], int(row["site"]), new["cpu"], old["status"],
                             old["seconds"], new["status"], new["seconds"]))
            values[(row["panel"], bool(row["site"]))].append((old["seconds"], new["seconds"], old["status"], new["status"]))
    for key, samples in values.items():
        matched = [row for row in samples if row[2] == row[3] == 0]
        if not matched:
            print("timing", key, "cases", len(samples), "matched", 0, flush=True)
            continue
        print("timing", key, "cases", len(samples), "matched", len(matched),
              "old mean", round(statistics.mean(row[0] for row in matched), 3),
              "new mean", round(statistics.mean(row[1] for row in matched), 3),
              "median paired ratio", round(statistics.median(row[1] / row[0] for row in matched), 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    accuracy(args.destination)
    if args.timing:
        timing(args.destination)
