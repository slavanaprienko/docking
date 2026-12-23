"""Evaluate fixed-list selections and stage selected poses for the pinned verifier."""

import argparse
import csv
import json
from pathlib import Path

from rdkit import Chem


ROOT = Path("build/frontier")
PANELS = ("astex", "posebusters", "wierbowski", "tide")


def selection(directory, panel, key, kind):
    path = directory / panel / key / "selection.json"
    if not path.exists():
        return 1, True
    value = json.loads(path.read_text()).get(kind, {})
    return int(value.get("rank", 1)), "rank" not in value


def score(directory, stage):
    for panel in PANELS:
        rows = list(csv.DictReader(open(f"benchmarks/cpu/frontier/{panel}-oracle.csv")))
        available = {(row["case"], int(row["rank"])): row for row in rows}
        keys = sorted({row["case"] for row in rows})
        baseline = hits = fallback = 0
        for key in keys:
            rank, defaulted = selection(directory, panel, key, "released")
            base = available.get((key, 1), {})
            picked = available.get((key, rank), {})
            baseline += int(base.get("valid") == "1")
            hits += int(picked.get("valid") == "1")
            fallback += int(defaulted)
        print(panel, "released shortlist", hits, "/", len(keys), "baseline", baseline,
              "fallbacks", fallback, flush=True)
    keys = json.loads(Path("../harbor/roster.json").read_text())
    baseline = hits = fallback = 0
    for key in keys:
        rank, defaulted = selection(directory, "posex", key, "full")
        path = ROOT / "posex-oracle" / key / "scores.json"
        records = json.loads(path.read_text()) if path.exists() else []
        valid = {row["rank"]: row["joint"] for row in records}
        baseline += int(valid.get(1, False))
        hits += int(valid.get(rank, False))
        fallback += int(defaulted)
    print("posex", "guided shortlist", hits, "/", len(keys), "baseline", baseline,
          "fallbacks", fallback, flush=True)
    for row in json.loads((ROOT / "roster.json").read_text()):
        panel, key = row["panel"], row["key"]
        if panel not in PANELS:
            continue
        source = ROOT / "full-pools" / panel / key
        target = stage / panel / key
        target.mkdir(parents=True, exist_ok=True)
        if (target / "result.json").exists():
            continue
        if not (source / "poses.sdf").exists():
            (target / "result.json").write_text(json.dumps(dict(status=1)))
            continue
        rank, defaulted = selection(directory, panel, key, "full")
        poses = Chem.SDMolSupplier(str(source / "poses.sdf"))
        if not 1 <= rank <= len(poses) or poses[rank-1] is None:
            rank, defaulted = 1, True
        Chem.MolToMolFile(poses[rank-1], str(target / "ballast.sdf"))
        if rank == 1 and (source / "score.json").exists():
            baseline_score = json.loads((source / "score.json").read_text())
            (target / "scores.json").write_text(json.dumps(dict(ballast=baseline_score)))
        (target / "result.json").write_text(json.dumps(dict(status=0, selected=rank, fallback=defaulted)))
    (stage / "finished").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suffix", required=True)
    args = parser.parse_args()
    score(ROOT / "remote" / "results" / ("ballast-eval" + args.suffix),
          ROOT / ("ballast-full" + args.suffix))
