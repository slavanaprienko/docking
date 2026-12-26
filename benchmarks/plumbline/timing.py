"""Audit complete command timings and join each one to the first pose actually scored."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, median

from benchmarks.box.report import registration, outcomes
from benchmarks.pareto.run import molecule
from benchmarks.pareto.stage import sha
from benchmarks.pareto.study import read, require
from benchmarks.trim.ledger import load_controls
from .compare import CONTROLS


def stats(times):
    values = sorted(times)
    return dict(
        n=len(values),
        mean=fmean(values),
        median=median(values),
        p95=values[math.ceil(0.95 * len(values)) - 1],
    )


def collect(folder, scores):
    studies = json.loads((folder / "study.json").read_text())
    cases = registration()
    baselines = load_controls(read(CONTROLS), cases)
    tag = folder.name + "/first"
    result = outcomes([scores], cases)[tag]
    require(
        studies["modes"] == 9
        and studies["budget"] in ("full", "half")
        and studies["threads"] == 1
        and studies["seed"] == 17
        and studies["methods"] == ["first"],
        "Changed timing protocol",
    )
    require(
        studies["platform"] == "Linux"
        and all(type(cpu) is int for cpu in studies["lanes"])
        and len(set(studies["lanes"])) == len(studies["lanes"]),
        "Expected pinned Linux workers",
    )
    require(0 < studies["total_parameters"] < 1000, "Score exceeds the parameter budget")
    pairs = [tuple(row) for row in studies["rows"]]
    require(
        len(pairs) == len(cases) == int((folder / "finished").read_text()) and set(pairs) == set(cases),
        "Timing panel mismatch",
    )
    common = [k for k in pairs if all(items[k].seconds is not None for items in baselines.values())]
    require(len(common) == 2766, "Wrong shared timing set")
    wall, cpu = {}, {}
    counts = 0
    for key in pairs:
        panel, case = key
        row = json.loads((folder / panel / (case + ".json")).read_text())
        require(
            (row["panel"], row["case"]) == key and row["cpu"] in studies["lanes"],
            "Changed command identity",
        )
        wall[key], cpu[key] = row["seconds"], row["cpu_seconds"]
        require(all(math.isfinite(t) and t > 0.0 for t in (wall[key], cpu[key])), "Invalid timing")
        if row.get("error"):
            require(
                row["error"] in ("engine", "timeout")
                and result[key].failed
                and not result[key].pose
                and not row["methods"],
                "Failed command produced a pose",
            )
            counts += 1
            continue
        require(row["status"] == 0 and set(row["methods"]) == {"first"}, "Missing prediction")
        sdf = folder / panel / "first" / (case + ".sdf")
        item = row["methods"]["first"]
        require(item["sha256"] == sha(sdf), "Prediction changed")
        poses = sdf.read_text().split("$$$$\n")
        require(
            1 <= len(item["selected"]) == len(poses) - 1 <= 9 and not poses[-1].strip(), "Incorrect SDF"
        )
        digest = sha256(molecule(poses[0] + "$$$$\n").encode()).hexdigest()
        require(item["pose"] == result[key].pose == digest, "Timed and evaluated poses differ")
    clocks = {name: stats(items[k].seconds for k in common) for name, items in baselines.items()}
    clocks[tag] = stats(wall[k] for k in common)
    return dict(
        command=tag,
        processor=studies["processor"],
        workers=len(studies["lanes"]),
        weights=studies["identity"]["weights"],
        parameters=studies["total_parameters"],
        total=len(cases),
        errors=counts,
        hits=sum(x.hit for x in result.values()),
        elapsed=clocks,
        process=stats(cpu[k] for k in common),
        all_elapsed=stats(wall.values()),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    content = json.dumps(collect(args.folder, args.scores), indent=2) + "\n"
    print(content)
    if args.out:
        args.out.write_text(content)
