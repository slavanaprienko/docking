"""Freeze paired CPU measurements without distributing structures or reference poses."""

import argparse
import csv
from gzip import GzipFile
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path

from benchmarks.box.elapsed import records
from benchmarks.pareto.ledger import read_cases
from benchmarks.pareto.nine_audit import Study
from benchmarks.pareto.run import molecule
from benchmarks.pareto.stage import PANELS, sha
from benchmarks.pareto.study import COLUMNS, RESULTS, require
from .config import CONTROLS, EVIDENCE, PRESETS

BENCHMARK = "22d906913bda78f3acb4683bff71ac641838d981"


def write(path, columns, rows):
    with path.open("xb") as stream, GzipFile(filename="", mode="wb", mtime=0, fileobj=stream) as gz:
        with TextIOWrapper(gz, encoding="utf-8", newline="") as text:
            out = csv.DictWriter(text, columns, lineterminator="\n")
            out.writeheader()
            out.writerows(rows)


def controls(base):
    """Authenticate the published controls against the independent input and evaluation manifests."""
    registry = Study()
    other = registry.comparators(base)
    require(other.keys() == set(CONTROLS), "Expected all five CPU comparison settings")
    for key, case in sorted(read_cases(RESULTS / "cases.csv").items()):
        require(registry.cases[key] == (case.site, case.group), "Different case or receptor group")
        for name in CONTROLS:
            result = other[name][key]
            yield dict(
                panel=key[0],
                case=key[1],
                method=name,
                pose=result.pose,
                rmsd_angstrom="" if result.rmsd is None else repr(result.rmsd),
                within_2A=int(result.near),
                valid_top1=int(result.hit),
                checks=result.checks,
                error=result.error,
                seconds="" if result.seconds is None else repr(result.seconds),
            )


def first_poses(raw, path, arms, receipts):
    """Transfer just the first molecular record to the isolated verifier.

    The checksum in the original timed call must still match. Preserve the
    hash of the full SDF and compare the molecular block again at scoring.
    """
    path.mkdir(parents=True, exist_ok=False)
    for arm in arms:
        target = path / arm
        target.mkdir()
        meta = json.loads((raw / arm / "study.json").read_text())
        meta["retained_ranks"] = [1]
        (target / "study.json").write_text(json.dumps(meta, sort_keys=True))
        for panel in meta["panels"]:
            (target / panel / "first").mkdir(parents=True)
    for row in receipts:
        arm, panel, key = row["method"], row["panel"], row["case"]
        target = path / arm / panel
        origin = raw / arm / panel
        entry = dict(panel=panel, case=key, methods={})
        if row["error"]:
            entry["error"] = row["error"]
        else:
            full = origin / "first" / (key + ".sdf")
            old = json.loads((origin / (key + ".json")).read_text())["methods"]["first"]
            require(sha(full) == old["sha256"], "Full prediction was modified")
            block = molecule(full.read_text().split("$$$$", 1)[0] + "$$$$\n")
            require(
                sha256(block.encode()).hexdigest() == row["pose"], "First pose differs from timing record"
            )
            short = target / "first" / (key + ".sdf")
            short.write_text(block)
            entry["methods"]["first"] = dict(
                selected=old["selected"][:1], sha256=sha(short), all_poses_sha256=old["sha256"]
            )
        (target / (key + ".json")).write_text(json.dumps(entry, sort_keys=True))
    for arm in arms:
        (path / arm / "finished").write_text((raw / arm / "finished").read_text())


def latest(raw, output, arms, subset=None):
    """Export the exact poses and clocks used in the release. Run before verification."""
    if not set(PRESETS) <= set(arms) or len(set(arms)) != len(arms):
        raise ValueError("Measure every profile in both modes exactly once per setting")
    measured = json.loads((RESULTS.parent / "nine/manifest.json").read_text())["measurements"]
    config = None
    versions, models = {}, {}
    for name in arms:
        info = json.loads((raw / name / "study.json").read_text())
        require(info.pop("settings") == name, "Invocation and label differ")
        roster = info.pop("rows")
        if config is None:
            config = info
        require(config == info, "Study configuration changed between settings")
        for panel, key in roster:
            r = json.loads((raw / name / panel / (key + ".json")).read_text())
            if r.get("error"):
                continue
            for k, v in r["versions"].items():
                require(versions.setdefault(k, v) == v, "Inconsistent runtime")
            for k, v in r["models"].items():
                require(models.setdefault(k, v) == v, "Model checksum changed")
    require(
        config["panels"] == {p: measured["panel_sha256"][p] for p in PANELS}
        and config["references"] == measured["site_sha256"],
        "Input or reference digest mismatch",
    )
    require(
        config["modes"] == 9 and config["threads"] == 1 and config["timeout"] == 300,
        "Expected single-threaded commands with nine requested poses and a 300-second limit",
    )
    data = list(records(raw, arms))
    config.update(versions=versions, weights=models, arms=sorted(arms))
    if subset is not None:
        first_poses(raw, subset, arms, data)
    write(output / "timings.csv.gz", list(data[0]), data)
    (output / "run.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


def manifest(path):
    required = ("controls.csv.gz", "timings.csv.gz", "verified.csv.gz", "run.json")
    files = {name: sha(path / name) for name in required}
    registry = json.loads((RESULTS.parent / "nine/manifest.json").read_text())
    return dict(
        benchmark_commit=BENCHMARK,
        checks=registry["flags"],
        comparator_cpu=registry["measurements"]["cpu"],
        cases=sha(RESULTS / "cases.csv"),
        selection=sha(RESULTS.parent / "nine/cases.csv"),
        sha256=files,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=EVIDENCE)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--controls", type=Path, help="Verified docking-benchmarks checkout")
    g.add_argument("--run", type=Path, help="Directory created by benchmarks.box.clock")
    g.add_argument("--seal", action="store_true", help="Verify and freeze the four evidence files")
    p.add_argument("--settings", nargs="+")
    p.add_argument("--first-poses", type=Path, help="Export only first poses for independent scoring")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.controls:
        write(args.output / "controls.csv.gz", COLUMNS, list(controls(args.controls)))
    elif args.run:
        if not args.settings:
            p.error("Pass --settings with each measured configuration name")
        latest(args.run, args.output, args.settings, args.first_poses)
    else:
        from .ledger import load

        load(args.output, check_manifest=False)
        with (args.output / "manifest.json").open("x") as file:
            file.write(json.dumps(manifest(args.output), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
