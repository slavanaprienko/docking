"""Paired first-pose differences for Leyden, with a separate geometry-only control."""

from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.box.report import read as decision, registration
from benchmarks.pareto.stage import sha
from benchmarks.pareto.study import read, require
from benchmarks.plumbline.compare import CONTROLS
from benchmarks.plumbline.ledger import check
from benchmarks.trim.ledger import load_controls
from . import leyden, paired

HERE = Path(__file__).parent
DATA = HERE / "evidence"
CLOCKS = HERE.parent / "evidence"
CONTROLS_DIGEST = "dcbe8d3f219499da4f023dea05df0cacf906fa9a0cf7e31ba40388f3416b9132"


def valid_rmsd(prefix, tag):
    result = {}
    with gzip.open(prefix.with_suffix(".csv.gz"), "rt", newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] == tag and row["rank"] == "1":
                key = row["panel"], row["case"]
                require(key not in result, "Repeated prediction")
                result[key] = float(row["rmsd"]) if decision(row).hit else np.inf
    return result


def benchmark(data):
    cases = registration()
    control = load_controls(read(CONTROLS), cases)["GNINA default"]
    methods = {
        "Lanyard": valid_rmsd(CLOCKS / "breakwater", "lanyard/first"),
        "GNINA default": {k: v.rmsd if v.hit else np.inf for k, v in control.items()},
        "Leyden": data,
    }
    require(sha(DATA / "controls.csv.gz") == CONTROLS_DIGEST, "Changed control poses")
    for name in ("meridian", "recalibrated", "recalibrated_combined"):
        methods[name] = valid_rmsd(DATA / "controls", "fields/" + name)
    require(
        all(m.keys() == cases.keys() for m in methods.values()),
        "Missing benchmark result",
    )
    groups = {
        "all": sorted(cases),
        "independent": [
            k for k in sorted(cases) if cases[k].site in {"independent", "occupied"}
        ],
    }
    for group, keys in groups.items():
        labels = [(cases[k].family, cases[k].group) for k in keys]
        for cutoff in (2, 1):
            hits = {
                name: np.array([values[k] <= cutoff for k in keys])
                for name, values in methods.items()
            }
            tests = {
                (m, "Leyden"): (hits[m], hits["Leyden"])
                for m in methods
                if m != "Leyden"
            }
            for row in paired.paired(labels, keys, tests):
                yield dict(panel=group, valid=True, rmsd_A=cutoff, **row)


def external():
    archive = DATA / "validation.csv.gz"
    stamp = json.loads((DATA / "validation.json").read_bytes())
    require(
        sha(archive) == stamp["export"]
        and sha(DATA / "models.json") == stamp["fitted"],
        "Changed external validation data",
    )
    with gzip.open(archive, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    families = [("external", int(row["family"])) for row in rows]
    require(
        len(rows) == 11965 and len(set(families)) == 181, "Incomplete validation roster"
    )
    keys = [row["id"] for row in rows]
    hits = {}
    for name in ("meridian", "recalibrated", leyden.MODEL, "recalibrated_combined"):
        x = np.array([float(r[name]) if r[name] else np.inf for r in rows])
        require(
            np.array_equal(np.isfinite(x), [not r["error"] for r in rows])
            and np.all(x >= 0),
            "Inconsistent validation error",
        )
        hits[name] = x <= 2.0
    tests = {
        (a, b): (hits[a], hits[b])
        for a, b in (
            ("meridian", leyden.MODEL),
            ("recalibrated", leyden.MODEL),
            (leyden.MODEL, "recalibrated_combined"),
        )
    }
    for row in paired.paired(families, keys, tests):
        yield dict(panel="validation", valid=False, rmsd_A=2, **row)


def run():
    for name in ("leyden", "breakwater"):
        check(CLOCKS / name, leyden.WEIGHTS)
    measured = valid_rmsd(CLOCKS / "leyden", "leyden/first")
    return [*benchmark(measured), *external()]


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    target = DATA / "paired.csv"
    with TemporaryDirectory() as work:
        output = Path(work) / target.name
        paired.save(output, run())
        if args.check:
            require(
                output.read_bytes() == target.read_bytes(), "Stale paired comparisons"
            )
        else:
            target.write_bytes(output.read_bytes())
