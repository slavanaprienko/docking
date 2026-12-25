"""Read the frozen experiment and join each first pose to its own measured invocation."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from benchmarks.box import report
from benchmarks.box.clock import source_identity
from benchmarks.pareto.ledger import read_cases
from benchmarks.pareto.run import order, recipe
from benchmarks.pareto.stage import PANELS
from benchmarks.pareto.study import RESULTS, COLUMNS, Outcome, finite, outcome, read, require
from .collect import manifest
from .config import CONTROLS, EVIDENCE, PANELS_BY_NAME, PRESETS, ROOT, SUFFIX

VERSION = "0.17.0"


@dataclass(frozen=True)
class Study:
    cases: dict
    subsets: dict
    values: dict
    config: dict


def subsets(cases, rotors, unique):
    require(
        set(rotors) == {k for k, c in cases.items() if c.occupied},
        "Missing or unexpected reference-guided flexibility records",
    )
    groups = {
        "main": list(cases),
        "occupied": [k for k, c in cases.items() if c.occupied],
        "cross": [k for k in cases if k[0] != "posebusters"],
        "original": [k for k in cases if not k[0].endswith("-added")],
        "added": [k for k in cases if k[0].endswith("-added")],
        "apo": [k for k, c in cases.items() if c.site == "apo"],
        "flexible": [k for k, v in rotors.items() if v >= 4],
        "less-flexible": [k for k, v in rotors.items() if v < 4],
        "unique": [k for k in cases if k in unique],
        **{
            "posex-added-" + g: [k for k, c in cases.items() if c.cohort == "posex-extension-" + g]
            for g in ("human", "nonhuman")
        },
        **{
            f + "-combined": [k for k, c in cases.items() if c.family == f]
            for f in ("posex", "wierbowski", "tide")
        },
        **{p: [k for k in cases if k[0] == p] for p in PANELS},
    }
    require(groups.keys() == PANELS_BY_NAME.keys(), "Unknown reporting subset")
    require(
        [len(groups[k]) for k in ("main", "occupied", "added", "apo", "cross", "unique", "flexible")]
        == [2772, 2229, 678, 235, 2464, 2759, 1500],
        "Unexpected cohort size",
    )
    return groups


def validate_setup(config):
    recorded = json.loads((RESULTS.parent / "nine/manifest.json").read_text())["measurements"]
    arms = config["arms"]
    require(
        len(arms) == len(set(arms)) and set(arms) >= set(PRESETS) and all(recipe(name)[0] for name in arms),
        "Missing, repeated or obsolete setting",
    )
    require(
        config["methods"] == ["first"]
        and config["modes"] == 9
        and config["seed"] == 17
        and config["threads"] == 1
        and config["timeout"] == 300,
        "Measurement protocol changed",
    )
    require(config["versions"]["docking"] == VERSION, "Engine version changed")
    source = source_identity(ROOT.parents[1])
    require(
        all(config["identity"].get(k) == v for k, v in source.items()),
        "The measured Trim source or weights differ from this checkout",
    )
    require(
        any(k.startswith("build/libdocking-rigid.") for k in config["identity"])
        and "build/docking-pose-archive" in config["identity"]
        and all(re.fullmatch("[0-9a-f]{64}", h) for h in config["identity"].values()),
        "Missing or invalid binary identity",
    )
    require(
        config["panels"] == {p: recorded["panel_sha256"][p] for p in PANELS}
        and config["references"] == recorded["site_sha256"],
        "Comparator and Trim inputs differ",
    )
    require(
        len(config["lanes"]) == len(set(config["lanes"]))
        and all(type(cpu) is int and cpu >= 0 for cpu in config["lanes"]),
        "Missing or unpinned CPU lanes",
    )
    return arms


def timings(rows, cases, config):
    arms = config["arms"]
    calls = {arm: {} for arm in arms}
    rotors, lanes, schedules = {}, {}, {}
    for row in rows:
        key = row["panel"], row["case"]
        arm = row["method"]
        require(
            arm in calls and row["settings"] == arm and key in cases and key not in calls[arm],
            "Unexpected or repeated timed case",
        )
        cpu = int(row["cpu"])
        require(cpu in config["lanes"] and lanes.setdefault(key, cpu) == cpu, "Unpaired CPUs")
        if key not in schedules:
            schedules[key] = sorted(arms, key=lambda tag: order("/".join((*key, tag))))
        require(int(row["order"]) == schedules[key].index(arm), "Invocation order differs from schedule")
        guided = cases[key].occupied and not arm.endswith(SUFFIX)
        require(row["guided"] == str(int(guided)) and row["modes"] == "9", "Wrong pocket mode or pose count")
        finite(row["seconds"], positive=True)
        finite(row["cpu_seconds"], positive=True)
        if not row["error"]:
            require(
                row["version"] == VERSION and re.fullmatch(r"[a-f0-9]{64}", row["pose"]),
                "Missing first pose or different Trim version",
            )
            uses_selector = not guided and recipe(arm)[0] != "sprint"
            require(
                row["selector"] in (("passage", "short-archive") if uses_selector else ("",)),
                "Unexpected box selector",
            )
        else:
            require(row["error"] in ("timeout", "engine") and not row["pose"], "Invalid failure status")
        if row["rotors"]:
            count = int(row["rotors"])
            require(
                count >= 0 and guided and arm.startswith("w") and rotors.setdefault(key, count) == count,
                "Inconsistent query flexibility",
            )
        calls[arm][key] = row
    require(all(t.keys() == cases.keys() for t in calls.values()), "Missing invocation")
    return calls, rotors


def scored(rows, calls):
    output = {arm: {} for arm in calls}
    existing = {}
    for r in rows:
        arm, sep, what = r["method"].partition("/")
        key = r["panel"], r["case"]
        require(
            sep
            and what == "first"
            and arm in calls
            and r["rank"] == "1"
            and key in calls[arm]
            and key not in output[arm],
            "Unexpected, duplicated or lower-ranked prediction",
        )
        clock = calls[arm][key]
        score = report.read(r)
        require(
            clock["pose"] == score.pose and bool(clock["error"]) == (r["error"] == "inference"),
            "Measured and verified first poses differ",
        )
        if score.pose:
            decision = r["rmsd"], r["checks"], r["error"]
            require(
                existing.setdefault((key, score.pose), decision) == decision, "Inconsistent duplicate score"
            )
        output[arm][key] = Outcome(
            score.near,
            score.hit,
            float(clock["seconds"]),
            score.pose,
            r["error"],
            float(r["rmsd"]) if r["rmsd"] else None,
            r["checks"],
        )
    require(all(values.keys() == calls[k].keys() for k, values in output.items()), "Missing verification")
    return output


def load_controls(rows, cases):
    outputs = {key: {} for key in CONTROLS}
    for row in rows:
        name, key = row["method"], (row["panel"], row["case"])
        require(
            tuple(row) == COLUMNS and name in outputs and key in cases and key not in outputs[name],
            "Unknown, incomplete or repeated comparator row",
        )
        value = outcome(row)
        require(
            (value.seconds is None) == (value.error == "preparation_failure"),
            "Only preparation failures lack a clock",
        )
        if value.error in ("preparation_failure", "engine_failure"):
            require(not value.pose, "Unexpected pose for a failed call")
        else:
            require(re.fullmatch("[0-9a-f]{64}", value.pose), "Missing comparator prediction digest")
        outputs[name][key] = value
    require(all(v.keys() == cases.keys() for v in outputs.values()), "Missing comparator records")
    return outputs


def load(directory=EVIDENCE, *, check_manifest=True):
    root = Path(directory)
    if check_manifest:
        require(json.loads((root / "manifest.json").read_text()) == manifest(root), "CPU evidence changed")
    cases = read_cases(RESULTS / "cases.csv")
    unique = {
        (r["panel"], r["case"]) for r in read(RESULTS.parent / "nine/cases.csv") if r["retained"] == "1"
    }
    config = json.loads((root / "run.json").read_text())
    validate_setup(config)
    calls, rotors = timings(read(root / "timings.csv.gz"), cases, config)
    values = scored(read(root / "verified.csv.gz"), calls)
    # The two policies issue exactly the same command in every case without
    # a reference ligand. Detect any difference, including within-box ranking.
    for arm in values:
        if arm + SUFFIX in values:
            for k, c in cases.items():
                if not c.occupied:
                    require(
                        values[arm][k].pose == values[arm + SUFFIX][k].pose,
                        "A reference-free case changed across the two modes",
                    )
    controls = load_controls(read(root / "controls.csv.gz"), cases)
    values.update(controls)
    return Study(cases, subsets(cases, rotors, unique), values, config)
