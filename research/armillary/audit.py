"""Recount the decision from anonymous group counts without any molecular data."""

from argparse import ArgumentParser
import csv
from fractions import Fraction
import gzip
import io
import json
from pathlib import Path
import numpy as np

from research.tributary.kit import load, digest, sha
from . import ledger

HERE = Path(__file__).resolve().parent
RAW = {
    "clockwork": "hairspring",
    "seasons": "hairspring-late",
    **{
        name: "hairspring-" + name
        for name in "aphelion cassini galileo halley rhea gemini bluehour moonbow auriga".split()
    },
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder, key, filename):
    with gzip.open(folder / (key + ".json.gz"), "rt") as stream:
        data = json.load(stream)
    raw = key != "groups"
    require(data.get("endpoint") == (key if raw else None), "Wrong endpoint")
    rows = list(ledger.recap(data, raw=raw))
    rebuilt = io.StringIO()
    writer = csv.DictWriter(rebuilt, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    require(
        rebuilt.getvalue().encode() == (folder / filename).read_bytes(),
        f"Disagreement with {filename}",
    )
    return data, rows


def mean(record, groups, task):
    return sum(
        Fraction(hit, n)
        for (hit, _, _), (n, _) in zip(
            record["paired"][task], groups[task], strict=True
        )
    ) / len(groups[task])


def possible(record, groups, redock_floor):
    hits, tight, _ = map(sum, zip(*record["paired"]["cross"], strict=True))
    return (
        hits >= 2240
        and tight >= 972
        and mean(record, groups, "cross") >= Fraction(6725, 10000)
        and mean(record, groups, "redock") >= redock_floor
    )


def compare(raw, filtered):
    require(
        raw["coefficients"] == filtered["coefficients"], "Different parameter budgets"
    )
    for task in ("cross", "redock"):
        # The same first pose is scored at both cutoffs. A failure of physical
        # validity on a pose within 1 Å must also remove it from the 2 Å count.
        diff = np.asarray(raw["paired"][task]) - np.asarray(filtered["paired"][task])
        require(
            np.all(diff[:, :2] >= 0) and np.all(diff[:, 1] <= diff[:, 0]),
            "The physical and geometric counts cannot describe the same first poses",
        )


def control(key):
    """The last sampling study repeats five earlier 18-search configurations."""
    study, method = key
    if study not in ("auriga", "hairspring-auriga"):
        return None
    if method in ("agree", "smooth", "majority"):
        origin = "gemini"
    elif method in ("joint", "residual"):
        origin = "moonbow"
    else:
        return None
    return (study.removesuffix("auriga") + origin, method + ".orc")


def repeated(rows):
    """Compare all five geometric controls and any repeated physical decisions."""
    count = 0
    for key, row in rows.items():
        original = control(key)
        if original is None or original not in rows:
            continue
        other = rows[original]
        require(
            row["coefficients"] == other["coefficients"]
            and row["paired"] == other["paired"],
            "Different outcomes for an identical search and score",
        )
        count += 1
    return count


def screen(data, motion, selected):
    groups = data["groups"]
    require(groups == motion["groups"], "Different groups")
    verified = {
        (u["study"], u["method"]): u for u in data["rows"] if u["kind"] == "prediction"
    }
    raw = {(r["study"], r["method"]): r for r in motion["rows"]}
    require(repeated(raw) == 5, "Missing original controls")
    repeated(verified)
    truss = verified["bounds", "truss"]
    floor = mean(truss, groups, "redock") - Fraction(2, 100)
    require(
        set(selected) == set(RAW) == {r["study"] for r in motion["rows"]},
        "Incomplete study list",
    )
    expected = set()
    for key, info in selected.items():
        if info is not None:
            expected.update(
                (RAW[key], method) for method in ["truss", *info["methods"]]
            )
    require(
        expected == {k for k in verified if k[0] in RAW.values()},
        "Missing or undeclared physical assessments",
    )
    possible_count = 0
    for r in motion["rows"]:
        k = RAW[r["study"]], r["method"]
        if possible(r, groups, floor):
            possible_count += 1
            require(
                k in expected, "An eligible geometric result lacks a physical verdict"
            )
        if k in expected:
            compare(r, verified[k])
            expected.remove(k)
        if k[1] == "truss" and k in verified:
            require(verified[k]["paired"] == truss["paired"], "Changed control")
    require(not expected, "Missing geometric results")
    return possible_count


def rank(data, rows):
    passed = []
    for record, row in zip(data["rows"], rows, strict=True):
        if row["gate"]:
            require(row["kind"] == "prediction", "Ineligible comparison")
            key = (
                -mean(record, data["groups"], "cross"),
                -row["cross_valid"],
                -row["cross_within_1"],
                row["coefficients"],
                row["method"],
                row["study"],
            )
            passed.append((key, row))
    return [row for _, row in sorted(passed)]


def audit(folder):
    decision = load(folder / "selection.json")
    data, rows = read(folder, "groups", "study.csv")
    motion, _ = read(folder, "motion", "motion.csv")
    geometry, _ = read(folder, "geometry", "geometry.csv")
    require(data["groups"] == geometry["groups"], "Different starting groups")
    count = screen(data, motion, decision["geometry"])
    choices = rank(data, rows)
    first = choices[0] if choices else None
    n = sum(r["kind"] == "prediction" for r in rows)
    studies = list(dict.fromkeys(r["study"] for r in rows))
    require(
        decision["stage"] == ("replay" if choices else "development")
        and decision["selected"] == first
        and decision["qualified"] == choices
        and decision["predictions"] == n
        and decision["comparisons"] == len(rows)
        and studies
        == ["bounds", "pilot", "crossbeam", "compass", "sidereal", *decision["studies"]]
        and decision["ledger"] == digest(data)
        and decision["criteria"] == sha(HERE / "verify.py")
        and decision["source"] == sha(HERE / "pennant.py"),
        "Decision does not reproduce",
    )
    distinct = {
        control((r["study"], r["method"])) or (r["study"], r["method"]) for r in choices
    }
    return {
        "qualifying_recipes": len(distinct),
        "predictions": n,
        "possible_in_motion": count,
        "qualified": len(choices),
        "selected": [first["study"], first["method"]] if first else None,
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=HERE / "evidence")
    print(json.dumps(audit(**vars(p.parse_args())), indent=2))
