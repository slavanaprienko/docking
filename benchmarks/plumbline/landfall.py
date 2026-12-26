"""Build an offline view of the verified CPU studies from aggregate counts."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from statistics import fmean

from benchmarks.box.report import read as decision, registration
from benchmarks.pareto.study import read, require
from benchmarks.trim.ledger import load_controls
from . import chartroom, flexibility, ledger, paired
from .compare import CONTROLS
from .report import studies
from .standings import FAMILIES, table

HERE = Path(__file__).parent
EVIDENCE = HERE / "evidence"
GNINA = "GNINA default"


@dataclass(frozen=True)
class Record:
    valid: bool
    precise: bool
    near: bool
    seconds: float | None

    def __post_init__(self):
        require(self.precise <= self.valid <= self.near, "Contradictory pose outcomes")


def cohorts(cases):
    rotors = flexibility.load()
    ids, outcomes = chartroom.read(EVIDENCE / "chartroom.csv.gz", cases)
    groups = {
        key: []
        for key in (
            "All cases",
            "Cross-docking",
            "Independent pockets",
            "Apo receptors",
            *FAMILIES,
            "Original cases",
            "Added cases",
            "PoseX-CD original",
            "PoseX-CD added",
            *(b + " rotatable bonds" for b in flexibility.BANDS),
            "Different query graph",
            "New ring topology",
        )
    }
    for k, case in cases.items():
        groups["All cases"].append(k)
        groups[case.family].append(k)
        if case.family != "PoseBusters":
            groups["Cross-docking"].append(k)
        if case.site in {"independent", "occupied"}:
            groups["Independent pockets"].append(k)
        if case.site == "apo":
            groups["Apo receptors"].append(k)
        groups["Added cases" if k[0].endswith("-added") else "Original cases"].append(k)
        if case.family == "PoseX-CD":
            groups[
                "PoseX-CD added" if k[0].endswith("-added") else "PoseX-CD original"
            ].append(k)
        groups[flexibility.band(rotors[k]) + " rotatable bonds"].append(k)
        train, both = outcomes[ids[k]]
        if train != "same_graph":
            groups["Different query graph"].append(k)
        if both == "new_core":
            groups["New ring topology"].append(k)
    return groups


def predictions(scores, times, data, *, tandem=False):
    clocks = {}
    with gzip.open(times, "rt", newline="") as f:
        for r in csv.DictReader(f):
            name = r["method"] + ("/first" if tandem else "")
            clocks[name, r["panel"], r["case"]] = float(r["seconds"])
    with gzip.open(scores, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["rank"] != "1":
                continue
            key, name = (r["panel"], r["case"]), r["method"]
            d = decision(r)
            require(key not in data[name], "Duplicate timing study")
            data[name][key] = Record(
                d.hit, d.hit and float(r["rmsd"]) <= 1, d.near, clocks.pop((name, *key))
            )
    require(not clocks, "Unscored cases")


def details(label, cpu, fitted=None, total=None):
    if label.endswith("/first"):
        label = label[:-6].capitalize()
    return dict(
        name=label, cpu=cpu.split("EPYC ")[1].split()[0], fit=fitted, count=total
    )


def audit_all(cases, prefixes):
    scores = defaultdict(dict)
    meta = {}
    controls = load_controls(read(CONTROLS), cases)
    for name, results in controls.items():
        for k, r in results.items():
            scores[name][k] = Record(r.hit, r.hit and r.rmsd <= 1, r.near, r.seconds)
    rows = table(prefixes, HERE / "weights")
    for prefix in prefixes:
        _, file, clock = ledger.paths(prefix)
        predictions(file, clock, scores)
    for row in rows:
        name = row["method"]
        fitted = row["coefficients"]
        total = fitted + row["settings"] if fitted != "" else None
        meta[name] = details(name, row["processor"], fitted or None, total)
        require(
            sum(v.valid for v in scores[name].values()) == row["valid"], "Hit mismatch"
        )
    return meta, scores


def audit_paired(folder):
    summary = paired.check(folder, HERE / "weights")
    studies = json.loads((folder / "study.json").read_bytes())["protocols"]
    scores, meta = defaultdict(dict), {}
    predictions(folder / "scores.csv.gz", folder / "times.csv.gz", scores, tandem=True)
    for method, protocol in studies.items():
        key = method + "/first"
        fit = (
            None if method == "gnina" else protocol["coefficients"] + protocol["forces"]
        )
        meta[key] = details(
            GNINA if method == "gnina" else key,
            protocol["processor"],
            fit,
            summary[method]["parameters"],
        )
    meta[GNINA] = meta.pop("gnina/first")
    scores[GNINA] = scores.pop("gnina/first")
    return meta, scores


def summarize(cases, keys, scores, meta):
    """Time every displayed method on the identical set of timed cases."""
    common = [k for k in keys if all(m[k].seconds is not None for m in scores.values())]
    group = {k: (cases[k].family, cases[k].group) for k in keys}
    methods = []
    for name, info in meta.items():
        data = scores[name]
        grouped = defaultdict(list)
        for k in keys:
            grouped[group[k]].append(data[k].valid)
        counts = {}
        for attr in ("valid", "precise", "near"):
            hits = {k for k in keys if getattr(data[k], attr)}
            ref = {k for k in keys if getattr(scores[GNINA][k], attr)}
            counts[attr] = [len(hits), len(hits - ref), len(ref - hits)]
        methods.append(
            dict(
                **info,
                **counts,
                groups=round(100 * fmean(map(fmean, grouped.values())), 5),
                seconds=round(fmean(data[k].seconds for k in common), 6),
            )
        )
    return dict(
        n=len(keys), timed=len(common), groups=len(set(group.values())), methods=methods
    )


def build():
    cases = registration()
    groups = cohorts(cases)
    sources = {"All CPU studies": audit_all(cases, studies(EVIDENCE))}
    if (EVIDENCE / "tandem").exists():
        sources["Same CPU and load"] = audit_paired(EVIDENCE / "tandem")
    result = {}
    for title, (meta, scores) in sources.items():
        require(meta.keys() == scores.keys(), "Missing study")
        require(
            all(d.keys() == cases.keys() for d in scores.values()), "Incomplete study"
        )
        result[title] = {
            k: summarize(cases, ids, scores, meta) for k, ids in groups.items()
        }
    return result


def render(data):
    source = (HERE / "landfall.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    require(source.count("@@OBSERVATIONS@@") == 1, "Missing data slot")
    return source.replace("@@OBSERVATIONS@@", payload)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    report = render(build())
    with path.open("x", encoding="utf-8") as dest:
        dest.write(report)
