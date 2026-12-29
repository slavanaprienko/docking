"""Build a standalone study reader from public aggregates and annotated references."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import re

from research.tributary.kit import load
from .diagnostics import LABELS as SUBSETS, verified, placement
from .external.tables import PANELS, LABELS
from .rivet.recount import checked
from .rivet import vernier

BASE = Path(__file__).resolve().parent
EVIDENCE = BASE / "evidence"
PREVIOUS = BASE.parent / "rapids/evidence"
STEPS = [
    ("jade-folio", "Add one search with a different conformer"),
    ("folio-surface", "Refit surface, polar and protein response terms"),
    ("surface-optic", "Compare up to five refined orientations"),
    ("optic-crown", "Increase from three searches to six"),
    ("crown-truss", "Replace redundant columns with paired contacts"),
]


def csvrows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def compress(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def sources(base=BASE):
    reading = csvrows(base / "references.csv")
    note = (base / "READING.md").read_text(encoding="utf-8")
    linked = re.findall(
        r"^\| \[(.*?)\]\((https://[^)]+)\) \| (.*?) \| (.*?) \|$", note, re.M
    )
    if len(reading) != 128 or len({r["url"] for r in reading}) != len(reading):
        raise ValueError("Expected the complete 128-source review")
    if linked != [(r["source"], r["url"], r["study"], r["idea"]) for r in reading]:
        raise ValueError("Reading list and bibliography disagree")
    if any(
        not r["title"]
        or not r["journal"]
        or not r["url"].startswith(
            ("https://doi.org/", "https://pubmed.ncbi.nlm.nih.gov/")
        )
        for r in reading
    ):
        raise ValueError("Incomplete citation")
    return reading


def data(folder=EVIDENCE):
    v = load(folder / "validation.json")
    t = load(folder / "release/report.json")
    prior = load(PREVIOUS / "release/report.json")
    ext = load(folder / "external.json")
    impact = compress(folder / "impact.json.gz")["tasks"]["cross"]["components"]
    diagnostic = compress(folder / "soundings.json.gz")["tasks"]["cross"]
    geometry = verified(folder)["tasks"]
    followup = checked(folder)
    trials = csvrows(folder / "trials.csv")
    if (
        len(trials) != 840
        or sum(r["metric"] == "joint" for r in trials) != 297
        or len(set(PANELS) ^ set(ext["panels"]))
        or list(LABELS) != ext["labels"]
    ):
        raise ValueError("Unexpected training or historical ledger")
    if t["result"]["artifact"] != ext["archive"] or v["archive"] != ext["archive"]:
        raise ValueError("Release did not use the validation archive")
    examples = [("All cross-docks", diagnostic["overall"])]
    for i, name in enumerate(("≤17", "18–25", "26–34", "35–45", ">45")):
        examples.append((name + " heavy atoms", diagnostic["inputs"]["heavy"][str(i)]))
    examples.extend(
        [
            ("9–12 movable bonds", diagnostic["inputs"]["rotors"]["3"]),
            ("Ring of ≥8 atoms", diagnostic["inputs"]["large_ring"]["True"]),
        ]
    )
    return {
        "release": [t["result"]["tasks"], prior["result"]["tasks"]],
        "validation": [v["result"]["tasks"], v["control"]["tasks"]],
        "pair": v["paired"],
        "speed": t["timing_seconds"],
        "panels": [
            [name, {k: v for k, v in ext["panels"][key].items() if k != "counts"}]
            for key, name in PANELS.items()
        ],
        "labels": ext["labels"],
        "effects": [[label, impact[k]] for k, label in STEPS],
        "diagnostic": examples,
        "pairs": vernier.inspect(folder),
        "switch": {
            k: v["parts"] for k, v in load(folder / "switch.json")["tasks"].items()
        },
        "followup": [
            {
                "study": run["features"]["study"],
                "methods": run["methods"],
                "parameters": run["parameters"],
                "parts": {k: v["parts"] for k, v in run["tasks"].items()},
            }
            for run in followup
        ],
        "placement": {
            task: [
                [name, items[k]["groups"], items[k]["totals"], placement(items[k])]
                for k, name in SUBSETS.items()
                if k in items
            ]
            for task, items in geometry.items()
        },
        "ledger": trials,
        "sources": sources(),
        "archive": ext["archive"],
        "coefficients": load(folder / "training.json")["coefficients"],
    }


def render(payload):
    text = (
        json.dumps(payload, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    shell = (BASE / "report.html.in").read_text(encoding="utf8")
    if shell.count("%%STUDY%%") != 1:
        raise ValueError("Missing report placeholder")
    return shell.replace("%%STUDY%%", text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    target = p.parse_args().destination
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(data()), encoding="utf-8")
    print("Standalone reader", target.name, target.stat().st_size, "bytes")
