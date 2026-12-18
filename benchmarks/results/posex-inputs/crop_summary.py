"""Summarize the answer-informed crop diagnostic. These are not forecasts."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from benchmarks.pose_ranking.aligned import read_panel
from benchmarks.pose_ranking.compare import PairedGroups

PROVENANCE = "bc1172f6cd9fb2def43f93d3692e80ed3ede7917dd7fa55f1d34c781a0c5030d"
ALIGNED = "b64572d9963a9e9ebded91820430246a817ba883f8860ea5f513aa8f82c3c257"
REPEATS = 12
BASE = ("original", "box_center", "box", "centroid")
MASKS = ("residues", "heavy", "surface", "both")
ROTATIONS = {"residues": "rotated", "surface": "surface_rotated", "both": "both_rotated"}
ARMS = (*BASE, *MASKS, *ROTATIONS.values(), "any")
SLATES = ("choices", "raw")
HEADER = ["case", "slate", *ARMS]


def read_outcomes(stream, cases):
    rows = csv.DictReader(stream, strict=True)
    if rows.fieldnames != HEADER:
        raise ValueError("Unexpected diagnostic columns")
    expected = {(key, slate) for key in cases for slate in SLATES}
    records = {}
    for row in rows:
        key = row["case"], row["slate"]
        if key not in expected or None in row or None in row.values():
            raise ValueError(f"Unknown, duplicate or malformed observation {key}")
        expected.remove(key)
        record = {}
        for arm in ARMS:
            limit = REPEATS if arm in ROTATIONS.values() else 1
            value = int(row[arm])
            if value < 0 or value > limit:
                raise ValueError(f"Out-of-range value for {key}, {arm}")
            record[arm] = value / limit
        if max(record.values()) > record["any"]:
            raise ValueError("A selection cannot beat the case ceiling")
        records[key] = record
    if expected:
        raise ValueError("Incomplete case or slate coverage")
    if any(records[k, "choices"]["any"] > records[k, "raw"]["any"] for k in cases):
        raise ValueError("A subset cannot contain a hit absent from the pool")
    return {s: {a: np.array([records[k, s][a] for k in cases]) for a in ARMS} for s in SLATES}


def contrast(x, other, groups):
    diff = x - other
    sums = np.bincount(groups.index, weights=diff)
    rates = sums / groups.sizes
    case_draws = groups.counts @ sums / groups.denominators
    cluster_draws = groups.counts @ rates / groups.ngroups
    return dict(delta=float(diff.mean()), delta95=np.quantile(case_draws, [.025, .975]).tolist(),
                macro_delta=float(rates.mean()), macro_delta95=np.quantile(cluster_draws, [.025, .975]).tolist())


def summarize(data, clusters):
    groups = PairedGroups(clusters, draws=10000, seed=6206)
    result = dict(n=groups.n, clusters=groups.ngroups)
    for slate, values in data.items():
        result[slate] = {}
        for name, hits in values.items():
            rates = np.bincount(groups.index, weights=hits) / groups.sizes
            row = dict(hits=float(hits.sum()), rate=float(hits.mean()), equal=float(rates.mean()))
            result[slate][name] = row
            if name == "any":
                continue
            controls = list(BASE)
            if name in ROTATIONS:
                controls.append(ROTATIONS[name])
            for other in controls:
                if name != other:
                    row[other] = contrast(hits, values[other], groups)
    return result


def checked(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return path


def run():
    meta = json.loads(checked(HERE / "crop-source.json", PROVENANCE).read_bytes())
    if meta["repeats"] != REPEATS:
        raise ValueError("Rotation denominator mismatch")
    with gzip.open(checked(HERE.parent / "external07/aligned.csv.gz", ALIGNED), "rt", newline="", encoding="utf-8") as stream:
        panel = read_panel(stream, "cross")
    with checked(HERE / "crop.csv", meta["outcomes_sha256"]).open(newline="", encoding="utf-8") as stream:
        data = read_outcomes(stream, panel.cases)
    return summarize(data, panel.clusters)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False, sort_keys=True))
