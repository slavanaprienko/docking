"""Collect PDB endpoint exclusions from training and registered benchmark metadata."""

import csv
import json
from pathlib import Path
import re


def pdb(value):
    text = str(value).upper()
    if not re.fullmatch(r"[0-9][A-Z0-9]{3}", text):
        raise ValueError(f"Invalid PDB identifier {value!r}")
    return text


def prefix(value):
    return pdb(value[:4])


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text())


def training(repo, corpus, extra=()):
    """Exclude every prepared-complex endpoint, including unused training candidates."""
    groups = {
        "combined_corpus": {prefix(path.name) for path in corpus.iterdir() if re.fullmatch(r"[0-9][A-Z0-9]{3}_.+", path.name)},
        "ranker": {pdb(row["entry"]) for row in read(repo / "benchmarks/pose_ranking/development.json")["items"]},
        "physics": {pdb(row["pdb"]) for row in table(repo / "benchmarks/pose_refinement/physics/training.csv")},
        "transfer": {prefix(row["id"]) for row in read(repo / "benchmarks/results/transfer/training.json")["cases"]},
    }
    quay = read(repo / "benchmarks/cpu/v014/quay-training.json")
    groups["quay"] = {prefix(endpoint) for part in ("training", "validation") for pair in quay[part] for endpoint in pair.split("__")}
    groups["additional_training"] = {pdb(line) for path in extra for line in path.read_text().split()}
    return groups


def benchmarks(repo, frontier, registration, old_keys):
    """Use registered endpoint metadata, without opening scores or coordinate answers."""
    base = repo / "benchmarks"
    groups = {"posex_current": {pdb(row[field]) for row in registration["roster"] if row["key"] in old_keys
                              and row["panel"] == "cross" for field in ("receptor_entry", "reference_entry")}}
    groups["astex"] = {pdb(row[field]) for row in table(base / "cpu/astex.csv") for field in ("query", "receptor")}
    groups["wierbowski"] = {pdb(row[field]) for row in table(base / "cpu/cohorts.csv") if row["panel"].lower() == "wierbowski"
                           for field in ("query", "receptor") if row[field]}
    groups["tide_current"] = {pdb(row[field]) for row in table(base / "tide/candidates.csv") for field in ("query", "receptor")}
    groups["aligndock"] = {prefix(endpoint) for row in read(frontier / "aligndock-roster.json") for endpoint in row["key"].split("__")}
    groups["posebusters"] = {prefix(row["key"]) for row in read(frontier / "roster.json") if row["panel"] == "posebusters"}
    groups["winter"] = {prefix(row[field]) for row in table(base / "gpu/winter/roster.csv") for field in ("case", "donor") if row[field]}
    comparison = base / "results/comparison"
    for name, field in (("astex", "entry"), ("casf-predictions", "entry"), ("apo", "id")):
        groups[f"legacy_{name}"] = {prefix(row[field]) for row in read(comparison / (name + ".json"))["cases"]}
    for name in ("dockgen", "posebusters"):
        groups[f"legacy_{name}"] = {pdb(row["pdb"]) for row in read(comparison / (name + "-roster.json"))}
    return groups


def union(groups):
    return set().union(*groups.values())


def write_groups(path, groups):
    path.write_text(json.dumps({name: sorted(ids) for name, ids in sorted(groups.items())}, indent=2) + "\n")
