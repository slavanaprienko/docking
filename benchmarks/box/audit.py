"""Audit the training roster, accession splits and numerical exports with Python alone."""

import argparse
import ast
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks.pareto.study import RESULTS, read, require
from .plan import split

ROOT = Path(__file__).resolve().parent
TRAINING = ROOT / "training"
WEIGHTS = ROOT.parent / "weights" / "refinement"
EXCLUSIONS = "d459e663dcdaa6a0b906c4ddc97cf8257964c9484bf2123479eb2ca5670807bc"


def details(name):
    return json.loads((TRAINING / f"{name}.json").read_text(encoding="utf-8"))


def benchmark_ids(checkout):
    keys = {(r["panel"], r["case"]) for r in read(RESULTS / "cases.csv")}
    rows = [r for r in read(checkout / "datasets/metadata/entries.csv") if (r["panel"], r["case"]) in keys]
    require(
        len(rows) == len(keys) == len({(r["panel"], r["case"]) for r in rows}) == 2772,
        "Missing or repeated benchmark entries",
    )
    ids = {r[column].upper() for r in rows for column in ("receptor", "reference")}
    require(
        len(ids) == 2437 and all(re.fullmatch("[A-Z0-9]{4}", s) for s in ids),
        "Unexpected benchmark endpoints",
    )
    return ids


def verify_pairs(rows, blocked):
    unique, used = set(), set()
    for row in rows:
        pair = row["pair"]
        endpoints = pair.split("__")
        require(
            len(endpoints) == 2 and all(re.fullmatch("[A-Z0-9]{4}_[A-Z0-9]+", e) for e in endpoints),
            "Invalid structure identifier",
        )
        require(pair not in unique, "Duplicate pair")
        require(row["split"] == split(row["family"]), "An accession crosses partitions")
        require(row["redock"] == (endpoints[0] == endpoints[1]), "Incorrect pair type")
        require(
            row["redock"] or endpoints[0][:4] != endpoints[1][:4], "A cross-dock reuses its own structure"
        )
        unique.add(pair)
        used.update(e[:4] for e in endpoints)
    require(used.isdisjoint(blocked), "A training or calibration structure was excluded")
    return used


def cohort(rows, info):
    subset = rows[: info["registered"]]
    omitted = set(info["omitted"])
    active = [r for r in subset if r["pair"] not in omitted]
    require(
        len(active) + len(omitted) == len(subset) and len(omitted) == len(info["omitted"]),
        "Unknown or duplicate omission",
    )
    require(
        Counter(r["split"] for r in active) == {"train": info["train"], "valid": info["valid"]},
        "Training split size differs from the saved run",
    )
    families = {p: {r["family"] for r in active if r["split"] == p} for p in ("train", "valid")}
    require(families["train"].isdisjoint(families["valid"]), "Shared validation accession")
    return families


def verify(checkout=None):
    tree, graph, motion = map(details, ("sounder", "gannet", "helm"))
    fits, vote = details("eligibility"), details("calibration")
    raw = gzip.decompress((TRAINING / "roster.jsonl.gz").read_bytes())
    blocked = (TRAINING / "excluded.txt").read_bytes()
    require(
        sha256(raw).hexdigest() == tree["roster"] and sha256(blocked).hexdigest() == EXCLUSIONS,
        "Changed training or exclusion list",
    )
    block = set(blocked.decode("ascii").split())
    rows = [json.loads(line) for line in raw.splitlines()]
    used = verify_pairs(rows, block)
    require(len(block) == 3291 and len(rows) == 44628 and len(used) == 10587, "Different source cohort")
    ranking = fits["ranking"]
    families = cohort(rows, ranking)
    for item in (tree, graph):
        require(set(item["failed"]) == set(ranking["omitted"]), "Different training omissions")
        require(
            item["training_pairs"] == ranking["train"]
            and item["validation_pairs"] == ranking["valid"]
            and item["training_families"] == len(families["train"])
            and item["validation_families"] == len(families["valid"]),
            "Inconsistent fitting or calibration split",
        )
    require(
        tree["schema"] == graph["schema"]
        and tree["prefix"] == graph["options"]["upto"] == ranking["registered"],
        "Different feature schema or ranking cohort",
    )
    require(
        vote["cases"] == ranking["valid"] and vote["families"] == len(families["valid"]),
        "Different calibration set",
    )
    motion_set = fits["movement"]
    cohort(rows, motion_set)
    require(
        motion["options"]["upto"] == motion_set["registered"]
        and motion["train"] == motion_set["train"]
        and motion["valid"] == motion_set["valid"],
        "Different movement training set",
    )
    source = ROOT.parents[1] / "docking/refine/passage.py"
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"SOUNDER", "GANNET", "HELM", "VOTE"}
    }
    exports = {
        "sounder": tree["export"]["sha256"],
        "gannet": graph["weight_sha256"],
        "helm": motion["weights"],
    }
    for name, expected in exports.items():
        digest = sha256((WEIGHTS / f"{name}.npz").read_bytes()).hexdigest()
        require(expected == digest == constants[name.upper()], f"Changed model export {name}")
    require(tuple(vote["parameters"]["list"]["final"]) == constants["VOTE"], "Changed calibration")
    if checkout is not None:
        ids = benchmark_ids(checkout)
        require(ids <= block and ids.isdisjoint(used), "Benchmark endpoint in new training roster")
        print(f"All {len(ids):,} benchmark PDB IDs are excluded from the box-only training roster.")
    return exports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baselines", type=Path, help="Also check the docking-benchmarks entry index")
    print("Verified", ", ".join(verify(p.parse_args().baselines)))
