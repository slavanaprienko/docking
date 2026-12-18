"""Recount candidate coverage and validate its relation to reported pose ranks."""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
FILES = ("selection.csv", "ceiling-cases.csv", "refinement.csv.gz")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(path, arm=None):
    opener = gzip.open if path.suffix == ".gz" else open
    records = {}
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if arm and (row["arm"] != arm or row["panel"] != "cross"):
                continue
            case = row["case"]
            require(case.startswith("cross-") and case not in records, f"Invalid or duplicate case {case}")
            records[case] = row
    return records


def check(row, pool, choice):
    case = row["case"]
    require(case == pool["case"] == choice["case"], f"Mismatched record for {case}")
    total, kept = int(pool["pool_candidates"]), int(row["kept"])
    full_near, near = int(pool["near_native_candidates"]), int(row["near"])
    require(0 <= near <= min(kept, full_near) and full_near <= total, f"Invalid hit count for {case}")
    require(0 <= full_near - near <= total - kept, f"Impossible discarded count for {case}")
    require(min(248, total) <= kept <= min(376, total), f"Invalid selection size for {case}")
    require(bool(total) == (pool["pool_status"] == "ok") == (choice["status"] == "ok"),
            f"Inconsistent preparation status for {case}")
    hit = row["status"] == "joint_pass"
    if hit:
        error = float(row["rmsd_A"])
        require(near and 0 <= int(row["witness"]) < total and math.isfinite(error) and 0 <= error < 2.,
                f"Invalid witness for {case}")
        require(re.fullmatch("[0-9a-f]{64}", row["pose_sha256"]), f"Invalid pose hash for {case}")
    else:
        reason = "shared_preparation_failed" if not total else "no_physical_pass" if near else "no_geometric_hit"
        require(row["status"] == reason and not any(row[k] for k in ("witness", "rmsd_A", "pose_sha256")),
                f"Invalid miss for {case}")
    full = pool["joint26_status"] == "hit"
    first, nine = int(choice["joint26_first"]), int(choice["joint26_top9"])
    require(0 <= first <= nine <= hit <= full <= bool(full_near), f"Impossible coverage for {case}")
    ranker, assisted = int(row["ranker24_near"]), int(row["history24_near"])
    require(0 <= ranker <= min(24, near) and 0 <= assisted <= min(24, full_near),
            f"Invalid top-24 geometry for {case}")
    require(pool["matched"] == choice["frozen_common_vina"] and pool["no_pb115"] == choice["no_pb115"],
            f"Different subsets for {case}")
    return dict(cases=1, candidates=total, kept=kept, full_geometry=int(full_near > 0),
                kept_geometry=int(near > 0), full_joint=int(full), kept_joint=int(hit),
                atom_first=first, atom_top9=nine, ranker24_geometry=int(ranker > 0),
                history24_geometry=int(assisted > 0))


def summarize(folder=HERE):
    proof = json.loads((folder / "selection-provenance.json").read_text(encoding="utf-8"))
    for name in FILES:
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        require(digest == proof["files"][name], f"Unexpected file digest for {name}")
    selection, pool = (index(folder / f) for f in FILES[:2])
    choices = index(folder / FILES[2], "choice")
    require(len(pool) == 638 and selection.keys() == pool.keys() == choices.keys(), "Inconsistent case lists")
    data = {k: check(row, pool[k], choices[k]) for k, row in selection.items()}
    result = {}
    for label, flags in (("all", ()), ("matched", ("matched",)), ("new_receptors", ("no_pb115",)),
                         ("matched_new_receptors", ("matched", "no_pb115"))):
        selected = [v for k, v in data.items() if all(pool[k][f] == "1" for f in flags)]
        result[label] = {k: sum(v[k] for v in selected) for k in next(iter(data.values()))}
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
