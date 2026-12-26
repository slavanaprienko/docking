"""Check paired runs that change only ligand strain or the cofactor policy.

Run after the original prediction bundles pass the ledger audit. This
examines the ordered candidate IDs and recorded interventions in addition
to the first-pose identities. No benchmark coordinates are loaded.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from benchmarks.box.report import registration
from benchmarks.pareto.study import require


def changed(left, right):
    for key in (
        "panels",
        "modes",
        "threads",
        "seed",
        "budget",
        "sampling",
        "spacing",
        "shortlist",
        "current",
        "fraction",
        "basin",
        "steps",
        "flexible",
        "drift",
    ):
        require(left.get(key) == right.get(key), f"Changed setting: {key}")
    for key in ("weights", "forces"):
        require(
            left["identity"][key] == right["identity"][key],
            f"Changed coefficients: {key}",
        )
    if not left.get("strain_guard") and right.get("strain_guard"):
        require(left.get("wall") == right.get("wall"), "Changed cofactor policy too")
        return "strain"
    if not left.get("wall") and right.get("wall"):
        require(
            bool(left.get("strain_guard")) == bool(right.get("strain_guard")),
            "Changed strain policy too",
        )
        return "cofactor"
    raise ValueError("Expected one additional protection")


def check_case(a, b, policy):
    """Check invariants that hold even when the two physical decisions differ."""
    require(policy in ("strain", "cofactor"), "Unknown protection")
    require(not a["status"] and not b["status"], "Unsuccessful prediction")
    require(a["candidates"] == b["candidates"], "Candidate count changed")
    x, y = a["methods"]["first"], b["methods"]["first"]
    selected = x["selected"] != y["selected"]
    first = x["selected"][0] != y["selected"][0]
    new_pose = x["pose"] != y["pose"]
    ranks = b["strain_adjusted_ranks"]
    require(
        len(ranks) == len(set(ranks))
        and all(type(i) is int and 1 <= i <= len(y["selected"]) for i in ranks),
        "Invalid list of repaired poses",
    )
    if policy == "strain":
        require(not selected, "Ligand repair changed the candidate order")
        require(
            a.get("structural_atoms", 0) == b.get("structural_atoms", 0),
            "Different structural atom count",
        )
        active = 1 in ranks
    else:
        require(not a.get("structural_atoms", 0), "Cofactors already present")
        active = b["structural_atoms"] > 0
        require(active or not selected, "Changed ranking without a cofactor")
    require(active or not new_pose, "First pose changed without an intervention")
    return dict(
        cases=1,
        applicable=int(active),
        changed_order=int(selected),
        changed_first_id=int(first),
        changed_first_pose=int(new_pose),
    )


def compare(before, after):
    left, right = [json.loads((p / "study.json").read_bytes()) for p in (before, after)]
    policy = changed(left, right)
    total = Counter()
    panels = {}
    for panel, key in registration():
        a, b = [
            json.loads((p / panel / (key + ".json")).read_bytes())
            for p in (before, after)
        ]
        require(
            all((r["panel"], r["case"]) == (panel, key) for r in (a, b)),
            "Inconsistent prediction ID",
        )
        for protocol, record in ((left, a), (right, b)):
            if protocol.get("wall"):
                require("structural_atoms" in record, "Cofactor count missing")
            else:
                require(not record.get("structural_atoms", 0), "Unexpected cofactors")
        result = check_case(a, b, policy)
        total.update(result)
        panels.setdefault(panel, Counter()).update(result)
    return dict(
        before=before.name,
        after=after.name,
        intervention=policy,
        code_changes=[
            k
            for k in ("sources", "search", "library")
            if left["identity"][k] != right["identity"][k]
        ],
        total=total,
        panels=panels,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.before, args.after), indent=2, sort_keys=True))
