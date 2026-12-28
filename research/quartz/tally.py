"""Export anonymous paired counts for auditing shortlist comparisons."""

import argparse
from pathlib import Path

from research.rapids.compare import group_counts
from research.tributary.kit import Training, digest, load, sha, write
from .witness import ORDER

PREFIXES = (1, 2, 3, 5, 9)


def collect(t, root, evidence):
    answer = load(root / "witness.private.json")
    moved = load(root / "prospect.private.json")
    proof = load(root / "witness.json")
    prefixes = load(root / "prospect.json")
    registration = load(root / "bearing.json")
    errors = load(root / "bearing.private.json")
    coverage = load(evidence / "coverage.json")
    if not (
        proof["data"] == prefixes["data"] == coverage["training"] == t.provenance()
        and proof["proof"] == digest(answer)
        and prefixes["scores"] == digest(moved)
        and coverage["matched"] == digest(proof)
        and coverage["refined"] == digest(prefixes)
        and coverage["registration"] == digest(registration)
        and registration["records"] == digest(errors)
        and [r["id"] for r in errors] == t.ids
        and set(answer) == set(moved) == set(t.ids)
    ):
        raise ValueError("Unregistered shortlist outcomes")
    methods = {k: {i: answer[i]["success"][k] for i in t.ids} for k in ORDER}
    hits = {str(n): {i: any(moved[i]["hits"][:n]) for i in t.ids} for n in PREFIXES}
    if hits["9"] != methods["moved_distinct"]:
        raise ValueError("Inconsistent nine-pose successes")
    wrong = {v["id"]: v["category"] for v in errors}
    if any((wrong[i] == "hit") != hits["1"][i] for i in t.ids):
        raise ValueError("Mismatched first-pose diagnostic")
    for key in sorted(set(wrong.values()) - {"hit"}):
        hits[key] = {i: wrong[i] == key for i in t.ids}
        for n in PREFIXES[1:]:
            hits[f"{key}_{n}"] = {i: hits[key][i] and hits[str(n)][i] for i in t.ids}
    for pair in sorted(coverage["metrics"]["cross"]["paired_shortlists"]):
        left, right = pair.split("_to_")
        hits[pair] = {i: methods[left][i] and methods[right][i] for i in t.ids}
    summary = group_counts(t, {**methods, **hits})
    # Only marginal counts and two-way intersections leave the training host.
    summary.pop("profiles")
    return dict(source=sha(__file__), result=digest(coverage), counts=summary)


def run(kit, root, evidence):
    with Training(kit) as t:
        write(evidence / "paired.json", collect(t, root, evidence))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "root", "evidence"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
