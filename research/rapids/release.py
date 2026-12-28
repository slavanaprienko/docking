"""Reconcile the one-time submission with the persistent custodian registry.

The judge emits no individual test results. Export only the official aggregates,
timestamps, digests and summary of invocation times.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
from collections import Counter

from docking_benchmarks.headwaters.bundle import read_role
from docking_benchmarks.headwaters.common import FROZEN, index, require
from docking_benchmarks.headwaters.holdout import (
    check_release,
    confirm,
    execution,
    read,
)
from research.tributary.kit import sha, write
from research.tributary.validation.report import timing


def report(work, registry, artifact):
    folder = work / "final"
    packet = work / "issued/inputs.zip"
    issuance = work / "issued/release.json"
    procedure = work / "procedure.json"
    check_release(FROZEN, packet, issuance, artifact, procedure)
    submission = folder / "seal.json"
    info = read(submission)
    key = read(issuance)
    gate = registry / key["id"]
    result = read(folder / "scores/result.json")
    accepted = read(gate / "submitted.json")
    require(
        key == read(gate / "release.json") == info["release"]
        and result == read(gate / "result.json")
        and result["role"] == "test"
        and result["release"] == key["id"]
        and result["seal"] == accepted["seal"] == sha(submission)
        and result["artifact"] == sha(artifact) == key["artifact"]
        and result["suite"] == key["suite"]
        and result["evaluator"] == key["evaluator"],
        "Unregistered release or missing submission",
    )
    require(
        confirm(FROZEN, packet, folder / "predictions", submission, registry) == info,
        "Changed sealed submission",
    )
    verified = execution(folder / "predictions", info["predictions"], key["settings"])
    require(verified == info["execution"], "Evidence of execution changed")
    times = [
        datetime.fromisoformat(t)
        for t in (
            key["issued"],
            info["sealed"],
            accepted["received"],
            result["measured"],
        )
    ]
    require(times == sorted(times), "Submission events out of order")
    roster = index(read_role(FROZEN, "test"), "id")
    calls = [
        json.loads(line) for line in (folder / "calls.jsonl").read_text().splitlines()
    ]
    stats = {"all": timing(calls)}
    for task in ("cross", "redock"):
        selected = [r for r in calls if roster[r["id"]]["task"] == task]
        groups = Counter(roster[r["id"]]["group"] for r in selected)
        metrics = result["tasks"][task]
        require(
            metrics["cases"] == len(selected) and metrics["groups"] == len(groups),
            "Different task or cohort",
        )
        stats[task] = dict(**timing(selected), largest_group=max(groups.values()))
    return dict(
        result=result,
        procedure=sha(procedure),
        issue=sha(issuance),
        execution=verified,
        timing_seconds=stats,
        sealed=info["sealed"],
        received=accepted["received"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "registry", "artifact", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    summary = report(a.work, a.registry, a.artifact)
    write(a.output, summary)
    print(summary["timing_seconds"])
