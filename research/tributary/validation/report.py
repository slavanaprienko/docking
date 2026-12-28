"""Verify all validation runs on the data host and export aggregate findings only.

Run with the unmodified Headwaters 1.0.0 Python package on PYTHONPATH.
No molecular data, keys or links to historical engine results are needed.
"""

import argparse
import hashlib
from collections import Counter
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
import statistics

from docking_benchmarks.headwaters.bundle import read_role
from docking_benchmarks.headwaters.common import FROZEN, digest, index, require, table
from docking_benchmarks.headwaters.compare import compare
from docking_benchmarks.headwaters.holdout import (
    evaluator_id,
    execution,
    files,
    read,
    suite,
)
from docking_benchmarks.headwaters.judge import summary
from docking_benchmarks.protocol import FLAGS, classify

from .runner import MODELS, PACKET, invocation, TIMEOUT, WORKERS


def settings(name, n):
    return dict(
        role="validation",
        cases=n,
        workers=WORKERS,
        timeout=float(TIMEOUT),
        command_sha256=hashlib.sha256(
            json.dumps(invocation(name)).encode()
        ).hexdigest(),
        packet_sha256=PACKET["validation.zip"],
        reader_sha256=PACKET["reader.py"],
        worker_sha256=PACKET["worker.py"],
    )


def timing(rows):
    values = sorted(r["seconds"] for r in rows)
    return dict(
        n=len(values),
        mean=round(statistics.mean(values), 6),
        median=round(statistics.median(values), 6),
        p90=values[(9 * len(values) - 1) // 10],
        status=dict(Counter(r["status"] for r in rows)),
    )


def recount(scores, roster, outcomes):
    rows = index(table(scores / "validation.csv"), "id")
    require(rows.keys() == roster.keys(), "Incomplete validation table")
    totals = []
    for kind in ("cross", "redock"):
        diagnostics = Counter()
        reasons = Counter()
        for i, row in rows.items():
            if roster[i]["task"] != kind:
                continue
            measured = row["status"] == "scored"
            good = {k: measured and row[k] == "True" for k in FLAGS}
            distance = float(row["rmsd"]) if row["rmsd"] else None
            near, hit = classify(distance, good) if measured else (False, False)
            within = hit and distance <= 1.0
            require(
                str(hit) == row["valid_2A"] and str(within) == row["valid_1A"],
                "Inconsistent hit",
            )
            diagnostics["geometric_2A"] += near
            diagnostics["valid"] += all(good.values())
            if near:
                reasons.update(k for k, v in good.items() if not v)
            totals.append(
                dict(id=i, status=row["status"], valid_2A=hit, valid_1A=within)
            )
        outcomes[kind] = dict(diagnostics, rejected_near_native_checks=dict(reasons))
    return summary(totals, roster)


def audit(model, folder, roster, protocol, evaluator):
    seal = read(folder / "seal.json")
    scores = folder / "scores"
    result = read(scores / "result.json")
    for r in (seal, result):
        require(
            r["role"] == "validation"
            and r["suite"] == protocol
            and r["evaluator"] == evaluator,
            "Expected the pinned validation study",
        )
    require(
        result["seal"] == digest(folder / "seal.json")
        and seal["packet"] == PACKET["validation.zip"],
        "Wrong packet or seal",
    )
    require(
        files(folder / "predictions", roster) == seal["predictions"], "Edited poses"
    )
    proof = execution(
        folder / "predictions", seal["predictions"], settings(model, len(roster))
    )
    rows = [
        json.loads(line) for line in (folder / "calls.jsonl").read_text().splitlines()
    ]
    durations = {"all": timing(rows)}
    for kind in ("cross", "redock"):
        durations[kind] = timing([r for r in rows if roster[r["id"]]["task"] == kind])
    diagnostics = {}
    require(
        recount(scores, roster, diagnostics) == result["tasks"],
        "Scores disagree with official counts",
    )
    return dict(
        verified=proof,
        timing_seconds=durations,
        result=result,
        diagnostics=diagnostics,
        sealed=seal["sealed"],
    )


def report(root, freeze):
    metadata = read(freeze)
    protocol = suite(FROZEN)
    evaluator = evaluator_id()
    require(
        metadata["role"] == "validation"
        and metadata["suite"] == protocol
        and metadata["commands"] == {m: invocation(m) for m in MODELS}
        and metadata["workers"] == WORKERS
        and metadata["timeout"] == TIMEOUT
        and metadata["packet"] == PACKET,
        "Changed freeze",
    )
    roster = index(read_role(FROZEN, "validation"), "id")
    require(len(roster) == 607, "Wrong validation roster")
    results = {m: audit(m, root / m, roster, protocol, evaluator) for m in MODELS}
    require(
        max(datetime.fromisoformat(r["sealed"]) for r in results.values())
        <= min(
            datetime.fromisoformat(r["result"]["measured"]) for r in results.values()
        ),
        "Expected all receipts before the first score",
    )
    differences = {
        f"{i} to {j}": compare(FROZEN, root / i / "scores", root / j / "scores")
        for i, j in combinations(MODELS, 2)
    }
    return dict(
        archive=metadata["archive_sha256"],
        freeze=digest(freeze),
        methods=results,
        paired=differences,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("freeze", type=Path)
    a = p.parse_args()
    print(
        json.dumps(report(a.runs, a.freeze), allow_nan=False, sort_keys=True, indent=2)
    )
