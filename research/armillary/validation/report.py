"""Recount a sealed validation, compare to Truss and enforce the frozen decision."""

import argparse
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path

from docking_benchmarks.headwaters.bundle import read_role
from docking_benchmarks.headwaters.common import FROZEN, digest, index, require, table
from docking_benchmarks.headwaters.compare import paired, validation
from docking_benchmarks.headwaters.holdout import (
    evaluator_id,
    execution,
    files,
    read,
    suite,
)
from research.keystone.validation import report as truss
from research.rapids.validation import report as jade
from research.tributary.validation import report as prior
from research.tributary.validation.runner import PACKET, WORKERS, TIMEOUT
from .runner import COMMAND
from .freeze import POLICY

KEY = Path(__file__).parents[1] / "evidence"
REFERENCE = Path(truss.__file__).parents[1] / "evidence"


def decision(rows):
    def rate(task, column):
        a = rows[task]
        return sum(Fraction(r[column], r[0]) for r in a) / len(a)

    passes = dict(
        floor=rate("cross", 1) > Fraction(str(POLICY["min_rate"])),
        improvement=rate("cross", 1) > rate("cross", 3),
        redock=rate("redock", 1)
        >= rate("redock", 3) - Fraction(str(POLICY["max_redock_loss"])),
    )
    return dict(criteria=passes, eligible=all(passes.values()), rule=POLICY)


def counts(roster, after, before, strict):
    report = dict(columns=["n", "saros", "saros_1A", "truss", "gained", "lost"])
    for task in ("cross", "redock"):
        groups = defaultdict(list)
        for i, row in roster.items():
            if row["task"] == task:
                groups[row["group"]].append(i)
        report[task] = [
            [
                len(ids),
                sum(after[i] for i in ids),
                sum(strict[i] for i in ids),
                sum(before[i] for i in ids),
                sum(after[i] and not before[i] for i in ids),
                sum(before[i] and not after[i] for i in ids),
            ]
            for _, ids in sorted(groups.items())
        ]
    return report


def verify_worker(here, freeze):
    meta = read(freeze)
    seal = read(here / "seal.json")
    roster = index(read_role(FROZEN, "validation"), "id")
    require(
        meta == read(KEY / "freeze.json")
        and meta["candidate"] == read(KEY / "training.json")["candidate"]
        and meta["command"] == COMMAND == jade.COMMAND
        and meta["policy"] == POLICY
        and meta["packet"] == PACKET
        and meta["workers"] == WORKERS
        and meta["timeout"] == TIMEOUT,
        "Different frozen invocation",
    )
    require(
        seal["packet"] == PACKET["validation.zip"]
        and meta["role"] == seal["role"] == "validation"
        and meta["suite"] == seal["suite"] == suite(FROZEN)
        and seal["evaluator"] == evaluator_id()
        and files(here / "predictions", roster) == seal["predictions"],
        "Unrecognized validation files",
    )
    calls = [json.loads(r) for r in (here / "calls.jsonl").read_text().splitlines()]
    proof = execution(here / "predictions", seal["predictions"], jade.settings())
    return meta, seal, roster, calls, proof


def report(here, reference, prior_jade, freeze):
    meta, seal, roster, calls, proof = verify_worker(here, freeze)
    scores = here / "scores"
    record = read(scores / "result.json")
    require(
        record["suite"] == meta["suite"]
        and record["evaluator"] == seal["evaluator"]
        and record["role"] == "validation"
        and record["seal"] == digest(here / "seal.json")
        and datetime.fromisoformat(seal["sealed"])
        <= datetime.fromisoformat(record["measured"]),
        "Wrong validation result",
    )
    diagnostics = {}
    require(
        prior.recount(scores, roster, diagnostics) == record["tasks"], "Bad joint count"
    )
    control = truss.report(reference, prior_jade, REFERENCE / "freeze.json")
    require(control == read(REFERENCE / "validation.json"), "Wrong control receipt")
    before = validation(FROZEN, reference / "scores", roster)
    after = validation(FROZEN, scores, roster)
    strict = {
        r["id"]: int(r["valid_1A"] == "True") for r in table(scores / "validation.csv")
    }
    groups = counts(roster, after, before, strict)
    timing = dict(all=prior.timing(calls))
    for task in ("cross", "redock"):
        timing[task] = prior.timing(
            [r for r in calls if roster[r["id"]]["task"] == task]
        )
    return dict(
        candidate=meta["candidate"],
        freeze=digest(freeze),
        archive=meta["archive_sha256"],
        sealed=seal["sealed"],
        verified=proof,
        diagnostics=diagnostics,
        result=record,
        control=control["result"],
        paired=paired(roster, before, after),
        groups=groups,
        timing_seconds=timing,
        decision=decision(groups),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("here", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("prior_jade", type=Path)
    p.add_argument("freeze", type=Path)
    print(
        json.dumps(
            report(**vars(p.parse_args())), indent=2, sort_keys=True, allow_nan=False
        )
    )
