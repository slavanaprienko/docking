"""Independently recount the submission under the pinned Headwaters judge."""

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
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
from research.tributary.validation import report as prior
from research.tributary.validation.runner import PACKET, WORKERS, TIMEOUT, MODELS
from .runner import COMMAND


def settings():
    return dict(
        role="validation",
        cases=607,
        workers=WORKERS,
        timeout=float(TIMEOUT),
        command_sha256=hashlib.sha256(json.dumps(COMMAND).encode()).hexdigest(),
        packet_sha256=PACKET["validation.zip"],
        reader_sha256=PACKET["reader.py"],
        worker_sha256=PACKET["worker.py"],
    )


def tabulate(roster, outcomes, strict):
    columns = ["cases", "jade", "jade_1A"]
    for model in MODELS:
        columns += [model, model + "_to_jade_gains", model + "_to_jade_losses"]
    report = {"columns": columns}
    for task in ("cross", "redock"):
        groups = defaultdict(list)
        for i, x in roster.items():
            if x["task"] == task:
                groups[x["group"]].append(i)
        records = []
        for _, keys in sorted(groups.items()):
            after = outcomes["jade"]
            row = [len(keys), sum(after[k] for k in keys), sum(strict[k] for k in keys)]
            for model in MODELS:
                before = outcomes[model]
                row.extend(
                    [
                        sum(before[k] for k in keys),
                        sum(after[k] and not before[k] for k in keys),
                        sum(before[k] and not after[k] for k in keys),
                    ]
                )
            records.append(row)
        report[task] = records
    return report


def report(root, freeze):
    meta = read(freeze)
    here = root / "jade"
    scores = here / "scores"
    record = read(scores / "result.json")
    seal = read(here / "seal.json")
    protocol = suite(FROZEN)
    evaluator = evaluator_id()
    require(
        meta["command"] == COMMAND
        and meta["packet"] == PACKET
        and meta["workers"] == WORKERS
        and meta["timeout"] == TIMEOUT,
        "Different execution",
    )
    require(
        all(
            obj["role"] == "validation" and obj["suite"] == protocol
            for obj in (meta, record, seal)
        )
        and record["evaluator"] == seal["evaluator"] == evaluator,
        "Wrong role or scoring procedure",
    )
    roster = index(read_role(FROZEN, "validation"), "id")
    require(
        seal["packet"] == PACKET["validation.zip"]
        and record["seal"] == digest(here / "seal.json")
        and datetime.fromisoformat(seal["sealed"])
        <= datetime.fromisoformat(record["measured"])
        and files(here / "predictions", roster) == seal["predictions"],
        "Missing, changed or unsealed submission",
    )
    proof = execution(here / "predictions", seal["predictions"], settings())
    calls = [json.loads(row) for row in (here / "calls.jsonl").read_text().splitlines()]
    timing = {"all": prior.timing(calls)}
    for task in ("cross", "redock"):
        timing[task] = prior.timing(
            [r for r in calls if roster[r["id"]]["task"] == task]
        )
    diagnostics = {}
    require(
        prior.recount(scores, roster, diagnostics) == record["tasks"],
        "Joint endpoint mismatch",
    )
    earlier = read(Path(prior.__file__).parents[1] / "evidence/validation.json")
    labels = {"jade": validation(FROZEN, scores, roster)}
    differences = {}
    for m in MODELS:
        require(
            prior.audit(m, root / m, roster, protocol, evaluator)
            == earlier["methods"][m],
            "Baseline must match the archived submission",
        )
        labels[m] = validation(FROZEN, root / m / "scores", roster)
        differences[m + " to jade"] = paired(roster, labels[m], labels["jade"])
    strict = {
        r["id"]: int(r["valid_1A"] == "True") for r in table(scores / "validation.csv")
    }
    return dict(
        archive=meta["archive_sha256"],
        freeze=digest(freeze),
        candidate=meta["candidate"],
        verified=proof,
        result=record,
        timing_seconds=timing,
        diagnostics=diagnostics,
        sealed=seal["sealed"],
        paired=differences,
        groups=tabulate(roster, labels, strict),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("freeze", type=Path)
    a = p.parse_args()
    print(json.dumps(report(**vars(a)), allow_nan=False, sort_keys=True, indent=2))
