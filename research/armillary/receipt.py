"""Check the fitted model, the frozen archive, and both possible validation decisions."""

from fractions import Fraction
from pathlib import Path

from research.tributary.kit import digest, sha, load
from research.tributary.snapshot import snapshot, runtime_files
from research.tributary.validation.runner import PACKET, WORKERS, TIMEOUT
from research.tributary.verify import check, rates, SUITE, EVALUATOR, COHORTS
from research.keystone.audit import performance, timeline
from .validation import freeze
from .validation.runner import COMMAND

ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).with_name("evidence")
TRUSS = ROOT / "research/keystone/evidence"


def fitted(folder):
    frozen = load(folder / "freeze.json")
    training = load(folder / "training.json")
    decision = load(folder / "selection.json")
    replay = load(folder / "replay.json")
    check(
        frozen["role"] == "validation"
        and frozen["suite"] == SUITE
        and frozen["candidate"] == training["candidate"]
        and frozen["decision"] == digest(decision)
        and frozen["replay"] == digest(replay)
        and frozen["policy"] == freeze.POLICY
        and frozen["packet"] == PACKET
        and frozen["command"] == COMMAND
        and frozen["workers"] == WORKERS
        and frozen["timeout"] == TIMEOUT,
        "frozen configuration",
    )
    snapshot(frozen, freeze.FILES)
    runtime = runtime_files(frozen, freeze.FILES)
    freeze.check(runtime, training, decision, replay, load(folder / "source.json"))
    model = load(ROOT / freeze.MODEL)
    check(
        model["base"] == load(ROOT / "docking/keystone/truss.json"),
        "different shared model",
    )
    base = load(TRUSS / "training.json")
    check(
        training["inputs"]["base"] == digest(base)
        and training["training"] == base["training"],
        "base training membership",
    )
    shared = training["inputs"]["refit"]
    check(
        shared["candidate"] == base["candidate"] == digest(model["base"])
        and shared["sha256"] == base["sha256"]
        and shared["settings"] == base["selector"]
        and shared["force_examples"] == base["force_examples"]
        and shared["selector_lists"] == base["training"]["cases"]
        and shared["training"] == base["training"]
        and shared["replay"] == training["replay"]
        and shared["source"] == training["code"]["research.armillary.ballast"]
        and shared["code"].items() <= training["code"].items(),
        "shared fit does not reproduce",
    )
    for key, fp in training["code"].items():
        check(
            sha(ROOT / (key.replace(".", "/") + ".py")) == fp, "fitting source differs"
        )
    check(
        training["source"] == sha(Path(__file__).with_name("fit_saros.py")),
        "changed fitting procedure",
    )
    return frozen


def recount(task, rows, prior, record):
    n, count = COHORTS[task]
    check(
        len(rows) == len(prior) == count and sum(r[0] for r in rows) == n,
        "incomplete validation groups",
    )
    for (size, hits, strict, base, gains, losses), old in zip(rows, prior, strict=True):
        check(
            [size, base] == old[:2]
            and size > 0
            and 0 <= strict <= hits <= size
            and 0 <= base <= size
            and 0 <= gains <= min(hits, size - base)
            and 0 <= losses <= min(base, size - hits)
            and hits - base == gains - losses,
            "inconsistent paired validation counts",
        )
    pooled, macro, interval, groups = rates([(r[1], r[0]) for r in rows])
    result = record["result"]["tasks"][task]
    check(
        result["cases"] == n == sum(result["status"].values())
        and result["groups"] == count
        and result["valid_2A"] == sum(r[1] for r in rows)
        and result["valid_1A"] == sum(r[2] for r in rows)
        and result["valid_2A_rate"] == pooled
        and result["family_macro_2A"] == macro
        and result["group_bootstrap_95"] == interval
        and result["family_macro_95"] == groups,
        "validation statistics",
    )
    diag = record["diagnostics"][task]
    scored = result["status"].get("scored", 0)
    rejected = diag["geometric_2A"] - result["valid_2A"]
    failed = diag["rejected_near_native_checks"]
    check(
        result["valid_2A"] <= min(diag["geometric_2A"], diag["valid"])
        and max(diag["geometric_2A"], diag["valid"]) <= scored
        and rejected <= scored - diag["valid"]
        and max(failed.values(), default=0) <= rejected <= sum(failed.values()),
        "physical and geometric validation",
    )
    delta, change, ci, group_ci = rates([(r[1] - r[3], r[0]) for r in rows])
    check(
        record["paired"][task]
        == dict(
            cases=n,
            groups=count,
            gained=sum(r[4] for r in rows),
            lost=sum(r[5] for r in rows),
            delta_case_rate=delta,
            delta_case_rate_95=ci,
            delta_family_macro=change,
            delta_family_macro_95=group_ci,
        ),
        "paired intervals",
    )
    return tuple(sum(Fraction(r[j], r[0]) for r in rows) / count for j in (1, 3))


def verdict(cross, redock):
    before = freeze.POLICY
    passed = dict(
        floor=cross[0] > Fraction(str(before["min_rate"])),
        improvement=cross[0] > cross[1],
        redock=redock[0] >= redock[1] - Fraction(str(before["max_redock_loss"])),
    )
    return dict(criteria=passed, eligible=all(passed.values()), rule=before)


def validation(folder, frozen):
    summary = load(folder / "validation.json")
    old = load(TRUSS / "validation.json")
    result = summary["result"]
    check(
        result["role"] == "validation"
        and result["suite"] == SUITE
        and result["evaluator"] == EVALUATOR
        and summary["freeze"] == sha(folder / "freeze.json")
        and summary["candidate"] == frozen["candidate"]
        and summary["archive"] == frozen["archive_sha256"]
        and summary["control"] == old["result"]
        and summary["groups"]["columns"]
        == ["n", "saros", "saros_1A", "truss", "gained", "lost"]
        and old["groups"]["columns"][:2] == ["n", "truss"],
        "mismatched validation protocol",
    )
    performance(summary["timing_seconds"], COHORTS)
    timeline(summary["sealed"], result["measured"])
    rates_ = {
        key: recount(key, summary["groups"][key], old["groups"][key], summary)
        for key in COHORTS
    }
    decision = verdict(**rates_)
    check(summary["decision"] == decision, "frozen decision does not reproduce")
    return result, decision


def main():
    frozen = fitted(FOLDER)
    result, decision = validation(FOLDER, frozen)
    for task, r in result["tasks"].items():
        print(
            task,
            r["valid_2A"],
            "/",
            r["cases"],
            f"{r['family_macro_2A']:.2%} across groups",
        )
    print(
        "Passed validation" if decision["eligible"] else "Stopped after validation",
        decision["criteria"],
    )
    if not decision["eligible"]:
        check(
            not (FOLDER / "release").exists()
            and not (FOLDER / "external.json").exists(),
            "release evaluation without qualification",
        )


if __name__ == "__main__":
    main()
