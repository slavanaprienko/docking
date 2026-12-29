"""Verify the registered Saros release from its public aggregate records.

No test structures or case outcomes are distributed here. The original custodian
can verify the submission itself with research.rapids.release.
"""

import argparse

from research.keystone.audit import performance, timeline, RELEASE
from research.tributary.kit import digest, load, sha
from research.tributary.verify import SUITE, EVALUATOR, check
from research.tributary.validation.runner import PACKET, TIMEOUT, WORKERS
from .receipt import FOLDER, TRUSS, fitted, validation
from .validation import freeze


def protocol(frozen):
    return dict(
        load(TRUSS / "release/procedure.json"),
        name="Saros",
        environment_sha256=frozen["files"][freeze.ENVIRONMENT],
    )


def cohort(results, timing, reference):
    check(set(results) == set(RELEASE), "release tasks")
    performance(timing, RELEASE)
    for task, (n, groups) in RELEASE.items():
        m = results[task]
        statuses = m["status"]
        check(
            m["cases"] == n == sum(statuses.values())
            and all(type(v) is int and v >= 0 for v in statuses.values())
            and m["groups"] == groups
            and 0 <= m["valid_1A"] <= m["valid_2A"] <= statuses.get("scored", 0)
            and m["valid_2A_rate"] == round(m["valid_2A"] / n, 6)
            and timing[task]["largest_group"] == reference[task]["largest_group"],
            "release cohort and counts",
        )
        for interval, metric in [
            ("family_macro_95", "family_macro_2A"),
            ("group_bootstrap_95", "valid_2A_rate"),
        ]:
            low, high = m[interval]
            check(0 <= low <= m[metric] <= high <= 1, "release intervals")


def registered(folder, frozen, approved):
    location = folder / "release"
    plan = location / "procedure.json"
    issue = location / "issue.json"
    spec, gate, report = load(plan), load(issue), load(location / "report.json")
    control = load(TRUSS / "release/issue.json")
    result = report["result"]
    settings = gate["settings"]
    check(
        spec == protocol(frozen)
        and spec["fit"] == "train"
        and [spec["command"]] == freeze.COMMAND
        and all(
            spec[key] is False
            for key in ("external_structures", "pretrained_weights", "test_tuning")
        )
        and spec["name"] == gate["name"] == "Saros"
        and spec["version"] == gate["version"] == "1.0.0"
        and report["procedure"] == gate["procedure"] == sha(plan)
        and report["issue"] == sha(issue)
        and result["release"] == gate["id"] == digest([gate["artifact"], SUITE])
        and gate["artifact"] == result["artifact"] == frozen["archive_sha256"]
        and result["suite"] == gate["suite"] == spec["suite"] == SUITE
        and result["evaluator"] == gate["evaluator"] == spec["evaluator"] == EVALUATOR,
        "registered model",
    )
    check(
        settings == control["settings"]
        and result["role"] == settings["role"] == "test"
        and settings["packet_sha256"] == gate["packet"] == control["packet"]
        and gate["packet"] != PACKET["validation.zip"]
        and settings["cases"] == 985
        and settings["workers"] == WORKERS
        and settings["timeout"] == TIMEOUT,
        "registered roster and execution settings",
    )
    timeline(
        approved["measured"],
        gate["issued"],
        report["sealed"],
        report["received"],
        result["measured"],
    )
    historical = load(TRUSS / "release/report.json")
    cohort(result["tasks"], report["timing_seconds"], historical["timing_seconds"])
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--test-only", action="store_true", help="Omit the later benchmark panels"
    )
    args = p.parse_args()
    archive = fitted(FOLDER)
    held, decision = validation(FOLDER, archive)
    check(decision["eligible"], "release attempted without passing validation")
    record = registered(FOLDER, archive, held)
    print("Verified the validation decision, release chronology and test aggregates.")
    for label, row in record["result"]["tasks"].items():
        print(
            label,
            row["valid_2A"],
            "/",
            row["cases"],
            f"{row['family_macro_2A']:.2%} across groups",
        )
    if not args.test_only:
        from .external.stats import verify
        from .hosts import confirm

        verify(FOLDER, archive, record["result"]["measured"])
        confirm(load(FOLDER / "hosts.json"))
        print("Validation, release test and historical panels used matching libraries.")


if __name__ == "__main__":
    main()
