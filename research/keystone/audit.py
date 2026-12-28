"""Verify commitments, validation counts, test aggregates and the historical comparisons.

Only group counts, source files and receipts are read. The test custodian withholds
case results, so only the commitments, chronology and internal consistency of those
aggregates can be checked here.
"""

import argparse
from collections import Counter
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from research.tributary.kit import sha, digest, load
from research.tributary.verify import SUITE, EVALUATOR, COHORTS, check, rates
from research.tributary.validation.runner import PACKET, WORKERS, TIMEOUT
from .validation.freeze import POLICY, FILES, pack
from .validation.runner import COMMAND
from .external import stats

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "research/keystone/evidence"
OLD = ROOT / "research/rapids/evidence"
RELEASE = {"cross": (600, 33), "redock": (385, 94)}


def timeline(*times):
    t = [datetime.fromisoformat(x) for x in times]
    check(all(x.tzinfo is not None for x in t) and t == sorted(t), "event times")


def verify_runtime(folder):
    f = load(folder / "freeze.json")
    check(
        f["role"] == "validation"
        and f["suite"] == SUITE
        and f["command"] == COMMAND
        and f["workers"] == WORKERS
        and f["timeout"] == TIMEOUT
        and f["packet"] == PACKET
        and f["policy"] == POLICY
        and set(f["files"]) == set(FILES),
        "frozen settings",
    )
    check(all(sha(ROOT / p) == h for p, h in f["files"].items()), "runtime inventory")
    with TemporaryDirectory() as d:
        out = Path(d) / "check.tar"
        pack(out, {p: (ROOT / p).read_bytes() for p in f["files"]})
        check(sha(out) == f["archive_sha256"], "frozen runtime archive")
    return f


def performance(timings, cohorts):
    n = sum(count for count, _ in cohorts.values())
    for k, (count, _) in {**cohorts, "all": (n, None)}.items():
        r = timings[k]
        check(
            r["n"] == count == sum(r["status"].values())
            and 0 < r["median"] <= r["p90"]
            and r["mean"] > 0,
            "timing",
        )
    check(
        abs(
            sum(timings[k]["mean"] * m for k, (m, _) in cohorts.items()) / n
            - timings["all"]["mean"]
        )
        <= 1.01e-6,
        "weighted mean",
    )


def recount(rows, previous, task, record):
    n, g = COHORTS[task]
    check(len(rows) == g and sum(r[0] for r in rows) == n, "validation roster")
    for (size, hit, strict, base, gain, loss), prior in zip(
        rows, previous, strict=True
    ):
        check(
            (size, base) == tuple(prior[:2])
            and size > 0
            and 0 <= strict <= hit <= size
            and 0 <= base <= size
            and 0 <= gain <= min(hit, size - base)
            and 0 <= loss <= min(base, size - hit)
            and gain - loss == hit - base,
            "paired validation counts",
        )
    mean, macro, interval, limits = rates([(r[1], r[0]) for r in rows])
    official = record["result"]["tasks"][task]
    check(
        official
        == dict(
            cases=n,
            groups=g,
            valid_2A=sum(r[1] for r in rows),
            valid_1A=sum(r[2] for r in rows),
            valid_2A_rate=mean,
            family_macro_2A=macro,
            group_bootstrap_95=interval,
            family_macro_95=limits,
            status={"scored": n},
        ),
        "validation result",
    )
    diff, delta, ci, bounds = rates([(r[1] - r[3], r[0]) for r in rows])
    check(
        record["paired"][task]
        == dict(
            cases=n,
            groups=g,
            gained=sum(r[4] for r in rows),
            lost=sum(r[5] for r in rows),
            delta_case_rate=diff,
            delta_case_rate_95=ci,
            delta_family_macro=delta,
            delta_family_macro_95=bounds,
        ),
        "paired intervals",
    )
    diag = record["diagnostics"][task]
    hit = official["valid_2A"]
    check(
        hit == diag["geometric_2A"] <= diag["valid"] <= n
        and not diag["rejected_near_native_checks"],
        "joint and geometric agreement",
    )
    return tuple(sum(Fraction(r[j], r[0]) for r in rows) / g for j in (1, 3))


def validation(folder, frozen):
    record = load(folder / "validation.json")
    previous = load(OLD / "validation.json")
    result = record["result"]
    check(
        result["role"] == "validation"
        and result["evaluator"] == EVALUATOR
        and result["suite"] == SUITE
        and record["freeze"] == sha(folder / "freeze.json")
        and record["candidate"] == frozen["candidate"]
        and record["archive"] == frozen["archive_sha256"]
        and record["control"] == previous["result"]
        and record["groups"]["columns"]
        == ["n", "truss", "truss_1A", "jade", "gained", "lost"]
        and previous["groups"]["columns"][:2] == ["cases", "jade"],
        "validation protocol",
    )
    timeline(record["sealed"], result["measured"])
    performance(record["timing_seconds"], COHORTS)
    results = {
        k: recount(record["groups"][k], previous["groups"][k], k, record)
        for k in COHORTS
    }
    current, base = results["cross"]
    red, control = results["redock"]
    passed = dict(
        floor=current >= Fraction(str(POLICY["min_rate"])),
        improvement=current > base,
        redock=red >= control - Fraction(str(POLICY["max_redock_loss"])),
    )
    check(
        all(passed.values())
        and record["decision"] == dict(criteria=passed, eligible=True, rule=POLICY),
        "decision before test inputs",
    )
    print(
        "Verified validation group counts, paired intervals and the release decision."
    )
    return result


def release(folder, frozen, valid):
    target = folder / "release"
    procedure = load(target / "procedure.json")
    issue = load(target / "issue.json")
    record = load(target / "report.json")
    r = record["result"]
    previous = load(OLD / "release/issue.json")
    expected = load(OLD / "release/procedure.json")
    settings = issue["settings"]
    check(
        procedure == dict(expected, name="Truss")
        and issue["name"] == "Truss"
        and issue["version"] == procedure["version"]
        and record["procedure"] == issue["procedure"] == sha(target / "procedure.json")
        and record["issue"] == sha(target / "issue.json")
        and r["release"] == issue["id"] == digest([issue["artifact"], SUITE])
        and issue["artifact"] == r["artifact"] == frozen["archive_sha256"]
        and r["suite"] == issue["suite"] == procedure["suite"] == SUITE
        and r["evaluator"] == issue["evaluator"] == procedure["evaluator"] == EVALUATOR,
        "registered candidate",
    )
    check(
        settings == previous["settings"]
        and r["role"] == settings["role"] == "test"
        and settings["packet_sha256"]
        == issue["packet"]
        == previous["packet"]
        != PACKET["validation.zip"]
        and settings["cases"] == 985
        and settings["workers"] == WORKERS
        and settings["timeout"] == TIMEOUT
        and [procedure["command"]] == COMMAND
        and frozen["files"]["research/tributary/validation/infer-linux.lock"]
        == procedure["environment_sha256"]
        and procedure["fit"] == "train"
        and all(
            procedure[k] is False
            for k in ("external_structures", "pretrained_weights", "test_tuning")
        ),
        "release test protocol",
    )
    timeline(
        valid["measured"],
        issue["issued"],
        record["sealed"],
        record["received"],
        r["measured"],
    )
    performance(record["timing_seconds"], RELEASE)
    for key, (n, g) in RELEASE.items():
        m = r["tasks"][key]
        check(
            m["cases"] == n == sum(m["status"].values())
            and m["groups"] == g
            and 0 <= m["valid_1A"] <= m["valid_2A"] <= n
            and m["valid_2A_rate"] == round(m["valid_2A"] / n, 6)
            and record["timing_seconds"][key]["largest_group"]
            == {"cross": 424, "redock": 155}[key],
            "test counts",
        )
        for name, metric in (
            ("family_macro_95", "family_macro_2A"),
            ("group_bootstrap_95", "valid_2A_rate"),
        ):
            lo, hi = m[name]
            check(0 <= lo <= m[metric] <= hi <= 1, "test interval")
    print(
        "Verified release commitments, chronology and internal consistency of aggregates."
    )
    return issue


def external(folder, frozen, issue):
    doc = load(folder / "external.json")
    prior = load(OLD / "external.json")
    receipt = doc["submission"]
    check(
        doc["archive"] == frozen["archive_sha256"]
        and doc["freeze"] == sha(folder / "freeze.json")
        and doc["reference"] == sha(OLD / "external.json")
        and set(doc["panels"]) == set(prior["panels"])
        and doc["methods"] == list(stats.METHODS)
        and doc["labels"] == list(stats.LABELS)
        and doc["bootstrap"] == stats.BOOTSTRAP
        and doc["group_fields"] == stats.FIELDS
        and doc["benchmark"] == prior["benchmark"]
        and all(
            receipt[k] == prior["submission"][k]
            for k in (
                "packet",
                "order",
                "cases",
                "runner",
                "command",
                "workers",
                "timeout",
            )
        ),
        "historical cohort",
    )
    timeline(issue["issued"], receipt["sealed"])
    expected = {
        f"{part}/{file}"
        for part, files in (
            ("rapids", ("pack.py", "infer.py", "submission.py")),
            ("keystone", ("judge.sh", "stats.py", "report.py")),
        )
        for file in files
    }
    check(
        set(doc["scripts"]) == expected
        and all(
            sha(
                ROOT / "research" / path.split("/")[0] / "external" / path.split("/")[1]
            )
            == h
            for path, h in doc["scripts"].items()
        ),
        "historical analysis files",
    )
    total = Counter()
    for panel, table in doc["panels"].items():
        base = prior["panels"][panel]
        recalculated = stats.inspect(table["counts"])
        stats.compare_control(recalculated, base)
        check(all(table[k] == v for k, v in recalculated.items()), "external recount")
        check(
            table["site_counts"] == base["site_counts"]
            and table["timing_common"][1:] == base["timing_common"]
            and table["timing_common"][0]["n"] == base["timing_common"][0]["n"]
            and table["truss_all"]["n"]
            == sum(table["calls"].values())
            == table["cases"]
            and table["calls"].get("ok", 0) >= table["cases"] - table["failures"][0]
            and table["jade_sha256"] == base["score_sha256"]
            and table["baseline_sha256"] == base["baseline_sha256"],
            "external controls",
        )
        total.update(table["calls"])
    check(
        dict(total) == receipt["status"] and total.total() == 2934, "all external calls"
    )
    print("Verified seven historical panels, their denominators and paired intervals.")


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--validation-only", action="store_true")
    a = arg.parse_args()
    f = verify_runtime(HERE)
    valid = validation(HERE, f)
    if not a.validation_only:
        issue = release(HERE, f, valid)
        external(HERE, f, issue)


if __name__ == "__main__":
    main()
