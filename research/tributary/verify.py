"""Check the study's distributed evidence using the Python standard library.

Recompute both accuracy endpoints and paired intervals from the public protein
group table. This audits the arithmetic and model linkage. A judge with the
original submissions and key is still needed to evaluate any molecular pose.
"""

import csv
from datetime import datetime
import math
from itertools import combinations
from pathlib import Path
import random

from .kit import digest, load, sha
from .validation.freeze import FILES
from .validation.groups import BITS, FIELDS, ONE
from .validation.runner import MODELS, PACKET, invocation, TIMEOUT, WORKERS

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(__file__).with_name("evidence")
SUITE = "bc1d315902ae4caef67ed0b11ab57e1c795e4d9db3906d08d08d50fe04bbf10a"
TRAINING = "8cd7ee7c80dcb1729c0a33eb7efad0ac17dc0a364ec9b397820f67deb4cfa3be"


EVALUATOR = "6625a9a19ba7e2e264e11c95ede8c1b48ff91140ad1ed3537f50babbf65d0933"
COHORTS = {"cross": (366, 22), "redock": (241, 41)}


def check(ok, message):
    if not ok:
        raise ValueError(f"Study record mismatch for {message}")


def group_table(path):
    records = {"cross": [], "redock": []}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        check(tuple(reader.fieldnames or []) == FIELDS, "group table schema")
        for raw in reader:
            task = raw.pop("task")
            check(task in records and set(raw) == set(FIELDS[1:]), "group fields")
            row = {k: int(v) for k, v in raw.items()}
            check(
                all(v >= 0 for v in row.values())
                and row["group"] == len(records[task]) + 1,
                "group index",
            )
            n = row["cases"]
            check(n > 0 and n == sum(row[k] for k in BITS), "paired counts")
            for j, m in enumerate(ONE):
                check(row[m] <= sum(row[k] for k in BITS if k[j] == "1"), m)
            records[task].append(row)
    check(all(records.values()), "missing task")
    return records


def rates(counts):
    """Calculate the family and pooled estimates with paired resampling."""

    def statistics(blocks):
        return (
            sum(k for k, _ in blocks) / sum(n for _, n in blocks),
            sum(k / n for k, n in blocks) / len(blocks),
        )

    point = statistics(counts)
    if len(counts) == 1:
        return round(point[0], 6), round(point[1], 6), None, None
    rand = random.Random(17)
    samples = [statistics(rand.choices(counts, k=len(counts))) for _ in range(10000)]

    def bounds(index):
        values = sorted(pair[index] for pair in samples)
        return [round(values[i], 6) for i in (250, 9750)]

    return round(point[0], 6), round(point[1], 6), bounds(0), bounds(1)


def recount(rows, task, report):
    values = []
    n = sum(r["cases"] for r in rows)
    for j, model in enumerate(MODELS):
        pairs = [(sum(r[k] for k in BITS if k[j] == "1"), r["cases"]) for r in rows]
        values.append(pairs)
        micro, macro, micro_ci, macro_ci = rates(pairs)
        expected = dict(
            cases=n,
            groups=len(rows),
            valid_1A=sum(r[ONE[j]] for r in rows),
            valid_2A=sum(k for k, _ in pairs),
            valid_2A_rate=micro,
            family_macro_2A=macro,
            family_macro_95=macro_ci,
            group_bootstrap_95=micro_ci,
        )
        observed = report["methods"][model]["result"]["tasks"][task]
        check(all(observed[k] == v for k, v in expected.items()), f"{task} {model}")
        check(sum(observed["status"].values()) == n, f"{task} status")
    for i, j in combinations(range(len(MODELS)), 2):
        key = MODELS[i] + " to " + MODELS[j]

        def changes(a, b):
            return sum(r[k] for r in rows for k in BITS if k[i] == a and k[j] == b)

        diff = [
            (after - before, n0)
            for (before, n0), (after, _) in zip(values[i], values[j], strict=True)
        ]
        micro, macro, micro_ci, macro_ci = rates(diff)
        expected = dict(
            cases=n,
            groups=len(rows),
            gained=changes("0", "1"),
            lost=changes("1", "0"),
            delta_family_macro=macro,
            delta_case_rate=micro,
            delta_family_macro_95=macro_ci,
            delta_case_rate_95=micro_ci,
        )
        check(expected == report["paired"][key][task], f"{task} {key}")


def models(root, evidence):
    folder = root / "docking/tributary/models"
    spec = load(folder / "recipe.json")
    candidate = spec.pop("candidate")
    record = load(evidence / "training.json")
    for path, expected in record["code"].items():
        check(sha(root / path) == expected, path)
    check(candidate == digest(spec) == record["candidate"], "candidate")
    settings = spec["provenance"]
    check(
        settings["suite"] == SUITE
        and settings["role"] == "train"
        and settings["files"]["training.zip"] == TRAINING
        and settings["accepted"] == 4469,
        "training source",
    )
    check(
        record["training"]["data"]["train_ids_sha256"] == settings["fit_ids"],
        "fit roster",
    )
    check(record["training"]["settings"] == spec["search"], "sampling")
    check(
        set(spec["sha256"]) == {"canopy.json", "flint.json", "eddy.json"},
        "recipe files",
    )
    for name, want in spec["sha256"].items():
        check(sha(folder / name) == want, name)
    check(
        len(load(folder / "flint.json")) == record["rank_coefficients"] == 628,
        "ranking size",
    )
    check(
        len(load(folder / "eddy.json")) == record["motion_coefficients"] == 306,
        "motion size",
    )
    trees = load(folder / "canopy.json")
    check(
        len(trees["roots"]) == record["tree"]["trees"] == 256
        and len(trees["value"]) == record["tree"]["nodes"],
        "forest size",
    )
    replay = load(evidence / "replication.json")
    parity = load(evidence / "parity.json")
    check(
        replay["software"]["candidates"] == parity["candidates"]
        and parity["candidates"][0] == candidate
        and parity["cases"] == 4469
        and parity["pool"] == record["training"]["pool"],
        "paired rebuilds",
    )
    return candidate


def evidence(record):
    """Verify count identities and timing scope in aggregate judge records."""
    methods = record["methods"]
    check(set(methods) == set(MODELS), "frozen model set")
    check(
        max(datetime.fromisoformat(r["sealed"]) for r in methods.values())
        <= min(
            datetime.fromisoformat(r["result"]["measured"]) for r in methods.values()
        ),
        "late seal",
    )
    for name, x in methods.items():
        r = x["result"]
        check(
            r["suite"] == SUITE
            and r["role"] == "validation"
            and r["evaluator"] == EVALUATOR,
            "validation protocol",
        )
        check(set(r["tasks"]) == set(COHORTS), "task roster")
        seconds = 0.0
        for task, (size, groups) in COHORTS.items():
            score = r["tasks"][task]
            check(
                (score["cases"], score["groups"]) == (size, groups), "validation roster"
            )
            # All registered commands returned a prediction and were scored.
            check(score["status"] == {"scored": size}, "scoring status")
            diag = x["diagnostics"][task]
            geo, valid, hits = diag["geometric_2A"], diag["valid"], score["valid_2A"]
            failed = list(diag["rejected_near_native_checks"].values())
            check(
                0 <= hits <= min(geo, valid)
                and geo + valid - hits <= size
                and max(failed, default=0) <= geo - hits <= sum(failed)
                and all(f > 0 for f in failed),
                f"invalid proximity counts for {name}",
            )
            seconds += size * x["timing_seconds"][task]["mean"]
        for task, size in [("cross", 366), ("redock", 241), ("all", 607)]:
            t = x["timing_seconds"][task]
            check(
                t["n"] == size
                and t["status"] == {"ok": size}
                and 0 < t["median"] <= t["p90"] <= TIMEOUT
                and 0 < t["mean"] <= TIMEOUT,
                "call records",
            )
        check(
            math.isclose(
                seconds / 607,
                x["timing_seconds"]["all"]["mean"],
                rel_tol=0.0,
                abs_tol=1.1e-6,
            ),
            "elapsed time",
        )


def training_controls(audit):
    """The registered geometric and joint estimates must have the same denominators."""
    row = audit["physical"]["first"]
    counts = row["scores"]
    check(set(counts) == {"rill", "flint_raw", "flint", "canopy"}, "training controls")
    for task, n, groups in [("cross", 3521, 92), ("redock", 948, 145)]:
        for m, cells in counts.items():
            x = cells[task]
            check(
                (x["cases"], x["groups"]) == (n, groups)
                and 0
                <= x["within_1"]
                <= x["hits"]
                <= min(x["geometry"], x["valid"])
                <= n
                and x["case"] == x["hits"] / n,
                m,
            )
        for label, delta in row["differences"][task].items():
            a, b = (counts[k][task] for k in label.split(" to "))
            check(
                b["hits"] - a["hits"] == delta["gains"] - delta["losses"]
                and math.isclose(
                    b["group"] - a["group"], delta["group_difference"], abs_tol=1e-14
                ),
                f"{task} change from {label}",
            )


def main():
    key = models(ROOT, EVIDENCE)
    fit = load(EVIDENCE / "training.json")["training"]
    audit = load(EVIDENCE / "folds/audit.json")
    training_controls(audit)
    check(audit["protocol"] == fit["data"], "fold audit")
    for name, field in (
        ("first", "pool"),
        ("first-labels", "labels"),
        ("first-x", "features"),
    ):
        check(audit["first"]["evidence"][name] == fit[field], name)
    check(audit["first"]["sampling"]["settings"] == fit["settings"], "search effort")
    check(audit["first"]["sampling"]["poses"] == fit["poses"], "candidate count")
    for trial in ("first", "adapt"):
        sampling = audit[trial]["sampling"]
        reproduced = load(EVIDENCE / "replication.json")[trial]
        for a, b in (("coordinates", "pools"), ("measurements", "features")):
            check(sampling[a] == reproduced[b]["fingerprints"][0], b)
        with (EVIDENCE / "folds" / (trial + ".csv")).open() as f:
            counts = {"cross": 3521, "redock": 948}
            tally = set()
            for r in csv.DictReader(f):
                k = (r["stage"], r["method"], r["task"])
                check(
                    k not in tally and int(r["cases"]) == counts[r["task"]],
                    "trial roster",
                )
                check(
                    0 <= int(r["hits_1A"]) <= int(r["hits_2A"]) <= int(r["cases"]),
                    "trial hits",
                )
                check(
                    0 <= float(r["group_1A"]) <= float(r["group_2A"]) <= 1,
                    "trial rates",
                )
                tally.add(k)
            check(
                all(("replay", m, t) in tally for m in MODELS for t in counts),
                "OOF comparisons",
            )
    freeze = load(EVIDENCE / "freeze.json")
    check(
        freeze["candidate"] == key
        and freeze["suite"] == SUITE
        and freeze["role"] == "validation"
        and freeze["commands"] == {m: invocation(m) for m in MODELS}
        and (freeze["timeout"], freeze["workers"], freeze["packet"])
        == (TIMEOUT, WORKERS, PACKET),
        "freeze",
    )
    check(freeze["files"] == {k: sha(ROOT / k) for k in FILES}, "runtime files")
    record = load(EVIDENCE / "validation.json")
    check(
        record["archive"] == freeze["archive_sha256"]
        and record["freeze"] == sha(EVIDENCE / "freeze.json"),
        "validation artifact",
    )
    table = group_table(EVIDENCE / "validation-groups.csv")
    check(
        sum(row["cases"] for rows in table.values() for row in rows) == 607,
        "case count",
    )
    evidence(record)
    for name, rows in table.items():
        recount(rows, name, record)
        print(
            f"{name} included {sum(row['cases'] for row in rows)} cases across {len(rows)} protein groups"
        )
    print(
        "Verified the model hashes, validation counts, and paired bootstrap intervals."
    )


if __name__ == "__main__":
    main()
