"""Recalculate aggregate results without molecular data, model fitting or an answer key."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from research.tributary.kit import load, digest, sha
from research.tributary.verify import SUITE, EVALUATOR, COHORTS, rates, check
from research.tributary.validation.runner import MODELS, PACKET, WORKERS, TIMEOUT
from .validation.freeze import FILES, verify_input
from .validation.runner import COMMAND

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(__file__).with_name("evidence")


def close(actual, expected, name):
    check(np.allclose(actual, expected, rtol=0.0, atol=1.0e-11), name)


def folds(report):
    check(
        report["protocol"]
        == load(ROOT / "research/tributary/evidence/folds/audit.json")["protocol"],
        "protocol",
    )
    check(
        report["bootstrap"] == dict(draws=10000, seed=17, unit="protein_group"),
        "bootstrap settings",
    )
    decisions = report["counts"]["columns"][1:]
    check(
        set(decisions) == set(report["metrics"]) == set(report["evidence"])
        and len(set(decisions)) == len(decisions),
        "designs",
    )
    for kind, n, ngroup in (("cross", 3521, 92), ("redock", 948, 145)):
        observed = report["counts"][kind]
        groups = report["counts"]["profiles"][kind]
        check(
            len(observed) == len(groups) == ngroup and sum(r[0] for r in observed) == n,
            "training group size",
        )
        for counts, patterns in zip(observed, groups, strict=True):
            check(
                all(
                    len(code) == len(decisions)
                    and set(code) <= set("10")
                    and type(count) is int
                    and count > 0
                    for code, count in patterns.items()
                ),
                "invalid paired count",
            )
            row = [sum(patterns.values())] + [
                sum(v for key, v in patterns.items() if key[j] == "1")
                for j in range(len(decisions))
            ]
            check(counts == row and counts[0] > 0, "joint counts")
        pool = np.array(observed, dtype=np.int64)
        fractions = pool[:, 1:] / pool[:, 0:1]
        rng = np.random.default_rng(17)
        batch = rng.integers(0, ngroup, (10000, ngroup))
        for j, label in enumerate(decisions):
            q = report["metrics"][label][kind]
            check(
                q["cases"] == n
                and q["groups"] == ngroup
                and q["hits"] == pool[:, j + 1].sum(),
                "training tally",
            )
            check(
                0 <= q["within_1"] <= q["hits"] <= min(q["geometry"], q["valid"])
                and max(q["geometry"], q["valid"]) <= n
                and q["geometry"] + q["valid"] - q["hits"] <= n,
                "endpoint ordering",
            )
            close(q["case"], q["hits"] / n, "pooled rate")
            close(q["group"], fractions[:, j].mean(), "training mean")
            close(
                q["interval"],
                np.quantile(fractions[:, j][batch].mean(1), [0.025, 0.975]),
                "group interval",
            )
            check(
                len(q["folds"]) == 5
                and sum(f["hits"] for f in q["folds"]) == q["hits"]
                and sum(f["groups"] for f in q["folds"]) == ngroup
                and sum(f["cases"] for f in q["folds"]) == n,
                "fold sums",
            )
            close(
                q["group"],
                sum(f["group"] * f["groups"] for f in q["folds"]) / ngroup,
                "fold means",
            )
        for i, j in combinations(range(len(decisions)), 2):
            label = decisions[i] + " to " + decisions[j]
            result = report["paired"][kind][label]
            diff = (pool[:, j + 1] - pool[:, i + 1]) / pool[:, 0]
            close(result["group_difference"], diff.mean(), label)
            close(
                result["interval"],
                np.quantile(diff[batch].mean(1), [0.025, 0.975]),
                label,
            )
            for key, direction in (("gains", "01"), ("losses", "10")):
                change = sum(
                    count
                    for grp in groups
                    for code, count in grp.items()
                    if code[i] + code[j] == direction
                )
                check(change == result[key], label)
            check(
                result["groups_up"] == np.sum(diff > 0)
                and result["groups_down"] == np.sum(diff < 0),
                label,
            )


def bounds(record, coverage, scorecard):
    inputs = coverage["inputs"]
    check(
        record["role"] == "training_label_oracle"
        and record["source"] == sha(Path(__file__).with_name("bounds.py"))
        and record["judge"] == sha(Path(__file__).with_name("physical.py"))
        and record["data"] == coverage["training"] == scorecard["protocol"]
        and record["threshold_disagreements"] == 0
        and record["inputs"]
        == {k: {"pool": v["search"], "labels": v["labels"]} for k, v in inputs.items()},
        "training diagnostic identity",
    )
    out = {}
    for task in ("cross", "redock"):
        final = scorecard["metrics"]["jade"][task]
        n = final["cases"]
        for k, search in (("two", "first+reach"), ("four", "first+reach+runoff+gorge")):
            pool = record["summary"][k][task]
            geom = coverage["measurements"][search]["geometry"][task]["2"]
            check(
                pool["groups"] == final["groups"]
                and pool["cases"] == n
                and 0
                <= pool["within_1"]
                <= pool["hits"]
                <= pool["geometry"]
                == geom["hits"]
                <= n
                and pool["hits"] <= pool["valid"] <= n
                and 0 <= pool["group"] <= geom["group"] <= 1,
                "training candidate coverage",
            )
            close(pool["case"], pool["hits"] / n, "training candidate rate")
        a, b, both = (record["summary"][k][task] for k in ("two", "four", "either"))
        check(
            max(a["hits"], b["hits"])
            <= both["hits"]
            <= min(a["hits"] + b["hits"], b["geometry"])
            and max(a["group"], b["group"]) <= both["group"] <= 1,
            "combined training bounds",
        )
        # Even if every first-pose recovery already had a valid retained pose,
        # the remaining certified pools are cases missed after search.
        out[task] = (max(0, a["hits"] - final["hits"]), n - final["hits"])
    return out


def diagnostics(folder, training, proof):
    trials = folder / "trials"
    survey = load(trials / "survey.json")
    counts = Counter()
    for name in ("ranking.csv", "screen.csv"):
        check(sha(trials / name) == survey["tables"][name], name)
        with (trials / name).open(newline="") as stream:
            counts.update(r["experiment"] for r in csv.DictReader(stream))
    check(
        survey["training"] == training
        and counts == survey["counts"]
        and set(counts) == set(survey["inputs"])
        and survey["source"] == sha(Path(__file__).with_name("survey.py")),
        "exploratory designs",
    )
    coverage = load(folder / "coverage.json")
    inputs = coverage["inputs"]
    check(
        coverage["training"] == training
        and coverage["source"] == sha(Path(__file__).with_name("coverage.py"))
        and proof["searches"] == [inputs[n]["settings"] for n in ("first", "reach")],
        "observed searches",
    )
    if proof["hydrogens"]:
        rotation = load(folder / "rotation.json")
        stats = rotation["stats"]
        check(
            rotation["data"] == training
            and rotation["input"] == proof["candidate"]
            and rotation["source"] == sha(Path(__file__).with_name("rotation.py"))
            and stats["cases"] == training["cases"]
            and 0 < stats["changed"] <= stats["cases"]
            and 0 <= stats["maximum"] < 1e-6
            and stats["over_1e_minus_6_angstrom"] == stats["over_milliangstrom"] == 0,
            "hydrogen frame",
        )


def controls(folder, selection):
    extra = load(folder / "controls.json")
    folds(extra)
    shared = set(extra["metrics"]).intersection(selection["metrics"])
    check(
        {"rank", "pooled", "jade"} <= shared
        and all(
            selection[table][key] == extra[table][key]
            for table in ("metrics", "evidence")
            for key in shared
        ),
        "control results",
    )


def model(root, folder):
    recipe = load(folder / "selection.json")
    scorecard = load(folder / "folds.json")
    fit = load(folder / "training.json")
    proof = load(folder / "parity.json")
    tag = recipe["comparison"]
    check(
        recipe["scorecard"] == digest(scorecard)
        and recipe["parity"] == digest(proof)
        and proof["candidate"] == scorecard["evidence"][tag]["entry"],
        "selection",
    )
    check(
        fit["training"] == proof["training"] == scorecard["protocol"]
        and fit["training"]["suite"] == SUITE
        and proof["cases"] == fit["training"]["cases"] == 4469
        and proof["stride"] > 0
        and proof["complete_searches"] == len(range(0, proof["cases"], proof["stride"]))
        and recipe["coefficients"] == 679
        and recipe["training"] == digest(fit["training"])
        and fit["coefficients"] == {"score": 373, "force": 306},
        "training protocol",
    )
    diagnostics(folder, fit["training"], proof)
    close(
        recipe["improvement"],
        scorecard["paired"]["cross"]["rank to " + tag]["group_difference"],
        "training gain",
    )
    check(
        recipe["control"] == scorecard["metrics"]["rank"]["cross"]["hits"] == 1604
        and recipe["hits"] == scorecard["metrics"][tag]["cross"]["hits"],
        "training result",
    )
    raw = {path: (root / path).read_bytes() for path in FILES}
    candidate, spec = verify_input(raw, recipe, fit)
    check(
        spec["search"] == proof["searches"]
        and spec["policy"] == proof["policy"]
        and spec["hydrogens"] == proof["hydrogens"],
        "deployment parity",
    )
    for f, h in fit["code"].items():
        check(sha(root / f) == h, f)
    for f, h in fit["environment"]["source"].items():
        check(sha(root / "docking/tributary" / f) == h, f)
    return candidate


def validation(folder, candidate):
    freeze = load(folder / "freeze.json")
    report = load(folder / "validation.json")
    result = report["result"]
    check(
        freeze["candidate"] == candidate == report["candidate"]
        and freeze["packet"] == PACKET
        and freeze["command"] == COMMAND
        and freeze["workers"] == WORKERS
        and freeze["timeout"] == TIMEOUT,
        "validation command",
    )
    check(
        freeze["suite"] == SUITE == result["suite"]
        and result["evaluator"] == EVALUATOR
        and datetime.fromisoformat(report["sealed"])
        <= datetime.fromisoformat(result["measured"])
        and report["freeze"] == sha(folder / "freeze.json")
        and report["archive"] == freeze["archive_sha256"]
        and result["role"] == "validation",
        "validation protocol",
    )
    check(freeze["files"] == {f: sha(ROOT / f) for f in FILES}, "frozen runtime")
    earlier = load(ROOT / "research/tributary/evidence/validation.json")
    calls = report["timing_seconds"]
    for task, size in (("cross", 366), ("redock", 241), ("all", 607)):
        t = calls[task]
        check(
            t["n"] == size
            and t["status"] == {"ok": size}
            and 0 < t["median"] <= t["p90"] <= TIMEOUT
            and 0 < t["mean"] <= TIMEOUT,
            "call counts or elapsed times",
        )
    expected_time = sum(calls[k]["mean"] * n for k, (n, _) in COHORTS.items())
    check(abs(expected_time / 607 - calls["all"]["mean"]) <= 1e-6, "mean latency")
    columns = report["groups"]["columns"]
    for task, (count, ngroups) in COHORTS.items():
        rows = [dict(zip(columns, r, strict=True)) for r in report["groups"][task]]
        check(len(rows) == ngroups and sum(r["cases"] for r in rows) == count, "roster")
        vals = [(r["jade"], r["cases"]) for r in rows]
        check(
            all(
                r["cases"] > 0 and 0 <= r["jade_1A"] <= r["jade"] <= r["cases"]
                for r in rows
            ),
            "valid pose counts",
        )
        rate, macro, ci, mc = rates(vals)
        metrics = result["tasks"][task]
        diag = report["diagnostics"][task]
        nvalid = diag["valid"]
        ngeo = diag["geometric_2A"]
        misses = ngeo - metrics["valid_2A"]
        reasons = list(diag["rejected_near_native_checks"].values())
        check(
            metrics["valid_2A"] <= min(nvalid, ngeo) <= max(nvalid, ngeo) <= count
            and misses + nvalid <= count
            and max(reasons, default=0) <= misses <= sum(reasons)
            and all(j > 0 for j in reasons),
            "near-native checks",
        )
        check(
            metrics["cases"] == count
            and metrics["groups"] == ngroups
            and metrics["valid_1A"] == sum(r["jade_1A"] for r in rows)
            and metrics["valid_2A"] == sum(s for s, _ in vals)
            and metrics["family_macro_2A"] == macro
            and metrics["valid_2A_rate"] == rate
            and metrics["group_bootstrap_95"] == ci
            and metrics["family_macro_95"] == mc
            and sum(metrics["status"].values()) == count,
            "validation summary",
        )
        for name in MODELS:
            before = earlier["methods"][name]["result"]["tasks"][task]
            check(sum(r[name] for r in rows) == before["valid_2A"], "baseline")
            gains = name + "_to_jade_gains"
            losses = name + "_to_jade_losses"
            check(
                all(
                    r[gains] - r[losses] == r["jade"] - r[name]
                    and r[losses] <= r[name]
                    and r[gains] <= r["cases"] - r[name]
                    and min(r.values()) >= 0
                    for r in rows
                ),
                "paired tally",
            )
            delta, dm, di, dmi = rates(
                [(r["jade"] - r[name], r["cases"]) for r in rows]
            )
            expected = dict(
                cases=count,
                groups=ngroups,
                gained=sum(r[gains] for r in rows),
                lost=sum(r[losses] for r in rows),
                delta_family_macro=dm,
                delta_case_rate=delta,
                delta_family_macro_95=dmi,
                delta_case_rate_95=di,
            )
            check(
                expected == report["paired"][name + " to jade"][task],
                "paired validation interval",
            )
        print(
            task,
            metrics["valid_2A"],
            "/",
            count,
            round(macro * 100, 3),
            "% over groups",
        )


def release(folder):
    """Check publicly verifiable commitments. The judge keeps individual test outcomes."""
    base = folder / "release"
    procedure = load(base / "procedure.json")
    issue = load(base / "issue.json")
    exposure = load(base / "exposure.json")
    record = load(base / "report.json")
    result = record["result"]
    freeze = load(folder / "freeze.json")
    val = load(folder / "validation.json")["result"]
    check(
        val["tasks"]["cross"]["family_macro_2A"] >= 0.55
        and exposure["shared_entries"]["test"] == 0
        and exposure["inventories"] == 6
        and exposure["unique_entries"] == 30280,
        "release eligibility",
    )
    check(
        procedure["protocol"] == "headwaters/from-scratch/1"
        and procedure["fit"] == "train"
        and procedure["name"] == issue["name"] == "Jade"
        and procedure["version"] == issue["version"] == "1.0.0"
        and procedure["environment_sha256"]
        == freeze["files"]["research/tributary/validation/infer-linux.lock"]
        and all(
            procedure[k] is False
            for k in ("external_structures", "pretrained_weights", "test_tuning")
        )
        and [s["seed"] for s in freeze["search"]] == [procedure["seed"], 71]
        and procedure["seed"] == 17,
        "release protocol",
    )
    check(
        record["issue"] == sha(base / "issue.json")
        and record["procedure"] == issue["procedure"] == sha(base / "procedure.json")
        and issue["artifact"] == result["artifact"] == freeze["archive_sha256"]
        and issue["suite"] == result["suite"] == procedure["suite"] == SUITE
        and issue["evaluator"]
        == result["evaluator"]
        == procedure["evaluator"]
        == EVALUATOR
        and issue["id"] == result["release"] == digest([issue["artifact"], SUITE]),
        "test commitment",
    )
    settings = issue["settings"]
    check(
        settings["role"] == result["role"] == "test"
        and settings["packet_sha256"] == issue["packet"] != PACKET["validation.zip"]
        and settings["cases"] == 985
        and settings["worker_sha256"] == PACKET["worker.py"]
        and settings["reader_sha256"] == PACKET["reader.py"]
        and settings["timeout"] == procedure["timeout"] == TIMEOUT
        and settings["workers"] == procedure["workers"] == WORKERS
        and [procedure["command"]] == COMMAND
        and settings["command_sha256"]
        == hashlib.sha256(json.dumps(COMMAND).encode()).hexdigest(),
        "test invocation",
    )
    times = [
        datetime.fromisoformat(t)
        for t in (
            val["measured"],
            issue["issued"],
            record["sealed"],
            record["received"],
            result["measured"],
        )
    ]
    check(times == sorted(times), "test chronology")
    seconds = 0
    for task, n, g, largest in [("cross", 600, 33, 424), ("redock", 385, 94, 155)]:
        m = result["tasks"][task]
        t = record["timing_seconds"][task]
        check(
            m["cases"] == t["n"] == n
            and m["groups"] == g
            and t["largest_group"] == largest
            and sum(m["status"].values()) == sum(t["status"].values()) == n
            and 0 <= m["valid_1A"] <= m["valid_2A"] <= m["status"]["scored"]
            and m["valid_2A_rate"] == round(m["valid_2A"] / n, 6)
            and 0 < t["median"] <= t["p90"] <= TIMEOUT
            and 0 < t["mean"] <= TIMEOUT,
            "release counts and timing",
        )
        for name, score in (
            ("family_macro_95", "family_macro_2A"),
            ("group_bootstrap_95", "valid_2A_rate"),
        ):
            lower, upper = m[name]
            check(0 <= lower <= m[score] <= upper <= 1, "release interval")
        seconds += n * t["mean"]
        print(
            "Release",
            task,
            m["valid_2A"],
            "/",
            n,
            round(m["family_macro_2A"] * 100, 3),
            "% over groups",
        )
    check(
        abs(record["timing_seconds"]["all"]["mean"] - seconds / 985) < 1e-6,
        "test latency",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--folds", type=Path, help="Check a training-only aggregate before freezing."
    )
    args = p.parse_args()
    selected = load(args.folds or EVIDENCE / "folds.json")
    folds(selected)
    if not args.folds:
        controls(EVIDENCE, selected)
        opportunities = bounds(
            load(EVIDENCE / "bounds.json"), load(EVIDENCE / "coverage.json"), selected
        )
        covered, missed = opportunities["cross"]
        print(
            f"At least {covered}/{missed} training cross-docking misses had a valid candidate."
        )
        candidate = model(ROOT, EVIDENCE)
        validation(EVIDENCE, candidate)
        release(EVIDENCE)
        from .external.audit import verify

        verify(EVIDENCE)
    print("Verified paired outcomes and protein-group bootstrap intervals.")


if __name__ == "__main__":
    main()
