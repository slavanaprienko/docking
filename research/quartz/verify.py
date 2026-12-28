"""Recompute group statistics from anonymous count tables. Requires NumPy only."""

import argparse
from pathlib import Path
import numpy as np

from research.tributary.kit import digest, load, sha

ROOT = Path(__file__).resolve().parent
FIXED = {"cross": (3521, 92, 1846), "redock": (948, 145, 642)}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def close(value, recorded):
    np.testing.assert_allclose(value, recorded, rtol=1.0e-9, atol=1.0e-11)


def limits(x):
    gen = np.random.default_rng(17)
    samples = gen.choice(x, size=(10000, len(x))).mean(1)
    return np.quantile(samples, [0.025, 0.975])


def recount(folds):
    models = folds["models"]
    counts = folds["counts"]
    names = counts["columns"][1:]
    require(
        set(names) == set(models) and len(names) == len(models) and names[0] == "jade",
        "Invalid model names",
    )
    require(
        folds["training"]["role"] == "train" and folds["training"]["cases"] == 4469,
        "Unexpected data role or case count",
    )
    require(
        folds["bootstrap"] == dict(group="protein", draws=10000, seed=17),
        "Unexpected uncertainty method",
    )
    for task, (total, groups, prior) in FIXED.items():
        val = np.asarray(counts[task])
        strict = np.asarray(counts["strict"][task])
        require(
            strict.shape == val.shape
            and np.issubdtype(strict.dtype, np.integer)
            and np.array_equal(strict[:, 0], val[:, 0])
            and np.all(strict >= 0)
            and np.all(strict <= val),
            "Wrong 1 Å counts",
        )
        k = np.asarray(counts["folds"][task])
        n = val[:, 0]
        require(
            val.shape == (groups, 1 + len(names))
            and k.shape == (groups,)
            and set(k) == set(range(1, 6))
            and np.issubdtype(val.dtype, np.integer)
            and np.all(n > 0)
            and n.sum() == total
            and np.all(val >= 0)
            and np.all(val <= n[:, None])
            and val[:, 1].sum() == prior,
            "Invalid group table",
        )
        for j, name in enumerate(names, 1):
            stats = models[name][task]
            c = val[:, j]
            rate = c / n
            delta = (c - val[:, 1]) / n
            require(
                stats["cases"] == total
                and stats["groups"] == groups
                and stats["hits"] == c.sum()
                and 0
                <= stats["within_1"]
                <= stats["hits"]
                <= stats["geometry"]
                <= total
                and stats["hits"] <= stats["valid"] <= total,
                "Incorrect hits",
            )
            close(c.sum() / total, stats["case"])
            close(rate.mean(), stats["group"])
            require(strict[:, j].sum() == stats["within_1"], "Wrong 1 Å total")
            a = strict[:, j] / n
            close(a.mean(), stats["strict"]["group"])
            close(limits(a), stats["strict"]["interval"])
            change = (strict[:, j] - strict[:, 1]) / n
            close(change.mean(), stats["strict"]["versus_jade"]["group_difference"])
            close(limits(change), stats["strict"]["versus_jade"]["interval"])
            close(limits(rate), stats["interval"])
            q = stats["versus_jade"]
            close(delta.mean(), q["group_difference"])
            close(limits(delta), q["interval"])
            require(
                (delta > 0).sum() == q["groups_up"]
                and (delta < 0).sum() == q["groups_down"]
                and (delta == 0).sum() == q["groups_tied"]
                and q["gains"] - q["losses"] == stats["hits"] - prior,
                "Incorrect paired comparison",
            )
            require(len(stats["folds"]) == 5, "Missing fold")
            for f, v in enumerate(stats["folds"], 1):
                subset = k == f
                require(
                    v["fold"] == f
                    and v["groups"] == subset.sum()
                    and v["cases"] == n[subset].sum()
                    and v["hits"] == c[subset].sum()
                    and v["net"] == (c[subset] - val[subset, 1]).sum(),
                    "Wrong fold aggregates",
                )
                close(rate[subset].mean(), v["group"])
                close(delta[subset].mean(), v["delta"])


def qualify(candidate):
    """Apply the accuracy gate unchanged, with case counts rounded upward."""
    c = candidate["cross"]
    d = c["versus_jade"]
    return (
        c["group"] >= 0.63
        and c["hits"] >= 1972
        and d["interval"][0] > 0.0
        and sum(s["delta"] > 0.0 for s in c["folds"]) >= 4
        and c["within_1"] >= 760
        and candidate["redock"]["versus_jade"]["group_difference"] >= -0.02
    )


def check_coverage(folds, coverage):
    for task, (n, _, correct) in FIXED.items():
        ref = coverage["metrics"][task]
        aligned = coverage["alignment"][task]
        require(
            ref["cases"] == n
            and ref["jade_hits"] == correct
            and sum(ref["jade_misses"].values()) + correct == n
            and sum(aligned["all"]["failures"].values()) == n - correct
            and sum(m["cases"] for g, m in aligned.items() if g != "all") == n,
            "Inconsistent diagnostic counts",
        )
        bounds = coverage["rank_bounds"][task]
        for keys in (("1", "3", "9", "24", "48", "all"), ("mode1", "mode3", "mode9")):
            lo = hi = 0
            for key in keys:
                a = bounds["certified"][key]["cases"]
                b = bounds["geometry"][key]["cases"]
                require(
                    lo <= a <= b <= n
                    and hi <= b
                    and ref["raw_missed_opportunities"][key] <= min(a, n - correct),
                    "Invalid prefix bounds",
                )
                lo, hi = a, b
        previous = correct
        for nmode in ("1", "2", "3", "5", "9"):
            point = coverage["refined_checks"][task][nmode]
            require(
                previous <= point["cases"] <= point["geometry"] <= n
                and point["cases"]
                == correct + ref["refined_missed_opportunities"][nmode],
                "Improper refined shortlist",
            )
            previous = point["cases"]
        verified = ref["matched_shortlists"]
        require(
            verified["moved_distinct"]["cases"] == previous,
            "Inconsistent distinct lists",
        )
        for mode, key in (("score", "9"), ("distinct", "mode9")):
            v = verified["raw_" + mode]
            for field in ("cases", "group"):
                require(
                    bounds["certified"][key][field] - 1.0e-12
                    <= v[field]
                    <= bounds["geometry"][key][field] + 1.0e-12,
                    "Inconsistent raw bounds",
                )
        for pair, record in ref["paired_shortlists"].items():
            before, after = pair.split("_to_")
            require(
                verified[after]["cases"] - verified[before]["cases"]
                == record["gains"] - record["losses"],
                "Unexpected paired hit counts",
            )
            require(
                record["groups_up"] + record["groups_tied"] + record["groups_down"]
                == FIXED[task][1],
                "Incorrect group directions",
            )
            close(
                verified[after]["group"] - verified[before]["group"],
                record["group_difference"],
            )
        for nmode, by_error in ref["recovery_by_error"].items():
            require(
                sum(by_error.values()) == ref["refined_missed_opportunities"][nmode],
                "Unaccounted shortlist recoveries",
            )
        close(
            coverage["refined_checks"][task]["1"]["group"],
            folds["models"]["jade"][task]["group"],
        )


def check_pairs(folds, coverage, paired):
    require(
        paired["source"] == sha(ROOT / "tally.py")
        and paired["result"] == digest(coverage),
        "Different shortlist data",
    )
    counts = paired["counts"]
    for task, (_, groups, _) in FIXED.items():
        rows = np.asarray(counts[task])
        head = counts["columns"]
        require(
            rows.shape == (groups, len(head))
            and len(set(head)) == len(head)
            and np.issubdtype(rows.dtype, np.integer)
            and np.all(rows >= 0)
            and np.all(rows <= rows[:, :1]),
            "Invalid shortlist counts",
        )
        data = dict(zip(head, rows.T, strict=True))
        n = data["cases"]
        reference = np.asarray(folds["counts"][task])
        require(
            head[0] == "cases"
            and np.array_equal(n, reference[:, 0])
            and np.array_equal(data["1"], reference[:, 1])
            and np.array_equal(data["9"], data["moved_distinct"]),
            "Shortlist control changed",
        )
        metric = coverage["metrics"][task]
        categories = coverage["alignment"][task]["all"]["failures"]
        require(
            np.array_equal(sum(data[k] for k in categories), n - data["1"]),
            "Missing first-pose errors",
        )
        for k, count in categories.items():
            require(data[k].sum() == count, "Incorrect first-pose error count")
            prior = np.zeros_like(n)
            for length in ("2", "3", "5", "9"):
                recovered = data[f"{k}_{length}"]
                require(
                    np.all((prior <= recovered) & (recovered <= data[k]))
                    and recovered.sum()
                    == metric["recovery_by_error"][length].get(k, 0),
                    "Inconsistent recoveries by error class",
                )
                prior = recovered
        for length in ("2", "3", "5", "9"):
            require(
                np.array_equal(
                    sum(data[f"{k}_{length}"] for k in categories),
                    data[length] - data["1"],
                ),
                "Missing shortlist recoveries by protein group",
            )
        previous = data["1"]
        for length in ("1", "2", "3", "5", "9"):
            require(np.all(data[length] >= previous), "Shortlist lost earlier hit")
            previous = data[length]
        for label, value in {
            **metric["matched_shortlists"],
            **coverage["refined_checks"][task],
        }.items():
            require(data[label].sum() == value["cases"], "Incorrect shortlist total")
            close((data[label] / n).mean(), value["group"])
        for label, record in metric["paired_shortlists"].items():
            a, b = (data[k] for k in label.split("_to_"))
            both = data[label]
            delta = (b - a) / n
            require(
                np.all(both <= np.minimum(a, b))
                and np.all(a + b - both <= n)
                and (a - both).sum() == record["losses"]
                and (b - both).sum() == record["gains"]
                and (delta > 0).sum() == record["groups_up"]
                and (delta < 0).sum() == record["groups_down"],
                "Incorrect shortlist intersection",
            )
            close(delta.mean(), record["group_difference"])
            close(limits(delta), record["interval"])


def check_clock(names, timing):
    sets = timing["seconds"]
    require(
        set(sets["random"]) == names == set(sets["groups"]),
        "Incomplete timing comparison",
    )
    require(
        timing["threads"] == 1
        and timing["parallel"] == 10
        and timing["matched_sdf"] == len(names) * 250,
        "Mismatch in timed outputs",
    )
    for arm, n in (("groups", 92), ("random", 160)):
        a = sets[arm]
        for v in a.values():
            require(
                v["n"] == n
                and 0 < v["median"] <= v["p90"]
                and 0 < v["mean_interval"][0] <= v["mean"] <= v["mean_interval"][1],
                "Invalid timing summary",
            )
            close(a["jade"]["mean"] / v["mean"], v["speed_ratio"])


def check_fan(coverage, timing, fan):
    require(
        fan["data"] == coverage["training"]
        and fan["pool"] == timing["pool"]
        and fan["witness"] == coverage["matched"]
        and fan["program"] == sha(ROOT / "fan.py")
        and fan["source"] == sha(ROOT / "replay.py"),
        "Fan replay used different inputs or code",
    )
    require(
        fan["first_identical"] == sum(v[0] for v in FIXED.values()),
        "First poses changed",
    )
    check_clock({"jade", "score", "distinct"}, fan)
    for task, (n, _, _) in FIXED.items():
        result = fan["counts"][task]
        counts = result["histogram"]
        require(
            result["cases"] == n == sum(counts.values())
            and set(counts) <= {str(i) for i in range(1, 10)}
            and all(type(v) is int and v > 0 for v in counts.values())
            and result["poses"] == sum(int(k) * v for k, v in counts.items()),
            "Invalid shortlist lengths",
        )
        close(result["poses"] / n, coverage["metrics"][task]["mean_orientations"])


def run(folder):
    folds = load(folder / "folds.json")
    coverage = load(folder / "coverage.json")
    timing = load(folder / "timing.json")
    require(
        folds["training"] == coverage["training"] == timing["data"],
        "Different training rosters",
    )
    for filename, value in [
        ("ledger.py", folds["source"]),
        ("clock.py", timing["source"]),
        ("pose.py", timing["program"]),
    ]:
        require(sha(ROOT / filename) == value, "Study code changed")
    recount(folds)
    check_coverage(folds, coverage)
    check_pairs(folds, coverage, load(folder / "paired.json"))
    require(timing["commands"] == timing["matched_sdf"], "Missing timed predictions")
    check_clock(set(folds["models"]), timing)
    if (folder / "fan.json").is_file():
        check_fan(coverage, timing, load(folder / "fan.json"))
        print("Checked Fan replay counts and 750 timed SDF matches")
    decisions = [name for name, d in folds["models"].items() if qualify(d)]
    print(
        f"Recounted {len(folds['models'])} models, 92 cross-docking and 145 redocking groups"
    )
    print("Accuracy gate passed by", ", ".join(decisions) if decisions else "no model")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT / "evidence")
    run(**vars(p.parse_args()))
