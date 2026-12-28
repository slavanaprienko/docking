"""Recompute group statistics from anonymous count tables. Requires NumPy only."""

import argparse
from pathlib import Path
import numpy as np

from research.tributary.kit import load, sha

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
        close(
            coverage["refined_checks"][task]["1"]["group"],
            folds["models"]["jade"][task]["group"],
        )


def check_clock(folds, timing):
    sets = timing["seconds"]
    names = set(sets["groups"])
    require(
        set(sets["random"]) == names and names <= set(folds["models"]),
        "Incomplete timing comparison",
    )
    require(
        timing["threads"] == 1
        and timing["commands"] == timing["matched_sdf"] == len(names) * 250,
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
    check_clock(folds, timing)
    decisions = [name for name, d in folds["models"].items() if qualify(d)]
    print(
        f"Recounted {len(folds['models'])} models, 92 cross-docking and 145 redocking groups"
    )
    print("Accuracy gate passed by", ", ".join(decisions) if decisions else "no model")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ROOT / "evidence")
    run(**vars(p.parse_args()))
