"""Reconcile the geometric error study with the archived out-of-fold ledger."""

from collections import Counter
import math

from research.tributary.kit import load, sha, digest
from research.tributary.verify import check, rates
from .verify import HERE, TASKS, read

OUTCOMES = ("hit", "invalid", "shift", "turn", "shape", "unscored")
LABELS = {
    "miss": "All first-pose misses",
    "losses": "Recovered by Jade only",
    "small_miss": "At most 17 heavy atoms",
    "positive_miss": "Positive net charge",
    "flexible_miss": "At least nine mobile bonds",
    "big_miss": "Over 45 heavy atoms",
    "ring_miss": "Ring of at least eight atoms",
    "exposed_miss": "20–40% of atoms exposed",
    "displaced_miss": "Over 3 Å from box center",
}


def verify_stratum(item, columns):
    rows, total = item["counts"], item["totals"]
    check(len(rows) == item["groups"] > 0, "number of groups")
    check(
        all(math.isfinite(y) for y in item["medians"].values()),
        "geometric medians",
    )
    check(set(total) == set(columns), "geometric columns")
    for row in rows:
        t = dict(zip(columns, row, strict=True))
        check(
            t["n"] > 0
            and all(type(x) is int and 0 <= x <= t["n"] for x in row)
            and sum(t[k] for k in OUTCOMES) == t["n"]
            and t["mapping_gap"] == t["unscored"] == 0
            and t["centered_at_2"] == t["hit"] + t["invalid"] + t["shift"]
            and t["aligned_at_2"] == t["centered_at_2"] + t["turn"]
            and t["aligned_at_1"] <= t["aligned_at_2"]
            and t["hit"] + t["invalid"] <= t["centroid_within_2"]
            and t["both"] + t["both_up"] <= t["surface_up"]
            and t["excess_burial"] <= t["surface_up"]
            and t["both"] <= t["direction_down"]
            and t["closer_by_1"] <= t["closer"],
            "geometric decomposition",
        )
    check(
        [total[k] for k in columns] == [sum(c) for c in zip(*rows, strict=True)],
        "geometric totals",
    )


def verify_task(items, columns, groups, pairs):
    for item in items.values():
        verify_stratum(item, columns)
    t = {k: b["totals"] for k, b in items.items()}
    check(
        {"positive", "negative", "neutral", "gains", "kept", "losses", "shared_miss"}
        <= set(items),
        "strata",
    )
    for name in items:
        if name.endswith("_miss") and name != "shared_miss":
            parent = t[name.removesuffix("_miss")]
            check(
                all(t[name][k] == parent[k] for k in OUTCOMES[1:])
                and t[name]["hit"] == 0
                and all(t[name][k] <= parent[k] for k in columns),
                "miss subset",
            )
    for key, parts in [
        ("all", ("kept", "gains", "miss")),
        ("miss", ("losses", "shared_miss")),
        ("all", ("positive", "neutral", "negative")),
    ]:
        check(
            all(t[key][k] == sum(t[name][k] for name in parts) for k in columns),
            "geometric partition",
        )
    sizes = []
    for group, pair in zip(groups, pairs, strict=True):
        _, n, _, _, base, _ = group
        success, _, gain = pair
        sizes.append((n, success, gain, base - success + gain))
    # Rows are anonymous. Only the multisets can be matched across studies.
    check(
        Counter((r[0], r[1]) for r in items["all"]["counts"])
        == Counter((n, h) for n, h, _, _ in sizes),
        "saved first poses",
    )
    for name, quantities in (
        ("gains", [g for _, _, g, _ in sizes]),
        ("losses", [loss for _, _, _, loss in sizes]),
        ("kept", [h - g for _, h, g, _ in sizes]),
        ("miss", [n - h for n, h, _, _ in sizes]),
        ("shared_miss", [n - h - loss for n, h, _, loss in sizes]),
    ):
        check(
            sorted(r[0] for r in items[name]["counts"])
            == sorted(x for x in quantities if x),
            "paired groups",
        )
    check(
        t["miss"]["hit"] == 0
        and t["gains"]["hit"] == t["gains"]["n"]
        and t["kept"]["hit"] == t["kept"]["n"],
        "paired outcomes",
    )


def verified(folder=HERE):
    doc = read(folder, "gnomon")
    folds = read(folder, "folds")
    decision = load(folder / "decision.json")
    check(
        doc["purpose"] == "training_post_prediction_only"
        and doc["source"] == sha(folder.parent / "gnomon.py")
        and doc["decision"] == digest(decision)
        and doc["training"] == decision["train"] == folds["training"]
        and doc["columns"][:7] == ["n", *OUTCOMES]
        and set(doc["tasks"]) == set(TASKS),
        "geometric diagnostic inputs",
    )
    (truss,) = [
        r for r in folds["results"] if r["method"] == "truss" and r["metric"] == "joint"
    ]
    for task, groups in doc["tasks"].items():
        verify_task(
            groups, doc["columns"], folds["groups"][task], truss[task]["paired"]
        )
    return doc


def placement(item):
    """Pooled and equal-group share of misses that require no change of shape."""
    # Count geometry misses that can be brought within 2 Å by a rigid alignment.
    # Physical failures already within 2 Å remain in the denominator only.
    return rates([(r[3] + r[4], r[0]) for r in item["counts"]])


def within_group(doc, subset, field):
    """A descriptive contrast where all parent groups have at least one miss.

    Gnomon always sorts by the same group ID. The subset of groups with a miss
    is contained in the parent set, hence equal sizes imply identical order.
    """
    group = doc["tasks"]["cross"]
    parent, missing = group[subset], group[subset + "_miss"]
    check(parent["groups"] == missing["groups"], "unaligned group sets")
    j = doc["columns"].index(field)
    changes = []
    for a, b in zip(parent["counts"], missing["counts"], strict=True):
        check(
            a[0] == a[1] + b[0] and 0 <= a[j] - b[j] <= a[1],
            "within-group comparison",
        )
        if a[1] > 0:
            changes.append(b[j] / b[0] - (a[j] - b[j]) / a[1])
    check(len(changes) > 1, "too few groups with hits and misses")
    return changes


def main():
    doc = verified()
    for task, group in doc["tasks"].items():
        print(task, "Group counts, pooled rigid share, group mean and 95% intervals")
        for key, label in LABELS.items():
            if key in group:
                item = group[key]
                print(label, item["groups"], placement(item))
    diff = within_group(doc, "positive", "excess_burial")
    print(
        "Excess burial on positive ligands, within group", diff, sum(diff) / len(diff)
    )


if __name__ == "__main__":
    main()
