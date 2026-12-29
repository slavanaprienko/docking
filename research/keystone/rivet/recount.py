"""Check both post-freeze studies using anonymous training evidence only."""

from pathlib import Path
import numpy as np

from research.tributary.kit import digest, sha, load
from research.tributary.verify import check
from ..verify import read, HERE

BASE = Path(__file__).resolve().parent


def paired(record, task, first, second):
    """Pair two fitted rules within groups, even when neither is Optic."""
    table = np.array(record["tasks"][task]["counts"])
    col = record["counts_columns"].index
    n = table[:, col("n")]
    difference = table[:, col(first + ".hit")] - table[:, col(second + ".hit")]
    rates = difference / n
    draws = np.random.default_rng(17).choice(rates, size=(10000, len(rates)))
    limits = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return int(difference.sum()), float(rates.mean()), *limits.tolist()


def recount(record, folds, errors, training, schema):
    tag = record["features"]["study"]
    names = [
        "optic",
        "remove",
        *(["occupancy"] if tag == "dewpoint" else []),
        "reuse",
        "assign",
        "extended",
    ]
    counts = dict(optic=999, remove=983, reuse=999, assign=999, extended=1015)
    if tag == "dewpoint":
        counts["occupancy"] = 991
    check(
        (record["role"], tag) == ("train", schema)
        and record["methods"] == names
        and record["parameters"] == counts,
        "registered study methods",
    )
    p = record["features"]
    code = p["source"]
    proof = record["commitments"]
    check(
        code["study"]
        == sha(BASE / ("water.py" if tag == "dewpoint" else "contacts.py"))
        and code["plan"]
        == proof["plan"]
        == sha(BASE / ("WATER.md" if tag == "dewpoint" else "PLAN.md"))
        and code["source"] == sha(BASE / "measure.py")
        and code["contacts"] == sha(BASE / "contacts.py")
        and code["chemistry"] == sha(BASE.parents[2] / "docking/tributary/chemistry.py")
        and code["ligand"] == sha(BASE.parents[2] / "docking/keystone/sites.py")
        and proof["program"] == sha(BASE / "evaluate.py")
        and proof["fitting"] == sha(BASE / "fit.py")
        and proof["truss"] == digest(training)
        and len(set(p["columns"])) == 16
        and p["inputs"] == folds["training"]
        and p["cases"] == 4469
        and p["shape"] == [139548, 32]
        and p["poses"] == p["shape"][0],
        "follow-up provenance",
    )
    check(
        record["counts_columns"]
        == [
            "fold",
            "n",
            *[f"{m}.{s}" for m in names for s in ("hit", "within_1", "gain", "loss")],
        ],
        "group ledger",
    )
    ref = next(
        r
        for r in folds["results"]
        if r["method"] == "mixed-duel-5"
        and r["stage"] == "optic"
        and r["metric"] == "joint"
    )
    for task in ("cross", "redock"):
        values = record["tasks"][task]
        table = np.array(values["counts"])
        n = table[:, 1]
        f = table[:, 0]
        b = table[:, 2]
        check(
            table.shape == (len(folds["groups"][task]), 2 + 4 * len(names))
            and np.array_equal(table[:, :2], np.array(folds["groups"][task])[:, :2])
            and np.array_equal(table[:, 2:4], np.array(ref[task]["paired"])[:, :2]),
            "unchanged Optic groups and predictions",
        )
        for j, name in enumerate(names):
            hits, strict, gain, loss = table[:, 2 + 4 * j : 6 + 4 * j].T
            check(
                np.all(
                    (hits - b == gain - loss)
                    & (gain <= n - b)
                    & (loss <= b)
                    & (gain <= hits)
                    & (strict >= 0)
                    & (strict <= hits)
                    & (gain >= 0)
                    & (loss >= 0)
                    & (hits <= n)
                ),
                "paired outcome counts",
            )
            d = values["parts"]["all"]["methods"][name]
            diff = hits / n - b / n
            draws = np.random.default_rng(17).choice(diff, size=(10000, len(n)))
            bounds = np.quantile(draws.mean(axis=1), [0.025, 0.975])
            check(
                (d["before"], d["after"], d["within_1"], d["gains"], d["losses"])
                == (b.sum(), hits.sum(), strict.sum(), gain.sum(), loss.sum())
                and d["gains"] + d["losses"] <= d["changed"] <= n.sum()
                and np.allclose(
                    [d["group"], d["difference"], *d["interval"]],
                    [(hits / n).mean(), diff.mean(), *bounds],
                    atol=1.0e-12,
                    rtol=0.0,
                ),
                "recomputed fold comparison",
            )
            for k, y in enumerate(values["folds"][name], 1):
                check(
                    y["fold"] == k
                    and y["net"] == (hits - b)[f == k].sum()
                    and abs(y["delta"] - diff[f == k].mean()) < 1e-12,
                    "purged fold change",
                )
        for key, v in values["parts"].items():
            q = v["coverage"]
            e = errors["tasks"][task][key]["totals"]
            check(
                q["n"] == e["n"]
                and q["misses"] == e["n"] - e["hit"]
                and 0 <= q["first"] <= q["five"] <= q["nine"] <= q["misses"]
                and 0 <= q["recovered_losses"] <= min(q["nine"], q["jade_only"])
                and 0
                <= q["jade_only"] - q["recovered_losses"]
                <= q["misses"] - q["nine"],
                "Truss miss coverage",
            )
            for d in v["methods"].values():
                check(
                    d["after"] - d["before"] == d["gains"] - d["losses"]
                    and 0 <= d["within_1"] <= d["after"] <= q["n"]
                    and d["cases"] == q["n"]
                    and d["gains"] + d["losses"] <= d["changed"] <= q["n"],
                    "subgroup comparison",
                )
        all_stats = values["parts"]["all"]
        existing = all_stats["primary_vs_reuse"]
        net, diff, low, high = paired(record, task, "assign", "reuse")
        check(
            existing["after"] == all_stats["methods"]["assign"]["after"]
            and existing["before"] == all_stats["methods"]["reuse"]["after"]
            and net == existing["gains"] - existing["losses"]
            and np.allclose(
                [diff, low, high],
                [existing["difference"], *existing["interval"]],
                atol=1.0e-12,
                rtol=0.0,
            ),
            "paired contrast with site reuse",
        )
        check(
            all_stats["coverage"]["jade_only"]
            == errors["tasks"][task]["losses"]["totals"]["n"],
            "regression count",
        )
    return record


def switch(folder, reference, approval):
    d = load(folder / "switch.json")
    check(
        d["role"] == "train"
        and d["program"] == sha(BASE / "switch.py")
        and d["decision"] == digest(approval)
        and d["physical"] == reference["commitments"]["assessment"]
        and d["source"] == reference["commitments"]["upstream"]
        and d["columns"]
        == ["n", "incumbent", "optic", "zero", "gain", "loss", "two", "five", "nine"],
        "fixed switch comparison",
    )
    for task, ledger in d["tasks"].items():
        r = reference["tasks"][task]
        table = np.asarray(ledger["groups"])
        n, incumbent, optic, zero, gain, loss, two, five, nine = table.T
        check(
            np.array_equal(table[:, [0, 2]], np.asarray(r["counts"])[:, 1:3])
            and np.all(table >= 0)
            and np.all(
                (zero - optic == gain - loss)
                & (loss <= optic)
                & (gain <= n - optic)
                & (optic <= two)
                & (zero <= two)
                & (incumbent <= two)
                & (two <= five)
                & (five <= nine)
                & (nine <= n)
            ),
            "switch outcome partitions",
        )
        totals = ledger["parts"]["all"]
        check(
            np.array_equal(
                table.sum(axis=0),
                [
                    totals[k]
                    for k in (
                        "cases",
                        "incumbent",
                        "before",
                        "after",
                        "gains",
                        "losses",
                        "two",
                        "five",
                        "nine",
                    )
                ],
            ),
            "alternative coverage",
        )
        change = zero / n - optic / n
        bounds = np.quantile(
            np.random.default_rng(17).choice(change, size=(10000, len(n))).mean(axis=1),
            [0.025, 0.975],
        )
        check(
            np.allclose(
                [change.mean(), *bounds],
                [totals["difference"], *totals["interval"]],
                atol=1e-12,
                rtol=0.0,
            ),
            "switch interval",
        )
        for name, subset in ledger["parts"].items():
            check(
                0
                <= max(subset["incumbent"], subset["before"], subset["after"])
                <= subset["two"]
                <= subset["five"]
                <= subset["nine"]
                <= subset["cases"]
                and subset["after"] - subset["before"]
                == subset["gains"] - subset["losses"],
                "subset coverage",
            )
        q = r["parts"]["all"]["coverage"]
        check(
            ledger["parts"]["lost"]["nine"] == q["recovered_losses"]
            and ledger["parts"]["truss_miss"]["nine"] == q["nine"]
            and ledger["parts"]["truss_miss"]["five"] == q["five"]
            and ledger["parts"]["truss_miss"]["before"] == q["first"],
            "matched misses",
        )
    return d


def checked(folder=HERE):
    f = read(folder, "folds")
    g = read(folder, "gnomon")
    approval = load(folder / "decision.json")
    names = ("rivet", "dewpoint")
    data = [recount(read(folder, k), f, g, approval, k) for k in names]
    for task in ("cross", "redock"):
        left, right = [doc["tasks"][task]["parts"] for doc in data]
        for key, x in left.items():
            check(
                x["coverage"] == right[key]["coverage"]
                and all(
                    x["methods"][n] == right[key]["methods"][n]
                    for n in ("optic", "remove")
                ),
                "common controls",
            )
    switch(folder, data[0], approval)
    return data


if __name__ == "__main__":
    for d in checked():
        study = d["features"]["study"]
        print(study, "verified on 4,469 training examples")
        comparisons = [("assign", "reuse"), ("assign", "remove")]
        if study == "dewpoint":
            comparisons.extend([("occupancy", "remove"), ("assign", "occupancy")])
        for first, second in comparisons:
            hits, delta, low, high = paired(d, "cross", first, second)
            print(
                f"  {first} vs {second} {hits:+d} hits, {100 * delta:+.3f} points "
                f"[{100 * low:+.3f}, {100 * high:+.3f}]"
            )
