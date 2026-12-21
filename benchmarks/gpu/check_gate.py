"""Fit on the disjoint pilot only, then audit the stored extension rankings."""

from pathlib import Path
import csv
import json
import sys
import numpy as np
from fixed_dock.gpu.contact_gate import adjust, evidence, fit, shortlist
from fixed_dock.gpu.portfolio import merge
from .check_panel import HERE, read, difference
from .selector import split

ARMS = ("adaptive", "global", "shuffled", "balanced", "winner", "unique")


def generate(folder):
    train, test = split()
    flags = json.loads((HERE / "selector.json").read_text())["flags"]
    if list(flags) != train:
        raise ValueError("Training cases changed")
    rows = []
    shuffled = []
    rng = np.random.default_rng(711)
    for k in train:
        with np.load(folder / (k + ".npz")) as z:
            base, features = evidence(z["x"], z["net"], z["contact"])
        hit = np.array([c == "1" for c in flags[k]])
        rows.append((base, features, hit))
        shuffled.append((base, features, rng.permutation(hit)))
    weights = [
        fit(rows),
        fit(rows, adaptive=False),
        fit(shuffled),
        fit(rows, balance=True),
    ]
    table = []
    for k, r in test.items():
        if r["prepared"] == "0":
            table.append([k, *([""] * (1 + len(ARMS)))])
            continue
        with np.load(folder / (k + ".npz")) as z:
            x, a, b = z["x"], z["net"], z["contact"]
            orders = [
                merge(x, *np.arange(27).reshape(3, 9), logits=adjust(x, a, b, w))
                for w in [np.zeros(7), *weights]
            ]
            np.testing.assert_array_equal(orders[0], z["order"])
            orders.append(shortlist(orders[0][0], b))
            orders.append(shortlist(orders[0][0], b, x))
            table.append([k, *[" ".join(map(str, o[:9])) for o in orders]])
    (HERE / "gate.json").write_text(
        json.dumps(dict(zip(ARMS[:4], [w.tolist() for w in weights])), indent=2) + "\n"
    )
    with (HERE / "gate.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "mix", *ARMS])
        writer.writerows(table)


def check():
    _, test = split()
    labels = read(HERE / "partial.csv", "case")
    orders = read(HERE / "gate.csv", "case")
    if orders.keys() != test.keys() or labels.keys() != test.keys():
        raise ValueError("Roster changed")

    def hit(k, m, n):
        flags = labels[k]["flags"]
        ids = list(map(int, orders[k][m].split()))
        if (
            m in ("winner", "unique")
            and orders[k][m].split()[:1] != orders[k]["mix"].split()[:1]
        ):
            raise ValueError("First pose changed")
        if (
            orders[k]["mix"] != labels[k]["mix"]
            or len(ids) != (9 if flags else 0)
            or len(ids) != len(set(ids))
            or any(i < 0 or i >= len(flags) for i in ids)
        ):
            raise ValueError(k)
        return int(any(flags[i] == "1" for i in ids[:n]))

    for task in ("cross", "self"):
        ids = [k for k, r in test.items() if r["panel"] == task]
        groups = [test[k]["cluster"] for k in ids]
        for n in (1, 9):
            y = np.array([hit(k, "mix", n) for k in ids])
            print(task, n, len(ids), "mixed", sum(y))
            for m in ARMS:
                x = np.array([hit(k, m, n) for k in ids])
                print(m, sum(x), sum(x > y), sum(x < y), difference(x, y, groups))
                if m == "unique" and n == 9:
                    delta = x - y
                    mask = np.array([labels[k]["flags"].count("1") == 1 for k in ids])
                    print("one hit", sum(x[mask]), sum(y[mask]))
                    leave = [
                        100 * delta[np.array(groups) != g].mean() for g in set(groups)
                    ]
                    print(
                        "leave one group out",
                        round(min(leave), 2),
                        round(max(leave), 2),
                    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        generate(Path(sys.argv[1]))
    check()
