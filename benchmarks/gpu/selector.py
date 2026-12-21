"""Train only on disjoint pilot cases, then check saved predictions on the extension."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from fixed_dock.gpu.selector import evidence, fit, promote
from .check_panel import HERE, difference, read


def split():
    pilot = read(HERE / "pilot_paired.csv", "case")
    test = read(HERE / "extension_paired.csv", "case")
    source = HERE.parent / "results" / "external07"
    groups = read(source / "posex-cases.csv", "case")
    ids = read(source / "posex-overlap.csv", "case")

    def tokens(k):
        r = ids[k]
        return set(groups[k]["group"].split("|")) | {
            r["reference"],
            r["receptor"],
            r["component"],
            r["graph_sha256"],
            groups[k]["cluster"],
        }

    blocked = set.union(*(tokens(k) for k in test))
    train = [
        k for k, r in pilot.items() if r["prepared"] == "1" and not tokens(k) & blocked
    ]
    if len(train) != 91 or len(test) != 226:
        raise ValueError("Split changed")
    return train, test


def load(root, k):
    with np.load(root / "inputs" / (k + ".npz")) as z:
        np.testing.assert_array_equal(z["lens"], [9] * 3)
        return z["ix"], *evidence(z["x"], z["scores"])


def train_and_predict(train, test, source, target):
    rng = np.random.default_rng(711)
    baseline = read(HERE / "contrast_replay.csv", "case")
    examples = []
    scrambled = []
    flags = {}
    for k in train:
        order, a, b = load(source, k)
        with (source / "audits" / (k + ".json")).open() as f:
            rows = json.load(f)
        if any(not np.isfinite(d) or (d < 2 and valid is None) for d, valid, _ in rows):
            raise ValueError(k)
        hit = np.array([d < 2 and bool(valid) for d, valid, _ in rows])
        for n in (1, 9):
            if hit[order[:n]].any() != int(baseline[k]["mix" + str(n)]):
                raise ValueError("Pilot label mismatch " + k)
        flags[k] = "".join(str(int(v)) for v in hit)
        examples.append((a, b, hit))
        scrambled.append((a, b, rng.permutation(hit)))
    weights = fit(examples)
    control = fit(scrambled)
    prediction = []
    for k, r in test.items():
        if r["prepared"] == "0":
            prediction.append([k, -1, -1])
            continue
        order, a, b = load(target, k)
        prediction.append(
            [k, *[promote(order, a, b, w)[0] for w in (weights, control)]]
        )
    with (HERE / "selector.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [["case", "chosen", "control"], *prediction]
        )
    (HERE / "selector.json").write_text(
        json.dumps(
            dict(weights=weights.tolist(), control=control.tolist(), flags=flags),
            indent=2,
        )
        + "\n"
    )


def check(train, test):
    model = json.loads((HERE / "selector.json").read_text())
    flags = model["flags"]
    if list(flags) != train:
        raise ValueError("Unexpected training roster")
    base = read(HERE / "contrast_replay.csv", "case")
    for k, s in flags.items():
        if len(s) != 27 or set(s) - set("01"):
            raise ValueError(k)
    print("informative cases", sum(len(set(s)) == 2 for s in flags.values()))
    data = read(HERE / "partial.csv", "case")
    prediction = read(HERE / "selector.csv", "case")
    if prediction.keys() != test.keys() or data.keys() != test.keys():
        raise ValueError("Unexpected evaluation roster")
    for panel in ("cross", "self"):
        keys = [k for k in test if test[k]["panel"] == panel]
        groups = [test[k]["cluster"] for k in keys]
        for depth in (1, 2, 3, 5, 9):
            covered = [
                any("1" in data[k]["flags"][j : j + depth] for j in (0, 9, 18))
                for k in keys
            ]
            print(
                panel,
                "depth",
                depth,
                "available",
                sum(covered),
                "missed by baseline",
                sum(v and not int(base[k]["mix1"]) for k, v in zip(keys, covered)),
            )
        for n in (1, 9):
            y = np.array([int(base[k]["mix" + str(n)]) for k in keys])
            for method in ("chosen", "control"):
                results = []
                for k in keys:
                    i = int(prediction[k][method])
                    s = data[k]["flags"]
                    if not s and i == -1 and test[k]["prepared"] == "0":
                        results.append(False)
                        continue
                    if not 0 <= i < len(s):
                        raise ValueError(k)
                    order = [i] + [
                        j for j in map(int, data[k]["mix"].split()) if j != i
                    ]
                    results.append(any(s[j] == "1" for j in order[:n]))
                x = np.array(results, int)
                print(
                    panel,
                    n,
                    method,
                    "hits",
                    sum(x),
                    "baseline",
                    sum(y),
                    "gained",
                    sum(x > y),
                    "lost",
                    sum(x < y),
                    difference(x, y, groups),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", nargs=2, type=Path)
    args = p.parse_args()
    train, test = split()
    if args.archives:
        train_and_predict(train, test, *args.archives)
    check(train, test)
