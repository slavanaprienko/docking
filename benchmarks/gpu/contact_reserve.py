"""Explore a six-plus-three contact shortlist on the retrospective extension."""

import sys
import csv
from pathlib import Path
import numpy as np
from .check_panel import read, HERE, difference


def reserve(x, order, contacts):
    result = list(order[:6])
    for i in np.argsort(-contacts, kind="stable"):
        if np.min(np.square(x[result] - x[i]).sum(-1).mean(-1)) >= 1:
            result.append(i)
            if len(result) == 9:
                break
    return (result + [i for i in order if i not in result])[:9]


def export(poses, features):
    import torch
    import lightgbm as lgb
    from fixed_dock.gpu.ranking import Ranker
    from fixed_dock.gpu.contrast import describe, blend

    torch.set_num_threads(2)
    weights = HERE.parent / "weights"
    model = Ranker(weights / "contest")
    tree = lgb.Booster(model_file=str(weights / "contrast.txt"))
    rows = []
    for k, r in read(HERE / "partial.csv", "case").items():
        if not r["flags"]:
            rows.append([k, "", ""])
            continue
        with np.load(poses / (k + ".npz")) as z, np.load(features / (k + ".npz")) as f:
            data = dict(f)
            logits = model.scores(data, prior=0)
            trees = tree.predict(describe(data), num_threads=1)
            contacts = z["scores"] - blend(trees, logits)
            if not np.isfinite(contacts).all():
                raise ValueError(k)
            order = np.argsort(-contacts, kind="stable")[:9]
            new = reserve(z["x"], list(map(int, r["mix"].split())), contacts)
            rows.append([k, " ".join(map(str, order)), " ".join(map(str, new))])
    with (HERE / "contact_reserve.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "contact", "reserve"])
        w.writerows(rows)


def check():
    rows = read(HERE / "contact_reserve.csv", "case")
    ref = read(HERE / "partial.csv", "case")
    groups = read(HERE / "contrast_replay.csv", "case")
    if rows.keys() != ref.keys():
        raise ValueError("Case mismatch")
    for k, r in rows.items():
        if r["reserve"].split()[:6] != ref[k]["mix"].split()[:6]:
            raise ValueError(k)
        for m in ("reserve", "contact"):
            idx = list(map(int, r[m].split()))
            if (
                len(idx) != (9 if ref[k]["flags"] else 0)
                or len(set(idx)) != len(idx)
                or not set(idx) <= set(range(27))
            ):
                raise ValueError(k)
    for task in ("cross", "self"):
        ids = [k for k in ref if k.startswith(task + "-")]
        for m, n in (("contact", 1), ("contact", 9), ("reserve", 9)):
            x = np.array(
                [
                    int(
                        any(
                            ref[k]["flags"][int(i)] == "1"
                            for i in rows[k][m].split()[:n]
                        )
                    )
                    for k in ids
                ]
            )
            y = np.array([int(groups[k]["mix" + str(n)]) for k in ids])
            lone = np.array([ref[k]["flags"].count("1") == 1 for k in ids])
            print(
                task,
                m,
                n,
                sum(x),
                sum(y),
                sum(x > y),
                sum(x < y),
                difference(x, y, [groups[k]["cluster"] for k in ids]),
                "lone",
                sum(x[lone]),
                sum(y[lone]),
            )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        export(*map(Path, sys.argv[1:]))
    check()
