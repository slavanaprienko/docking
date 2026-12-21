"""Cross-receptor voting on frozen unassisted extension candidates."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .check_panel import HERE, read, difference
from fixed_dock.gpu.receptors import anchors, align, rerank


def predict(cases, meta, inputs, archive):
    plan = json.loads((inputs / "cases.json").read_text())
    structures = {}
    data = {}
    for k in cases:
        rec = plan[k]["receptor"]
        if rec not in structures:
            structures[rec] = anchors(inputs / (rec + ".cif"))
        with np.load(archive / (k + ".npz")) as z:
            x, s = z["x"], z["scores"]
            np.testing.assert_array_equal(rerank(x, s, [])[:9], z["ix"][:9])
            data[k] = (x, s, z["names"], structures[rec])
    rows = []
    for k, (x, s, names, target) in data.items():
        peers = {}
        for j, (y, t, other, source) in data.items():
            if (
                cases[j]["cluster"] != cases[k]["cluster"]
                or plan[j]["ligand"] != plan[k]["ligand"]
                or meta[j]["receptor"] in (meta[k]["reference"], meta[k]["receptor"])
            ):
                continue
            np.testing.assert_array_equal(names, other)
            motion = align(source, target)
            if motion is not None:
                rot, shift = motion
                peers[j] = (y @ rot + shift, t)
        orders = [
            rerank(x, s, list(peers.values()), centroid=c)[:9] for c in (False, True)
        ]
        rows.append(
            [k, " ".join(peers), *[" ".join(map(str, order)) for order in orders]]
        )
    with (HERE / "receptors.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [["case", "peers", "full", "centroid"], *rows]
        )


def check(cases, meta):
    votes = read(HERE / "receptors.csv", "case")
    labels = read(HERE / "partial.csv", "case")
    if votes.keys() != cases.keys() or len(votes) != 157:
        raise ValueError("Invalid coverage")
    for k, r in votes.items():
        peers = r["peers"].split()
        ids = [meta[j]["receptor"] for j in peers]
        if len(set(ids)) != len(ids) or set(ids) & {
            meta[k]["reference"],
            meta[k]["receptor"],
        }:
            raise ValueError("Invalid peer receptor")
        for j in peers:
            if (
                j not in cases
                or cases[k]["cluster"] != cases[j]["cluster"]
                or meta[k]["graph_sha256"] != meta[j]["graph_sha256"]
            ):
                raise ValueError("Invalid peer")
        for method in ("full", "centroid"):
            idx = list(map(int, r[method].split()))
            if (
                len(idx) != 9
                or len(set(idx)) != 9
                or min(idx) < 0
                or max(idx) >= 27
                or (not peers and r[method] != labels[k]["mix"])
            ):
                raise ValueError("Invalid ranking")
    groups = [r["cluster"] for r in cases.values()]
    print(
        "supported",
        sum(bool(r["peers"]) for r in votes.values()),
        "pairs",
        sum(len(r["peers"].split()) for r in votes.values()),
    )
    for n in (1, 9):
        h = {}
        for name, table in [("mix", labels), ("full", votes), ("centroid", votes)]:
            h[name] = np.array(
                [
                    any(
                        labels[k]["flags"][int(i)] == "1"
                        for i in table[k][name].split()[:n]
                    )
                    for k in cases
                ]
            )
        for m, b in [("full", "mix"), ("centroid", "mix"), ("full", "centroid")]:
            x, y = h[m], h[b]
            print(
                n,
                m,
                b,
                sum(x),
                sum(y),
                sum(x > y),
                sum(x < y),
                difference(x, y, groups),
            )
            print(
                [
                    int((x.astype(int) - y)[np.array(groups) == g].sum())
                    for g in sorted(set(groups))
                ]
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predict", nargs=2, type=Path)
    args = p.parse_args()
    cases = {
        k: v
        for k, v in read(HERE / "extension_paired.csv", "case").items()
        if v["panel"] == "cross"
    }
    meta = read(HERE.parent / "results/external07/posex-overlap.csv", "case")
    if args.predict:
        predict(cases, meta, *args.predict)
    else:
        check(cases, meta)
