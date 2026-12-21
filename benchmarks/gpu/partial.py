"""Evaluate partial pose agreement and upper bounds for three frozen search lists."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fixed_dock.gpu.portfolio import merge
from .check_panel import HERE, difference, read


def prepare(key, root):
    with np.load(root / "inputs" / (key + ".npz")) as z:
        x, sizes, scores = z["x"], z["lens"], z["scores"]
        groups = np.split(np.arange(len(x)), sizes.cumsum()[:-1])
        original = merge(x, *groups, logits=scores)
        np.testing.assert_array_equal(original, z["ix"])
        trial = merge(x, *groups, logits=scores, partial_weight=0.5)
    with (root / "audits" / (key + ".json")).open() as stream:
        data = json.load(stream)
    if len(data) != len(x) or any(
        not np.isfinite(d) or (d < 2 and valid is None) for d, valid, _ in data
    ):
        raise ValueError(key)
    flags = "".join("1" if valid else "0" if d < 2 else "-" for d, valid, _ in data)

    def ids(a):
        return " ".join(map(str, a))

    source = np.searchsorted(sizes.cumsum(), original, side="right")
    quota = [i for j, i in enumerate(original) if np.sum(source[:j] == source[j]) < 3]
    return [key, ids(sizes), flags, ids(original[:9]), ids(trial[:9]), ids(quota)]


def evaluate(row, ref, prepared):
    sizes = list(map(int, row["sizes"].split()))
    flags = row["flags"]
    if (
        len(sizes) != 3
        or len(flags) != sum(sizes)
        or set(flags) - set("10-")
        or (sizes != [9] * 3 if prepared else sizes != [0] * 3)
    ):
        raise ValueError(row["case"])
    hits = np.array([f == "1" for f in flags], dtype=bool)
    broad, grid, cpu = np.split(hits, np.cumsum(sizes)[:-1])
    result = dict(
        broad=broad.any(),
        grid=grid.any(),
        cpu=cpu.any(),
        gpu=grid.any() or broad.any(),
        pool=hits.any(),
        geometry=bool(set(flags) & set("10")),
    )
    for name in ("mix", "partial", "quota"):
        ix = list(map(int, row[name].split()))
        if (
            len(ix) != min(9, len(flags))
            or len(set(ix)) != len(ix)
            or any(i < 0 or i >= len(flags) for i in ix)
        ):
            raise ValueError(row["case"])
        for n in (1, 9):
            key = name + str(n)
            result[key] = hits[ix[:n]].any()
            if name == "mix" and result[key] != int(ref[key]):
                raise ValueError("Baseline mismatch " + row["case"])
    if prepared and (
        row["quota"].split()[0] != row["mix"].split()[0]
        or sorted(int(i) // 9 for i in row["quota"].split())
        != [0] * 3 + [1] * 3 + [2] * 3
    ):
        raise ValueError("Invalid quota")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    cases = read(HERE / "extension_paired.csv", "case")
    baseline = read(HERE / "contrast_replay.csv", "case")
    path = HERE / "partial.csv"
    if args.archive:
        rows = [
            prepare(k, args.archive)
            if r["prepared"] == "1"
            else [k, "0 0 0", "", "", "", ""]
            for k, r in cases.items()
        ]
        with path.open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(
                [["case", "sizes", "flags", "mix", "partial", "quota"], *rows]
            )
    data = read(path, "case")
    if data.keys() != cases.keys():
        raise ValueError("Case mismatch")
    for panel, count in (("cross", 157), ("self", 69)):
        keys = [k for k, r in cases.items() if r["panel"] == panel]
        if len(keys) != count:
            raise ValueError(panel)
        groups = [cases[k]["cluster"] for k in keys]
        results = [
            evaluate(data[k], baseline[k], cases[k]["prepared"] == "1") for k in keys
        ]
        h = {field: np.array([r[field] for r in results]) for field in results[0]}
        print(panel, {k: int(v.sum()) for k, v in h.items()})
        for n in "19":
            x, y = h["partial" + n], h["mix" + n]
            print(n, "won", sum(x > y), "lost", sum(x < y), difference(x, y, groups))
        print(
            "GPU only", sum(h["gpu"] > h["cpu"]), "CPU only", sum(h["cpu"] > h["gpu"])
        )
        x, y = h["quota9"], h["mix9"]
        print("quota wins and losses", sum(x > y), sum(x < y), difference(x, y, groups))
        for arm in ("broad", "grid", "cpu"):
            exclusive = h[arm].copy()
            for other in ("broad", "grid", "cpu"):
                if other != arm:
                    exclusive &= ~h[other]
            print(
                arm,
                "exclusive",
                int(exclusive.sum()),
                "in groups",
                len(set(np.array(groups)[exclusive])),
            )
        for method in ("cpu", "gpu"):
            print(
                method,
                "unique hits retained first / nine / quota",
                [
                    sum(h[k] & h[method] & ~(h["gpu"] & h["cpu"]))
                    for k in ("mix1", "mix9", "quota9")
                ],
            )


if __name__ == "__main__":
    main()
