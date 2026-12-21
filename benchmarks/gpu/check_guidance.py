"""Compare geometry throughout paired searches and validity after repair."""

import numpy as np
from .check_panel import HERE, read, roster, fixed, difference


def metrics(row, arm):
    geo, first, nine = fixed(row, arm)
    if row["prepared"] == "0":
        if any(row[arm + "_" + k] for k in ("near", "best", "short", "seconds")):
            raise ValueError("Unexpected results for failure")
        return np.zeros(6, int)
    best = float(row[arm + "_best"])
    near = int(row[arm + "_near"])
    short = int(row[arm + "_short"])
    if not (
        np.isfinite(best)
        and best >= 0
        and 0 <= near <= 256
        and (best < 2) == (near > 0)
        and 0 <= short <= min(24, near)
    ):
        raise ValueError("Invalid search pool")
    return np.array([near > 0, near, short > 0, geo, first, nine], int)


def consensus(row, second):
    if row["prepared"] == "0":
        return np.zeros(2, int)
    d = [float(u) for arm in ("base", second) for u in row[arm + "_rmsd"].split()]
    flags = row["base_checks"] + row[second + "_checks"]
    ids = list(map(int, row[second + "_order"].split()))
    if sorted(ids) != list(range(len(d))):
        raise ValueError("Invalid consensus order")
    hits = [d[i] < 2 and flags[i] == "1" for i in ids]
    return np.array([hits[0], any(hits[:9])], int)


def main():
    data = read(HERE / "guidance.csv", "case")
    release = read(HERE.parent / "results/precision09/paired_cases.csv", "id")
    paired = read(HERE / "pilot_paired.csv", "case")
    if set(data) != roster(release) or any(
        row["prepared"] != paired[k]["prepared"] for k, row in data.items()
    ):
        raise ValueError("Panel mismatch")
    for panel in ("cross", "self"):
        keys = sorted(k for k in data if release[k]["panel"] == panel)
        groups = [release[k]["dependency_cluster"] for k in keys]
        a, b = [
            np.stack([metrics(data[k], arm) for k in keys]) for arm in ("base", "field")
        ]
        print(panel, len(keys), len(set(groups)))
        for i, label in enumerate(
            ["pool", "near poses", "short", "geometry", "joint first", "joint nine"]
        ):
            print(
                label,
                a[:, i].sum(),
                b[:, i].sum(),
                int((b[:, i] > a[:, i]).sum()),
                int((b[:, i] < a[:, i]).sum()),
                difference(b[:, i], a[:, i], groups) if i != 1 else "",
            )
        control, mixed = [
            np.stack([consensus(data[k], arm) for k in keys])
            for arm in ("base", "field")
        ]
        for i in (0, 1):
            print(
                "consensus",
                i,
                control[:, i].sum(),
                mixed[:, i].sum(),
                "vs duplicate",
                difference(mixed[:, i], control[:, i], groups),
                "vs original",
                difference(mixed[:, i], a[:, 4 + i], groups),
            )
        for arm in ("base", "field"):
            print(
                arm,
                "median search seconds",
                np.median(
                    [
                        float(data[k][arm + "_seconds"])
                        for k in keys
                        if data[k]["prepared"] == "1"
                    ]
                ),
            )


if __name__ == "__main__":
    main()
