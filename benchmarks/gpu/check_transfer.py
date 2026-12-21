"""Audit changes to the order of archived cross-docking shortlists."""

import numpy as np
from .check_panel import HERE, read, difference


def main():
    rows = read(HERE / "shell_transfer.csv", "case")
    keys = sorted(rows)
    groups = [rows[k]["acc"] for k in keys]
    if len(keys) != 409 or len(set(groups)) != 26:
        raise ValueError("Unexpected transfer panel")
    for n in (1, 9):
        values = {}
        for model in ("archive", "radial", "full", "refit"):
            a = np.array([int(rows[k][model + str(n)]) for k in keys])
            if not set(a) <= {0, 1} or any(
                int(rows[k][model + "1"]) > int(rows[k][model + "9"]) for k in keys
            ):
                raise ValueError("Unexpected hit flags")
            values[model] = a
            print(n, model, int(a.sum()))
        for candidate, base in [
            ("full", "archive"),
            ("full", "radial"),
            ("refit", "full"),
        ]:
            a, b = values[candidate], values[base]
            by_target = np.array(
                [(a - b)[np.array(groups) == t].mean() for t in sorted(set(groups))]
            )
            print(
                candidate,
                base,
                "wins, losses",
                sum(a > b),
                sum(a < b),
                "paired interval",
                difference(a, b, groups),
                "protein mean pp",
                round(100 * by_target.mean(), 2),
                "proteins up, down",
                sum(by_target > 0),
                sum(by_target < 0),
            )


if __name__ == "__main__":
    main()
