"""Audit the paired change in early enrichment from internal energy weighting."""

from .check_rigid_screen import read
from .screen_stats import compare


def check():
    rows = read("strain_screen.csv")
    methods = [
        "geometric",
        "rigid",
        "flex",
        "equal",
        "weighted",
        "shuffle",
        "penalty",
        "equal_energy",
        "weighted_energy",
    ]
    ref = {}
    for name, source in [("rigid", "rigid_screen.csv"), ("flex", "flex_screen.csv")]:
        for r in read(source):
            if r["method"] == "contact":
                ref[r["assay"], name] = r
            if r["method"] == "geometric":
                ref[r["assay"], "geometric"] = r
    data = {(r["assay"], r["method"]): r for r in rows}
    assays = {k[0] for k in ref}
    if (
        len(assays) != 9
        or len(rows) != 81
        or data.keys() != {(a, m) for a in assays for m in methods}
    ):
        raise ValueError("Incomplete panel")
    for key, r in data.items():
        if key in ref and any(
            r[k] != ref[key][k]
            for k in ("hits", "actives", "target", "hits_0_1", "ap", "n", "hits5")
        ):
            raise ValueError(key)
        if int(r["hits"]) - int(data[key[0], "equal"]["hits"]) != int(r["added"]) - int(
            r["lost"]
        ):
            raise ValueError(key)
    for m in methods:
        print(
            m,
            *[
                sum(int(data[a, m][k]) for a in assays)
                for k in ("hits_0_1", "hits", "added", "lost")
            ],
        )
    for m, b in [
        ("weighted", "equal"),
        ("weighted", "flex"),
        ("weighted", "rigid"),
        ("weighted", "geometric"),
        ("weighted_energy", "equal_energy"),
    ]:
        keys, d, _, ci = compare(rows, m, b)
        print(m, b, dict(zip(keys, d[:, 0].tolist())), ci[:, 0].tolist())


if __name__ == "__main__":
    check()
