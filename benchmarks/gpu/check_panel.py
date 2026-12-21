"""Audit first-pose and top-nine pilot counts, resampling dependency clusters."""

from pathlib import Path
import csv
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent


def read(f, key):
    with f.open() as stream:
        rows = list(csv.DictReader(stream))
    indexed = {r[key]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate case")
    return indexed


def roster(release):
    groups = {}
    for k, r in release.items():
        groups.setdefault((r["panel"], r["reference_receptor_group"]), []).append(k)

    def order(k):
        return hashlib.sha256(("broad-v1/" + k).encode()).digest()

    cross = {
        k
        for (p, _), g in groups.items()
        if p == "cross"
        for k in sorted(g, key=order)[:2]
    }
    redock = sorted(
        (min(g, key=order) for (p, _), g in groups.items() if p == "self"), key=order
    )[:32]
    return cross | set(redock)


def difference(x, y, clusters):
    labels, g = np.unique(clusters, return_inverse=True)
    draws = np.random.default_rng(711).integers(len(labels), size=(10000, len(labels)))
    delta = np.array(x, dtype=int) - np.array(y, dtype=int)
    values = np.bincount(g, weights=delta)[draws].sum(1) / np.bincount(g)[draws].sum(1)
    return np.round(100 * np.quantile(values, [0.025, 0.975]), 1).tolist()


def fixed(row, arm):
    rms = np.asarray(row[arm + "_rmsd"].split(), float)
    flags = row[arm + "_checks"]
    if not len(rms) and row["prepared"] == "0" and not flags:
        return 0, 0, 0
    if (
        len(flags) != len(rms)
        or not 1 <= len(flags) <= 9
        or not np.isfinite(rms).all()
        or flags[0] not in "01"
    ):
        raise ValueError(row["case"])
    if any(f not in "01" and (f != "x" or d < 2) for f, d in zip(flags, rms)):
        raise ValueError("Missing joint check")
    hits = (rms < 2) & np.array([v == "1" for v in flags])
    return int(rms[0] < 2), int(hits[0]), int(hits.any())


def main():
    release = read(HERE.parent / "results/precision09/paired_cases.csv", "id")
    paired = read(HERE / "pilot_paired.csv", "case")
    aligned = read(HERE / "pilot_aligned.csv", "case")
    if set(paired) != roster(release) or set(aligned) != set(paired) - {
        "self-8UCC_WFQ"
    }:
        raise ValueError("Wrong pilot roster")
    repairs = read(HERE / "repair.csv", "case")
    if repairs.keys() != paired.keys():
        raise ValueError("Unexpected repair roster")
    for panel in ("cross", "self"):
        for table in (paired, aligned):
            keys = [k for k in table if release[k]["panel"] == panel]
            clusters = [release[k]["dependency_cluster"] for k in keys]
            frame = "fixed" if table is paired else "aligned"
            corrected = [int(repairs[k][frame + "_joint"]) for k in keys]
            previous = [
                fixed(table[k], "broad")[1]
                if table is paired
                else int(table[k]["broad_joint"])
                for k in keys
            ]
            print(
                "repair",
                frame,
                panel,
                sum(previous),
                sum(corrected),
                difference(corrected, previous, clusters),
            )
            if table is paired:
                values = {
                    arm: np.array([fixed(table[k], arm) for k in keys])
                    for arm in ("grid", "broad")
                }
                print(
                    "fixed",
                    panel,
                    len(keys),
                    {k: v.sum(0).tolist() for k, v in values.items()},
                )
                for arm in ("grid", "cold_adjusted", "vina"):
                    ids = [
                        i
                        for i, k in enumerate(keys)
                        if arm != "vina" or release[k]["vina_status"] == "ok"
                    ]
                    ours = values["broad"][ids, 1]
                    other = (
                        values["grid"][ids, 1]
                        if arm == "grid"
                        else [int(release[keys[i]][arm + "_joint_first"]) for i in ids]
                    )
                    print(
                        arm,
                        len(ids),
                        sum(ours),
                        sum(other),
                        difference(ours, other, [clusters[i] for i in ids]),
                    )
            else:
                print("aligned", panel, len(keys))
                ours = [int(table[k]["broad_joint"]) for k in keys]
                for field in table[keys[0]]:
                    if not field.endswith("_joint"):
                        continue
                    arm = field[:-6]
                    other = [int(table[k][field]) for k in keys]
                    print(
                        arm,
                        sum(int(table[k][arm + "_geometry"]) for k in keys),
                        sum(other),
                        difference(ours, other, clusters),
                    )


if __name__ == "__main__":
    main()
