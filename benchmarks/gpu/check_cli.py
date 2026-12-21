"""Check the CUDA CLI pilot roster and paired, cluster-resampled results."""

from collections import Counter

import numpy as np

from .check_panel import HERE, difference, fixed, read, roster


def compare(a, b, clusters):
    return dict(
        gained=int((a > b).sum()),
        lost=int((a < b).sum()),
        pp=round(100 * float((a - b).mean()), 1),
        interval=difference(a, b, clusters),
    )


def consensus(row, field):
    hits = []
    for arm in ("default", "diverse"):
        hits.extend(
            float(d) < 2 and v == "1"
            for d, v in zip(row[arm + "_rmsd"].split(), row[arm + "_checks"])
        )
    ids = [int(v) for v in row[field].split()]
    if (
        len(ids) != min(9, len(hits))
        or len(set(ids)) != len(ids)
        or any(i < 0 or i >= len(hits) for i in ids)
    ):
        raise ValueError("Invalid shortlist")
    return [
        int(bool(ids) and hits[ids[0]]),
        int(any(hits[i] for i in ids)),
        int(any(hits)),
    ]


def classify(row, arm):
    """Separate an internal-shape limitation from placement and selection."""
    if row["prepared"] == "0":
        return "unprepared"
    shape = np.array(row[arm + "_shape"].split(), dtype=float)
    frame = np.array(row[arm + "_rmsd"].split(), dtype=float)
    if (
        shape.shape != frame.shape
        or not np.isfinite(shape).all()
        or np.any(shape < 0)
        or np.any(shape > frame + 1e-5)
    ):
        raise ValueError("Invalid best rigid alignment")
    _, first, nine = fixed(row, arm)
    if first:
        return "success"
    if nine:
        return "rank"
    if frame.min() < 2:
        return "physical"
    if shape.min() < 2:
        return "placement"
    return "shape"


def main():
    release = read(HERE.parent / "results/precision09/paired_cases.csv", "id")
    paired = read(HERE / "cli_paired.csv", "case")
    pilot = read(HERE / "pilot_paired.csv", "case")
    if set(paired) != roster(release) or set(paired) != set(pilot):
        raise ValueError("Unexpected case roster")
    for key, row in paired.items():
        if row["prepared"] != pilot[key]["prepared"]:
            raise ValueError("Unexpected preparation status")
        for arm in ("default", "diverse"):
            t = row[arm + "_s"]
            if row["prepared"] == "1":
                if (
                    not np.isfinite(float(t))
                    or float(t) <= 0
                    or not row[arm + "_checks"]
                ):
                    raise ValueError("Missing prediction")
            elif t or row[arm + "_checks"] or row[arm + "_rmsd"]:
                raise ValueError("Unexpected prediction")
    for panel in ("cross", "self"):
        keys = sorted(k for k in paired if release[k]["panel"] == panel)
        clusters = [release[k]["dependency_cluster"] for k in keys]
        print(panel, len(keys), len(set(clusters)), "clusters")
        values = {}
        for arm in ("default", "diverse"):
            x = np.array([fixed(paired[k], arm) for k in keys])
            seconds = [
                float(paired[k][arm + "_s"])
                for k in keys
                if paired[k]["prepared"] == "1"
            ]
            print(
                arm,
                x.sum(0),
                "median, total seconds",
                round(float(np.median(seconds)), 3),
                round(sum(seconds), 2),
            )
            values[arm] = x
            print(arm, Counter(classify(paired[k], arm) for k in keys))
            misses = [
                paired[k] for k in keys if classify(paired[k], arm) == "placement"
            ]
            print(
                "placement misses with shape <1 A",
                sum(min(map(float, r[arm + "_shape"].split())) < 1 for r in misses),
            )
        for field in ("standard", "symmetry"):
            merged = np.array([consensus(paired[k], field) for k in keys])
            print(
                field,
                "first, nine, union",
                merged.sum(0),
                "first vs default",
                compare(merged[:, 0], values["default"][:, 1], clusters),
            )
        cpu = np.array(
            [
                [
                    int(release[k]["cold_adjusted_" + field])
                    for field in ("geom_first", "joint_first", "joint_nine")
                ]
                for k in keys
            ]
        )
        print("CPU precision", cpu.sum(0))
        for i, title in enumerate(("geometry", "joint", "nine")):
            a, b = values["diverse"][:, i], values["default"][:, i]
            print(title, "diverse vs default", compare(a, b, clusters))
            print(title, "default vs CPU", compare(b, cpu[:, i], clusters))
        ids = [
            i
            for i, k in enumerate(keys)
            if release[k]["frozen_primary_common_vina"] == "1"
        ]
        if ids:
            vina = np.array([int(release[keys[i]]["vina_joint_first"]) for i in ids])
            a = values["default"][ids, 1]
            print(
                "default vs Vina",
                len(ids),
                a.sum(),
                vina.sum(),
                compare(a, vina, [clusters[i] for i in ids]),
            )


if __name__ == "__main__":
    main()
