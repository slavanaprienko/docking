"""Audit full-pool scoring, pose identity and paired changes on the pilot."""

import numpy as np

from .check_extension import select as extension_roster
from .check_panel import HERE, difference, fixed, read


def audit(row, arms):
    seen = {}
    for arm in arms:
        ids = list(map(int, row[arm + "_ids"].split()))
        rmsds = list(map(float, row[arm + "_rmsd"].split()))
        flags = row[arm + "_checks"]
        if (
            len(ids) != len(rmsds)
            or len(set(ids)) != len(ids)
            or any(i < 0 or i >= 256 for i in ids)
        ):
            raise ValueError("Invalid trajectory IDs")
        for i, rms, flag in zip(ids, rmsds, flags, strict=True):
            if i in seen:
                other, check = seen[i]
                if rms != other or (flag != check and "x" not in (flag, check)):
                    raise ValueError("Shared pose disagreement")
            seen[i] = (rms, flag)


def check():
    arms = ("direct", "voted", "energy")
    rows = read(HERE / "vote_extension.csv", "case")
    release = extension_roster()
    earlier = read(HERE / "extension_paired.csv", "case")
    if set(rows) != set(release):
        raise ValueError("Wrong panel")
    for k, row in rows.items():
        if row["prepared"] != earlier[k]["prepared"]:
            raise ValueError("Inconsistent preparation")
        audit(row, arms)
    for panel in ("cross", "self"):
        keys = sorted(k for k in rows if release[k]["panel"] == panel)
        groups = [release[k]["dependency_cluster"] for k in keys]
        values = {arm: np.array([fixed(rows[k], arm) for k in keys]) for arm in arms}
        values["precision"] = np.array(
            [
                [
                    int(release[k]["cold_adjusted_" + a])
                    for a in ("geom_first", "joint_first", "joint_nine")
                ]
                for k in keys
            ]
        )
        print(panel, len(keys), len(set(groups)), "clusters")
        for name, x in values.items():
            print(name, x.sum(0))
        for test, control in (
            ("voted", "direct"),
            ("voted", "energy"),
            ("direct", "energy"),
            ("voted", "precision"),
        ):
            for i in (1, 2):
                a, b = values[test][:, i], values[control][:, i]
                print(
                    test,
                    control,
                    ("first" if i == 1 else "nine"),
                    int((a > b).sum()),
                    int((a < b).sum()),
                    round(100 * float((a - b).mean()), 1),
                    difference(a, b, groups),
                )

        a = values["voted"][:, 1]
        print(
            "joint CPU or GPU nine",
            np.maximum(values["voted"][:, 2], values["precision"][:, 2]).sum(),
        )
        for label, m in [("first", 1), ("nine", 2)]:
            delta = values["voted"][:, m] - values["energy"][:, m]
            ix = np.array(groups)
            print(
                label,
                "equal-cluster pp",
                round(
                    100
                    * float(
                        np.mean([delta[ix == g].mean() for g in sorted(set(groups))])
                    ),
                    1,
                ),
            )
        paired = np.array(
            [release[k]["frozen_primary_common_vina"] == "1" for k in keys]
        )
        if paired.any():
            matched = [k for k, ok in zip(keys, paired) if ok]
            vina = np.array([int(release[k]["vina_joint_first"]) for k in matched])
            print(
                "matched Vina",
                len(matched),
                a[paired].sum(),
                vina.sum(),
                difference(a[paired], vina, np.asarray(groups)[paired]),
            )
        aligned = read(HERE / "extension_aligned.csv", "case")
        available = [k for k in keys if k in aligned]
        print("aligned cases", len(available))
        v = np.array([int(rows[k]["aligned_joint"]) for k in available])
        for key in available:
            r = rows[key]
            if not 0 <= int(r["aligned_joint"]) <= int(r["aligned_geometry"]) <= 1 or r[
                "aligned_status"
            ] not in ("ok", "preparation_failed"):
                raise ValueError(key)
        for arm in (
            "cold_adjusted",
            "published_gnina_relaxation",
            "published_surfdock_relaxation",
            "published_alphafold3_relaxation",
        ):
            x = np.array([int(aligned[k][arm + "_joint"]) for k in available])
            print(
                arm,
                v.sum(),
                x.sum(),
                difference(v, x, [release[k]["dependency_cluster"] for k in available]),
            )


if __name__ == "__main__":
    check()
