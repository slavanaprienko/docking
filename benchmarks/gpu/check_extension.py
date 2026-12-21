"""Paired analysis of the frozen extension, including group sensitivity."""

from hashlib import sha256
import json
import numpy as np
from .check_panel import HERE, read, roster, difference, fixed


def select():
    release = read(HERE.parent / "results/precision09/paired_cases.csv", "id")
    excluded = read(HERE / "extension_overlap.csv", "case")
    if set(excluded) != set(release) - roster(release):
        raise ValueError("Invalid source roster")
    eligible = []
    for key, row in excluded.items():
        flags = [v for k, v in row.items() if k != "case"]
        if len(flags) != 8 or not set(flags) <= {"0", "1"}:
            raise ValueError("Invalid overlap flags")
        if "1" not in flags:
            eligible.append(key)
    digest = sha256(json.dumps(sorted(eligible)).encode()).hexdigest()
    if digest != "c9129d1a41c0975007ee8ffb4ef24a41b2f6725dcd0a90442cb6239c50994b53":
        raise ValueError("Extension roster mismatch")
    return {k: release[k] for k in sorted(eligible)}


def compare(a, b, groups):
    delta = np.asarray(a, int) - np.asarray(b, int)
    keys, g = np.unique(groups, return_inverse=True)
    n = np.bincount(g)
    counts = np.bincount(g, weights=delta)
    drop = 100 * (delta.sum() - counts) / (len(delta) - n)
    return dict(
        hits=int(sum(a)),
        other=int(sum(b)),
        wins=int(sum(delta > 0)),
        losses=int(sum(delta < 0)),
        points=round(100 * delta.mean(), 1),
        interval=difference(a, b, groups),
        equal_groups=round(100 * (counts / n).mean(), 1),
        drop_one=[round(float(drop.min()), 1), round(float(drop.max()), 1)],
    )


def main():
    release = select()
    paired = read(HERE / "extension_paired.csv", "case")
    aligned = read(HERE / "extension_aligned.csv", "case")
    if release.keys() != paired.keys() or paired.keys() != aligned.keys():
        raise ValueError("Missing case")
    for key, row in release.items():
        for t in [paired[key], aligned[key]]:
            if (
                t["cluster"] != row["dependency_cluster"]
                or t["panel"] != row["panel"]
                or t["prepared"] != paired[key]["prepared"]
            ):
                raise ValueError("Metadata mismatch")
        for arm in ("cold", "assisted"):
            a = aligned[key]
            if a[arm + "_status"] != (
                "ok" if a["prepared"] == "1" else "preparation_failed"
            ):
                raise ValueError(key)
        for k, v in aligned[key].items():
            if (
                k.endswith("_joint")
                and not 0 <= int(v) <= int(aligned[key][k[:-6] + "_geometry"]) <= 1
            ):
                raise ValueError("Invalid aligned hit")
    for panel in ["cross", "self"]:
        ids = [k for k, r in release.items() if r["panel"] == panel]
        groups = [release[k]["dependency_cluster"] for k in ids]
        print(
            panel,
            len(ids),
            len(set(groups)),
            sum(int(paired[k]["prepared"]) for k in ids),
        )
        for arm in ["cold", "assisted"]:
            first = [int(aligned[k][arm + "_joint"]) for k in ids]
            for name in [
                arm + "_adjusted",
                "published_gnina_relaxation",
                "published_surfdock_relaxation",
                "published_alphafold3_relaxation",
            ]:
                print(
                    "aligned",
                    arm,
                    name,
                    compare(
                        first, [int(aligned[k][name + "_joint"]) for k in ids], groups
                    ),
                )
            for index, rank in [(1, "first"), (2, "nine")]:
                hits = [fixed(paired[k], arm)[index] for k in ids]
                old = [
                    int(release[k][arm + "_adjusted_joint_" + rank] or 0) for k in ids
                ]
                print("fixed", arm, rank, compare(hits, old, groups))


if __name__ == "__main__":
    main()
