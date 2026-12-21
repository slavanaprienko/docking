"""Cross-check first-pose identity, aligned comparisons and fixed-frame misses."""

import numpy as np
from .check_panel import HERE, read, difference
from .check_extension import select
from .check_duet import evaluate


def main():
    plan = select()
    orders = read(HERE / "duet.csv", "case")
    gpu = read(HERE / "vote_extension.csv", "case")
    archived = read(HERE / "extension_aligned.csv", "case")
    measured = read(HERE / "duet_aligned.csv", "case")
    if (
        not plan.keys()
        == orders.keys()
        == gpu.keys()
        == archived.keys()
        == measured.keys()
    ):
        raise ValueError("Case mismatch")
    for k, r in measured.items():
        slot = orders[k]["mixed"].split()[:1]
        if (
            slot != r["selected"].split()
            or r["status"] != ("ok" if slot else "preparation_failed")
            or not 0 <= int(r["joint"]) <= int(r["geometry"]) <= int(bool(slot))
        ):
            raise ValueError(k)
        if slot and slot[0] in ("0", "9"):
            for metric in ("geometry", "joint"):
                gold = (
                    archived[k]["cold_adjusted_" + metric]
                    if slot[0] == "0"
                    else gpu[k]["aligned_" + metric]
                )
                if gold != r[metric]:
                    raise ValueError("Replay mismatch " + k)
    for panel in ("cross", "self"):
        keys = [k for k, r in plan.items() if r["panel"] == panel]
        groups = [plan[k]["dependency_cluster"] for k in keys]
        fixed = np.stack([evaluate(plan[k], gpu[k], orders[k]) for k in keys])
        for a, b in ((1, 1), (1, 0), (0, 1), (0, 0)):
            rows = (fixed[:, 0, 1] == a) & (fixed[:, 1, 1] == b)
            print(panel, a, b, rows.sum(), fixed[rows, 3].sum(0))
        joint = np.array([int(measured[k]["joint"]) for k in keys])
        print(
            panel,
            "aligned",
            len(keys),
            sum(int(measured[k]["geometry"]) for k in keys),
            joint.sum(),
        )
        for arm in (
            "cold_adjusted",
            "published_gnina_relaxation",
            "published_surfdock_relaxation",
            "published_alphafold3_relaxation",
        ):
            y = np.array([int(archived[k][arm + "_joint"]) for k in keys])
            print(arm, y.sum(), difference(joint, y, groups))


if __name__ == "__main__":
    main()
