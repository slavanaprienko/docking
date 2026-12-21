"""Check shortlist membership and paired fixed-frame recoveries without inference."""

import numpy as np
from .check_panel import HERE, read, difference, fixed
from .check_extension import select


def evaluate(cpu, gpu, row):
    methods = ("plain", "mixed", "shared", "contacts")
    if gpu["prepared"] == "0":
        if any(row[m] for m in methods) or cpu["cold_adjusted_pb26_by_rank"]:
            raise ValueError("Unexpected poses")
        return np.zeros((6, 2), int)
    dist = np.array(
        (cpu["cold_adjusted_rmsd_A"] + " " + gpu["voted_rmsd"]).split(), float
    )
    flags = cpu["cold_adjusted_pb26_by_rank"] + gpu["voted_checks"]
    if len(flags) != 18 or dist.shape != (18,) or not np.isfinite(dist).all():
        raise ValueError("Inconsistent pose counts")
    hits = (dist < 2) & np.array([f == "1" for f in flags])
    selections = [np.arange(9), np.arange(9, 18)]
    for name in methods:
        ids = np.array(row[name].split(), int)
        if ids.shape != (9,) or len(set(ids)) != 9 or min(ids) < 0 or max(ids) > 17:
            raise ValueError("Invalid shortlist")
        selections.append(ids)
    if selections[3][0] != selections[5][0]:
        raise ValueError("Changed winner")
    counts = np.array([[hits[i[0]], hits[i].any()] for i in selections], int)
    if tuple(counts[1]) != fixed(gpu, "voted")[1:] or tuple(counts[0]) != tuple(
        int(cpu["cold_adjusted_joint_" + a]) for a in ("first", "nine")
    ):
        raise ValueError("Input replay mismatch")
    return counts


def main():
    plan = select()
    gpu = read(HERE / "vote_extension.csv", "case")
    orders = read(HERE / "duet.csv", "case")
    if plan.keys() != gpu.keys() or plan.keys() != orders.keys():
        raise ValueError("Case mismatch")
    for panel in ("cross", "self"):
        keys = [k for k in plan if plan[k]["panel"] == panel]
        groups = [plan[k]["dependency_cluster"] for k in keys]
        table = np.stack([evaluate(plan[k], gpu[k], orders[k]) for k in keys])
        print(panel, len(keys), "union", table[:, :2, 1].max(1).sum())
        for i, name in enumerate(
            ("cpu", "gpu", "plain", "mixed", "shared", "contacts")
        ):
            print(name, table[:, i].sum(0))
            if i >= 2:
                for j in (0, 1):
                    a, b = table[:, i, j], table[:, 0, j]
                    print(
                        "gained/lost",
                        (a > b).sum(),
                        (a < b).sum(),
                        difference(a, b, groups),
                    )


if __name__ == "__main__":
    main()
