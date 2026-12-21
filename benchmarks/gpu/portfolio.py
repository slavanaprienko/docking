"""Replay saved H100 shortlists and join case-level physical audits."""

import csv
import json
import sys
from pathlib import Path
import numpy as np
from fixed_dock.gpu.portfolio import merge


def replay(plan, original, repaired):
    for key, spec in sorted(plan.items()):
        result = dict(case=key)
        for name in ("broad", "grid", "alternate", "coverage"):
            for size in (1, 3, 9):
                result[f"{name}{size}"] = 0
        result["union"] = 0
        if spec:
            arms = ("broad", "grid")
            with np.load(original / "predictions" / (key + ".npz")) as z:
                xyz = np.zeros((int(z["n_poses"]), len(z["names"]), 3))
                a, b = [z[arm + "_indices"] for arm in arms]
                for arm, ix in zip(arms, (a, b)):
                    xyz[ix] = z[arm]
                for arm, ix in zip(arms, (a, b)):
                    np.testing.assert_array_equal(xyz[ix], z[arm])
            alt = merge(xyz, a, b, coverage=False)
            greedy = merge(xyz, a, b)
            audit = json.loads((repaired / "audits" / (key + ".json")).read_text())
            hits = {}
            with np.load(repaired / "predictions" / (key + ".npz")) as z:
                for arm, ix in zip(arms, (a, b)):
                    np.testing.assert_array_equal(ix, z[arm + "_indices"])
                    for i, (rms, valid, _) in zip(ix, audit[arm], strict=True):
                        if rms < 2 and valid is None:
                            raise ValueError("Missing physical audit")
                        hit = int(rms < 2 and valid)
                        if hits.setdefault(i, hit) != hit:
                            raise ValueError("Duplicate pose mismatch")
            for name, order in zip(
                ("broad", "grid", "alternate", "coverage"), (a, b, alt, greedy)
            ):
                for size in (1, 3, 9):
                    result[f"{name}{size}"] = max(hits[i] for i in order[:size])
            result["union"] = max(hits.values())
        yield result


if __name__ == "__main__":
    orig, post = map(Path, sys.argv[1:])
    rows = list(
        replay(json.loads((orig / "inputs/cases.json").read_text()), orig, post)
    )
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
