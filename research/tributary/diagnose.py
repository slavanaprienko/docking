"""Group-weighted and paired training diagnostics. No validation inputs."""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np

from .kit import Training, digest, load
from .sample import read_jobs, validate_store


def paired(ids, groups, baseline, candidate):
    diffs = defaultdict(list)
    gain = loss = 0
    for i in ids:
        d = int(candidate[i]) - int(baseline[i])
        diffs[groups[i]].append(d)
        gain += d > 0
        loss += d < 0
    delta = np.array([np.mean(diffs[g]) for g in sorted(diffs)])
    rng = np.random.default_rng(17)
    interval = np.quantile(
        rng.choice(delta, size=(10000, len(delta))).mean(axis=1), [0.025, 0.975]
    )
    return dict(
        gains=gain,
        losses=loss,
        group_difference=float(delta.mean()),
        interval=interval.tolist(),
        groups_up=int((delta > 0).sum()),
        groups_down=int((delta < 0).sum()),
    )


def main(kit, samples, selection, method):
    with Training(kit) as data:
        meta, headers = validate_store(samples, data)
        labels = samples.with_name(samples.name + "-labels")
        pred = load(selection / "selection.json")
        info = load(selection / "manifest.json")
        target = read_jobs(labels)
        if (
            info["pool"] != digest(meta)
            or digest(pred) != info["selection"]
            or digest(target) != load(labels / "manifest.json")["jobs_sha256"]
            or load(labels / "manifest.json")["pool"] != digest(meta)
        ):
            raise ValueError("Unmatched pool")
        torsions = {r["id"]: r["bonds"] for r in headers}
        groups = {i: r["group"] for i, r in data.data.rows.items()}
        y = {r["id"]: r["rmsd"] for r in target}
        base = {i: y[i][0] <= 2 for i in data.ids}
        selected = {i: y[i][pred[method][i]] <= 2 for i in data.ids}
        pool = {i: min(y[i]) <= 2 for i in data.ids}
        for task in ("cross", "redock"):
            ids = [i for i in data.ids if data.data.rows[i]["task"] == task]
            print(task, paired(ids, groups, base, selected))
            for lo, hi in [(0, 2), (3, 5), (6, 8), (9, 12), (13, 100)]:
                sub = [i for i in ids if lo <= torsions[i] <= hi]
                print(
                    (lo, hi),
                    len(sub),
                    [sum(b[i] for i in sub) for b in (base, selected, pool)],
                )
            for j, (_, check) in enumerate(data.folds, 1):
                sub = sorted(set(ids).intersection(check))
                print(
                    "fold",
                    j,
                    len(sub),
                    [
                        round(np.mean([b[i] for i in sub]), 4)
                        for b in (base, selected, pool)
                    ],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "selection"):
        p.add_argument(field, type=Path)
    p.add_argument("method")
    main(**vars(p.parse_args()))
