"""Verify the secondary ablations and summarize effects on pose selection."""

import argparse
import csv
from pathlib import Path

from .audit import Audit, FLINT, TASKS, require
from .diagnose import paired
from .kit import Training, digest, load, sha, write


def main(kit, original, secondary, dest):
    with Training(kit) as t:
        a = Audit(t, original, "first")
        b = Audit(t, secondary, "first")
        for term in ("coordinates", "measurements", "targets"):
            require(a.sampling[term] == b.sampling[term], f"repeated search {term}")
        a.selections("linear", "linear")
        b.selections("mechanisms", "mechanisms")
        p = secondary / "mechanisms"
        metadata = load(p / "manifest.json")
        for i, fold in enumerate(metadata["folds"], 1):
            path = p / f"fold{i}.json"
            require(fold["model"] == sha(path), "modified ablation coefficients")
            fit = load(path)
            ref = load(original / "canopy" / f"fold{i}.json")
            require(
                fit["fit_ids"] == ref["fit_ids"]
                and fit["check_ids"] == ref["check_ids"],
                "diagnostic fold membership",
            )
        outputs = load(p / "selection.json")
        require(
            outputs["full"] == a.picks["flint"],
            "difference in full score across builds",
        )
        metrics = b.trials["mechanisms"]
        require(
            metrics["full"] == a.trials["linear"][FLINT],
            "difference in full score counts",
        )
        records = []
        groups = {i: r["group"] for i, r in t.data.rows.items()}
        for task in TASKS:
            ids = [i for i in t.ids if t.data.rows[i]["task"] == task]
            hits = {
                k: {i: b.dist[i][idx[i]] <= 2 for i in ids}
                for k, idx in outputs.items()
            }
            for name, m in metrics.items():
                v = m[task]
                if name == "full":
                    delta = dict(gains=0, losses=0, group_difference=0, interval=(0, 0))
                else:
                    delta = paired(ids, groups, hits[name], hits["full"])
                    require(
                        delta == metadata["differences"][task][name], "paired changes"
                    )
                records.append(
                    [
                        task,
                        name,
                        metadata["subsets"].get(name, 628),
                        v["n"],
                        v["groups"],
                        v["2"]["hits"],
                        v["2"]["group"],
                        v["1"]["hits"],
                        delta["gains"],
                        delta["losses"],
                        delta["group_difference"],
                        *delta["interval"],
                    ]
                )
        dest.mkdir(parents=True, exist_ok=False)
        with (dest / "effects.csv").open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "task",
                    "method",
                    "parameters",
                    "cases",
                    "groups",
                    "hits_2A",
                    "group_2A",
                    "hits_1A",
                    "full_wins",
                    "full_losses",
                    "full_minus_method",
                    "low",
                    "high",
                ]
            )
            writer.writerows(records)
        write(
            dest / "effects.json",
            dict(
                original=digest(a.meta),
                repeated=digest(b.meta),
                full_matches=len(t.ids),
                manifest=digest(metadata),
                models=metadata["folds"],
                selection=metadata["selection"],
                source=metadata["source"],
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "original", "secondary", "dest"):
        p.add_argument(key, type=Path)
    main(**vars(p.parse_args()))
