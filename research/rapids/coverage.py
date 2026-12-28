"""Separate the quality of a search from the ability to choose its first pose."""

import argparse
from pathlib import Path
import statistics

import numpy as np

from research.tributary.audit import require, TASKS
from research.tributary.kit import Training, digest, write, sha
from research.tributary.sample import validate_store
from research.tributary.labels import summary
from research.tributary.diagnose import paired
from . import current


def run(kit, root, specs, out):
    with Training(kit) as t:
        groups = {i: row["group"] for i, row in t.data.rows.items()}
        by_task = {s: [i for i in t.ids if t.data.rows[i]["task"] == s] for s in TASKS}
        modes = {}
        evidence = {}
        totals = {}
        for name in sorted({s for p in specs for s in p.split("+")}):
            meta, rows = validate_store(root / name, t)
            require(not meta["fitted"], "fitted sampler")
            labels, proof = current.registered(t, root / name)
            require(
                all(len(labels[h["id"]]) == h["poses"] for h in rows),
                "different pool size",
            )
            evidence[name] = dict(
                search=digest(meta),
                labels=proof,
                settings=meta["settings"],
                candidates=sum(h["poses"] for h in rows),
                starts=sum(h["starts"] for h in rows),
                workers=meta["workers"],
            )
            modes[name] = {i: min(labels[i]) for i in t.ids}
            timings = {h["id"]: h for h in rows}
            evidence[name]["time"] = {
                task: {
                    stage: statistics.mean(timings[i][stage] for i in ids)
                    for stage in ("prepare_seconds", "search_seconds")
                }
                for task, ids in by_task.items()
            }
        ref = {i: modes["first"][i] <= 2.0 for i in t.ids}
        for tag in specs:
            searches = tag.split("+")
            require(len(set(searches)) == len(searches), "duplicate source")
            nearest = {i: min(modes[s][i] for s in searches) for i in t.ids}
            hits = {i: d <= 2.0 for i, d in nearest.items()}
            m = summary(t, t.ids, np.array(list(nearest.values())))
            changes = {s: paired(ids, groups, ref, hits) for s, ids in by_task.items()}
            totals[tag] = dict(geometry=m, compared_to_first=changes)
            print(
                tag,
                [
                    (round(x["2"]["group"], 4), x["2"]["hits"], x["1"]["hits"])
                    for x in m.values()
                ],
            )
        write(
            out,
            dict(
                training=t.provenance(),
                inputs=evidence,
                measurements=totals,
                source=sha(__file__),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("specs", nargs="+")
    run(**vars(p.parse_args()))
