"""Measure how much geometric headroom remains in an unranked pose pool.

Distances from the joint evaluator are computed on the same graph and rounded
coordinates. The proximity screen alone cannot establish physical validity.
"""

import argparse
from pathlib import Path
import numpy as np

from docking.keystone import canopy, studio
from research.rapids import channel, delta
from research.tributary.kit import Training, digest, sha, write
from research.tributary.training import checked_table
from research.quartz import ledger
from . import crown, motif


def arm(t, root, key, config):
    folder = root / key
    m, rows = delta.records(t, folder)
    h, dist = checked_table(folder / "channel", t, m, rows)
    if (
        m["branches"] != list(config)
        or digest(m["settings"]) != digest(config)
        or m["fitted"]
        or h["source"] != sha(channel.__file__)
        or h["key"] != "xyz"
    ):
        raise ValueError("Wrong distance source")
    matrix = []
    for row, d in zip(rows, dist, strict=True):
        counts = [row["counts"][k] for k in config] if key == "atlas" else row["counts"]
        r = np.asarray(d["rmsd"])
        if (
            not np.isfinite(r).all()
            or (r < 0).any()
            or len(r) != sum(counts)
            or len(r) != row["poses"]
            or len(counts) != len(config)
            or min(counts) < 1
        ):
            raise ValueError("Unmatched distances")
        matrix.append(np.minimum.reduceat(r, np.cumsum([0] + counts[:-1])))
    return dict(zip(config, np.array(matrix).T, strict=True)), dict(
        input=digest(m), labels=digest(h), poses=sum(r["poses"] for r in rows)
    )


def run(kit, root, out):
    with Training(kit) as t:
        x, orig = arm(t, root, "atlas", studio.CONFIG)
        z, deep = arm(t, root, "canopy", canopy.CONFIG)
        if set(x) & set(z):
            raise ValueError("Repeated search")
        x.update(z)
        combinations = dict(
            studio=tuple(studio.CONFIG),
            additional=tuple(canopy.CONFIG),
            jade=("first", "reach"),
            all=tuple(x),
            **{"motif-" + k: v for k, v in motif.PANELS.items()},
            **{"crown-" + k: v for k, v in crown.GROUPS.items()},
        )
        data = {}
        for k, v in combinations.items():
            r = np.min([x[j] for j in v], axis=0)
            data[k] = dict(
                arms=list(v),
                attempts=sum(
                    {**studio.CONFIG, **canopy.CONFIG}[j][1]["breadth"]
                    * (2 + {**studio.CONFIG, **canopy.CONFIG}[j][1]["rounds"])
                    for j in v
                ),
            )
            for cut in (1, 2):

                def found(y):
                    return dict(zip(t.ids, (y <= cut).tolist(), strict=True))

                data[k][str(cut)] = ledger.by_task(
                    t, found(np.minimum(x["first"], x["reach"])), found(r)
                )
            if k in (
                "studio",
                "additional",
                "all",
                "jade",
                "motif-plus-folio",
                "crown-long",
                "crown-four",
                "crown-six",
            ):
                print(
                    k,
                    data[k]["attempts"],
                    *(data[k][str(c)]["cross"]["hits"] for c in (1, 2)),
                )
        write(
            out,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                atlas=orig,
                canopy=deep,
                metric="minimum unrefined geometry",
                choices=data,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
