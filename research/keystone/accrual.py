"""Measure geometric coverage at equal search budget. Only for training diagnostics."""

import argparse
from pathlib import Path
import numpy as np

from research.quartz import ledger
from research.rapids import current
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.audit import roster

POOLS = ("first", "reach", "pike", "folio")
COMBINED = {
    "first": (0,),
    "reach": (1,),
    "pike": (2,),
    "folio": (3,),
    "jade": (0, 1),
    "pike-long": (1, 2),
    "folio-long": (1, 3),
    "pike-plus": (0, 1, 2),
    "folio-plus": (0, 1, 3),
    "all": (0, 1, 2, 3),
}


def run(kit, root, out):
    with Training(kit) as t:
        refs = {}
        minima = []
        controls = {}
        for name in POOLS:
            m = load(root / name / "manifest.json")
            rows = roster(t, root / name, m)
            if m["data"] != t.provenance() or m["fitted"]:
                raise ValueError("Fitted or mismatched input")
            labels, proof = current.registered(t, root / name)
            if not all(
                r["poses"] == len(labels[r["id"]])
                and np.isfinite(labels[r["id"]]).all()
                for r in rows
            ):
                raise ValueError("Missing labels")
            minima.append([min(labels[i]) for i in t.ids])
            refs[name] = dict(
                source=digest(m), screen=proof, poses=sum(r["poses"] for r in rows)
            )
            controls[name] = m
        if (
            controls["pike"]["settings"] != controls["folio"]["settings"]
            or controls["folio"]["control"] != refs["pike"]["source"]
        ):
            raise ValueError("Unmatched conformer searches")
        matrix = np.array(minima)
        data = {}
        for radius in (1, 2):
            seen = {
                k: dict(
                    zip(
                        t.ids,
                        (matrix[list(idx)].min(axis=0) <= radius).tolist(),
                        strict=True,
                    )
                )
                for k, idx in COMBINED.items()
            }
            table = {}
            for k, hits in seen.items():
                v = ledger.by_task(t, seen["jade"], hits)
                if k in {"folio", "folio-long", "folio-plus"}:
                    same = ledger.by_task(t, seen[k.replace("folio", "pike")], hits)
                    for task in v:
                        v[task]["versus_seed"] = same[task]["versus_jade"]
                table[k] = v
                c = v["cross"]
                print(radius, k, c["hits"], f"{c['group']:.2%}", flush=True)
            data[str(radius)] = table
        write(
            out,
            dict(
                input=refs,
                data=t.provenance(),
                source=sha(__file__),
                metric="raw pool geometric upper bound",
                scores=data,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
