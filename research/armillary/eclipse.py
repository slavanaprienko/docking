"""Measure orientation coverage before movement using frozen proposal indices.

These are geometric diagnostics. The physically valid top-one comparison is
in verify.py. No geometry label is an input to make_choices.
"""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from types import SimpleNamespace
from docking.keystone import dovetail, truss
from docking.rapids import ford
from research.tributary.kit import Training, digest, write, sha, load
from . import equinox, capsule
from .samples import require


def make_choices(table, models):
    xyz = table["xyz"]
    c = table["counts"]
    system = SimpleNamespace(symmetry=table["symmetry"])
    design = table["x"].T.copy()
    require(sum(c) == len(xyz) == len(design), "Incomplete search")
    results = {}
    for name, w in models.items():
        scores = design @ truss.expand(w)
        modes = ford.Modes.select(system, xyz, scores)
        leaders = dovetail.regions(modes, 9)
        at = modes.indices[leaders]
        results["score." + name] = [int(modes.indices[0])]
        results["vote." + name] = [int(at[0])]
        if name in ("reach", "focus-hit-0.01", "six-hit-0.01"):
            for k in (3, 5, 9):
                results[f"orientations.{name}.{k}"] = at[:k].tolist()
            results["top48." + name] = modes.indices.tolist()
    return dict(picks=results, counts=c.tolist())


def one(job):
    folder, record, models = job
    return make_choices(capsule.get(folder, record), models)


def propose(kit, base, out, workers):
    with Training(kit) as t:
        _, rows, _, model, book = equinox.verified(t, base, base / "equinox.json")
        jobs = [(base / "orrery", r, model[(r["fold"],)][0]) for r in rows]
        with ProcessPoolExecutor(workers) as pool:
            choices = list(pool.map(one, jobs, chunksize=8))
        write(
            out,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                weights=book,
                choices=choices,
                sealed=digest(choices),
            ),
        )


def summarize(t, d):
    from . import verify
    from research.keystone import sheet

    d = {k: np.array(v) for k, v in d.items()}
    masks = sheet.masks(t)
    base = d["vote.reach"] <= 2
    return {k: verify.measure(masks, base, v <= 2.0, v <= 1.0) for k, v in d.items()}


def score(kit, base, predictions, out):
    with Training(kit) as t:
        _, _, labels, _, book = equinox.verified(t, base, base / "equinox.json")
        p = load(predictions)
        require(
            p["data"] == t.provenance()
            and p["sealed"] == digest(p["choices"])
            and p["weights"] == book
            and p["source"] == sha(__file__),
            "Choices not frozen",
        )
        from collections import defaultdict

        diagnostics = defaultdict(list)
        for row, item in zip(labels, p["choices"], strict=True):
            d = capsule.get(base / "quadrant", row)["d"]
            n = item["counts"]
            require(len(d) == sum(n), "Inconsistent search size")
            for name, ids in item["picks"].items():
                diagnostics[name].append(d[ids].min())
            for k, (a, b) in enumerate(
                zip([0, *np.cumsum(n)[:-1]], np.cumsum(n), strict=True), 1
            ):
                diagnostics[f"source.{k}"].append(d[a:b].min())
                diagnostics[f"pool.{k}"].append(d[:b].min())
        records = summarize(t, diagnostics)
        write(
            out,
            dict(
                source=sha(__file__),
                predictions=digest(p),
                geometry=records,
                poses=int(sum(sum(o["counts"]) for o in p["choices"])),
            ),
        )
        for name, row in records.items():
            a = row["cross"]
            print(
                name,
                a["hits"],
                a["within_1"],
                f"{a['group']:.2%}",
                row["redock"]["hits"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--predictions", type=Path)
    a = p.parse_args()
    if a.predictions:
        score(a.kit, a.base, a.predictions, a.out)
    else:
        propose(a.kit, a.base, a.out, a.workers)
