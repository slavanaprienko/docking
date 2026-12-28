"""Score changed Fanfare orientations while the Motif assessment runs.

Prove identical scorer input for each reused score. Score every other pose
with the same evaluator, including predicted misses. These comparisons use
only exact repeats from the same case. No distance shortcut is used.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
import argparse
import multiprocessing
import numpy as np

from research.rapids import delta, physical
from research.tributary.kit import Training, digest, load, write, sha
from . import splice


PARENTS = ("surface-three", "surface-all", "cover-all")


def routing(coords, original, keys):
    """Return a score route and the set of distinct coordinates still to judge."""
    if (
        len(coords) != len(keys)
        or len(set(keys)) != len(keys)
        or set(keys) & set(original)
        or not all(np.isfinite(x).all() for x in coords)
    ):
        raise ValueError("Invalid variant names or positions")
    seen = dict(original)
    routes = {}
    todo = []
    for j, (name, point) in enumerate(zip(keys, coords, strict=True)):
        match = next((tag for tag, x in seen.items() if np.array_equal(x, point)), None)
        if match is None:
            todo.append((name, j))
            seen[name] = point
            match = name
        routes[name] = match
    return routes, todo


def schedule(t, root):
    m, rows = delta.records(t, root / "fanfare")
    b, parent = delta.records(t, root / "motif")
    assigned = {i: k for k, (_, v) in enumerate(t.folds, 1) for i in v}
    if m["control"] != digest(b):
        raise ValueError("Different inputs")
    tags = [n for n in m["names"] if any(n.startswith(k + "-") for k in PARENTS)]
    if not tags or len(tags) != len(set(tags)):
        raise ValueError("Unknown selector")
    pos = [m["names"].index(n) for n in tags]
    work = []
    routes = []
    roundtrips = 0
    for row, old in zip(rows, parent, strict=True):
        i = row["id"]
        if (
            old["id"] != i
            or row["fold"] != assigned[i]
            or old["fold"] != assigned[i]
            or row["poses"] != len(m["names"])
            or old["poses"] != len(b["names"])
        ):
            raise ValueError("Case missing or changed")
        x = delta.read(root / "fanfare", row)
        prior = delta.read(root / "motif", old)
        known = {n: prior[b["names"].index(n)] for n in PARENTS}
        mol = None
        for n, point in known.items():
            current = x[m["names"].index(n)]
            if not np.array_equal(point, current):
                if mol is None:
                    mol, _ = t.targets.molecule(t.data.read(i, "query.sdf"))
                if not np.allclose(
                    point, current, rtol=0, atol=1.0e-10
                ) or physical.as_sdf(mol, point) != physical.as_sdf(mol, current):
                    raise ValueError("Changed evaluator input")
                known[n] = current
                roundtrips += 1
        route, todo = routing(x[pos], known, tags)
        routes.append(dict(id=i, table=route))
        if todo:
            work.append((t.path, root / "fanfare", row, [(k, pos[j]) for k, j in todo]))
    return (
        tags,
        routes,
        work,
        dict(
            data=t.provenance(),
            source=sha(__file__),
            judge=sha(physical.__file__),
            worker=sha(splice.__file__),
            identical_sdf=roundtrips,
            input=digest(m),
            control=digest(b),
        ),
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        names, tables, jobs, proof = schedule(t, root)
        count = sum(len(job[3]) for job in jobs)
        print(
            "Variants",
            len(names),
            "cases",
            len(jobs),
            "additional assessments",
            count,
            flush=True,
        )
        values = []
        start = monotonic()
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for n, row in enumerate(pool.map(splice.evaluate, jobs), 1):
                values.append(row)
                if n % 100 == 0:
                    print(n, len(jobs), round(monotonic() - start, 1), flush=True)
        data = dict(scores=values, routes=tables)
        write(out.with_suffix(".private.json"), data)
        write(out, dict(**proof, results=digest(data), methods=names, checks=count))
        print("Finished all changed predictions", flush=True)


def checked(t, root):
    from research.rapids import compare

    cert = load(root / "reprise.json")
    extra = load(root / "reprise.private.json")
    b, _ = delta.records(t, root / "motif")
    m, _ = delta.records(t, root / "fanfare")
    base, header = compare.checked(t, root / "motif-pb", root / "motif")
    if (
        cert["worker"] != sha(splice.__file__)
        or cert["source"] != sha(__file__)
        or cert["judge"] != sha(physical.__file__)
        or header["source"] != cert["judge"]
        or cert["data"] != t.provenance()
        or cert["control"] != digest(b)
        or cert["input"] != digest(m)
        or cert["results"] != digest(extra)
        or m["control"] != cert["control"]
        or not set(PARENTS) <= set(header["metrics"])
        or cert["checks"] != sum(len(v["evaluations"]) for v in extra["scores"])
    ):
        raise ValueError("Wrong evaluation lineage")
    methods = cert["methods"]
    bycase = {v["id"]: v["evaluations"] for v in extra["scores"]}
    if len(bycase) != len(extra["scores"]) or set(methods) != {
        n for n in m["names"] if any(n.startswith(k + "-") for k in PARENTS)
    }:
        raise ValueError("Wrong prediction names")
    rows = []
    for i, r, old in zip(t.ids, extra["routes"], base, strict=True):
        routes = r["table"]
        parent = {k: old["evaluations"][k] for k in PARENTS}
        changed = bycase.pop(i, {})
        if (
            r["id"] != i
            or old["id"] != i
            or set(methods) != set(routes)
            or set(routes.values()) - set(PARENTS) != set(changed)
            or any(k != routes[k] for k in changed)
        ):
            raise ValueError("Different predictions")
        values = {**parent, **changed}
        rows.append(dict(id=i, evaluations={k: values[routes[k]] for k in methods}))
    if bycase:
        raise ValueError("Unknown assessments")
    scores = {
        k: {task: physical.summarize(t, rows, k, task) for task in ("cross", "redock")}
        for k in methods
    }
    return rows, dict(
        source=sha(__file__),
        base=digest(header),
        certificate=digest(cert),
        metrics=scores,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
