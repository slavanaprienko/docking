"""Score every potentially correct extra orientation from Dovetail.

This is an evaluation program. It reads only the outer, out-of-fold lists.
It verifies any existing physical result before reusing it. The near-miss
buffer follows the earlier Quartz diagnostic. Release candidates always
require a separate complete first-pose evaluation.
"""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from time import monotonic
import numpy as np

from research.tributary.kit import Training, load, write, sha, digest
from research.rapids import physical, delta, channel
from . import splice


def plan(t, root):
    meta, rows = delta.records(t, root / "tandem")
    h, values = delta.records(t, root / "tandem/channel")
    m, selected = delta.records(t, root / "braid")
    cert = load(root / "splice.json")
    prev = load(root / "splice.private.json")
    cached = {v["id"]: v["evaluations"] for v in prev}
    if (
        m["inputs"]["poses"] != digest(meta)
        or m["inputs"]["distances"] != digest(h)
        or h["pool"] != digest(meta)
        or h["source"] != sha(channel.__file__)
        or h["key"] != "xyz"
        or cert["data"] != t.provenance()
        or cert["input"] != digest(m)
        or cert["judge"] != sha(physical.__file__)
        or cert["source"] != sha(splice.__file__)
        or cert["scores"] != digest(prev)
        or len(prev) != len(cached)
    ):
        raise ValueError("Different assessment lineage")
    jobs = []
    assignments = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
    matches = 0
    for r, d, chosen in zip(rows, values, selected, strict=True):
        i = r["id"]
        if (
            r["fold"] != assignments[i]
            or d["pool_sha256"] != r["sha256"]
            or r["fold"] != chosen["fold"]
        ):
            raise ValueError("Different case or fold")
        xyz = delta.read(root / "tandem", r)
        with np.load(root / "tandem" / (i + ".npz"), allow_pickle=False) as buf:
            use = np.flatnonzero(buf["outer"] == r["fold"])
        if not 1 <= len(use) <= 9 or not np.array_equal(
            xyz[use[chosen["choices"]]], delta.read(root / "braid", chosen)
        ):
            raise ValueError("Selection mismatch")
        rmsd = np.asarray(d["rmsd"])[use]
        old = cached.get(i, {})
        if set(old) != {str(k) for k in chosen["choices"] if k != 0}:
            raise ValueError("Expected all changed orientations")
        todo = []
        for k in range(1, len(use)):
            if str(k) in old:
                if old[str(k)]["geometry"] != bool(rmsd[k] <= 2):
                    raise ValueError("Geometry mismatch")
                matches += 1
            elif rmsd[k] <= 2.001:
                todo.append((str(k), int(use[k])))
        if todo:
            jobs.append((t.path, root / "tandem", r, todo))
    return jobs, dict(
        data=t.provenance(),
        source=sha(__file__),
        input=digest(meta),
        targets=digest(h),
        judge=sha(physical.__file__),
        prior=digest(cert),
        reused=matches,
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        jobs, proof = plan(t, root)
        count = sum(len(job[3]) for job in jobs)
        print(
            "Cases", len(jobs), "checks", count, "reused", proof["reused"], flush=True
        )
        start = monotonic()
        values = []
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as ex:
            for n, r in enumerate(ex.map(splice.evaluate, jobs), 1):
                values.append(r)
                if n % 100 == 0:
                    print(n, len(jobs), round(monotonic() - start, 1), flush=True)
        write(out.with_suffix(".private.json"), values)
        write(out, dict(**proof, scores=digest(values), checks=count))
        print("All additional orientations assessed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
