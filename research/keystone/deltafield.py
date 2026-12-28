"""Cache receptor-side surface terms on all three independently generated pools."""

import argparse
from pathlib import Path

from research.tributary.kit import Training, load, write, sha, digest
from research.tributary.sample import read_jobs, run_jobs
from . import library, rhythm


def run(kit, root, out, workers):
    with Training(kit) as t:
        main = root / "rhythm"
        meta = load(main / "manifest.json")
        rows = read_jobs(main)
        if (
            meta["fitted"]
            or meta["data"] != t.provenance()
            or meta["code"] != rhythm.code()
            or [r["id"] for r in rows] != t.ids
            or digest(rows) != meta["jobs_sha256"]
        ):
            raise ValueError("Unverified three-search data")
        out.mkdir(exist_ok=False)
        jobs = run_jobs(
            [(kit, main, r, "lagoon", out) for r in rows], library.one, out, workers
        )
        names = library.source("lagoon")[0]._lagoon.names()
        if (
            [j["id"] for j in jobs] != t.ids
            or not all(j["terms"] == digest(names) for j in jobs)
            or len(names) != 150
        ):
            raise ValueError("Inconsistent receptor measurements")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                features=library.fingerprint("lagoon"),
                names=names,
                pool=digest(meta),
                jobs_sha256=digest(jobs),
            ),
        )
        print("Contact areas", sum(r["poses"] for r in jobs), "poses", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
