"""Compare one alternate conformer to an equal-budget random-seed control."""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np

from docking.tributary import chemistry, observables
from docking.keystone import folio
from research.tributary import sample
from research.tributary.kit import Training, sha, write, digest

SETTINGS = dict(seed=239, breadth=128, rounds=4, limit=96, spacing=0.58)


def one(job):
    kit, out, features, key = job
    t0 = monotonic()
    s = chemistry.prepare(*sample.packet(kit).inputs(key))
    t1 = monotonic()
    alternate, info = folio.choose(s)
    t2 = monotonic()
    pocket = alternate.native()
    pool = pocket.search(**SETTINGS)
    t3 = monotonic()
    x, distance = observables.measure(pocket, pool)
    if not len(x) or not all(np.isfinite(v).all() for v in pool.values()):
        raise ValueError("Invalid generated poses")
    raw = sample.numeric_save(out / (key + ".npz"), **pool)
    fitted = sample.numeric_save(features / (key + ".npz"), x=x, distance=distance)
    return dict(
        id=key,
        sha256=raw,
        poses=len(x),
        starts=pool["attempts"],
        atoms=len(s.ligand),
        bonds=len(s.hinges),
        symmetry=len(s.symmetry),
        prepare_seconds=t1 - t0,
        search_seconds=t3 - t2,
        embed_seconds=t2 - t1,
        shape=info,
        measured=dict(id=key, sha256=fitted, pool_sha256=raw),
    )


def run(kit, root, workers):
    with Training(kit) as t:
        t.data.verify()
        control, _ = sample.validate_store(root / "pike", t)
        if control["settings"] != SETTINGS or control["fitted"]:
            raise ValueError("Wrong search control")
        out, features = root / "folio", root / "folio-x"
        out.mkdir(exist_ok=False)
        features.mkdir(exist_ok=False)
        rows = sample.run_jobs(
            [(kit, out, features, i) for i in t.ids], one, out, workers
        )
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Altered order")
        machine = sample.machine()
        meta = dict(
            data=t.provenance(),
            machine=machine,
            search_identity=sample.search_identity(),
            settings=SETTINGS,
            workers=workers,
            command_sha256=sha(__file__),
            cases=len(rows),
            fitted=False,
            conformer=sha(folio.__file__),
            control=digest(control),
            jobs_sha256=digest(rows),
        )
        write(out / "manifest.json", meta)
        evidence = [r["measured"] for r in rows]
        import json

        with (features / "jobs.jsonl").open("x") as f:
            for r in evidence:
                f.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
        write(
            features / "manifest.json",
            dict(
                data=t.provenance(),
                machine=machine,
                pool=digest(meta),
                jobs_sha256=digest(evidence),
                features=observables.names(),
                code=sha(__file__),
                transform=sha(observables.__file__),
            ),
        )
        sample.validate_store(out, t)
        print(
            "Alternate geometry",
            sum(r["shape"]["effective"] for r in rows),
            "median deviation",
            np.median([r["shape"]["deviation"] for r in rows]),
            "mean embedding seconds",
            np.mean([r["embed_seconds"] for r in rows]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
