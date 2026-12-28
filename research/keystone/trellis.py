"""Measure candidate environments on the original and deeper training searches."""

from pathlib import Path
import argparse
from docking.keystone import sites, trellis
from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, write
from research.tributary.sample import read_case, packet, numeric_save, run_jobs
from research.tributary.training import checked_table
from . import rhythm, canopy

SOURCES = {"rhythm": rhythm.verified, "canopy": canopy.verified}


def code():
    return dict(
        kernel=sha(Path(trellis.__file__).with_suffix(".cpp")),
        source=sha(__file__),
        measurement=sha(trellis.__file__),
        typing=sha(sites.__file__),
        columns=trellis._trellis.names(),
    )


def measure(task):
    kit, folder, r, out = task
    s = chemistry.prepare(*packet(kit).inputs(r["id"]))
    labels, x = trellis.measure(s, read_case(folder, r)["xyz"])
    return dict(
        id=r["id"],
        poses=len(x),
        columns=digest(labels),
        pool_sha256=r["sha256"],
        sha256=numeric_save(out / (r["id"] + ".npz"), x=x),
    )


def build(kit, root, source, workers):
    with Training(kit) as t:
        rows, m, *_ = SOURCES[source](t, root)
        out = root / ("trellis-" + source)
        out.mkdir(exist_ok=False)
        jobs = run_jobs(
            [(kit, root / source, r, out) for r in rows], measure, out, workers
        )
        stamp = code()
        if [r["id"] for r in jobs] != t.ids or any(
            r["columns"] != digest(stamp["columns"]) for r in jobs
        ):
            raise ValueError("Unmatched columns")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                pool=digest(m),
                code=stamp,
                source=source,
                jobs_sha256=digest(jobs),
            ),
        )
        print("Trellis", source, sum(r["poses"] for r in jobs), flush=True)


def verified(t, root, source="rhythm"):
    rows, m, *_ = SOURCES[source](t, root)
    h, values = checked_table(root / ("trellis-" + source), t, m, rows)
    if (
        h["source"] != source
        or h["code"] != code()
        or any(r["poses"] != u["poses"] for r, u in zip(rows, values, strict=True))
    ):
        raise ValueError("Changed positions")
    return list(zip(rows, values, strict=True)), h


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("source", choices=sorted(SOURCES))
    p.add_argument("--workers", type=int, default=12)
    build(**vars(p.parse_args()))
