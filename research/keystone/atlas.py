"""Rebuild three prior search arms and add competing conformer sources."""

from pathlib import Path
import argparse
import hashlib
from io import BytesIO
from time import monotonic
import numpy as np

from docking.keystone import studio, folio, origami, sites, skin
from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import packet, read_jobs, numeric_save, machine, run_jobs
from . import paper


def code():
    return {
        m.__name__: sha(m.__file__)
        for m in (studio, folio, origami, sites, skin, paper)
    } | {k: sha(Path(studio.__file__).with_name(k)) for k in ("key.cpp", "skin.cpp")}


def hash_search(raw):
    buf = BytesIO()
    np.savez(buf, **raw)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def generate(job):
    kit, root, key, query, earlier, out = job
    start = monotonic()
    data = packet(kit).inputs(key)
    s = chemistry.prepare(*data)
    shapes = paper.read(root / "paper", query, data[1])
    if not np.array_equal(s.ligand[:, :3], shapes["input"]):
        raise ValueError("Reordered input")
    prepared = monotonic()
    xyz, design, names, all_raw = studio.candidates(s, shapes, studio.CONFIG)
    duration = monotonic() - prepared
    hashes = {k: hash_search(v) for k, v in all_raw.items()}
    counts = {k: len(v["xyz"]) for k, v in all_raw.items()}
    replay = {k: hashes[k] == h for k, h in earlier.items()}
    fingerprint = numeric_save(out / (key + ".npz"), xyz=xyz, x=design)
    return dict(
        id=key,
        sha256=fingerprint,
        poses=len(xyz),
        counts=counts,
        search=hashes,
        repeated=replay,
        names=digest(names),
        query=query["sha256"],
        measured=duration,
        prepared=prepared - start,
    )


def references(t, root):
    earlier = {}
    for stage in ("first", "reach", "folio"):
        main = load(root / stage / "manifest.json")
        rows = read_jobs(root / stage)
        if (
            main["data"] != t.provenance()
            or main["jobs_sha256"] != digest(rows)
            or main["settings"] != studio.CONFIG[stage][1]
            or main["fitted"]
            or [r["id"] for r in rows] != t.ids
        ):
            raise ValueError("Changed reference search")
        earlier[stage] = {r["id"]: r["sha256"] for r in rows}
    return earlier


def run(kit, root, out, workers):
    with Training(kit) as t:
        shapes, source = paper.verified(t, root / "paper")
        earlier = references(t, root / "fits")
        out.mkdir(exist_ok=False)
        tasks = [
            (
                kit,
                root,
                i,
                shapes[t.data.rows[i]["files"]["query.sdf"]],
                {k: values[i] for k, values in earlier.items()},
                out,
            )
            for i in t.ids
        ]
        rows = run_jobs(tasks, generate, out, workers)
        if [r["id"] for r in rows] != t.ids or len({r["names"] for r in rows}) != 1:
            raise ValueError("Different order or vocabularies")
        matches = {k: sum(r["repeated"][k] for r in rows) for k in earlier}
        print("Exact pool matches", matches, flush=True)
        if any(v != len(rows) for v in matches.values()):
            raise ValueError("Investigate different search hashes")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                terms=code(),
                machine=machine(),
                settings=studio.CONFIG,
                branches=list(studio.CONFIG),
                conformers=source,
                fitted=False,
                references=digest(earlier),
                replayed=matches,
                jobs_sha256=digest(rows),
            ),
        )


def verified(t, root, folder):
    m = load(folder / "manifest.json")
    rows = read_jobs(folder)
    if (
        m["data"] != t.provenance()
        or m["source"] != sha(__file__)
        or m["terms"] != code()
        or m["conformers"] != paper.verified(t, root / "paper")[1]
        or m["jobs_sha256"] != digest(rows)
        or m["references"] != digest(references(t, root / "fits"))
        or m["fitted"]
        or m["branches"] != list(studio.CONFIG)
        or digest(m["settings"]) != digest(studio.CONFIG)
        or [r["id"] for r in rows] != t.ids
        or not all(all(r["repeated"].values()) for r in rows)
    ):
        raise ValueError("Unmatched candidate source")
    return rows, m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=9)
    run(**vars(p.parse_args()))
