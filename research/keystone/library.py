"""Cache new terms on every retained pose, before any fitted filtering."""

import argparse
from pathlib import Path
import numpy as np
from docking.tributary import chemistry
from docking.keystone import sites
from research.tributary.kit import Training, sha, write, digest
from research.tributary.sample import (
    read_case,
    run_jobs,
    numeric_save,
    packet,
    validate_store,
)
from research.tributary import training


def source(label):
    if label == "lagoon":
        from docking.keystone import lagoon

        return lagoon, ["lagoon.cpp"]
    if label == "polar":
        return sites, ["key.cpp"]
    if label == "skin":
        from docking.keystone import skin

        return skin, ["skin.cpp"]
    raise ValueError("Unknown feature family")


def fingerprint(label):
    src, native = source(label)
    return dict(
        method=label,
        terms=sha(src.__file__),
        native={s: sha(Path(src.__file__).with_name(s)) for s in native},
    )


def one(job):
    kit, folder, row, label, out = job
    system = chemistry.prepare(*packet(kit).inputs(row["id"]))
    xyz = read_case(folder, row)["xyz"]
    names, x = source(label)[0].measure(system, xyz)
    if (
        len(x) != row["poses"]
        or len(names) != x.shape[1]
        or len(set(names)) != len(names)
    ):
        raise ValueError("Nonconforming measurements")
    fp = numeric_save(out / (row["id"] + ".npz"), x=x)
    return dict(
        id=row["id"],
        poses=len(x),
        sha256=fp,
        pool_sha256=row["sha256"],
        terms=digest(names),
    )


def run(kit, folder, label, out, workers):
    with Training(kit) as t:
        meta, rows = validate_store(folder, t)
        if meta["fitted"]:
            raise ValueError("Required an unfitted search")
        out.mkdir(exist_ok=False)
        info = run_jobs([(kit, folder, r, label, out) for r in rows], one, out, workers)
        sys = chemistry.prepare(*t.inputs(rows[0]["id"]))
        names, _ = source(label)[0].measure(sys, read_case(folder, rows[0])["xyz"][:1])
        if any(r["terms"] != digest(names) for r in info):
            raise ValueError("Inconsistent names")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                pool=digest(meta),
                source=sha(__file__),
                names=names,
                features=fingerprint(label),
                jobs_sha256=digest(info),
            ),
        )
        print(label, len(names), sum(r["poses"] for r in rows), flush=True)


def checked(t, root, pool, label):
    store = root / (pool + "-" + label)
    header, raw = validate_store(root / pool, t)
    meta, rows = training.checked_table(store, t, header, raw)
    if not (
        meta["features"] == fingerprint(label)
        and not header["fitted"]
        and len(set(meta["names"])) == len(meta["names"])
        and all(r["terms"] == digest(meta["names"]) for r in rows)
    ):
        raise ValueError("Unrecognized measurements")
    return store, rows, meta


def extra(t, root, pool, labels):
    names = []
    fingerprints = {}
    parts = []
    for label in labels:
        folder, rows, meta = checked(t, root, pool, label)
        names.extend(meta["names"])
        fingerprints[label] = digest(meta)
        parts.append([(folder, r) for r in rows])
    if not labels or len(set(names)) != len(names):
        raise ValueError("Empty or duplicate vocabulary")
    return names, list(zip(*parts, strict=True)), fingerprints


def read(key, entries):
    if any(r["id"] != key for _, r in entries):
        raise ValueError("Pose assignment mismatch")
    x = np.column_stack([read_case(folder, row)["x"] for folder, row in entries])
    if not np.isfinite(x).all():
        raise ValueError("Invalid terms")
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "folder", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--label", default="polar")
    run(**vars(p.parse_args()))
