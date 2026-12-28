"""Authenticated, non-fitted candidate pools and held-out fold IDs for Quartz."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from docking.rapids import cairn
from docking.tributary import chemistry, observables
from research.rapids import course, current
from research.tributary import training
from research.tributary.kit import Training, digest, load
from research.tributary.sample import packet, read_case, search_sources, validate_store

JADE = "reduced-raw-0.03-registered"
POOLS = ("first", "reach")


@dataclass(frozen=True)
class Request:
    kit: Path
    root: Path
    key: str
    fold: int
    heads: list
    rank: np.ndarray
    force: np.ndarray


def roster(t, root, pools=POOLS):
    if not pools or len(set(pools)) != len(pools):
        raise ValueError("Expected unique searches")
    rankers, _, folds, force, meta = course.sources(t, root, root / "jade", [JADE])
    fits = rankers[JADE]["folds"]
    data = []
    evidence = {}
    expected = load(Path(__file__).parents[1] / "rapids/evidence/selection.json")
    for name in pools:
        raw, entries = validate_store(root / name, t)
        measured, features = training.checked_table(
            root / (name + "-x"), t, raw, entries
        )
        if (
            raw["fitted"]
            or measured["features"] != observables.names()
            or measured["machine"]["source"] != search_sources()
        ):
            raise ValueError("Untrusted search or feature set")
        coordinates = digest([r["sha256"] for r in entries])
        if name in POOLS and coordinates != expected["coordinates"][POOLS.index(name)]:
            raise ValueError("Search did not reproduce the training coordinates")
        evidence[name] = dict(
            coordinates=coordinates, search=digest(raw), features=digest(measured)
        )
        data.append([(name, a, b) for a, b in zip(entries, features, strict=True)])
    jobs = []
    for i, row in zip(t.ids, zip(*data, strict=True), strict=True):
        f = folds[i]
        beta = np.asarray(fits[str(f)]["coefficients"], dtype=float)
        if beta.shape != (373,) or force[f].shape != (306,):
            raise ValueError("Unexpected Jade coefficient count")
        jobs.append(Request(t.path, root, i, f, list(row), beta, force[f]))
    meta["pools"] = evidence
    return jobs, meta


def inputs(job):
    table = job.heads
    if any(
        a["id"] != job.key or b["id"] != job.key or a["sha256"] != b["pool_sha256"]
        for _, a, b in table
    ):
        raise ValueError("Different search and feature rows")
    system = chemistry.prepare(*packet(job.kit).inputs(job.key))
    coords = np.concatenate([read_case(job.root / p, a)["xyz"] for p, a, _ in table])
    x = np.concatenate([read_case(job.root / (p + "-x"), b)["x"] for p, _, b in table])
    if (
        len(x) != len(coords)
        or not np.isfinite(x).all()
        or not np.isfinite(coords).all()
    ):
        raise ValueError("Search measurements and coordinates must correspond")
    return system, coords, cairn.reduce_pairs(x)


def targets(t: Training, root, pools=POOLS):
    """For fitting and diagnostics. This data is separate from the predictor inputs."""
    y, refs = [], {}
    for p in pools:
        dist, refs[p] = current.registered(t, root / p)
        y.append(dist)
    return {i: np.concatenate([v[i] for v in y]) for i in t.ids}, refs
