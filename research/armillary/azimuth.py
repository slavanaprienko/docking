"""Azimuth. Compare energy experts before and after the same local adjustment.

For split A, the fitting predictions for a case from B use only the fitted
intersection A ∩ B. The 84-weight Truss orientation selector is used on its
own check cases solely to verify the control, never as an inner feature.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import monotonic
import numpy as np
from docking.keystone import truss, dovetail, filament, resonance
from docking.rapids import sluice, ford
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, load, sha, write, digest
from research.tributary.sample import packet
from research.rapids.current import partition
from . import asterism, measure, capsule, ephemeris, equinox
from .samples import require

EXPERTS = ("reach", "six-hit-0.01", "focus-hit-0.01")
LIMITS = (9, 4, 4)
KEEP = [*resonance.ACTIVE, *range(373, 693)]
COMPONENTS = (0, 3, 10, 69, 112, 244, 265, 373, 465, 609, 641, 657, 693)


def source():
    return dict(
        code=sha(__file__),
        scores=sha(equinox.__file__),
        energy=measure.source(),
        groups=asterism.source(),
        experts=list(EXPERTS),
        limits=list(LIMITS),
    )


def replay(system, xyz, values, terms, selector, expected):
    features = np.column_stack((values[:, :13], values[:, 13 + 373 : 13 + 609]))
    names = list(dovetail.SIMPLE) + terms[357:593]
    j = filament.pick(features[:5], names, selector, 5)
    require(
        ephemeris.fingerprint(system.mol, xyz[j]) == expected, "Control SDF mismatch"
    )
    return j


def links(t, ctrl):
    membership = partition(t)
    result = []
    for i, name in enumerate(t.ids):
        held = ctrl["member"][i]
        require(held not in membership[name], "Included own outcome")
        records = []
        for k in sorted([held, *membership[name]]):
            pair = tuple(sorted({held, k}))
            records.append((k, pair))
        result.append(records)
    return result


def sources(xyz, counts):
    require(
        len(counts) == 6 and min(counts) >= 1 and sum(counts) == len(xyz),
        "Bad search sizes",
    )
    return xyz[np.r_[0, np.cumsum(counts[:-1])]]


def pick(system, xyz, scores, n):
    modes = ford.Modes.select(system, xyz, scores)
    take = dovetail.regions(modes, limit=n)
    ix = modes.indices[take]
    return modes, take, ix


def diagnostics(modes, take, raw, ids, scores):
    def mass(scale, r):
        weights = modes.weights(scale)
        m = np.exp(-0.5 * modes.d2[take] / (r * r)) * weights
        return np.log(np.maximum(m.sum(1), 1.0e-14))

    return np.column_stack(
        (
            mass(2.5, 1.05),
            mass(0.0, 1.05),
            scores[ids],
            modes.preference[take],
            mass(2.5, 0.75),
            mass(2.5, 1.7),
            np.log1p(take),
            raw[ids, 2],
        )
    )


def views(system, xyz, design, weights):
    for expert in EXPERTS:
        w = truss.expand(weights[expert])
        scores = design @ w
        yield w, scores, pick(system, xyz, scores, LIMITS[EXPERTS.index(expert)])


def block(context, xyz, x, counts, weights, force):
    system, pocket, field, guard, fragments = context
    ranks, origins, ids, coordinates, diagnostics0 = [], [], [], [], []
    evidence = []
    for j, (rank, z, (modes, take, idx)) in enumerate(views(system, xyz, x, weights)):
        _, moved, safe, fixed = dovetail.placements(
            system, field, guard, modes, take, force
        )
        ranks.append((rank, z, modes))
        diagnostics0.append(diagnostics(modes, take, x, idx, z))
        evidence.append(np.linalg.norm(safe - moved, axis=2).max(1))
        origins.extend([j] * len(idx))
        ids.extend(idx)
        coordinates.append(fixed)
    fixed = np.concatenate(coordinates)
    primary = measure.empirical(system, pocket, fixed)
    raw = x[ids]
    delta = (primary - raw)[:, KEEP]
    j = np.asarray(origins)
    corrected = np.zeros(len(ids))
    shared = []
    for h, (rank, scores, modes) in enumerate(ranks):
        # A common scoring scale and spatial neighborhood for all three proposals.
        # Local energy change includes only terms computable at a fixed geometry.
        before = scores[ids]
        after = before + delta @ rank[KEEP]
        corrected[j == h] = after[j == h]
        scale = max(0.05, np.std(scores))
        totals = [
            before,
            after,
            (before - scores.max()) / scale,
            (after - scores.max()) / scale,
        ]
        contacts = raw.copy()
        contacts[:, KEEP] = primary[:, KEEP]
        for a, b in zip(COMPONENTS, COMPONENTS[1:]):
            totals.append(contacts[:, a:b] @ rank[a:b])
        union = np.concatenate((modes.points, fixed))
        diff = ford.pair_distances(union, system.symmetry)[
            len(modes.points) :, : len(modes.points)
        ]
        for scale0, r in ((2.5, 1.05), (0.0, 1.05), (2.5, 1.7)):
            mass = np.exp(-0.5 * diff / r**2) @ modes.weights(scale0)
            totals.append(np.log(np.maximum(mass, 1.0e-14)))
        shared.append(np.column_stack(totals))
    repeat = np.stack([field.step(a, force, 1.0) for a in fixed])
    simple = np.column_stack(
        (
            np.concatenate(diagnostics0),
            corrected,
            np.concatenate(evidence),
            [guard.gap(a) for a in fixed],
            dovetail.rms(repeat - fixed),
            dovetail.rms(fixed - xyz[ids]),
        )
    )
    stars = fragments.evidence(fixed, xyz, ranks[0][1], counts)
    matrix = np.column_stack([simple, primary, stars, *shared]).astype("f")
    require(
        matrix.shape == (len(ids), WIDTH) and np.isfinite(matrix).all(),
        "Bad candidate data",
    )
    return dict(
        xyz=fixed,
        features=matrix,
        origin=np.asarray(origins, np.int8),
        raw=np.asarray(ids, np.int32),
    )


WIDTH = 13 + 693 + len(asterism.NAMES) + 3 * (len(COMPONENTS) - 1 + 7)


def initialize(kit, folder, out, ctrl, rows, registry, assignment):
    global _kit, _base, _out, _ctrl, _rows, _registry, _links
    _kit, _base, _out, _ctrl, _rows, _registry, _links = (
        kit,
        folder,
        out,
        ctrl,
        rows,
        registry,
        assignment,
    )


def task(i):
    start = monotonic()
    t = packet(_kit)
    s = chemistry.prepare(*t.inputs(t.ids[i]))
    data = capsule.get(_base / "orrery", _rows[i])
    xyz, x, c = data["xyz"], data["x"].T.copy(), data["counts"]
    require(np.array_equal(data["symmetry"], s.symmetry), "Graph changed")
    fragments = asterism.Query.from_system(s, sources(xyz, c))
    context = s, s.native(), eddy.Field(s), sluice.Clearance(s), fragments
    held = _ctrl["member"][i]
    parts = []
    check = -1
    for k, pair in _links[i]:
        weights, force = _registry[pair]
        result = block(context, xyz, x, c, weights, force)
        if k == held:
            main = result["origin"] == 0
            check = replay(
                s,
                result["xyz"][main],
                result["features"][main],
                _ctrl["terms"],
                _ctrl["parameters"][str(k)]["selector"],
                _ctrl["expected"][i],
            )
        result["fold"] = np.full(len(result["xyz"]), k, np.int8)
        parts.append(result)
    table = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    require(check >= 0 and np.isfinite(table["xyz"]).all(), "Missing control")
    row = capsule.put(_out, i, **table)
    return dict(
        **row,
        choice=check,
        poses=len(table["fold"]),
        held=held,
        blocks=len(parts),
        forms=len(set(fragments.groups.tolist())),
        seconds=monotonic() - start,
    )


def run(kit, base, file, out, workers):
    with Training(kit) as t:
        ctrl, rows, _, registry, stamp = equinox.verified(t, base, file)
        assignment = links(t, ctrl)
    out.mkdir(exist_ok=False)
    start = monotonic()
    plan = dict(
        study=source(),
        control=digest(ctrl),
        scores=stamp,
        assignments=digest(assignment),
        workers=workers,
        width=WIDTH,
    )
    write(out / "setup.json", plan)
    order = sorted(range(len(rows)), key=lambda j: -rows[j]["seconds"])
    stats = []
    with (
        (out / "progress.jsonl").open("x") as log,
        ProcessPoolExecutor(
            workers,
            initializer=initialize,
            initargs=(kit, base, out, ctrl, rows, registry, assignment),
        ) as pool,
    ):
        jobs = [pool.submit(task, i) for i in order]
        for job in as_completed(jobs):
            record = job.result()
            stats.append(record)
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if len(stats) in (1, 10, 50, len(rows)) or len(stats) % 250 == 0:
                print(
                    len(stats),
                    len(rows),
                    "elapsed",
                    round(monotonic() - start, 1),
                    "poses",
                    sum(r["poses"] for r in stats),
                    flush=True,
                )
    stats.sort(key=lambda v: v["index"])
    write(
        out / "manifest.json",
        dict(**plan, rows=stats, results=digest(stats), wall=monotonic() - start),
    )


def verified(t, base, file, folder):
    ctrl, rows, _, reg, stamp = equinox.verified(t, base, file)
    assignment = links(t, ctrl)
    meta = load(folder / "manifest.json")
    stats = meta["rows"]
    require(
        meta["study"] == source()
        and meta["scores"] == stamp
        and meta["control"] == digest(ctrl)
        and meta["assignments"] == digest(assignment)
        and meta["width"] == WIDTH
        and meta["results"] == digest(stats)
        and len(stats) == len(rows)
        and all(
            r["index"] == i
            and r["held"] == ctrl["member"][i]
            and r["blocks"] == len(assignment[i])
            for i, r in enumerate(stats)
        ),
        "Changed pose proposals",
    )
    return ctrl, assignment, stats, reg, digest(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "file", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, required=True)
    run(**vars(p.parse_args()))
