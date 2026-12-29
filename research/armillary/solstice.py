"""Solstice. Apply the fixed motion field and original selector to new energies.

The shortlist screen never opens any physical flags. Its aggregate geometric
decisions are made once on the purged training folds. A separate worker can
reproduce all selected coordinates from the registered potentials alone.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from research.tributary.kit import Training, digest, write, load, sha
from research.tributary.sample import packet
from research.keystone.truss import project
from docking.keystone import truss, dovetail, filament
from docking.tributary import chemistry, eddy
from docking.rapids import sluice
from . import apsis, heliograph, firmament, measure, ephemeris, capsule, azimuth
from .samples import require


def pick(report, dimensions):
    eligible = {name: report["vote." + name]["cross"] for name in dimensions}

    def best(first, second, small=False):
        return min(
            (k for k in eligible if not small or dimensions[k] == 609),
            key=lambda k: (-eligible[k][first], -eligible[k][second], dimensions[k], k),
        )

    return dict(
        cases=best("hits", "group"),
        groups=best("group", "hits"),
        compact=best("hits", "group", True),
    )


def plan(src, file):
    index = load(src / "manifest.json")
    report = load(src.with_suffix(".json"))
    require(
        report["source"] == sha(heliograph.__file__)
        and report["predictions"] == digest(index)
        and len(index["models"]) == 41
        and set(index["blocks"]) == set(apsis.BLOCKS),
        "Need all declared potentials",
    )
    chosen = pick(report["geometry"], index["dimensions"])
    print(chosen, flush=True)
    write(
        file,
        dict(
            source=sha(__file__),
            proposals=digest(index),
            result=digest(report),
            choose=chosen,
            models=list(dict.fromkeys(["reach", *chosen.values()])),
        ),
    )


def features(sys, x, extra):
    return np.column_stack(
        (x, extra, extra[:, : apsis.RADIAL].reshape(len(x), -1, 9).sum(1))
    )


def propose(context, data, z, rank, field_weights, model, terms, selector, check):
    system, pocket, field, guard = context
    raw = data["x"].T.copy()
    xyz = data["xyz"]
    modes, take, idx = azimuth.pick(system, xyz, z, 5)
    require(
        np.array_equal(modes.indices, check[:48])
        and np.array_equal(idx, check[48:53][check[48:53] >= 0]),
        "Different geometric shortlist",
    )
    _, moved, safe, final = dovetail.placements(
        system, field, guard, modes, take, field_weights
    )
    observed = measure.empirical(system, pocket, final)
    pose = raw[idx].copy()
    pose[:, azimuth.KEEP] = observed[:, azimuth.KEEP]
    if model == "reach":
        change = (observed - raw[idx])[:, azimuth.KEEP] @ rank[azimuth.KEEP]
        ref = z[idx] + change
        scale = 1.0
    else:
        scale = 4.5
        local = firmament.features(system, final).astype("e").astype("f")
        require(np.isfinite(local).all(), "Out-of-range descriptor")
        ref = features(system, project(pose), local) @ rank / scale
    repeat = np.stack([field.step(p, field_weights, 1.0) for p in final])
    x = np.column_stack(
        (
            azimuth.diagnostics(modes, take, raw, idx, z / scale),
            ref,
            np.linalg.norm(safe - moved, axis=2).max(1),
            [guard.gap(p) for p in final],
            dovetail.rms(repeat - final),
            dovetail.rms(final - xyz[idx]),
            observed[:, 373:609],
        )
    ).astype("f")
    names = [*dovetail.SIMPLE, *terms[357:593]]
    selected = filament.pick(x, names, selector, 5)
    return np.stack((xyz[idx[0]], final[0], final[selected])), selected


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    t0 = monotonic()
    root, out, rows, buf, offsets, matrices, order, names, chosen, ctrl = _study
    r = rows[i]
    j = r["fold"]
    p = ctrl["parameters"][str(j)]
    data = capsule.get(root, r)
    sys = chemistry.prepare(*_t.inputs(_t.ids[i]))
    context = sys, sys.native(), eddy.Field(sys), sluice.Clearance(sys)
    require(np.array_equal(sys.symmetry, data["symmetry"]), "Unexpected graph")
    core, weights, force = matrices[j]
    logits = heliograph.components(buf, slice(offsets[i], offsets[i + 1])) @ weights
    baseline = data["x"].T.copy() @ core
    results = []
    decisions = []
    for name in chosen:
        k = names.index(name)
        z = logits[:, k - 1] if k else baseline
        coeff = weights[:, k - 1] if k else core
        poses, selection = propose(
            context,
            data,
            z,
            coeff,
            force,
            name,
            ctrl["terms"],
            p["selector"],
            order[i, k],
        )
        results.append(poses)
        decisions.append(selection)
    points = np.vstack(results)
    require(
        ephemeris.fingerprint(sys.mol, points[2]) == ctrl["expected"][i],
        "Changed original model",
    )
    capture = capsule.put(out, i, xyz=points)
    return dict(
        **capture,
        fold=j,
        positions=len(points),
        decision=decisions,
        seconds=monotonic() - t0,
    )


def run(kit, base, models, screen, choices, out, workers):
    global _study
    stamp = load(screen / "manifest.json")
    spec = load(choices)
    ctrl = load(base / "ephemeris/control.json")
    with Training(kit) as t:
        rows, _, buf, offsets, fits, source = heliograph.weights(
            t, base, models, stamp["blocks"]
        )
        ephemeris.verify(t, ctrl)
    names = stamp["models"]
    require(
        stamp["source"] == source
        and stamp["choices"] == sha(screen / "placements.npy")
        and spec["source"] == sha(__file__)
        and spec["proposals"] == digest(stamp)
        and spec["models"] == list(dict.fromkeys(["reach", *spec["choose"].values()])),
        "Unrecognized deployment",
    )
    order = np.load(screen / "placements.npy", allow_pickle=False, mmap_mode="r")
    heliograph.valid(order, [r["poses"] for r in rows])
    selected = spec["models"]
    matrices = {
        k[0]: (
            truss.expand(a),
            np.column_stack([heliograph.unpack(n, b[n]) for n in names[1:]]),
            f,
        )
        for k, (a, b, f) in fits.items()
    }
    out.mkdir(exist_ok=False)
    _study = (
        base / "orrery",
        out,
        rows,
        buf,
        offsets,
        matrices,
        order,
        names,
        selected,
        ctrl,
    )
    counts = {}
    for label in selected:
        base_count = 609 if label == "reach" else stamp["dimensions"][label]
        for tag, extra in (("raw", 0), ("moved", 306), ("selected", 390)):
            counts[label + "." + tag] = base_count + extra
    require(max(counts.values()) <= 4096, "Over budget")
    start = monotonic()
    manifest = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, record in enumerate(pool.map(one, range(len(rows)), chunksize=4), 1):
            manifest.append(record)
            if i == 1 or i % 250 == 0 or i == len(rows):
                print(i, round(monotonic() - start, 2), flush=True)
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            shortlist=digest(stamp),
            selection=spec,
            training=ctrl["data"],
            control=digest(ctrl),
            models=counts,
            names=list(counts),
            baseline="reach.selected",
            rows=manifest,
            frozen=digest(manifest),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("screen", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument(
        "--place", nargs=4, type=Path, metavar=("KIT", "BASE", "MODELS", "OUT")
    )
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.place:
        kit, base, models, out = a.place
        run(kit, base, models, a.screen, a.plan, out, a.workers)
    else:
        plan(a.screen, a.plan)
