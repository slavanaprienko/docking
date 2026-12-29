"""Pass qualifying Latitude scores through the two frozen orientation rules."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from docking.keystone import truss, dovetail
from docking.rapids import ford, sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, write, load, sha
from research.tributary.sample import packet
from . import cassini, capsule, ephemeris, latitude, libration, sunline
from .samples import require


def setup(t, base):
    rows, _, energies, z, names, sizes, proof, _ = latitude.read(
        t, base, base / "latitude-fit.json"
    )
    folder = base / "latitude"
    stamp = load(folder / "manifest.json")
    proposals = latitude.replay(folder, rows, stamp, names, sizes, proof)
    result = load(base / "latitude.json")
    selected = sunline.advance(result["geometry"], sizes)
    require(
        result["predictions"] == digest(stamp)
        and selected
        and selected == result["selected"]
        and result["source"] == sha(latitude.__file__),
        "Missing qualifying energy",
    )
    raw, _, fixed, ctrl, params, picks, origin = cassini.source(t, base)
    require(rows == raw, "Different raw candidates")
    n = {"truss": 999, "balance": 3273}
    for name in selected:
        n[name + ".truss"] = sizes[name] + 390
        n[name + ".balance"] = sizes[name] + 390 + 1944 + 330
    require(max(n.values()) <= 4096, "Over budget")
    return (
        (rows, energies, z, names, proposals, selected, fixed, ctrl, params, picks),
        n,
        dict(
            training=t.provenance(),
            control=digest(ctrl),
            selection=digest(result),
            motions=origin,
            code=sha(cassini.__file__),
        ),
    )


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    (
        base,
        out,
        order,
        rows,
        models,
        z,
        names,
        checks,
        chosen,
        fixed,
        ctrl,
        params,
        slots,
    ) = _job
    r = rows[i]
    k = r["fold"]
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    data = capsule.get(base / "orrery", r)
    x = data["x"].T.copy()
    betas, force = latitude.expand(data, z[i], models[k], chosen)
    _, _, beta, model, _ = params[k]
    potential = libration.Potential(s)
    pocket = s.native()
    guard = sluice.Clearance(s)
    field = eddy.Field(s)
    output = {}
    for name in ["reach", *chosen]:
        weight = truss.expand(betas[name])
        score = x @ weight
        modes = ford.Modes.select(s, data["xyz"], score)
        top = modes.indices[dovetail.regions(modes, 5)]
        ref = checks[i, names.index(name)]
        require(
            np.array_equal(modes.indices, ref[:48])
            and np.array_equal(top, ref[48:53][ref[48:53] >= 0]),
            "Changed shortlist",
        )
        frame = cassini.Frame(
            s,
            pocket,
            potential,
            field,
            guard,
            weight,
            np.asarray(force),
            beta,
            model,
            list(dovetail.SIMPLE) + ctrl["terms"][357:593],
        )
        coords, adjusted, old, pick = frame.choose(modes, x, score)
        prefix = "" if name == "reach" else name + "."
        output[prefix + "truss"] = coords[old]
        output[prefix + "balance"] = adjusted[pick]
    book = capsule.get(base / "zenith", fixed[i])
    original = book["xyz"][~book["fit"]][slots[i]]
    require(
        ephemeris.fingerprint(s.mol, output["truss"]) == ctrl["expected"][i]
        and ephemeris.fingerprint(s.mol, output["balance"])
        == ephemeris.fingerprint(s.mol, original),
        "Unmatched controls",
    )
    arr = np.stack([output[name] for name in order])
    require(np.isfinite(arr).all(), "Invalid pose")
    saved = capsule.put(out, i, xyz=arr)
    return dict(**saved, positions=len(order), fold=k, seconds=monotonic() - start)


def run(kit, base, out, workers):
    global _job
    with Training(kit) as t:
        details, counts, stamp = setup(t, base)
    out.mkdir(exist_ok=False)
    order = list(counts)
    _job = base, out, order, *details
    records = []
    start = monotonic()
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, r in enumerate(pool.map(one, range(len(details[0])), chunksize=5), 1):
            records.append(r)
            if i in (1, len(details[0])) or i % 500 == 0:
                print(i, round(monotonic() - start, 2), flush=True)
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            **stamp,
            baseline="truss",
            models=counts,
            names=order,
            rows=records,
            frozen=digest(records),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
