"""Use the same contact weights in the selector and its final coordinate step."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np

from research.tributary.kit import Training, digest, sha, load, write
from docking.tributary import chemistry
from docking.rapids import sluice
from . import (
    analemma,
    bezel,
    capsule,
    daybreak,
    ephemeris,
    escapement,
    gnomon,
    libration,
    pendulum,
    sundial,
    sundog,
)
from .samples import require


def replay(t, base, ctrl):
    s, array, key = gnomon.read(t, base)
    other, planes, proof = sundog.read(t, base)
    require(digest(other.header) == digest(s.header), "Unmatched proposals")
    study = load(base / "analemma.json")
    require(
        study["study"] == digest(s.header)
        and study["code"] == sha(analemma.__file__)
        and study["predictions"] == digest(study["choices"]),
        "Unverified selectors",
    )
    table = np.column_stack(
        (
            s.x[:, bezel.fields(ctrl)["original"]],
            planes[:, sundog.columns()["rings"]],
            array,
        )
    )
    data = replace(s, x=table)
    original = s.choice[s.check]
    picked = dict(control=original)
    counts = dict(truss=999, control=2943)
    for n in (5, 9):
        for method, margin in (("first", 1.25), ("pair", 0.5)):
            name = f"response.rings.{n}.{method}"
            hold = f"{name}.hold{margin:g}"
            subset = study["models"][name]
            target = study["models"][hold]
            require(
                subset["source"]["motion"] == key
                and subset["source"]["rings"] == proof
                and subset["columns"] == list(range(table.shape[1]))
                and subset["count"] == 915 + table.shape[1] + 1 + libration.WIDTH
                and target == dict(count=3273, base=name, margin=margin),
                "Wrong shared potential",
            )
            scores = np.full((len(t.ids), n), np.nan)
            for k, (train, _) in enumerate(t.folds, 1):
                _, held = s.split(k)
                fit = subset["weights"][str(k)]
                require(
                    fit["fitting"] == digest(train) and len(fit["beta"]) == 330,
                    "Incorrect selector",
                )
                scores[s.case[held]] = bezel.predict(
                    data,
                    held,
                    tuple(range(n)),
                    np.arange(table.shape[1]),
                    np.array(fit["beta"]),
                )
            choice = escapement.fixed(scores, original, margin)
            require(np.array_equal(choice, study["choices"][hold]), "Changed decisions")
            picked[hold] = choice
            counts[hold] = target["count"]
    sundial.frozen(s, picked)
    book = load(base / "azimuth/manifest.json")
    require(digest(book) == s.header["input"], "Changed coordinates")
    return np.column_stack(list(picked.values())), book["rows"], digest(study), counts


def one(i):
    start = monotonic()
    base, out, ref, rows, picks, models, ctrl = _context
    r = rows[i]
    d = capsule.get(base / "azimuth", r)
    k = r["held"]
    ids = np.flatnonzero((d["origin"] == 0) & (d["fold"] == k))
    existing = capsule.get(base / "escapement", ref["rows"][i])["xyz"]
    system = chemistry.prepare(*escapement._t.inputs(escapement._t.ids[i]))
    points = d["xyz"][ids]
    selected = points[picks[i, 0]]
    require(
        ephemeris.fingerprint(system.mol, selected) == ctrl["expected"][i]
        and r["choice"] == picks[i, 0]
        and ref["rows"][i]["fold"] == k,
        "Control changed",
    )
    energy = libration.Potential(system)
    guard = sluice.Clearance(system)
    new = {
        u: next(energy.adjust(points[u], models[k], guard, steps=1))
        for u in np.unique(picks[i])
    }
    xyz = np.stack([selected, *[new[j] for j in picks[i]]])
    require(
        np.array_equal(xyz[:2], existing[:2]) and np.isfinite(xyz).all(),
        "Changed correction",
    )
    rec = capsule.put(out, i, xyz=xyz)
    return dict(**rec, fold=k, positions=len(xyz), seconds=monotonic() - start)


def run(kit, base, out, workers):
    global _context
    start = monotonic()
    with Training(kit) as t:
        ctrl = load(base / "ephemeris/control.json")
        ephemeris.verify(t, ctrl)
        slots, rows, proof, counts = replay(t, base, ctrl)
        ref, stamp = daybreak.check(t, base, base / "escapement")
        require(
            ref["names"][:2] == ["truss", "control.both.oriented"], "Wrong baseline"
        )
        models, sizes, cert = pendulum.read(t, base, base / "pendulum.json")
        require(
            gnomon.MODEL == "both.oriented" and sizes[gnomon.MODEL] == 1944,
            "Wrong potential",
        )
    weights = {k: models[k,][gnomon.MODEL] for k in range(1, 6)}
    _context = base, out, ref, rows, slots, weights, ctrl
    out.mkdir(exist_ok=False)
    records = []
    with ProcessPoolExecutor(
        workers,
        initializer=escapement.init,
        initargs=(kit,),
        mp_context=mp.get_context("fork"),
    ) as pool:
        for i, r in enumerate(pool.map(one, range(len(rows)), chunksize=4), 1):
            records.append(r)
            if i in (1, len(rows)) or i % 500 == 0:
                print(i, round(monotonic() - start, 1), flush=True)
    write(
        out / "manifest.json",
        dict(
            training=ctrl["data"],
            control=digest(ctrl),
            source=sha(__file__),
            motion=cert,
            ref=stamp,
            selection=proof,
            names=list(counts),
            models=counts,
            baseline="truss",
            rows=records,
            frozen=digest(records),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
