"""Freeze paired combinations of ring orientation and derivative corrections."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from docking.rapids import sluice
from docking.tributary import chemistry
from research.tributary.kit import Training, load, sha, digest, write
from research.tributary.sample import packet
from . import (
    arc,
    bezel,
    capsule,
    daybreak,
    ephemeris,
    libration,
    pendulum,
    sundial,
    sundog,
)
from .samples import require


LIMITS = (5, 9)
CORRECTIONS = ("both.oriented", "search.oriented")


def fixed(z, original, margin):
    idx = np.arange(len(z))
    require(
        len(z) == len(original)
        and np.isfinite(z[idx, original]).all()
        and not np.isnan(z).any()
        and margin > 0,
        "Missing original",
    )
    take = z.argmax(1)
    return np.where(z[idx, take] > z[idx, original] + margin, take, original)


def replay(t, base, ctrl):
    s, planes, key = sundog.read(t, base)
    study = load(base / "arcjoint.json")
    require(
        study["study"] == digest(s.header)
        and study["code"] == sha(arc.__file__)
        and digest(study["choices"]) == study["predictions"],
        "Unverified ring comparisons",
    )
    cols = sundog.columns()["rings"]
    raw = bezel.fields(ctrl)["original"]
    design = np.column_stack((s.x[:, raw], planes[:, cols]))
    data = replace(s, x=design)
    previous = s.choice[s.check]
    picked = [previous]
    for n in LIMITS:
        tag = f"rings.{n}.first"
        record = study["models"][tag]
        target = study["models"][tag + ".hold1.25"]
        require(
            record["source"]["source"] == key
            and record["source"]["labels"] != "clearance"
            and record["source"]["groups"] == cols.tolist()
            and record["columns"] == list(range(design.shape[1]))
            and record["count"] == 1183
            and target == dict(base=tag, margin=1.25, count=1267),
            "Wrong ring selector",
        )
        energy = np.full((len(t.ids), n), np.nan)
        for k, (train, _) in enumerate(t.folds, 1):
            _, held = s.split(k)
            model = record["weights"][str(k)]
            require(
                model["fitting"] == digest(train)
                and len(model["beta"]) == design.shape[1] + 1,
                "Wrong selector exclusions",
            )
            energy[s.case[held]] = bezel.predict(
                data,
                held,
                tuple(range(n)),
                np.arange(design.shape[1]),
                np.array(model["beta"]),
            )
        choice = fixed(energy, previous, 1.25)
        require(
            np.array_equal(study["choices"][tag + ".hold1.25"], choice),
            "Changed selection",
        )
        picked.append(choice)
    slots = np.column_stack(picked)
    sundial.frozen(s, {f"source{j}": v for j, v in enumerate(slots.T)})
    rows = load(base / "azimuth/manifest.json")
    require(digest(rows) == s.header["input"], "Changed source")
    return slots, rows["rows"], digest(study)


def positions(system, arr, sel, slots, models, prior):
    potential = libration.Potential(system)
    guard = sluice.Clearance(system)
    saved = {}
    result = [arr[sel[slots[0]]]]
    require(np.array_equal(result[0], prior["truss"]), "Wrong input start")
    for slot in slots:
        for k in CORRECTIONS:
            if (slot, k) not in saved:
                saved[slot, k] = next(
                    potential.adjust(arr[sel[slot]], models[k], guard, steps=1)
                )
            if slot == slots[0]:
                require(np.array_equal(saved[slot, k], prior[k + ".1"]), "Wrong motion")
            result.append(saved[slot, k])
    return np.stack(result)


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, rows, slots, reference, ctrl, models = _study
    k = rows[i]["held"]
    arr = capsule.get(base / "azimuth", rows[i])
    sel = np.flatnonzero((arr["origin"] == 0) & (arr["fold"] == k))
    record = reference["rows"][i]
    previous = capsule.get(base / "clockwork", record)["xyz"]
    prior = dict(zip(reference["names"], previous, strict=True))
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    require(
        rows[i]["choice"] == slots[i, 0]
        and ephemeris.fingerprint(system.mol, prior["truss"]) == ctrl["expected"][i]
        and k == record["fold"] == ctrl["member"][i],
        "Truss output changed",
    )
    xyz = positions(system, arr["xyz"], sel, slots[i], models[k,], prior)
    require(len(xyz) == 7 and np.isfinite(xyz).all(), "Wrong placements")
    rec = capsule.put(out, i, xyz=xyz)
    return dict(**rec, fold=k, positions=len(xyz), seconds=monotonic() - start)


def run(kit, base, out, workers):
    global _study
    start = monotonic()
    with Training(kit) as t:
        ctrl = load(base / "ephemeris/control.json")
        ephemeris.verify(t, ctrl)
        slots, rows, proof = replay(t, base, ctrl)
        reference, stamp = daybreak.check(t, base, base / "clockwork")
        models, sizes, cert = pendulum.read(t, base, base / "pendulum.json")
        require(cert == reference["potential"], "Wrong model")
    budgets = dict(truss=999)
    for key, cost in (("control", 999), ("rings5", 1267), ("rings9", 1267)):
        for mode in CORRECTIONS:
            budgets[key + "." + mode] = cost + sizes[mode]
    _study = base, out, rows, slots, reference, ctrl, models
    out.mkdir(exist_ok=False)
    records = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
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
            motion=stamp,
            selection=proof,
            names=list(budgets),
            models=budgets,
            baseline="truss",
            rows=records,
            frozen=digest(records),
            switches=(slots[:, 1:] != slots[:, [0]]).sum(axis=0).tolist(),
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
