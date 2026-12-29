"""Use disagreement between credible orientations to propose a small movement."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax

from docking.rapids import ford, sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, sha, load, write
from research.tributary.sample import packet
from . import almagest, capsule, daybreak, ephemeris, pleiades, seasons, zenith
from .samples import require

START = {
    "smooth": ("support.9.soft.0.hold0.5", 9, ("pleiades",)),
    "agree": ("balance.pleiades.5.unanimous", 5, ("balance", "pleiades")),
    "majority": ("balance.kepler.pleiades.5.majority", 5, almagest.NAMES),
}
KERNELS = ("near", "shell")
MOVES = ("whole", "rigid", "internal")
SCALE = (0.5, 1.0)


def weights(xyz, maps, chosen, probs):
    require(
        xyz.ndim == 3
        and xyz.shape[-1] == 3
        and 0 <= chosen < len(xyz)
        and probs.shape == (len(xyz),)
        and np.isfinite(xyz).all()
        and np.all(probs >= 0)
        and probs[chosen] > 0
        and abs(probs.sum() - 1) < 1e-8,
        "Invalid position distribution",
    )
    x = xyz[chosen]
    mapped, d = ford.closest(x, xyz, maps)
    near = np.exp(-0.5 * d / 1.6**2)
    shell = np.exp(-0.5 * ((np.sqrt(d) - 2.0) / 0.6) ** 2)
    shell[chosen] = 1.0
    for name, kernel in zip(KERNELS, (near, shell), strict=True):
        w = probs * kernel
        yield name, (w / w.sum()) @ (mapped - x).reshape(len(w), -1)


def project(j, residual):
    h = sluice.metric(j)
    b = j.T @ residual
    whole = np.linalg.solve(h, b)
    rigid = np.zeros_like(whole)
    rigid[:6] = np.linalg.solve(h[:6, :6], b[:6])
    # Project rotations of internal bonds orthogonally to rigid motions. Use
    # least squares for linear molecules where the rigid block loses a column.
    internal = np.zeros_like(whole)
    if j.shape[1] > 6:
        compensate = np.linalg.lstsq(j[:, :6], j[:, 6:], rcond=1e-10)[0]
        free = j[:, 6:] - j[:, :6] @ compensate
        rhs = free.T @ residual
        internal[6:] = np.linalg.solve(free.T @ free + 2.5 * np.eye(len(rhs)), rhs)
        internal[:6] = -compensate @ internal[6:]
    return (whole, rigid, internal)


def propose(system, guard, xyz, idx, probs):
    x = xyz[idx]
    j = eddy.jacobian(x, system.hinges)
    clean = seasons.adjust(system, x.copy(), guard)
    yield "", x
    yield ".clear", clean
    for mode, residual in weights(xyz, system.symmetry, idx, probs):
        for kind, u in zip(MOVES, project(j, residual), strict=True):
            for alpha in SCALE:
                delta = sluice.cap(j, alpha * u, radius=0.65, turn=0.32)
                if np.max(np.abs(delta)) < 1e-10:
                    result = clean
                else:
                    result = seasons.adjust(
                        system, eddy.move(x, system.hinges, delta), guard
                    )
                yield f".{mode}.{kind}.{alpha:g}", result


def source(t, base):
    ctrl = load(base / "ephemeris/control.json")
    ephemeris.verify(t, ctrl)
    ref, proof = daybreak.check(t, base, base / "escapement")
    s, rows, _, _, version = zenith.read(t, base)
    r, heads, sig = almagest.replay(t, base)
    require(
        version == sig
        and digest(s.header) == digest(r.header)
        and ref["names"][:2] == ["truss", "control.both.oriented"],
        "Unmatched controls",
    )
    prior = {m: almagest.read(base, m, s) for m in (pleiades, almagest)}
    decisions = {}
    budgets = {"truss": 999}
    ids = s.grid[s.check, :9]
    for name, (tag, n, which) in START.items():
        packet = prior[pleiades if name == "smooth" else almagest]
        model = packet["models"][tag]
        pick = np.array(packet["choices"][tag])
        require(
            model["source_hash"] == sig
            and 0 <= min(pick)
            and max(pick) < n
            and model["count"]
            == 999 + 1944 + sum(heads[k, n][1]["width"] for k in which),
            "Inconsistent predictions",
        )
        p = np.mean([softmax(heads[k, n][0], axis=1) for k in which], axis=0)
        decisions[name] = pick, p
        for key in [name, name + ".clear"] + [
            f"{name}.{g}.{k}.{u:g}" for g in KERNELS for k in MOVES for u in SCALE
        ]:
            budgets[key] = model["count"]
    proof = dict(
        earlier=proof, coordinates=sig, choices=[digest(r) for r in prior.values()]
    )
    return (ctrl, ref["rows"], rows, ids, s.choice[s.check], decisions), budgets, proof


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, names, inputs = _context
    ctrl, old, rows, ids, original, decisions = inputs
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    guard = sluice.Clearance(system)
    record = capsule.get(base / "zenith", rows[i])
    check = ~record["fit"]
    xyz = record["xyz"][check]
    ref = capsule.get(base / "escapement", old[i])["xyz"]
    require(
        np.array_equal(ids[i, ids[i] >= 0], record["ids"][check])
        and rows[i]["fold"] == old[i]["fold"] == ctrl["member"][i]
        and np.array_equal(xyz[original[i]], ref[1])
        and ephemeris.fingerprint(system.mol, ref[0]) == ctrl["expected"][i],
        "Incorrect pose list",
    )
    results = dict(truss=ref[0])
    for name, (pick, p) in decisions.items():
        m = min(len(xyz), p.shape[1])
        for label, pos in propose(system, guard, xyz[:m], pick[i], p[i, :m]):
            results[name + label] = pos
    x = np.stack(list(results.values()))
    require(list(results) == names and np.isfinite(x).all(), "Missing position")
    entry = capsule.put(out, i, xyz=x)
    return dict(
        **entry, fold=rows[i]["fold"], positions=len(names), seconds=monotonic() - start
    )


def run(kit, base, out, workers):
    global _context
    start = monotonic()
    with Training(kit) as t:
        inputs, budget, proof = source(t, base)
        amount = len(t.ids)
    _context = base, out, list(budget), inputs
    out.mkdir(exist_ok=False)
    records = []
    with ProcessPoolExecutor(
        workers, mp_context=mp.get_context("fork"), initializer=init, initargs=(kit,)
    ) as pool:
        for i, r in enumerate(pool.map(one, range(amount), chunksize=4), 1):
            records.append(r)
            if i % 250 == 0 or i in (1, amount):
                print(i, len(budget), round(monotonic() - start, 2), flush=True)
    ctrl = inputs[0]
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            training=ctrl["data"],
            control=digest(ctrl),
            names=list(budget),
            models=budget,
            baseline="truss",
            rows=records,
            frozen=digest(records),
            seconds=monotonic() - start,
            workers=workers,
            inputs=proof,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
