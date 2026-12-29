"""Compare the learned joint decision with fixed voting and each original list."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax

from docking.rapids import sluice
from docking.tributary import chemistry
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet
from . import capsule, castor, daybreak, ephemeris, gemini, horologe, rayleigh, rhea
from .samples import require

RULES = ("direct", "hold", "shell", "density")
SIMPLE = ("smooth9", "balance", "agree.planes", "agree.residual")
CONTROLS = ("first", "flow", "both")


def prefix(name):
    return name if name in CONTROLS else "both"


def counts(models):
    result = dict(truss=999, first=3301, flow=3911, both=3883)
    for name, n, goal in rayleigh.trials():
        key = f"{name}.{n}.{goal}"
        size = models[key]["count"] - (610 if name == "first" else 0)
        for rule in RULES:
            result[prefix(name) + "." + key + "." + rule] = size
    for name, size in zip(SIMPLE, (3911, 3883, 4096, 4094), strict=True):
        for rule in gemini.RULES:
            result[f"both.vote.{name}.{rule}"] = size
    return result


def mixture(d, k, scores):
    """Unadjusted, protected, then neighborhood and movement decisions."""
    p = softmax(scores)
    keep = horologe.decide(scores, k, 0.5)
    z = np.exp(-0.5 * d / 1.4**2) @ p
    center = horologe.decide(np.log(np.maximum(z, 1.0e-300)), k, 0.15)
    return int(scores.argmax()), keep, center, p


def joint(system, guard, data, tag, previous, name, n, logits):
    loc = int(data[tag + "split"])
    all_ = data[tag + "xyz"]
    ix = rayleigh.indices(loc, len(all_) - loc)
    allowed = rayleigh.slots(name, n)
    valid = np.isin(allowed, ix)
    require(
        np.array_equal(valid, np.isfinite(logits)), "Different number of orientations"
    )
    j = np.searchsorted(ix, allowed[valid])
    xyz = all_[j]
    d = data[tag + "pair"][0][np.ix_(j, j)]
    old = previous[1] if name == "flow" else previous[0]
    best, keep, center, p = mixture(d, old, logits[valid])
    moved = rhea.movement(system, guard, xyz, keep, p)
    new = moved if keep == center else rhea.movement(system, guard, xyz, center, p)
    return xyz[best], xyz[keep], moved, new


def fixed(system, guard, data, tag, previous, heads):
    x = data[tag + "x"]
    xyz = data[tag + "xyz"]
    split = int(data[tag + "split"])
    decisions = []
    for selection, default in zip(
        (slice(0, split), slice(split, None)), previous, strict=True
    ):
        design = x[selection] - x[selection][:1]
        values = {}
        for key, j, p, _ in rhea.choices(design, default, heads):
            if key in SIMPLE:
                values[key] = xyz[selection][: len(p)], j, p
        decisions.append(values)
    ref = {}
    result = {}
    for key in SIMPLE:
        parts = [w[key] for w in decisions]
        start = [rhea.movement(system, guard, *r) for r in parts]
        if key == "smooth9":
            ref["first"], ref["flow"] = start
        if key == "balance":
            pos, k, _ = parts[1]
            ref["both"] = pos[k]
        merged = gemini.consensus(system, guard, parts, start)
        for rule, point in zip(gemini.RULES, merged, strict=True):
            result[f"both.vote.{key}.{rule}"] = point
    return ref, result


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, ctrl, params, cast, rows, scores, prior, names = _ctx
    row = rows[i]
    k = row["fold"]
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    guard = sluice.Clearance(s)
    data = capsule.get(base / "twilight", row)
    args = (s, guard, data, str(k), row["original"])
    _, _, heads, _ = castor.make(s, k, ctrl, params)
    initial, votes = fixed(*args, heads)
    matched = capsule.get(base / "castor", cast[i])["control"]
    ref = capsule.get(base / "rhea", prior[0][i])["xyz"][prior[1]]
    result = dict(truss=matched[0], **initial)
    for key, point in zip(
        result, (matched[0], matched[3], ref, matched[1]), strict=True
    ):
        require(
            ephemeris.fingerprint(s.mol, result[key])
            == ephemeris.fingerprint(s.mol, point),
            f"Changed control {key}",
        )
    require(
        ephemeris.fingerprint(s.mol, matched[0]) == ctrl["expected"][i], "Wrong control"
    )
    for name, n, goal in rayleigh.trials():
        key = f"{name}.{n}.{goal}"
        answers = joint(*args, name, n, scores[key][i])
        for rule, point in zip(RULES, answers, strict=True):
            result[prefix(name) + "." + key + "." + rule] = point
    result.update(votes)
    xyz = np.stack(list(result.values()))
    require(list(result) == names and np.isfinite(xyz).all(), "Missing decision")
    record = capsule.put(out, i, xyz=xyz)
    return dict(**record, fold=k, positions=len(result), seconds=monotonic() - start)


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        rows, scores, models, seal = rayleigh.read(t, base)
        ctrl, params, cast, stamp = castor.read(t, base)
        original, proof = daybreak.check(t, base, base / "rhea")
        prior = original["rows"], original["names"].index("flow.smooth9.shell")
        n = len(t.ids)
    registry = counts(models)
    names = list(registry)
    require(
        max(registry.values()) <= 4096 and len(names) == 112,
        "Unexpected number of decisions",
    )
    _ctx = base, out, ctrl, params, cast, rows, scores, prior, names
    out.mkdir(exist_ok=False)
    records = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for j, r in enumerate(pool.map(one, range(n), chunksize=2), 1):
            records.append(r)
            if j in (1, 10, n) or j % 250 == 0:
                print(j, n, len(names), round(monotonic() - start, 2), flush=True)
    write(
        out / "manifest.json",
        dict(
            training=ctrl["data"],
            control=digest(ctrl),
            inputs=[seal, stamp, proof],
            source=sha(__file__),
            models=registry,
            names=names,
            baseline="truss",
            rows=records,
            frozen=digest(records),
            seconds=monotonic() - start,
            workers=workers,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
