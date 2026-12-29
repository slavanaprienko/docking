"""Let the displacement potential change support before the first vote.

Fixed combinations of two fitted scores and a shared motion potential.
These calculations are independent of the case outcomes. The original
Truss and Balance decisions must reproduce byte for byte in the output.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from docking.keystone import truss, dovetail, filament
from docking.rapids import sluice, ford
from docking.tributary import chemistry, eddy
from research.keystone.truss import project
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import packet
from . import (
    azimuth,
    capsule,
    ephemeris,
    horologe,
    libration,
    measure,
    nocturnal,
    syzygy,
    zenith,
)
from .samples import require


MODELS = (
    "balance",
    "alternative",
    "linear",
    "union",
    "drift",
    "fixed",
    "flow",
    "flow.alt",
    "flow.mix",
    "two.states",
    "both.scores",
    "both.before",
)
VOTE_WIDTH = 48
SECOND = "one.both"


def counts():
    """Count shared coefficients once. Keep a conservative full-path count."""
    n = {"truss": 999}
    for tag in MODELS:
        extra = 0 if tag in ("balance", "drift", "fixed") else 610
        # The flow and two-state lists also depend on the second score's
        # top 48. The voter alone ignores both orientation selectors.
        n[tag] = 3273 + extra
        n[tag + ".lead"] = 915 + libration.WIDTH + extra
    for key in ("union", "both.scores", "both.before"):
        for margin in (0.0, 1.25):
            n[f"agree.{key}.{margin:g}"] = 3883
    return n


def distribution(z, scale, n=VOTE_WIDTH):
    """One search produces a unit mass on at most n candidates."""
    require(
        z.ndim == 1 and len(z) >= n and np.isfinite(z).all() and scale > 0,
        "Invalid scores",
    )
    ids = np.argsort(-z, kind="stable")[:n]
    w = np.exp(np.maximum(-80.0, 2.5 * (z[ids] - z[ids[0]]) / scale))
    q = np.zeros(len(z))
    q[ids] = w / w.sum()
    return q


def weighted(points, q, maps):
    require(
        np.isfinite(q).all()
        and q.min() >= 0
        and abs(q.sum() - 1) < 1e-10
        and len(q) == len(points),
        "Unnormalized vote",
    )
    take = np.flatnonzero(q > 0)
    take = take[np.argsort(-q[take], kind="stable")]
    odds = np.log(q[take])
    preference = (odds - odds.max()) / 2.5
    return ford.Modes(
        points[take], take, preference, ford.pair_distances(points[take], maps)
    )


def two(a, b):
    require(
        a.shape == b.shape and abs(a.sum() - 1) < 1e-10 and abs(b.sum() - 1) < 1e-10,
        "Missing alternative",
    )
    return np.r_[0.5 * a, 0.5 * b]


def match(system, points, modes):
    """Log support at fixed coordinates without displacing them again."""
    return np.log(
        np.maximum(
            1e-300,
            np.array(
                [
                    np.exp(
                        -0.5
                        * ford.closest(p, modes.points, system.symmetry)[1]
                        / 1.05**2
                    )
                    @ modes.weights()
                    for p in points
                ]
            ),
        )
    )


@dataclass
class Frame:
    system: object
    pocket: object
    potential: object
    field: object
    guard: object
    rank: np.ndarray
    force: np.ndarray
    beta: np.ndarray
    fitted: dict
    names: list

    def finish(self, poses, data):
        model = self.fitted
        original = filament.pick(data, self.names, model["base"]["selector"], 5)
        x = horologe.evidence(
            self.system,
            poses,
            self.guard,
            data,
            self.potential,
            self.beta,
            model["columns"],
        )
        w = np.array(model["selector"])
        z = x @ w[1:]
        z -= z[0]
        z[1:] += w[0]
        pick = horologe.decide(z, original, model["margin"])
        return original, pick

    def choose(self, modes, design, scores, regions=None):
        index = dovetail.regions(modes, 5) if regions is None else regions
        ids = modes.indices[index]
        _, moved, safe, fixed = dovetail.placements(
            self.system, self.field, self.guard, modes, index, self.force
        )
        primary = measure.empirical(self.system, self.pocket, fixed)
        initial = design[ids]
        corrected = (
            scores[ids] + (primary - initial)[:, azimuth.KEEP] @ self.rank[azimuth.KEEP]
        )
        repeat = np.stack([self.field.step(a, self.force, 1.0) for a in fixed])
        simple = np.column_stack(
            (
                azimuth.diagnostics(modes, index, design, ids, scores),
                corrected,
                np.linalg.norm(safe - moved, axis=2).max(1),
                [self.guard.gap(a) for a in fixed],
                dovetail.rms(repeat - fixed),
                dovetail.rms(fixed - modes.points[index]),
            )
        )
        data = np.column_stack((simple, primary[:, 373:609])).astype("f")
        old, pick = self.finish(fixed, data)
        after = np.stack(
            [
                next(self.potential.adjust(a, self.beta, self.guard, steps=1))
                for a in fixed
            ]
        )
        return fixed, after, old, pick


def move(frame, points, raw):
    adjusted = np.stack(
        [frame.guard.retract(frame.potential.step(p, frame.beta), 0.80) for p in points]
    )
    x = raw.copy()
    measured = measure.empirical(frame.system, frame.pocket, adjusted)
    x[:, azimuth.KEEP] = measured[:, azimuth.KEEP]
    return adjusted, x


def all_scores(frame, points, design, secondary):
    terms = frame.potential.batch(points, False)[0].astype("f")
    a = design @ frame.rank
    b = project(design) @ secondary[:609] + terms @ secondary[609:]
    require(np.isfinite(a).all() and np.isfinite(b).all(), "Invalid score")
    return a, b


def compare(frame, raw, secondary, check):
    xyz = raw["xyz"]
    x = raw["x"].T.copy()
    s = frame.system
    primary, alternate = all_scores(frame, xyz, x, secondary)
    original = ford.Modes.select(s, xyz, primary)
    other = ford.Modes.select(s, xyz, alternate)
    require(
        np.array_equal(original.indices, check[0, :VOTE_WIDTH])
        and np.array_equal(other.indices, check[1, :VOTE_WIDTH]),
        "Changed original energies",
    )
    a, b = max(0.05, np.std(primary)), max(0.05, np.std(alternate))
    ids = np.union1d(original.indices, other.indices)
    before, first = xyz[ids], x[ids]
    mixed = (primary / a + alternate / b) * 0.5
    joint = ford.Modes.select(s, xyz, mixed)
    q = distribution(primary, a)[ids]
    t = distribution(alternate, b)[ids]
    unit = (q + t) * 0.5
    simple = weighted(before, unit, s.symmetry)
    moved, last = move(frame, before, first)
    post, post_alt = all_scores(frame, moved, last, secondary)
    flow = distribution(post, a)
    contrast = distribution(post_alt, b)
    pair = (flow + contrast) * 0.5
    together = np.concatenate([before, moved])
    features = np.concatenate([first, last])
    scores = np.r_[primary[ids], post]

    # Keep the reported energy channels on the original Truss scale. The
    # alternative vote changes support and the positions that we refine.
    results = {}
    landmarks = None
    base_pick = None
    output = None

    def apply(tag, modes, d, score, index=None):
        nonlocal landmarks, base_pick, output
        fixed, adjusted, old, pick = frame.choose(modes, d, score, index)
        if tag == "balance":
            results["truss"] = fixed[old]
            landmarks = fixed
            base_pick = pick
            output = adjusted
        results[tag] = adjusted[pick]
        results[tag + ".lead"] = adjusted[0]
        if tag in ("union", "both.scores", "both.before"):
            z = match(s, landmarks, modes)
            for margin in (0.0, 1.25):
                k = horologe.decide(z, base_pick, margin)
                results[f"agree.{tag}.{margin:g}"] = output[k]

    apply("balance", original, x, primary)
    apply("alternative", other, x, primary)
    apply("linear", joint, x, primary)
    apply("union", simple, first, primary[ids])
    # Preserve raw order even when the lower probability clamp causes a tie.
    subset = np.searchsorted(ids, original.indices)
    shifted = moved[subset]
    drift = ford.Modes(
        shifted, subset, original.preference, ford.pair_distances(shifted, s.symmetry)
    )
    require(
        np.array_equal(ids[drift.indices], original.indices),
        "Different placement order",
    )
    apply("drift", drift, last, post)
    apply("fixed", drift, last, post, dovetail.regions(original, 5))
    apply("flow", weighted(moved, flow, s.symmetry), last, post)
    apply("flow.alt", weighted(moved, contrast, s.symmetry), last, post)
    apply("flow.mix", weighted(moved, pair, s.symmetry), last, post)
    apply("two.states", weighted(together, two(q, flow), s.symmetry), features, scores)
    apply(
        "both.scores", weighted(together, two(unit, pair), s.symmetry), features, scores
    )
    apply(
        "both.before", weighted(together, two(unit, unit), s.symmetry), features, scores
    )
    require(set(results) == set(counts()), "Missing predictions")
    return results, len(ids)


def source(t, base):
    raw, _, registry, names, seal, _ = syzygy.read(t, base, base / "syzygy-fit.json")
    prior, proof = syzygy.replay(base / "syzygy", seal, names, raw)
    i = names.index(SECOND)
    expected = prior[:, [0, i]]
    s, rows, models, _, stamp = zenith.read(t, base)
    ctrl = load(base / "ephemeris/control.json")
    choices = {k: load(base / (k + ".json")) for k in ("analemma", "kepler")}
    for study in choices.values():
        require(
            study["study"] == digest(s.header)
            and study["predictions"] == digest(study["choices"]),
            "Unverified orientation weights",
        )
    picks = choices["analemma"]["choices"]["response.rings.5.first.hold1.25"]
    record = load(base / "syzygy-fit.json")["models"]
    params = {}
    for k, (train, _) in enumerate(t.folds, 1):
        score, w, force = registry[k]
        model = nocturnal.weights(k, ctrl, models, choices, train)["balance"]
        alt = w[:, i - 1]
        c = record[str(k)]["amplitudes"]["both"]
        require(
            np.array_equal(alt[609:], models[(k,)] * c), "Non-shared motion potential"
        )
        params[k] = (truss.expand(score), np.asarray(force), models[(k,)], model, alt)
    header = dict(
        orientation=digest(choices["analemma"]),
        check=stamp,
        proposals=digest(proof),
        score=seal,
        table=sha(azimuth.__file__),
        motion=libration.source(),
        selector=sha(horologe.__file__),
        modes=sha(ford.__file__),
        builder=sha(nocturnal.__file__),
        source=sha(__file__),
        training=t.provenance(),
        control=digest(ctrl),
    )
    return raw, expected, rows, ctrl, params, picks, header


def init(kit):
    global _train
    _train = packet(kit)


def one(i):
    start = monotonic()
    base, out, names, raw, expected, rows, ctrl, params, picks = _task
    r = raw[i]
    k = r["fold"]
    data = capsule.get(base / "orrery", r)
    s = chemistry.prepare(*_train.inputs(_train.ids[i]))
    rank, force, beta, model, alternate = params[k]
    frame = Frame(
        s,
        s.native(),
        libration.Potential(s),
        eddy.Field(s),
        sluice.Clearance(s),
        rank,
        force,
        beta,
        model,
        list(dovetail.SIMPLE) + ctrl["terms"][357:593],
    )
    require(
        np.array_equal(s.symmetry, data["symmetry"]) and k == rows[i]["fold"],
        "Unmatched molecule",
    )
    result, n = compare(frame, data, alternate, expected[i])
    archive = capsule.get(base / "zenith", rows[i])
    ref = archive["xyz"][~archive["fit"]][picks[i]]
    # BLAS can change the last binary digits of a projected displacement.
    # Require the same SDF as well as agreement within 1e-9 angstrom.
    deviation = float(np.max(np.abs(result["balance"] - ref)))
    require(
        ephemeris.fingerprint(s.mol, result["truss"]) == ctrl["expected"][i]
        and ephemeris.fingerprint(s.mol, result["balance"])
        == ephemeris.fingerprint(s.mol, ref)
        and deviation < 1e-9,
        f"Control mismatch at {i}",
    )
    arr = np.stack([result[name] for name in names])
    require(np.isfinite(arr).all(), "Nonfinite predictions")
    entry = capsule.put(out, i, xyz=arr)
    return dict(
        **entry,
        fold=k,
        positions=len(names),
        proposals=n,
        discrepancy=deviation,
        seconds=monotonic() - start,
    )


def run(kit, base, out, workers, subset=None, merge=None):
    global _task
    start = monotonic()
    with Training(kit) as t:
        *parts, stamp = source(t, base)
    n = len(parts[0])
    amounts = counts()
    names = list(amounts)
    out.mkdir(exist_ok=False)
    records = []
    _task = base, out, names, *parts
    if merge:
        require(not subset, "Cannot merge a subset")
        expected = {i for i in range(n)}
        for shard in merge:
            book = load(shard / "manifest.json")
            require(
                book["provenance"] == stamp
                and book["models"] == amounts
                and book["frozen"] == digest(book["rows"])
                and book["names"] == names,
                "Incompatible partition",
            )
            for r in book["rows"]:
                i = r["index"]
                require(i in expected, "Duplicate case")
                src = capsule.filename(shard, i)
                require(sha(src) == r["sha256"] and not src.is_symlink(), "Bad record")
                capsule.filename(out, i).hardlink_to(src)
                expected.remove(i)
                records.append(r)
        require(not expected, "Missing prediction")
        records.sort(key=lambda r: r["index"])
    else:
        ids = list(range(n))
        if subset is not None:
            ids = sorted(load(subset))
            require(
                len(ids) > 0
                and len(set(ids)) == len(ids)
                and min(ids) >= 0
                and max(ids) < n,
                "Bad subset",
            )
        with ProcessPoolExecutor(
            workers,
            initializer=init,
            initargs=(kit,),
            mp_context=mp.get_context("fork"),
        ) as pool:
            for j, r in enumerate(pool.map(one, ids, chunksize=2), 1):
                records.append(r)
                if j in (1, 10, len(ids)) or j % 100 == 0:
                    print(
                        j,
                        len(ids),
                        sum(a["proposals"] for a in records),
                        round(monotonic() - start, 2),
                        flush=True,
                    )
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            training=stamp["training"],
            control=stamp["control"],
            baseline="truss",
            models=amounts,
            names=names,
            rows=records,
            frozen=digest(records),
            workers=workers,
            provenance=stamp,
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    opt = p.add_mutually_exclusive_group()
    opt.add_argument("--subset", type=Path)
    opt.add_argument("--merge", type=Path, nargs="+")
    run(**vars(p.parse_args()))
