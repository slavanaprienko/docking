"""Optic. Contrast pose confidence with within-query ranking on identical lists.

Only nested fit examples supply labels. Store outer predictions before reading
any physical assessments. A confidence is estimated from the fitting proxy
(distance and steric clearance) and is checked against the full joint event.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing
from pathlib import Path

import numpy as np
from scipy.special import expit

from research.tributary.kit import Training, digest, sha, write
from . import braid, beacon, choose


def vocabulary(names):
    def family(*groups):
        return tuple(
            n for n in names if n.startswith(tuple("skin." + g + "." for g in groups))
        )

    patch = family("patch")
    face = family("facing")
    pressure = tuple(
        "skin.pressed." + key
        for key in ["all", "oil", "aromatic", "acceptor", "donor", "conflict"]
    )
    contacts = tuple(k for k in names if k.startswith(("polar.", "skin.", "response.")))
    if len(patch) != 32 or len(face) != 14 or len(contacts) != 236:
        raise ValueError("Wrong terms for refinement")
    local = choose.COARSE + patch + face + family("pressed")
    blocks = {
        "local": local,
        "mixed": choose.SIMPLE + choose.COARSE + patch + face + pressure,
        "rings": choose.SIMPLE + family("facing", "pressed", "near", "tight", "dry"),
        "layers": choose.SIMPLE
        + choose.COARSE
        + family("facing", "dry", "wet")
        + tuple("skin.patch." + k for k in braid.PATCH),
        "physical": contacts,
        "joint": choose.SIMPLE + contacts,
    }
    for key, cols in blocks.items():
        if (
            set(cols) - set(names)
            or len(set(cols)) != len(cols)
            or braid.BASE + len(cols) + 1
            > (2000 if key in ("physical", "joint") else 999)
        ):
            raise ValueError("Wrong compact dictionary")
    return blocks


def designs(names):
    for key, cols in vocabulary(names).items():
        if key in ("mixed", "layers", "rings"):
            for how, reg, limit in (
                ("ridge", 0.14, 5),
                ("duel", 0.10, 5),
                ("pair", 0.10, 9),
            ):
                yield f"{key}-{how}-{limit}", choose.Trial(key, how, reg, limit), cols
        if key in ("local", "mixed", "physical", "joint"):
            for c in (0.0, 0.15, 1.0):
                yield f"{key}-prob-{c:g}", beacon.Settings(key, contrast=c), cols


def probability(t, b, spec, cols):
    choices = np.full(len(t.ids), -1, dtype=int)
    probs = np.full(len(b.x), np.nan)
    priors = np.full(len(t.ids), np.nan)
    models = {}
    for fold in range(1, 6):
        train, held = b.fitting(t, fold)
        ids, start, sizes, owner, _ = choose.packed(b, train, spec.limit)
        x = b.x[np.ix_(ids, b.columns(cols))].astype(float)
        y = (b.labels[ids] <= 2.0) & (b.x[ids, b.names.index("move.gap")] >= 0.75)
        beta, rate = beacon.train(x, y, start, sizes, owner, spec)
        models[str(fold)] = dict(zip(["intercept", *cols], beta.tolist(), strict=True))
        ids, start, _, owner, _ = choose.packed(b, held, spec.limit)
        x = b.x[np.ix_(ids, b.columns(cols))].astype(float)
        z = beta[0] + x @ beta[1:]
        if np.isfinite(probs[ids]).any() or not np.isfinite(z).all():
            raise ValueError("Duplicate or invalid predictions")
        probs[ids] = expit(z)
        peak = np.maximum.reduceat(z, start)
        choices[b.case[held]] = (
            np.minimum.reduceat(
                np.where(z == peak[owner], np.arange(len(ids)), len(ids)), start
            )
            - start
        )
        priors[b.case[held]] = rate
    ids, *_ = choose.packed(b, b.held, 9)
    if (
        (choices < 0).any()
        or not np.isfinite(priors).all()
        or not np.isfinite(probs[ids]).all()
    ):
        raise ValueError("Incomplete query coverage")
    return choices, models, probs[ids], priors


def fit(job):
    key, cfg, cols = job
    score = {}
    if isinstance(cfg, choose.Trial):
        take, coef = choose.exercise(_t, _b, cfg, cols)
    else:
        take, coef, prob, base = probability(_t, _b, cfg, cols)
        score = {"prob": prob.tolist(), "prior": base.tolist()}
    n = braid.BASE + len(cols) + 1
    if not all(len(v) + braid.BASE == n for v in coef.values()):
        raise ValueError("Wrong parameter count")
    model = dict(settings=asdict(cfg), columns=cols, parameters=n, coefficients=coef)
    if (take >= _b.size[_b.held]).any():
        raise ValueError("Index exceeds orientation list")
    print(key, n, int((take > 0).sum()), flush=True)
    return key, model, dict(choice=take.tolist(), **score)


def run(kit, root, out, workers):
    global _t, _b
    with Training(kit) as _t:
        _b, _ = braid.assemble(_t, root)
        tasks = list(designs(_b.names))
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            fits = list(pool.map(fit, tasks))
        info = dict(
            **_b.reference,
            optic=sha(__file__),
            probability=sha(beacon.__file__),
            models={k: m for k, m, _ in fits},
        )
        if len(info["models"]) != len(tasks):
            raise ValueError("Duplicate design")
        data = dict(
            models=digest(info),
            size=_b.size[_b.held].tolist(),
            rmsd=_b.labels[choose.packed(_b, _b.held, 9)[0]].tolist(),
            predictions={k: pred for k, _, pred in fits},
        )
        out.mkdir(exist_ok=False)
        write(out / "fits.json", info)
        write(out / "outer.private.json", data)
        write(
            out / "manifest.json",
            dict(data=_t.provenance(), models=digest(info), predictions=digest(data)),
        )
        print("Predictions sealed", len(fits), digest(info), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("kit", "root", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
