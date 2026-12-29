"""Vane. Use an orientation contrast score on actual six-search shortlists.

The matrix multiplication only receives single-pose measurements and frozen
weights. No measured coordinates, augmented poses or distances are inputs.
"""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from research.tributary.kit import Training, load
from . import azimuth, bezel, equinox, roseglass, sundial, sundog, vesper
from .samples import require


def apply(core, planes, beta):
    """Match the Janus descriptor order on an independently supplied pose."""
    features = np.column_stack([core, planes])
    require(
        features.shape[1] == beta.shape[0]
        and np.isfinite(features).all()
        and np.isfinite(beta).all(),
        "Bad placement features",
    )
    return features @ beta


def scores(t, s, planes, names, matrices):
    pairs = roseglass.allocation(s)
    out = np.full((len(s.x), len(names)), np.nan)
    take = s.grid[:, :9]
    cols = 13 + np.asarray(azimuth.KEEP)
    for pair in equinox.KEYS:
        mask = np.array([p == pair for p in pairs])
        train, _ = equinox.split(t, pair)
        require(
            not set(train).intersection(t.ids[i] for i in s.case[mask]),
            "Attempt to score a fitted observation",
        )
        ids = take[mask]
        ids = ids[ids >= 0]
        out[ids] = apply(s.x[np.ix_(ids, cols)], planes[ids], matrices[pair])
    require(
        np.isfinite(out[take[take >= 0]]).all()
        and np.isfinite(out).sum() == np.sum(take >= 0) * len(names),
        "Incomplete score table",
    )
    return np.nan_to_num(out, copy=False)


def ranked(grid, values):
    z = values[grid]
    z[grid < 0] = -np.inf
    require(np.isfinite(z[:, 0]).all() and not np.isnan(z).any(), "Missing first pose")
    return z.argmax(1)


def run(kit, base, out, joint):
    start = monotonic()
    with Training(kit) as t:
        s, planes, key = sundog.read(t, base)
        names, matrices, stamp = vesper.verify(t, base, base / "vesper.json")
        z = scores(t, s, planes, names, matrices)
        labels = "clearance"
        if joint:
            from . import gloaming, samples

            y, _, labels = gloaming.labels(
                base, base / "gloaming", s, samples.read(t, base / "cache")
            )
            s = replace(s, y=y)
        original = bezel.fields(load(base / "ephemeris/control.json"))["original"]
        require(len(original) == 83, "Original selector changed")
        prior = s.x[:, original]
        models, choices = {}, {}
        for j, name in enumerate(names):
            params = len(vesper.fields(name.split(".")[1]))
            info = dict(source=key, labels=labels, contrast=stamp, name=name)
            for k in (5, 9):
                raw = f"{name}.{k}.direct"
                choices[raw] = ranked(s.grid[s.check, :k], z[:, j])
                models[raw] = dict(source=info, count=915 + params)
            x = np.column_stack([prior, z[:, j]])
            record, picks = roseglass.decisions(
                replace(s, x=x),
                (len(original), np.arange(x.shape[1])),
                t.folds,
                name,
                0,
                info,
            )
            for m in record.values():
                m["count"] += params
                require(m["count"] <= 4096, "Too many fitted coefficients")
            models.update(record)
            choices.update(picks)
            print(name, params, round(monotonic() - start, 2), flush=True)
        sundial.save(out, s, __file__, models, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--joint", action="store_true")
    run(**vars(p.parse_args()))
