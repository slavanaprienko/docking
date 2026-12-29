"""Compare a selector fitted before and after a coordinate correction."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
from research.tributary.kit import Training, load, digest
from . import gnomon, libration, refract, roseglass, sundog, sundial, zodiac
from .samples import require


def labels(base, s):
    d, y, source = zodiac.read(base, s)
    train = s.grid[~s.held, :9]
    test = s.grid[s.held, :9]
    require(
        np.all(y[train[train >= 0]] >= 0)
        and np.all(y[test[test >= 0]] == -1)
        and np.all(np.isnan(d[test[test >= 0]])),
        "Incorrect target mask",
    )
    return replace(s, d=d, y=y), source


def setup(t, base):
    s, after, cols, ring, proof = refract.read(t, base)
    a, response, contact = gnomon.read(t, base)
    b, planes, orientation = sundog.read(t, base)
    require(digest(s.header) == digest(a.header) == digest(b.header), "Mismatched data")
    before = np.column_stack((s.x[:, cols], planes[:, ring], response))
    require(
        before.shape == after.shape and np.isfinite(before).all(),
        "Wrong representation",
    )
    s, source = labels(base, s)
    info = dict(
        contacts=contact,
        planes=orientation,
        updated=proof,
        labels=source,
        source_hash=digest(load(base / "zenith/manifest.json")),
    )
    return s, before, after, info


def variants(before, after):
    yield "original", before[:, :83]
    yield "rings", before[:, :267]
    yield "response", before
    yield "corrected", after
    yield "average", 0.5 * (before + after)
    # Keep the common vote and history exactly once.
    dynamic = np.r_[8, 10, 13 : after.shape[1]]
    yield "change", np.column_stack((before, after[:, dynamic] - before[:, dynamic]))
    yield "both", np.column_stack((before, after[:, dynamic]))


def run(kit, base, out):
    start = monotonic()
    with Training(kit) as t:
        s, before, after, info = setup(t, base)
        reference = load(base / "analemma.json")
        require(
            reference["predictions"] == digest(reference["choices"])
            and reference["study"] == digest(s.header),
            "Unverified old choices",
        )
        models = {}
        choices = {}
        for key, row in reference["choices"].items():
            if not key.startswith("response.rings."):
                continue
            tag = "previous." + key.removeprefix("response.rings.")
            n = reference["models"][key]["count"]
            choices[tag] = np.array(row)
            models[tag] = dict(
                count=n,
                previous=key,
                study=digest(reference),
                source_hash=info["source_hash"],
            )
        require(len(choices) == 12, "Missing matched controls")
        for name, x in variants(before, after):
            subset, picks = roseglass.decisions(
                replace(s, x=x), (0, np.arange(x.shape[1])), t.folds, name, 0, info
            )
            for m in subset.values():
                m["count"] += libration.WIDTH
                m["source_hash"] = info["source_hash"]
                require(m["count"] <= 4096, "Exceeded budget")
            models.update(subset)
            choices.update(picks)
            print(name, x.shape[1], round(monotonic() - start, 2), flush=True)
        sundial.save(out, s, __file__, models, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
