"""Analemma. Predict preferred orientations from energy or mobility."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from research.tributary.kit import Training, load, digest
from . import bezel, gloaming, gnomon, libration, roseglass, samples, sundial, sundog
from .samples import require


def versions(x, measurements, planes):
    fields = gnomon.indices()
    ring = sundog.columns()["rings"]
    yield "control", x, 0
    yield "ring", np.column_stack((x, planes[:, ring])), 0
    for name, cols in fields.items():
        extra = measurements[:, cols]
        yield name, np.column_stack((x, extra)), libration.WIDTH
        yield (
            name + ".rings",
            np.column_stack((x, planes[:, ring], extra)),
            libration.WIDTH,
        )


def run(kit, base, out):
    start = monotonic()
    with Training(kit) as t:
        s, array, key = gnomon.read(t, base)
        copy, planes, proof = sundog.read(t, base)
        require(digest(s.header) == digest(copy.header), "Missing alignment")
        del copy
        y, _, labels = gloaming.labels(
            base, base / "gloaming", s, samples.read(t, base / "cache")
        )
        s = replace(s, y=y)
        original = bezel.fields(load(base / "ephemeris/control.json"))["original"]
        require(len(original) == 83, "Different control")
        prior = s.x[:, original]
        reference = load(base / "arcjoint.json")
        old = reference["choices"]
        require(
            reference["predictions"] == digest(old)
            and reference["study"] == digest(s.header),
            "Different baseline choices",
        )
        models, choices = {}, {}
        for tag, x, n in versions(prior, array, planes):
            info = dict(motion=key, labels=labels, rings=proof, block=tag)
            record, picks = roseglass.decisions(
                replace(s, x=x),
                (len(original), np.arange(x.shape[1])),
                t.folds,
                tag,
                0,
                info,
            )
            for k, v in record.items():
                if n == 0:
                    ref = k if tag == "control" else k.replace("ring.", "rings.", 1)
                    require(
                        np.array_equal(old[ref], picks[k]), "Changed control decisions"
                    )
                v["count"] += n
                require(v["count"] <= 4096, "Too many parameters")
            models.update(record)
            choices.update(picks)
            print(tag, x.shape[1], round(monotonic() - start, 2), flush=True)
        sundial.save(out, s, __file__, models, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
