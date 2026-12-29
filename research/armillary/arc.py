"""Estimate the incremental value of explicitly oriented group measurements."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from research.tributary.kit import Training, load
from . import bezel, sundog, sundial, roseglass
from .samples import require


def run(kit, base, out, joint):
    start = monotonic()
    with Training(kit) as t:
        s, values, key = sundog.read(t, base)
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
        models = {}
        choices = {}
        for mode, cols in {"control": np.array([], int), **sundog.columns()}.items():
            x = np.column_stack((prior, values[:, cols]))
            study = replace(s, x=x)
            info = dict(source=key, labels=labels, groups=cols.tolist())
            record, picks = roseglass.decisions(
                study, (len(original), np.arange(x.shape[1])), t.folds, mode, 0, info
            )
            models.update(record)
            choices.update(picks)
            print(mode, len(cols), round(monotonic() - start, 2), flush=True)
        sundial.save(out, s, __file__, models, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--joint", action="store_true")
    run(**vars(p.parse_args()))
