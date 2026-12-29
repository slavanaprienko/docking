"""Compare packing, normalized displacement and missing-contact residuals."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from research.tributary.kit import Training, load
from . import bezel, frostline, roseglass, sundial, sundog
from .samples import require


def run(kit, base, out, joint):
    start = monotonic()
    with Training(kit) as t:
        s, planes, measurements, stamp = frostline.read(t, base)
        labels = "clearance"
        if joint:
            from . import gloaming, samples

            y, _, labels = gloaming.labels(
                base, base / "gloaming", s, samples.read(t, base / "cache")
            )
            s = replace(s, y=y)
        original = bezel.fields(load(base / "ephemeris/control.json"))["original"]
        core = s.x[:, original]
        rings = planes[:, sundog.columns()["rings"]]
        arms = {
            "control": np.array([], int),
            **frostline.columns(),
            "combined": frostline.columns()["joint"],
        }
        records, choices = {}, {}
        for j, label in enumerate(frostline.METRICS):
            for mode, cols in arms.items():
                if j and mode not in ("residual", "joint", "combined"):
                    continue
                prefix = ("permuted." if j else "") + mode
                features = measurements[j][:, cols]
                x = (
                    np.column_stack((core, features, rings))
                    if mode == "combined"
                    else np.column_stack((core, features))
                )
                refit = (
                    frostline.LOCAL if mode in ("residual", "joint", "combined") else 0
                )
                info = dict(
                    source=stamp,
                    mode=mode,
                    measurements=label,
                    labels=labels,
                    local=refit,
                )
                reg, picks = roseglass.decisions(
                    replace(s, x=x),
                    (len(original), np.arange(x.shape[1])),
                    t.folds,
                    prefix,
                    0,
                    info,
                )
                for m in reg.values():
                    m["count"] += refit
                    require(m["count"] <= 4096, "Over budget")
                choices.update(picks)
                records.update(reg)
                print(prefix, len(picks), round(monotonic() - start, 2), flush=True)
        sundial.save(out, s, __file__, records, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--joint", action="store_true")
    run(**vars(p.parse_args()))
