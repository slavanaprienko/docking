"""Longitude. Is it enough to fill the cavity, or does the atom type matter?"""

import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
from research.tributary.kit import Training, load, digest
from . import bezel, sextant, sundial
from .samples import require


def designs(ctrl, offset):
    ordinary = bezel.fields(ctrl)
    core = ordinary["original"]
    mixed = np.r_[core, ordinary["alt"]]
    probe = offset + np.arange(sextant.WIDTH)
    matrix = probe[: sextant.SITES].reshape(len(sextant.ROLES), -1)
    volume = matrix[0, [0, 2, 3, 6, 8]]
    occupied = matrix[:, 0]
    pocket = matrix[1:][:, [1, 3, 4, 9]].ravel()
    all_sites = matrix.ravel()
    for number, features in ((1, core), (3, mixed)):
        for name, extra in (
            ("plain", np.empty(0, int)),
            ("volume", volume),
            ("occupied", occupied),
            ("polar", pocket),
            ("sites", all_sites),
        ):
            yield number, name, np.r_[features, extra]
        if number == 3:
            yield number, "votes", np.r_[features, probe]
            yield number, "fragments", np.unique(np.r_[ordinary["mixture"], probe])


def run(kit, base, cache, out):
    with Training(kit) as t:
        s = sundial.read(t, cache)
        probe = sextant.read(s, base / "sextant")
        control = load(base / "ephemeris/control.json")
        stamp = digest(load(base / "sextant/index.json"))
        require(
            digest(control) == load(base / "azimuth/manifest.json")["control"],
            "Different model",
        )
        source = s.x.shape[1]
        s = replace(s, x=np.column_stack((s.x, probe)))
        models = {}
        choices = {}
        pairs = {}
        for count, name, fields in designs(control, source):
            p = 0 if count == 1 else 3
            slots = bezel.PROPOSALS[p]
            n = 306 + 609 * count + len(fields) + 1
            require(n + 84 <= 4096, "Too many coefficients")
            for loss in ("first", "pair"):
                label = f"{count}.{name}.{loss}"
                z = np.full((len(t.ids), len(slots)), np.nan)
                coef = {}
                for k in range(1, 6):
                    fit, test = s.split(k)
                    if (k, p, loss) not in pairs:
                        pairs[k, p, loss] = bezel.comparisons(s, fit, slots, loss)
                    beta = bezel.train_model(s, pairs[k, p, loss], fields, 0.04)
                    coef[str(k)] = beta.tolist()
                    z[s.case[test]] = bezel.predict(s, test, slots, fields, beta)
                require(
                    not np.isnan(z).any() and np.isfinite(z[:, 0]).all(),
                    "No predictions",
                )
                alt = z.argmax(1)
                choices[label] = alt
                models[label] = dict(
                    count=n, columns=fields.tolist(), folds=coef, probe=stamp
                )
                truss = s.choice[s.check]
                i = np.arange(len(t.ids))
                for margin in (0.5, 1.25):
                    key = f"{label}.hold{margin:g}"
                    select = z[i, alt] > z[i, truss] + margin
                    choices[key] = np.where(select, alt, truss)
                    models[key] = dict(count=n + 84, base=label, margin=margin)
                print(label, n, int(np.sum(alt != truss)), flush=True)
        sundial.save(out, s, __file__, models, choices)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "cache", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
