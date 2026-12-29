"""Keep the candidate coordinates fixed when testing sensitivity to a box."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from research.tributary.kit import Training, load, digest
from . import bezel, caliper, coronet, roseglass, sundog, sundial
from .samples import require


def stress(s, folds, data, model, source, names, tag):
    picks, records = {}, {}
    study = replace(s, x=data)
    for n in (5, 9):
        for mode in ("first", "pair"):
            base = f"{tag}.{n}.{mode}"
            fitted = model[base]
            require(
                fitted["source"] == source
                and fitted["columns"] == list(range(data.shape[1])),
                "Unexpected model",
            )
            v = np.full((len(s.check), n), np.nan)
            for k in range(1, 6):
                coeff = fitted["weights"][str(k)]
                require(
                    coeff["fitting"] == digest(folds[k - 1][0]), "Wrong fitting cases"
                )
                _, held = s.split(k)
                v[s.case[held]] = bezel.predict(
                    study,
                    held,
                    tuple(range(n)),
                    np.asarray(fitted["columns"]),
                    np.asarray(coeff["beta"]),
                )
            for suffix, a in coronet.decide(study, v).items():
                name = base + suffix
                label = names + "." + name
                picks[label] = a
                records[label] = dict(base=name, count=model[name]["count"], test=names)
    return records, picks


def run(kit, base, out):
    start = monotonic()
    with Training(kit) as t:
        s, ring, x, proof = caliper.read(t, base)
        original = bezel.fields(load(base / "ephemeris/control.json"))["original"]
        prior = s.x[:, original]
        planes = ring[:, sundog.columns()["rings"]]
        variants = {
            "control": np.array([], int),
            **caliper.Box.columns(),
            "combined": caliper.Box.columns()["all"],
        }
        records, choices = {}, {}
        for tag, cols in variants.items():
            first = prior if tag != "combined" else np.column_stack([prior, planes])
            value = np.column_stack([first, x[0][:, cols]])
            source = dict(observations=proof, input=tag)
            model, picks = roseglass.decisions(
                replace(s, x=value),
                (len(original), np.arange(value.shape[1])),
                t.folds,
                tag,
                0,
                source,
            )
            if tag in ("all", "combined"):
                for j, label in enumerate(caliper.STRESS[1:], 1):
                    data = np.column_stack([first, x[j][:, cols]])
                    a, b = stress(s, t.folds, data, model, source, label, tag)
                    records.update(a)
                    choices.update(b)
            records.update(model)
            choices.update(picks)
            print(tag, len(picks), round(monotonic() - start, 1), flush=True)
        sundial.save(out, s, __file__, records, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
