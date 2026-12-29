"""Export the fitting-fold scores for comparing Jade, Surface and Truss.

A fitting proposal for model A on a case from B uses weights trained
only on the permitted intersection. Copy no validation or release artifacts.
"""

from pathlib import Path
import argparse
import numpy as np
from research.tributary.kit import Training, digest, load, sha, write
from . import after, equinox, samples
from .samples import require


def key(pair):
    return equinox.key(tuple(sorted(set(pair))))


def run(kit, base, jade, root, out):
    with Training(kit) as t:
        store = samples.read(t, base / "cache")
        prior, by_row = after.matched(t, store, jade, root)
        ctrl = load(base / "ephemeris/control.json")
        bundle = load(base / "equinox.json")
        require(
            ctrl["data"] == t.provenance()
            and bundle["source"] == sha(equinox.__file__),
            "Wrong control",
        )
        table = {}
        for which, (surface, short) in prior.items():
            label = key(which)
            weights = bundle["models"][label]
            fitting, _ = equinox.split(t, tuple(sorted(set(which))))
            require(weights["fit"] == digest(fitting), "Unexpected outer fit")
            table[label] = dict(
                surface=surface.tolist(),
                jade=short.tolist(),
                reach=weights["weights"]["reach"],
                fit=digest(fitting),
            )
        require(len(table) == 15, "Incomplete intersections")
        write(
            out,
            dict(
                data=t.provenance(),
                code=sha(__file__),
                registry=sha(after.__file__),
                assignments=digest(by_row.tolist()),
                cache=digest(store.certificate),
                first=digest(bundle),
                scores=table,
            ),
        )
        print(
            "Registered",
            len(table),
            "sets of coefficients and",
            len(by_row),
            "assignments",
        )


def read(t, base, old, model):
    book = load(base / "chronicle.json")
    require(
        book["code"] == sha(__file__)
        and book["registry"] == sha(after.__file__)
        and book["data"] == t.provenance()
        and book["cache"] == digest(old.certificate)
        and book["first"] == digest(load(base / "equinox.json")),
        "Different initial scores",
    )
    require(
        np.array_equal(old.case, model.case)
        and np.array_equal(old.outer, model.held)
        and np.array_equal(old.fold, model.fold)
        and np.array_equal(old.weight, model.weight),
        "Different purged populations",
    )
    assignment = np.sort(
        np.column_stack((model.fold, model.fold[model.check][model.case])), axis=1
    )
    require(book["assignments"] == digest(assignment.tolist()), "Wrong training blocks")
    require(set(book["scores"]) == {key(z) for z in equinox.KEYS}, "Wrong fold fits")
    for pair in equinox.KEYS:
        fit, _ = equinox.split(t, pair)
        item = book["scores"][key(pair)]
        require(
            item["fit"] == digest(fit)
            and len(item["reach"]) == len(item["surface"]) == 609
            and len(item["jade"]) == 373,
            "Different scoring function",
        )
    return assignment, book["scores"], digest(book)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "base", "jade", "root", "out"):
        p.add_argument(field, type=Path)
    run(**vars(p.parse_args()))
