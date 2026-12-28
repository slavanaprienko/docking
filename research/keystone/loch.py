"""Loch. Do confinement and solvent screening improve six-search ranking?

Compare terms separately, together, and alongside contact area. Preserve the
double exclusions and evaluate selected coordinates in a separate process.
"""

import argparse
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
from docking.keystone import bellows, tidepool, filament
from research.tributary.kit import Training, write, digest, sha
from research.tributary.training import checked_table
from research.tributary.sample import numeric_save, read_case
from research.rapids import delta
from . import spandrel, undertow, choose, braid, optic, anchor


def designs(names):
    core = choose.SIMPLE + choose.COARSE
    patch = tuple("skin.patch." + k for k in braid.PATCH)
    water = tuple(tidepool.NAMES)
    motion = tuple(bellows.NAMES)
    pair = tuple(k for k in water if ".pair." in k)
    balance = tuple(
        k for k in motion if k.split(".")[-1] in ("rigid", "hinges", "relief", "worst")
    )
    loss = tuple(k for k in motion if k.endswith((".rigid", ".rotation", ".hinges")))
    mixed = optic.vocabulary(names)["mixed"]
    settings = {
        "core": core + patch,
        "freedom": core + patch + loss,
        "spring": core + patch + balance,
        "elastic": core + motion,
        "charge": core + patch + pair,
        "field": core + patch + water,
        "joint": core + water + balance,
        "packed": core + patch + pair + balance,
        "extended": mixed + motion + water,
    }
    for name, terms in settings.items():
        cap = 2000 if name == "extended" else 999
        if (
            len(terms) + 916 > cap
            or len(set(terms)) != len(terms)
            or set(terms) - set(names)
        ):
            raise ValueError("Wrong restraint channels")
        for how, limit, reg in (
            ("duel", 5, 0.10),
            ("pair", 9, 0.10),
            ("ridge", 5, 0.14),
        ):
            yield (
                f"{name}-{how}-{limit}",
                choose.Trial(name, how, reg, limit, cap=cap),
                terms,
            )


def run(kit, root, out):
    with Training(kit) as t:
        b, positions, _ = spandrel.assemble(t, root)
        m, rows = delta.records(t, root / "mantle")
        h, terms = checked_table(root / "undertow", t, m, rows)
        control, prior = delta.records(t, root / "spandrel")
        if h["code"] != undertow.code() or control["source"] != sha(spandrel.__file__):
            raise ValueError("Unexpected extra measurements")
        extra = []
        for item, r in zip(terms, rows, strict=True):
            v = read_case(root / "undertow", item)["x"]
            if (
                v.shape != (r["poses"], 80)
                or item["poses"] != r["poses"]
                or not np.isfinite(v).all()
            ):
                raise ValueError("Unmatched table")
            extra.append(v)
        b.names += h["code"]["names"]
        b.x = np.column_stack((b.x, np.concatenate(extra)))
        fits = {}
        select = {}
        for key, cfg, cols in designs(b.names):
            choice, coef = choose.exercise(t, b, cfg, cols)
            fits[key] = dict(
                rule=asdict(cfg),
                coefficients=coef,
                columns=cols,
                parameters=916 + len(cols),
            )
            select[key] = choice
            print(key, int((choice > 0).sum()), flush=True)
        out.mkdir(exist_ok=False)
        rec = dict(
            source=sha(__file__), prior=b.reference, measurements=digest(h), models=fits
        )
        write(out / "fits.json", rec)
        saved = []
        with (out / "jobs.jsonl").open("x") as stream:
            for j, (i, r, xyz, inc) in enumerate(
                zip(t.ids, b.held, positions, prior, strict=True)
            ):
                a = b.x[b.start[r] : b.start[r] + b.size[r]]
                k = int(b.fold[r])
                chosen = []
                for name, spec in fits.items():
                    at = filament.pick(
                        a, b.names, spec["coefficients"][str(k)], spec["rule"]["limit"]
                    )
                    if at != select[name][j]:
                        raise ValueError("Inconsistent orientation")
                    chosen.append(at)
                old = read_case(root / "spandrel", inc)["xyz"]
                for key in ("core-duel-5", "core-pair-9", "core-ridge-5"):
                    anchor.verify(xyz[select[key][j]], old[control["names"].index(key)])
                fp = numeric_save(out / (i + ".npz"), xyz=xyz[chosen])
                gaps = (a[chosen, b.names.index("move.gap")] >= 0.75).tolist()
                row = dict(
                    id=i,
                    fold=k,
                    poses=len(chosen),
                    sha256=fp,
                    steric=gaps,
                    choices=chosen,
                )
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                saved.append(row)
        costs = {k: v["parameters"] for k, v in fits.items()}
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                models=digest(rec),
                control=digest(control),
                names=list(fits),
                parameters=costs,
                jobs_sha256=digest(saved),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    run(**vars(p.parse_args()))
