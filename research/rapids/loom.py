"""Fit small contact scores on one or more training-only pools.

Cross-fitted coefficients and their predictions are saved alongside hashes of
the exact check and fitting rosters. A complete fit is a different artifact
and is never accepted by the fold evaluator.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np

from docking.rapids import brim, cairn
from research.tributary import flint, training
from research.tributary.kit import Training, digest, sha, write, load
from research.tributary.sample import validate_store, read_case
from research.tributary.labels import summary
from . import current
from .cairn import load_extra


@dataclass(frozen=True)
class Alternative:
    x: np.ndarray
    y: np.ndarray
    weight: float
    measured: np.ndarray
    extra: np.ndarray | None


def check_modes(terms):
    settings = []
    for name in terms:
        scheme, scale, r, t = name.split("-")
        if scheme not in (
            "control",
            "reduced",
            "fields",
            "peaks",
            "preferences",
            "profile",
            "types",
            "cluster",
            "anchors",
        ):
            raise ValueError("Unknown physical channels")
        if scale not in ("raw", "mix", "z", "limit", "rarity"):
            raise ValueError("Unknown scaling")
        if t not in ("mixed", "registered", "smooth", "broad"):
            raise ValueError("Unknown target")
        if not 0.001 <= float(r) <= 10.0:
            raise ValueError("Regularization out of range")
        settings.append((scheme, scale, float(r), t))
    if len(terms) != len(set(terms)) or not terms:
        raise ValueError("Need distinct model definitions")
    return settings


def data(t, root, use_extra):
    pool, headers = validate_store(root, t)
    if pool["fitted"]:
        raise ValueError("Only unfitted search may be shared across folds")
    fields = root.with_name(root.name + "-x")
    features, x = training.checked_table(fields, t, pool, headers)
    labels, y = training.checked_table(
        root.with_name(root.name + "-labels"), t, pool, headers
    )
    from docking.tributary.observables import names
    from research.tributary.sample import search_sources

    if (
        features["features"] != names()
        or features["machine"]["source"] != search_sources()
    ):
        raise ValueError("Changed contact vocabulary")
    registered, fprint = current.registered(t, root)
    if use_extra:
        ext, fp = load_extra(t, root, root.with_name(root.name + "-cairn"))
    else:
        ext, fp = {}, None
    records = {}
    for name, h, row, target in zip(t.ids, headers, x, y, strict=True):
        a = read_case(fields, row)["x"]
        if (
            len(a) != h["poses"]
            or len(registered[name]) != len(a)
            or not np.isfinite(a).all()
            or len(target["rmsd"]) != len(a)
        ):
            raise ValueError("Inconsistent alternatives")
        records[name] = Alternative(
            a,
            np.asarray(target["rmsd"]),
            t.data.rows[name]["weight"],
            registered[name],
            ext.get(name),
        )
    meta = dict(
        pool=digest(pool),
        features=digest(features),
        labels=digest(labels),
        registered=fprint,
        extra=fp,
        coordinates=digest([q["sha256"] for q in headers]),
        search=pool["settings"],
    )
    return records, meta


def join(t, directories, extra):
    pieces, lineage = [], []
    for root in directories:
        rows, d = data(t, root, extra)
        pieces.append(rows)
        lineage.append(d)
    if len(set(m["pool"] for m in lineage)) != len(lineage):
        raise ValueError("Duplicate pools")
    merged = {}
    if len(pieces) == 1:
        return pieces[0], lineage
    for name in t.ids:
        records = [p.pop(name) for p in pieces]

        def combine(column):
            return np.concatenate([getattr(row, column) for row in records])

        merged[name] = Alternative(
            combine("x"),
            combine("y"),
            records[0].weight,
            combine("measured"),
            combine("extra") if extra else None,
        )
    return merged, lineage


def design(row, scheme, scale):
    if scheme == "control":
        base = row.x[:, brim.columns()]
    elif scheme == "reduced":
        base = cairn.reduce_pairs(row.x)
    else:
        base = cairn.transform(row.x, row.extra, scheme)
    return brim.relative(base, scale)


def fit_one(t, rows, setting, final=False):
    scheme, scale, ridge, target = setting
    col = ("mixed", "registered", "smooth", "broad").index(target)
    n = design(rows[t.ids[0]], scheme, scale).shape[1]
    if n > 693:
        raise ValueError("Over budget")

    def data_for(i):
        row = rows[i]
        return current.preference(row, design(row, scheme, scale), row.measured)

    equations = current.fold_equations(t, data_for, n, final=final)
    return {
        k: flint.solve_score((g, b[:, col]), ridge) for k, (g, b) in equations.items()
    }


def run(kit, base, pools, dest, terms, final=False):
    settings = check_modes(terms)
    if final and len(terms) != 1:
        raise ValueError("Choose one configuration for a full fit")
    start = monotonic()
    dest.mkdir(exist_ok=False)
    with Training(kit) as t:
        needs_extra = any(spec[0] not in ("control", "reduced") for spec in settings)
        cases, lineage = join(t, [base / n for n in pools], needs_extra)
        stages = {0: (t.ids, [])} if final else dict(enumerate(t.folds, 1))
        record = {}
        print(f"Read {len(cases)} cases in {monotonic() - start:.1f}s", flush=True)
        for name, setting in zip(terms, settings, strict=True):
            model = fit_one(t, cases, setting, final)
            picked = {}
            folds = {}
            for k, (fit, check) in stages.items():
                coef = model[k]
                folds[k] = dict(
                    fit=digest(fit), check=digest(check), coefficients=coef.tolist()
                )
                for i in check:
                    row = cases[i]
                    scores = design(row, *setting[:2]) @ coef
                    if not np.isfinite(scores).all() or i in picked:
                        raise ValueError("Invalid check prediction")
                    picked[i] = int(scores.argmax())
            if not final and set(picked) != set(t.ids):
                raise ValueError("Incomplete checks")
            values = (
                {}
                if final
                else summary(t, t.ids, [cases[i].measured[picked[i]] for i in t.ids])
            )
            artifact = dict(
                folds=folds, predictions=picked, setting=setting, metrics=values
            )
            write(dest / (name + ".json"), artifact)
            record[name] = dict(sha256=digest(artifact), metrics=values, n=len(coef))
            print(
                name,
                len(coef),
                [
                    (round(a["2"]["group"], 4), a["2"]["hits"], a["1"]["hits"])
                    for a in values.values()
                ],
                f"{monotonic() - start:.1f}s",
                flush=True,
            )
        write(
            dest / "manifest.json",
            dict(
                data=t.provenance(),
                pools=pools,
                lineage=lineage,
                final=final,
                terms=record,
                source=sha(__file__),
                fit_code=sha(current.__file__),
                reduced=sha(cairn.__file__),
                relative=sha(brim.__file__),
            ),
        )


def checked_fits(t, folder, methods):
    record = load(folder / "manifest.json")
    if (
        record["data"] != t.provenance()
        or record["final"] is not False
        or record["source"] != sha(__file__)
        or record["fit_code"] != sha(current.__file__)
        or record["reduced"] != sha(cairn.__file__)
        or record["relative"] != sha(brim.__file__)
    ):
        raise ValueError("Expected folded scores from the registered code")
    models = {}
    check_modes(methods)
    for name in methods:
        art = load(folder / (name + ".json"))
        if (
            digest(art) != record["terms"][name]["sha256"]
            or tuple(art["setting"]) != check_modes([name])[0]
            or set(art["predictions"]) != set(t.ids)
        ):
            raise ValueError("Unexpected fit or tampered prediction")
        if set(art["folds"]) != {str(k) for k in range(1, 6)}:
            raise ValueError("Check fits must be fold specific")
        for k, (fit, check) in enumerate(t.folds, 1):
            s = art["folds"][str(k)]
            if s["fit"] != digest(fit) or s["check"] != digest(check):
                raise ValueError("Incorrect fold for ranking")
        models[name] = art
    return record, models


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "base", "dest"):
        p.add_argument(n, type=Path)
    p.add_argument("--pools", nargs="+", required=True)
    p.add_argument("--terms", nargs="+", required=True)
    p.add_argument("--final", action="store_true")
    run(**vars(p.parse_args()))
