"""Combine scores only after replaying each expert's original predictions."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, digest, sha, load
from . import arc, bezel, oculus, oriel, roseglass, sundog, sundial
from .samples import require


def decide(s, values):
    incumbent = s.choice[s.check]
    ix = np.arange(len(incumbent))
    require(
        values.shape[0] == len(incumbent)
        and (incumbent >= 0).all()
        and np.isfinite(values[ix, incumbent]).all()
        and not np.isnan(values).any(),
        "No confidence for incumbent",
    )
    chosen = values.argmax(1)
    out = {"": chosen}
    advantage = values[ix, chosen] - values[ix, incumbent]
    for margin in (0.5, 1.25):
        out[f".hold{margin:g}"] = np.where(advantage > margin, chosen, incumbent)
    return out


def replay(s, folds, model, name, n, source):
    values = np.full((len(s.check), n), np.nan)
    b = model["models"][name]
    require(
        b["source"] == source and b["columns"] == list(range(s.x.shape[1])),
        "Changed features",
    )
    for k in range(1, 6):
        fit = b["weights"][str(k)]
        _, held = s.split(k)
        require(fit["fitting"] == digest(folds[k - 1][0]), "Model fit on wrong cases")
        values[s.case[held]] = bezel.predict(
            s, held, tuple(range(n)), np.asarray(b["columns"]), np.asarray(fit["beta"])
        )
    for key, result in decide(s, values).items():
        require(
            np.array_equal(model["choices"][name + key], result),
            "Failed to reproduce a previous decision",
        )
    return values


def data(t, base, s, oracle):
    new, proof = roseglass.aggregate(t, oracle, base, base / "oculus")
    proof["labels"] = "clearance"
    prior = bezel.fields(load(base / "ephemeris/control.json"))["original"]
    common = s.x[:, prior]
    ring, measurements, key = sundog.read(t, base)
    group = sundog.columns()["rings"]
    require(
        np.array_equal(s.grid, ring.grid) and s.header == ring.header,
        "Mismatched lists",
    )
    components = {}
    for name, family, table, source, procedure in (
        ("occupancy", "roseglass", new["occupancy"], proof, roseglass),
        (
            "rings",
            "arc",
            measurements[:, group],
            dict(source=key, labels="clearance", groups=group.tolist()),
            arc,
        ),
    ):
        record = load(base / (family + ".json"))
        require(
            record["predictions"] == digest(record["choices"])
            and record["code"] == sha(procedure.__file__)
            and record["study"] == digest(s.header),
            "Different fitted selector",
        )
        components[name] = (
            replace(s, x=np.column_stack([common, table])),
            record,
            source,
        )
    combined = np.column_stack((common, new["occupancy"], measurements[:, group]))
    return components, replace(s, x=combined)


def run(kit, base, out):
    with Training(kit) as t:
        m = oriel.layout(t, base)
        s = m.s
        pieces, combined = data(t, base, s, m)
        parameters = (len(oculus.columns("occupancy")) + 1) * oculus.classes(
            "occupancy"
        )
        source = {k: digest(v[1]) for k, v in pieces.items()}
        picks = {}
        models = {}
        for n in (5, 9):
            slots = tuple(range(n))
            for mode in ("first", "pair"):
                parts = []
                count = 915
                for key, (study, model, columns) in pieces.items():
                    name = f"{key}.{n}.{mode}"
                    v = replay(study, t.folds, model, name, n, columns)
                    parts.append(v)
                    count += model["models"][name]["count"] - 915
                z = np.full_like(parts[0], np.nan)
                fits = {}
                cols = np.arange(combined.x.shape[1])
                for k in range(1, 6):
                    train, held = s.split(k)
                    pairs = bezel.comparisons(combined, train, slots, mode)
                    weights = bezel.train_model(combined, pairs, cols, 0.04)
                    z[s.case[held]] = bezel.predict(
                        combined, held, slots, cols, weights
                    )
                    fits[str(k)] = dict(
                        beta=weights.tolist(), fit=digest(t.folds[k - 1][0])
                    )
                for tag, values, size, coefficients in (
                    ("average", (parts[0] + parts[1]) * 0.5, count, {}),
                    ("union", z, 915 + parameters + len(cols) + 1, fits),
                ):
                    require(size + 84 <= 4096, "Exceeds deployment budget")
                    name = f"{tag}.{n}.{mode}"
                    for key, a in decide(s, values).items():
                        picks[name + key] = a
                        models[name + key] = (
                            dict(count=size + 84, base=name, margin=float(key[5:]))
                            if key
                            else dict(count=size, weights=coefficients, source=source)
                        )
                print(n, mode, len(picks), flush=True)
        sundial.save(out, s, __file__, models, picks)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
