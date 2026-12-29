"""Roseglass. Consult a masked-site expert on fixed, doubly purged lists.

At every position, compare the proposed identity with plausible alternatives
for the same molecule. No other query is available in this inference step.
"""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import logsumexp

from research.tributary.kit import Training, digest, sha, load
from . import bezel, equinox, oculus, oriel, sundial
from .samples import require


def features(logits, kind):
    """Measure overall agreement, disagreements and support by chemical class."""
    n, m, k = logits.shape
    a = oriel.CLASSES
    require(
        k in (a, a + 1)
        and len(kind) == m
        and np.isfinite(logits).all()
        and kind.dtype.kind in "iu"
        and kind.min() >= 0
        and kind.max() < a,
        "Unknown local score",
    )
    real = logits[:, :, :a]
    norm = logsumexp(real, axis=-1)
    actual = real[:, np.arange(m), kind]
    conditional = actual - norm
    contrast = actual - real[:, :, kind].mean(-1)
    regret = actual - real.max(axis=2)
    data = [conditional, contrast, regret]
    if k > a:
        data.extend([norm - logits[:, :, a], actual - logits[:, :, a]])
    parts = []
    for d in data:
        tail = np.sort(d, axis=1)[:, : max(1, m // 5)]
        parts.extend((d.sum(1), d.mean(1), d.min(1), d.max(1), d.std(1), tail.mean(1)))
    parts.extend(conditional[:, kind == j].sum(1) for j in range(a))
    return np.column_stack(parts)


def allocation(s):
    owner = s.fold[s.check][s.case]
    require(np.array_equal(s.held, s.fold == owner), "Own fold in fit")
    return [tuple(sorted({int(a), int(b)})) for a, b in zip(owner, s.fold, strict=True)]


def aggregate(t, m, base, models):
    home = load(base / "oriel-learn/manifest.json")
    require(
        home["learning"] and home["source"] == m.source, "Wrong training measurements"
    )
    s = m.s
    stamp = oculus.source(m, digest(home))
    table, group, applied = oriel.read(m, base / "oriel", fit=False)
    require(
        home["files"]["types"] == sha(base / "oriel/types.npy"), "Mismatched identities"
    )
    pairs = allocation(s)
    records = oculus.schema(t, m)
    results = {}
    proofs = {}
    for name in oculus.TESTS:
        proof = {}
        k = oculus.classes(name)
        weights = {}
        for pair in equinox.KEYS:
            key = equinox.key(pair)
            path = models / f"{key}-{name}.json"
            beta = oculus.checked(path, records[key], name, stamp)
            require(
                not np.isin(
                    s.case[[p == pair for p in pairs]], records[key]["rows"]
                ).any(),
                "Cannot use locations seen in fitting",
            )
            proof[key] = sha(path)
            # Match the arithmetic in all comparisons without gathering slices per pose.
            w = np.zeros((oriel.WIDTH, k))
            w[oculus.columns(name)] = beta[1:]
            weights[pair] = w, beta[0]
        output = np.zeros((len(s.y), 42 if k > oriel.CLASSES else 30), np.float32)
        for h, pair in enumerate(pairs):
            i = s.case[h]
            atoms = group[m.query[i] : m.query[i + 1]]
            take = s.grid[h, :9]
            take = take[take >= 0]
            points = table[m.atoms_at[h] : m.atoms_at[h + 1]]
            w, b = weights[pair]
            val = (points @ w + b).reshape(len(take), len(atoms), k)
            output[take] = features(val, atoms)
        require(np.isfinite(output).all(), "Nonfinite predicted chemistry")
        results[name] = output
        proofs[name] = digest(proof)
        print(name, output.shape, flush=True)
    return results, dict(models=proofs, applications=applied, training=digest(home))


def decisions(s, fields, folds, mode, parameters, source):
    """Apply the original and expanded pairwise models to the identical lists."""
    models = {}
    picks = {}
    base = s.choice[s.check]
    index = np.arange(len(base))
    for limit in (5, 9):
        slots = tuple(range(limit))
        if parameters:
            first = s.grid[s.check, :limit]
            for j, key in ((0, "logp"), (6, "contrast")):
                name = f"{mode}.{limit}.{key}"
                val = s.x[first, fields[0] + j]
                val[first < 0] = -np.inf
                picks[name] = val.argmax(1)
                models[name] = dict(count=915 + parameters, source=source)
        for loss in ("pair", "first"):
            cols = fields[1]
            name = f"{mode}.{limit}.{loss}"
            value = np.full((len(base), limit), np.nan)
            n = 915 + parameters + len(cols) + 1
            require(n + 84 <= 4096, "Too many parameters")
            learned = {}
            for k in range(1, 6):
                train, check = s.split(k)
                examples = bezel.comparisons(s, train, slots, loss)
                beta = bezel.train_model(s, examples, cols, 0.04)
                value[s.case[check]] = bezel.predict(s, check, slots, cols, beta)
                learned[str(k)] = dict(
                    beta=beta.tolist(), fitting=digest(folds[k - 1][0])
                )
            require(
                np.isfinite(value[:, 0]).all()
                and not np.isnan(value).any()
                and np.isfinite(value[index, base]).all(),
                "Incomplete prediction",
            )
            choice = value.argmax(1)
            models[name] = dict(
                count=n, source=source, columns=cols.tolist(), weights=learned
            )
            picks[name] = choice
            for margin in (0.5, 1.25):
                label = f"{name}.hold{margin:g}"
                picks[label] = np.where(
                    value[index, choice] > value[index, base] + margin, choice, base
                )
                models[label] = dict(count=n + 84, base=name, margin=margin)
    return models, picks


def run(kit, base, models, out, joint):
    start = monotonic()
    with Training(kit) as t:
        m = oriel.layout(t, base)
        s = m.s
        new, proof = aggregate(t, m, base, models)
        proof["labels"] = "clearance"
        if joint:
            from . import gloaming, samples

            labels, _, stamp = gloaming.labels(
                base, base / "gloaming", s, samples.read(t, base / "cache")
            )
            proof["labels"] = stamp
            s = replace(s, y=labels)
        ctrl = load(base / "ephemeris/control.json")
        control = bezel.fields(ctrl)["original"]
        require(len(control) == 83, "Changed selector")
        table = s.x[:, control]
        methods = {}
        decisions_by_name = {}
        for name, feature in [("control", np.zeros((len(table), 0))), *new.items()]:
            data = np.column_stack([table, feature])
            size = (
                (len(oculus.columns(name)) + 1) * oculus.classes(name)
                if name != "control"
                else 0
            )
            x = replace(s, x=data)
            record, picks = decisions(
                x, (len(control), np.arange(data.shape[1])), t.folds, name, size, proof
            )
            methods.update(record)
            decisions_by_name.update(picks)
            print(name, len(record), round(monotonic() - start, 1), flush=True)
        sundial.save(out, s, __file__, methods, decisions_by_name)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "models", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--joint", action="store_true")
    run(**vars(p.parse_args()))
