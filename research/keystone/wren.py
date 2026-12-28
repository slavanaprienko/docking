"""Wren. Compare two candidate poses with a small, printable set of rules.

Every comparison occurs within one example. Both directions have equal weight.
Export explicit split names, thresholds and additive leaf values. The evaluator
uses these rules, so no fitted library object is needed at inference.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
from scipy.special import expit
from . import assess, choose, vault
from research.tributary.kit import Training, sha


def columns(b, name):
    if name == "full":
        return tuple(b.names)
    if name == "alloy":
        return choose.define(b.names, "full")
    if name == "coarse":
        return choose.define(b.names, "coarse")
    raise ValueError(name)


def comparisons(b, rows, size, names, all_pairs):
    ids, start, sizes, which, _ = choose.packed(b, rows, size)
    low, high = np.triu_indices(size, 1)
    if not all_pairs:
        high = high[low == 0]
        low = np.zeros_like(high)
    j, z = np.nonzero(high[None, :] < sizes[:, None])
    i1, i2 = start[j] + low[z], start[j] + high[z]
    x = b.x[np.ix_(ids, b.columns(names))]
    if not np.isfinite(x).all():
        raise ValueError("Bad comparison input")
    return ids, start, sizes, which, i1, i2, x[i2] - x[i1]


def learn(b, rows, size, names, depth, steps, all_pairs):
    from sklearn.ensemble import GradientBoostingClassifier

    ids, start, sizes, which, i1, i2, x = comparisons(b, rows, size, names, all_pairs)
    good = (b.labels[ids] <= 2.0) & (b.x[ids, b.names.index("move.gap")] >= 0.75)
    take = good[i1] != good[i2]
    win = good[i2][take]
    case = which[i1[take]]
    count = np.bincount(case, minlength=len(rows))
    weight = b.weight[b.case[rows]] ** 0.5
    w = weight[case] / count[case]
    # Use a neutral initial log odds. The pair is duplicated in reverse.
    d = np.concatenate([x[take], -x[take]])
    y = np.r_[win, ~win]
    model = GradientBoostingClassifier(
        init="zero",
        learning_rate=0.15,
        n_estimators=steps,
        max_depth=depth,
        min_samples_leaf=40,
        random_state=1701,
        loss="log_loss",
    ).fit(d, y, sample_weight=np.tile(w, 2))
    return model


def rules(model, names, steps):
    out = {}

    def visit(t, k, path):
        if t.children_left[k] < 0:
            out[path + ".leaf"] = model.learning_rate * float(t.value[k, 0, 0])
        else:
            out[path + ".term"] = names[t.feature[k]]
            out[path + ".cut"] = float(t.threshold[k])
            visit(t, t.children_left[k], path + "L")
            visit(t, t.children_right[k], path + "R")

    for i, (tree,) in enumerate(model.estimators_[:steps]):
        visit(tree.tree_, 0, str(i))
    if len(out) > 500:
        raise ValueError("Rule cap exceeded")
    return out


def apply(x, names, coeff, steps):
    x = np.asarray(x, np.float32)
    score = np.zeros(len(x))
    mapping = {v: i for i, v in enumerate(names)}

    def node(path, indices):
        if path + ".leaf" in coeff:
            score[indices] += coeff[path + ".leaf"]
        else:
            j = mapping[coeff[path + ".term"]]
            left = x[indices, j].astype(float) <= coeff[path + ".cut"]
            node(path + "L", indices[left])
            node(path + "R", indices[~left])

    indices = np.arange(len(x))
    for i in range(steps):
        node(str(i), indices)
    return score


def decision(b, rows, size, terms, coeff, steps, form):
    ids, start, sizes, which, i1, i2, x = comparisons(
        b, rows, size, terms, form == "vote"
    )
    raw = 0.5 * (apply(x, terms, coeff, steps) - apply(-x, terms, coeff, steps))
    z = np.zeros(len(ids))
    if form == "vote":
        q = expit(raw) - 0.5
        np.add.at(z, i1, -q)
        np.add.at(z, i2, q)
    elif form == "direct":
        z[i2] = raw
    else:
        raise ValueError(form)
    peak = np.maximum.reduceat(z, start)
    return (
        np.minimum.reduceat(
            np.where(z == peak[which], np.arange(len(z)), len(z)), start
        )
        - start
    )


def fitfold(task):
    k, size, block, all_pairs, depth, runs = task
    b = _b
    names = columns(b, block)
    fit, check = b.fitting(_t, k)
    tree = learn(b, fit, size, names, depth, max(runs), all_pairs)
    records = []
    for steps in runs:
        spec = dict(
            block=block,
            all_pairs=all_pairs,
            depth=depth,
            limit=size,
            steps=steps,
            rate=0.15,
            min_samples_leaf=40,
        )
        coef = rules(tree, names, steps)
        for form in ("vote", "direct"):
            name = f"{block}-{size}-{'pairs' if all_pairs else 'lead'}-{depth}x{steps}-{form}"
            choice = decision(b, check, size, names, coef, steps, form)
            records.append((name, choice, coef, dict(**spec, form=form)))
    return k, b.case[check], records


def trials():
    for size, block, pairs in (
        (5, "coarse", False),
        (5, "alloy", False),
        (9, "alloy", False),
        (9, "full", True),
        (5, "coarse", True),
    ):
        for depth, runs in ((2, (15, 31, 50)), (3, (14, 22)), (6, (1,))):
            if depth == 6 and block == "full":
                continue
            for k in range(1, 6):
                yield k, size, block, pairs, depth, runs


def run(kit, root, out, extra, workers):
    global _t, _b
    import sklearn

    with Training(kit) as _t:
        _b = vault.assemble(_t, root, extra)
        assess.control(_b)
        gathered = {}
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as ex:
            for j, (k, ids, values) in enumerate(ex.map(fitfold, trials()), 1):
                for key, choice, coef, options in values:
                    if key not in gathered:
                        gathered[key] = (np.full(len(_t.ids), -1), {}, options)
                    outputs, models, spec = gathered[key]
                    if (
                        spec != options
                        or str(k) in models
                        or np.any(outputs[ids] != -1)
                    ):
                        raise ValueError("Duplicate or inconsistent fit")
                    outputs[ids] = choice
                    models[str(k)] = coef
                if j % 5 == 0:
                    print(j, "fold fits", flush=True)
        assess.audit(
            _t,
            _b,
            dict(
                wren=sha(__file__),
                sklearn=sklearn.__version__,
                choose=sha(choose.__file__),
                vault=sha(vault.__file__),
            ),
            out,
            [(key, *parts) for key, parts in gathered.items()],
            cap=2000,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--extra", type=Path, nargs="*", default=[])
    run(**vars(p.parse_args()))
