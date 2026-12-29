"""Transit. Use one independent vote per search and learn the cost of a switch.

Each expert can support an orientation even when it reports a different
pose first. The credibility of a matching pose depends on the score gap
inside the search that proposed it. Alternative sources use the same atom
correspondence and are never aligned by a rigid fit.
"""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit
from research.tributary.kit import Training, digest
from . import polaris, sundial, mariner
from .samples import require


def votes(grid, common, pairs):
    """One max per source. A repeated identical proposal cannot add support."""
    valid = grid >= 0
    sources = []
    for start in (0, 9, 18):
        slots = slice(start, start + 9)
        scores = common[np.maximum(grid[:, slots], 0), 0]
        scores = np.where(valid[:, slots], scores - scores[:, :1], -np.inf)
        relative = np.minimum(scores[:, None, :], 0.0)
        d = pairs[:, :, slots]
        parts = []
        for j, scale in ((0, 0.72), (0, 1.6), (1, 1.1), (2, 0.3), (3, 0.32), (4, 0.30)):
            dist = -d[..., j] * 0.5 / (scale**2) if j < 2 else (d[..., j] - 1) / scale
            z = np.max(dist + relative, axis=2)
            parts.extend([np.exp(dist[:, :, 0]), np.exp(z), np.maximum(-6.0, z)])
        sources.append(np.stack(parts, axis=2))
    return np.concatenate(sources, axis=-1)[valid]


def transform(s, geom, desc):
    grid = s.grid
    row, slot = np.nonzero(grid >= 0)
    channel = slot // 9
    source = grid[row, channel * 9]
    common = s.x[:, :13]
    relative = common - common[source]
    # Components on adjusted poses. Terms absent from an old fit are zero.
    energy = s.x[:, 13:52]
    deviation = common - common[grid[row, 0]]
    anchors = np.column_stack(
        (
            slot > 0,
            channel == 1,
            channel == 2,
            slot == 9,
            slot == 18,
            np.log1p(slot % 9),
        )
    )
    marginal = np.column_stack(
        (anchors, common, relative[:, [0, 2, 3, 8]], energy[:, [0, 13, 26]])
    )
    # Candidate features on one set of inputs. Two refinements by the same
    # engine may compete. A single list cannot endorse itself twice.
    whole = []
    for j in range(0, len(grid), 1200):
        whole.append(votes(grid[j : j + 1200], common, geom[j : j + 1200]))
    evidence = np.concatenate(whole)
    role = evidence.reshape(len(row), 3, 6, 3)
    relevant = role[:, :, 0:2, 1].mean(axis=2)
    own = relevant[np.arange(len(row)), channel]
    other = (relevant.sum(1) - own) / 2
    polar = role[:, :, 4:, 1].mean(axis=(1, 2))
    volume = role[:, :, 3, 1].mean(axis=1)
    # Continuous interaction terms allow weight on a repeated spatial
    # agreement to depend on chemistry, size and flexibility of this query.
    factors = desc[s.case[row]][:, [0, 2, 5, 8, 10, 11, 12, 24, 28, -10]]
    core = np.column_stack(
        (
            deviation[:, 0],
            deviation[:, 3],
            deviation[:, 8],
            other,
            other * other,
            polar,
            polar - volume,
            polar * other,
        )
    )
    mixed = (core[:, :, None] * factors[:, None, :]).reshape(len(row), -1)
    extras = np.column_stack((s.x[:, 52:132], s.x[:, 132 + 373 : 132 + 609]))
    common2 = np.column_stack((marginal, energy[:, 1:], core))
    # Keep a single design with explicit term indices for each ablation.
    fields = dict(
        base=marginal,
        components=common2[:, marginal.shape[1] :],
        spatial=evidence.reshape(len(row), 3, 6, 3)[:, :, :3].reshape(len(row), -1),
        contacts=evidence.reshape(len(row), 3, 6, 3)[:, :, 3:].reshape(len(row), -1),
        inputs=mixed,
        sites=extras,
    )
    keep = {}
    first = 0
    for k, f in fields.items():
        keep[k] = np.arange(first, first + f.shape[1])
        first += f.shape[1]
    return np.column_stack(list(fields.values())).astype("f"), keep


def contests(s, rows, depth, kind):
    grid = s.grid[rows]
    allowed = np.arange(27) % 9 < depth
    active = (grid >= 0) & allowed
    y = s.y[np.maximum(grid, 0)]
    require(np.all(y[active] >= 0), "Held labels in fitting")
    mask = (y[:, :, None] != y[:, None, :]) & active[:, :, None] & active[:, None, :]
    if kind == "first":
        i, b = np.nonzero(mask[:, 0])
        a = np.zeros(len(i), int)
    else:
        i, a, b = np.nonzero(np.triu(mask, 1))
    require(len(i) > 0, "No discordant observations")
    mass = np.sqrt(s.weight[rows[i]])
    v = 1.0 / np.sqrt(1 + (a % 9) + (b % 9))
    if kind == "case":
        mass *= v / np.bincount(i, v)[i]
    elif kind in ("first", "pair"):
        mass *= v / np.maximum(active.sum(1)[i] - 1, 1)
    else:
        raise ValueError("Unknown pair loss")
    return grid[i, a], grid[i, b], y[i, b].astype(float), mass / mass.sum()


def fit(x, examples, cols, reg):
    a, b, y, w = examples
    diff = x[np.ix_(b, cols)].astype(float) - x[np.ix_(a, cols)]
    scale = np.sqrt(np.maximum(1.0e-6, w @ (diff * diff)))
    scale[:5] = 1.0
    diff /= scale
    rates = np.full(len(scale), reg)
    rates[:5] *= 0.1
    rates[6] *= 0.10
    metric = (diff.T * w) @ diff * 0.2 + np.diag(rates)
    u = solve_triangular(np.linalg.cholesky(metric).T, np.eye(len(rates)))
    k = diff @ u
    penalty = u.T @ (rates[:, None] * u)

    def obj(v):
        z = k @ v
        q = penalty @ v
        return w @ (np.logaddexp(0, z) - y * z) + 0.5 * v @ q, k.T @ (
            w * (expit(z) - y)
        ) + q

    out = minimize(
        obj,
        np.zeros(k.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=200, gtol=1.0e-7, ftol=1.0e-11),
    )
    require(out.success, str(out.message))
    return (u @ out.x) / scale


def trials():
    for mode in ("base", "spatial", "agree", "chemical", "adaptive", "sites"):
        for depth in (5, 9):
            for loss in ("first", "pair"):
                yield mode, depth, loss, 0.06
        yield mode, 5, "case", 0.06
    for mode in ("spatial", "chemical", "adaptive"):
        for reg in (0.015, 0.25):
            yield mode, 5, "pair", reg


def select(keep, mode):
    ablations = dict(
        base=("base",),
        spatial=("base", "spatial"),
        agree=("base", "spatial", "contacts"),
        chemical=("base", "spatial", "contacts", "components"),
        adaptive=("base", "spatial", "contacts", "components", "inputs"),
        sites=("base", "spatial", "contacts", "components", "sites"),
    )
    return np.concatenate([keep[k] for k in ablations[mode]])


def publish(picks, models, s, trial, z, record):
    require(np.isfinite(z[:, 0]).all() and not np.isnan(z).any(), "No winner")
    trial_index = z.argmax(1)
    original = s.choice[s.check]
    idx = np.arange(len(original))
    picks[trial] = trial_index
    models[trial] = record
    for limit in (0.6, 1.4):
        name = f"{trial}.hold{limit:g}"
        change = z[idx, trial_index] > z[idx, original] + limit
        picks[name] = np.where(change, trial_index, original)
        models[name] = dict(count=record["count"] + 84, base=trial, margin=limit)


def run(kit, base, cache, out, joint=False):
    start = monotonic()
    with Training(kit) as t:
        require(cache.resolve() == (base / "polaris").resolve(), "Different table")
        s, g, _, _ = polaris.study(t, base, joint=joint)
        desc, stamp = mariner.read(t, base / "mariner.json")
        x, fields = transform(s, g, desc)
        require(len(x) == len(s.y) and np.isfinite(x).all(), "Bad inputs")
        s = replace(s, x=x)
        picks = {}
        models = {}
        controls = {}
        for mode, depth, loss, reg in trials():
            label = f"{mode}.{depth}.{loss}.{reg:g}"
            cols = select(fields, mode)
            count = polaris.BASE + len(cols)
            require(count + 84 <= 4096, "Model too large")
            z = np.full((len(t.ids), 27), -np.inf)
            coef = {}
            for k in range(1, 6):
                a, b = s.split(k)
                if (k, depth, loss) not in controls:
                    controls[k, depth, loss] = contests(s, a, depth, loss)
                beta = fit(x, controls[k, depth, loss], cols, reg)
                grid = s.grid[b]
                valid = (grid >= 0) & (np.arange(27) % 9 < depth)
                i, j = np.nonzero(valid)
                z[s.case[b[i]], j] = x[np.ix_(grid[valid], cols)] @ beta
                coef[str(k)] = beta.tolist()
            publish(
                picks,
                models,
                s,
                label,
                z,
                dict(
                    count=count,
                    folds=coef,
                    descriptors=stamp,
                    columns=cols.tolist(),
                    schema=digest(list(fields)),
                ),
            )
            print(
                label,
                count,
                int(sum(picks[label] != s.choice[s.check])),
                round(monotonic() - start, 1),
                flush=True,
            )
        sundial.save(out, s, __file__, models, picks)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--joint", action="store_true")
    run(**vars(p.parse_args()))
