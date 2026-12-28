"""Beacon. Estimate per-pose correctness and measure calibration after selection.

A pose-only model can operate on one placed molecule. A context model also
knows how other candidates in the same search scored. The optional relative
loss asks the score to distinguish near competitors within each example.
Calibration and selection are evaluated separately, on the purged check side.
"""

from pathlib import Path
from dataclasses import dataclass, asdict
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.stats import rankdata

from research.tributary.kit import Training, sha, write
from . import choose, assess, vault


@dataclass(frozen=True)
class Settings:
    block: str
    contrast: float = 0.0
    ridge: float = 0.005
    transform: bool = False
    include_center: bool = True
    limit: int = 9


def design(b, spec, rows):
    ids, start, sizes, owner, rank = choose.packed(b, rows, spec.limit)
    names = [k for k in b.names if k.startswith("after.")]
    if spec.block != "plain":
        names.extend(
            k for k in b.names if k.startswith(("polar.", "response.", "skin."))
        )
    if not spec.include_center:
        names = [n for n in names if not n.startswith("after.pose.")]
    if spec.block in ("context", "contrast"):
        names.extend(k for k in b.names if k.startswith(("move.", "vote.", "parts.")))
    elif spec.block not in ("plain", "pose"):
        raise ValueError(spec.block)
    vals = b.x[np.ix_(ids, b.columns(names))].astype(float)
    if spec.transform:
        vals = np.column_stack([vals, np.arcsinh(vals)])
        names = names + ["asinh." + k for k in names]
    if spec.block in ("context", "contrast"):
        vals = np.column_stack((vals, rank == 0, np.log1p(rank)))
        names += ["first", "order"]
    if spec.block == "contrast":
        mean = np.add.reduceat(vals, start) / sizes[:, None]
        vals = np.column_stack([vals, vals - mean[owner]])
        names += ["delta." + k for k in names]
    if len(set(names)) != len(names) or not np.isfinite(vals).all():
        raise ValueError("Invalid score inputs")
    return ids, start, sizes, owner, names, vals


def objective(beta, z, y, weight, starts, owner, conditional, target, ridge):
    scores = beta[0] + z @ beta[1:]
    val = weight @ (np.logaddexp(0.0, scores) - scores * y)
    d = (expit(scores) - y) * weight
    if conditional is not None:
        prob, normalizer = choose.prob(scores, starts, owner)
        val += conditional @ normalizer - (conditional[owner] * target) @ scores
        d += conditional[owner] * (prob - target)
    grad = z.T @ d
    val += 0.5 * ridge * (beta[1:] @ beta[1:])
    return val, np.r_[d.sum(), grad + ridge * beta[1:]]


def train(x, y, start, sizes, owner, spec):
    # Scaling belongs to this fit only. Fold the transform into the single
    # vector before export. The held-out predictor never estimates statistics.
    n = len(sizes)
    weights = (1.0 / (n * sizes))[owner]
    center = weights @ x
    z = x - center
    scale = np.sqrt(np.maximum(1.0e-6, weights @ (z * z)))
    z /= scale
    prevalence = float(weights @ y)
    if not 0.0 < prevalence < 1.0:
        raise ValueError("Degenerate Bernoulli targets")
    y = y.astype(float)
    conditional = target = None
    if spec.contrast:
        count = np.add.reduceat(y, start)
        use = (count > 0) & (count < sizes)
        conditional = use * (spec.contrast / max(1, use.sum()))
        target = y / np.maximum(1, count[owner])
    fit = minimize(
        objective,
        np.r_[logit(prevalence), np.zeros(z.shape[1])],
        args=(z, y, weights, start, owner, conditional, target, spec.ridge),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=550, ftol=1e-10, gtol=5e-8),
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    slopes = fit.x[1:] / scale
    return np.r_[fit.x[0] - center @ slopes, slopes], prevalence


def exercise(t, b, spec):
    models = {}
    selected = np.full(len(t.ids), -1, int)
    rates = np.full(len(t.ids), np.nan)
    outputs = np.full(len(b.x), np.nan)
    for fold in range(1, 6):
        fit, check = b.fitting(t, fold)
        ids, start, sizes, owner, names, x = design(b, spec, fit)
        # The inner fitting lists have distances and a local clash diagnostic.
        # The physical-check ledger is for outer evaluation only.
        good = (b.labels[ids] <= 2.0) & (b.x[ids, b.names.index("move.gap")] >= 0.75)
        beta, prevalence = train(x, good, start, sizes, owner, spec)
        models[str(fold)] = dict(zip(["intercept", *names], beta.tolist(), strict=True))
        ids, start, sizes, owner, features, x = design(b, spec, check)
        if names != features or np.any(np.isfinite(outputs[ids])):
            raise ValueError("Overlapping or reordered inputs")
        log_odds = beta[0] + x @ beta[1:]
        outputs[ids] = expit(log_odds)
        max_score = np.maximum.reduceat(log_odds, start)
        selected[b.case[check]] = (
            np.minimum.reduceat(
                np.where(log_odds == max_score[owner], np.arange(len(ids)), len(ids)),
                start,
            )
            - start
        )
        rates[b.case[check]] = prevalence
    if (selected < 0).any() or not np.isfinite(rates).all():
        raise ValueError("Missing predictions")
    ids, start, sizes, owner, _ = choose.packed(b, b.held, spec.limit)
    return selected, models, outputs[ids], rates


def reliability(p, y, base):
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Invalid probabilities")
    y = np.asarray(y, float)
    label = np.minimum(9, (p * 10).astype(int))
    bins = []
    for k in range(10):
        mask = label == k
        if mask.any():
            bins.append(
                [k, int(mask.sum()), float(p[mask].mean()), float(y[mask].mean())]
            )
    n = len(y)
    a = y.sum()
    auc = (y @ rankdata(p) - a * (a + 1) / 2) / (a * (n - a)) if 0 < a < n else None
    return dict(
        n=n,
        positives=int(a),
        average=float(p.mean()),
        brier=float(np.mean((y - p) ** 2)),
        prevalence_brier=float(np.mean((y - base) ** 2)),
        log_loss=float(-np.log(np.clip(np.where(y, p, 1 - p), 1e-12, 1)).mean()),
        auc=float(auc) if auc is not None else None,
        bins=bins,
        calibration_error=sum(count * abs(pred - rate) for _, count, pred, rate in bins)
        / n,
    )


def diagnostics(b, chosen, prob, prior, spec):
    _, start, sizes, owner, rank = choose.packed(b, b.held, spec.limit)
    offset = np.cumsum(np.r_[0, b.size[b.held][:-1]])
    y = b.joint[offset[owner] + rank]
    if not np.array_equal(y[start + chosen], assess.observations(b, chosen)[0]):
        raise ValueError("Different selected outcomes")
    masks = {
        "all": np.ones(len(y), bool),
        "first": rank == chosen[owner],
        "jade": rank == 0,
    }
    return {
        task: {
            name: reliability(prob[q], y[q], prior[owner[q]])
            for name, mask in masks.items()
            for q in [mask & (b.task[owner] == task)]
        }
        for task in ("cross", "redock")
    }


def tasks():
    for block in ["plain", "pose", "context", "contrast"]:
        for mix in [0.0, 0.15, 1.0]:
            for transform in [False, True]:
                if (block == "contrast" and transform) or (
                    block == "plain" and mix == 0.15
                ):
                    continue
                yield Settings(block, contrast=mix, transform=transform)
    for block in ["pose", "context"]:
        yield Settings(block, include_center=False)
        yield Settings(block, contrast=0.15, ridge=0.05)


def contest(spec):
    name = f"{spec.block}-{spec.contrast:.2g}-{spec.ridge:.3g}"
    if spec.transform:
        name += "-sat"
    if not spec.include_center:
        name += "-local"
    chosen, models, pred, prior = exercise(_t, _b, spec)
    diag = diagnostics(_b, chosen, pred, prior, spec)
    print(name, round(diag["cross"]["all"]["auc"], 4), flush=True)
    return (name, chosen, models, asdict(spec)), diag


def run(kit, root, out, extra, workers):
    global _b, _t
    with Training(kit) as _t:
        _b = vault.assemble(_t, root, extra)
        assess.control(_b)
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as ex:
            results = list(ex.map(contest, tasks()))
        assess.audit(
            _t,
            _b,
            dict(
                beacon=sha(__file__),
                vault=sha(vault.__file__),
                choose=sha(choose.__file__),
            ),
            out,
            [r for r, _ in results],
            cap=2000,
        )
        write(
            out.with_suffix(".calibration.json"),
            dict(
                source=sha(__file__),
                study=sha(out),
                scores={r[0]: d for r, d in results},
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--extra", type=Path, nargs="*", default=[])
    run(**vars(p.parse_args()))
