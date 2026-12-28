"""Fit Cartesian forces for the recovery thresholds on query-generated poses.

This module handles the training labels. Only the fitted force arrays cross
the boundary to the held-out predictor. A case excluded by purging never
contributes a normalization, a label or a coordinate to the fit in that fold.
"""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from time import monotonic

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit
from docking.tributary import chemistry, eddy
from docking.keystone import isobar
from research.tributary import eddy as fit_eddy
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import (
    packet,
    read_case,
    run_jobs,
    numeric_save,
    validate_store,
    read_jobs,
)
from research.rapids import current
from research.quartz import pools


def materialize(job):
    kit, root, out, key, stages = job
    t = packet(kit)
    s = chemistry.prepare(*t.inputs(key))
    y = np.asarray(t.targets.example(t.data, key).coordinates)
    field = eddy.Field(s)
    selected = []
    for stage, row, dist in stages:
        if row["id"] != key or len(dist) != row["poses"]:
            raise ValueError("Bad motion training list")
        pts = read_case(root / stage, row)["xyz"]
        # Cover good placements, high-energy-ranked poses and near misses.
        close = np.flatnonzero(dist < 3.6)
        use = np.unique(
            np.r_[
                close[:4],
                np.argsort(dist, kind="stable")[:2],
                np.argsort(np.abs(dist - 2.0), kind="stable")[:3],
            ]
        )
        for i in use:
            x = pts[i]
            target, d = fit_eddy.closest(x, y, s.symmetry)
            if d > 3.6:
                continue
            j, q, basis = isobar.project(field, x)
            scale = np.sqrt(len(x))
            offset = (target - x).ravel() / scale
            match = q.T @ offset
            unexplained = max(0.0, d * d - float(match @ match))
            selected.append((basis / scale, match, d, unexplained))
    axes = min(3 * len(s.ligand), 6 + len(s.hinges))
    a = np.asarray([v[0] for v in selected], dtype="f").reshape(-1, axes, eddy.WIDTH)
    b = np.asarray([v[1] for v in selected], dtype="f").reshape(-1, axes)
    residual = np.asarray([v[3] for v in selected], float)
    observed = np.asarray([v[2] for v in selected], float)
    if not np.allclose((b * b).sum(1) + residual, observed**2, atol=2e-6):
        raise ValueError("Motion decomposition changed RMSD")
    fp = numeric_save(
        out / (key + ".npz"), a=a, b=b, residual=residual, observed=observed
    )
    return dict(id=key, sha256=fp, poses=len(a), axes=axes)


def build(kit, root, out, workers):
    with Training(kit) as t:
        templates = []
        provenance = {}
        for stage in pools.POOLS:
            meta, rows = validate_store(root / stage, t)
            if meta["fitted"]:
                raise ValueError("Disallowed training source")
            labels, stamp = current.registered(t, root / stage)
            provenance[stage] = dict(input=digest(meta), labels=stamp)
            templates.append([(stage, r, labels[r["id"]]) for r in rows])
        jobs = [
            (kit, root, out, k, stages)
            for k, stages in zip(t.ids, zip(*templates, strict=True), strict=True)
        ]
        out.mkdir(exist_ok=False)
        rows = run_jobs(jobs, materialize, out, workers)
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Missing training records")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                pools=provenance,
                source=sha(__file__),
                projection=sha(isobar.__file__),
                field=sha(eddy.__file__),
                jobs_sha256=digest(rows),
            ),
        )
        print("training displacements", sum(r["poses"] for r in rows), flush=True)


def records(t, folder):
    proof = load(folder / "manifest.json")
    rows = read_jobs(folder)
    if (
        proof["data"] != t.provenance()
        or proof["source"] != sha(__file__)
        or proof["projection"] != sha(isobar.__file__)
        or proof["field"] != sha(eddy.__file__)
        or proof["jobs_sha256"] != digest(rows)
        or [r["id"] for r in rows] != t.ids
    ):
        raise ValueError("Changed motion source")
    return {r["id"]: read_case(folder, r) for r in rows}


def packet_loss(move, start, owner, b, residual, weight, goal):
    # Bound the moved ligand's mean-square step. Its derivative couples the
    # motion axes of the same pose. Separate poses are independent.
    length = np.add.reduceat(move * move, start)
    shrink = 1.0 / np.sqrt(1.0 + length / 0.50**2)
    diff = move * shrink[owner] - b
    r2 = np.add.reduceat(diff * diff, start) + residual
    slope = np.full(len(r2), 0.07)
    cost = slope * r2
    for center, tau, factor in goal:
        x = expit((center**2 - r2) / tau)
        cost -= factor * x
        slope += factor / tau * x * (1.0 - x)
    ds = 2.0 * (weight * slope)[owner] * diff
    normal = np.add.reduceat(ds * move, start) * shrink**3 / 0.50**2
    return weight @ cost, ds * shrink[owner] - move * normal[owner]


class Forces:
    def __init__(self, t, records, fit):
        arrays = []
        basis = []
        target = []
        resid = []
        weight = []
        d = []
        for key in fit:
            r = records[key]
            n, m = r["b"].shape
            if not n:
                continue
            arrays.extend([m] * n)
            basis.append(r["a"].reshape(-1, eddy.WIDTH))
            target.append(r["b"].ravel())
            resid.append(r["residual"])
            weight.extend([np.sqrt(t.data.rows[key]["weight"]) / n] * n)
            d.extend(r["observed"])
        self.start = np.cumsum(np.r_[0, arrays[:-1]])
        self.owner = np.repeat(np.arange(len(arrays)), arrays)
        self.axis = np.minimum(
            2, (np.arange(len(self.owner)) - self.start[self.owner]) // 3
        )
        self.b = np.concatenate(target).astype(float)
        self.residual = np.concatenate(resid)
        self.weight = np.asarray(weight) * np.exp(-0.5 * (np.asarray(d) / 2.4) ** 2)
        self.weight /= self.weight.sum()
        self.a = np.concatenate(basis)

    def models(self, separate):
        loc = (
            [np.flatnonzero(self.axis == k) for k in range(3)]
            if separate
            else [slice(None)]
        )
        xs = [self.a[i] for i in loc]
        pre = []
        diag = []
        first = []
        for z, idx in zip(xs, loc, strict=True):
            w = self.weight[self.owner[idx]]
            design = z * np.sqrt(w[:, None]).astype(np.float32)
            gram = (design.T @ design).astype(float)
            penalty = 0.035 * np.maximum(np.diag(gram), np.mean(np.diag(gram)) * 0.02)
            chol = cholesky(gram + np.diag(penalty), lower=True)
            y = (z.T @ (w * self.b[idx]).astype("f")).astype(float)
            initial = solve_triangular(chol, y, lower=True)
            pre.append(chol)
            diag.append(penalty)
            first.append(initial)

        def beta(coefs):
            return [
                solve_triangular(c, v, lower=True, trans="T", check_finite=False)
                for c, v in zip(pre, coefs.reshape(len(pre), -1), strict=True)
            ]

        def loss(coefs, goals):
            w = beta(coefs)
            move = np.zeros(len(self.b))
            for idx, x, v in zip(loc, xs, w, strict=True):
                move[idx] = x @ v.astype("f")
            value, du = packet_loss(
                move, self.start, self.owner, self.b, self.residual, self.weight, goals
            )
            grad = []
            for idx, x, v, c, pen in zip(loc, xs, w, pre, diag, strict=True):
                z = (x.T @ du[idx].astype("f")).astype(float)
                value += 0.5 * pen @ (v * v)
                grad.append(
                    solve_triangular(c, z + pen * v, lower=True, check_finite=False)
                )
            return value, np.concatenate(grad)

        model = {}
        init = np.concatenate(first)
        for name, goals in (
            ("least", ()),
            ("both", ((2.0, 1.0, 1.0), (1.0, 0.4, 0.25))),
            ("edge", ((2.0, 0.50, 1.0), (1.0, 0.22, 0.20))),
        ):
            stats = {}
            if goals:
                fit = minimize(
                    loss,
                    init,
                    args=(goals,),
                    jac=True,
                    method="L-BFGS-B",
                    options=dict(maxiter=70, ftol=1.0e-9, gtol=1.0e-6),
                )
                if not np.isfinite(fit.fun):
                    raise ValueError("Failed force optimization")
                stats = dict(
                    loss=float(fit.fun),
                    steps=int(fit.nit),
                    converged=bool(fit.success),
                    gradient=float(np.max(np.abs(fit.jac))),
                )
                init = fit.x
            w = np.array(beta(init))
            if not separate:
                w = w[0]
            key = ("split" if separate else "joint") + "-" + name
            model[key] = dict(
                coefficients=w.tolist(), parameters=int(w.size), stats=stats
            )
        return model


def trainfold(k):
    start = monotonic()
    fit, check = _t.folds[k - 1]
    if set(fit) & set(check):
        raise ValueError("Leaky force model")
    field = Forces(_t, _inputs, fit)
    models = field.models(False)
    models.update(field.models(True))
    print(
        "Fold",
        k,
        len(field.b),
        "coordinates",
        round(monotonic() - start, 1),
        flush=True,
    )
    return str(k), dict(fit=digest(fit), check=digest(check), models=models)


def fit(kit, root, out, workers):
    global _t, _inputs
    with Training(kit) as _t:
        _inputs = records(_t, root)
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            fields = dict(pool.map(trainfold, range(1, 6)))
        write(
            out,
            dict(
                data=_t.provenance(),
                source=sha(__file__),
                input=digest(load(root / "manifest.json")),
                method=sha(isobar.__file__),
                folds=fields,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    (fit if a.fit else build)(a.kit, a.root, a.out, a.workers)
