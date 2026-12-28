"""Lode fits a single linear energy with probabilities normalized within each query.

The soft loss asks for calibrated probability on plausible poses. The marginal
part rewards any good pose without forcing many near-copies to tie. The model
uses exactly Jade's 373 measurements and the same 306-coefficient force field.
"""

from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from concurrent.futures import ProcessPoolExecutor
import argparse
import multiprocessing

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize

from research.tributary.kit import Training, digest, sha, write


def distribution(z, starts, which):
    peak = np.maximum.reduceat(z, starts)
    unnormalized = np.exp(z - peak[which])
    denom = np.add.reduceat(unnormalized, starts)
    return unnormalized / denom[which], peak + np.log(denom)


@dataclass
class Likelihood:
    x: np.ndarray
    starts: np.ndarray
    which: np.ndarray
    weights: np.ndarray
    logmatch: np.ndarray
    target: np.ndarray
    diag: np.ndarray
    chol: np.ndarray

    @classmethod
    def build(cls, arrays, labels, weights, ridge):
        if not len(arrays) == len(labels) == len(weights) or not arrays or ridge <= 0:
            raise ValueError("Expected aligned fitting cases and a positive penalty")
        lengths = np.asarray([len(a) for a in arrays])
        if min(lengths) < 1 or any(n != len(d) for n, d in zip(lengths, labels)):
            raise ValueError("Incomplete pose list")
        starts = np.cumsum(lengths) - lengths
        which = np.repeat(np.arange(len(lengths)), lengths)
        y = np.concatenate(labels).astype(float)
        if not np.isfinite(y).all() or np.any(y < 0):
            raise ValueError("Invalid training labels")
        best = np.minimum.reduceat(y, starts)
        w = np.sqrt(weights) * np.exp(-0.55 * np.square(np.maximum(best - 2.0, 0.0)))
        if not np.isfinite(w).all() or np.any(w < 0) or not w.sum() > 0:
            raise ValueError("Uninformative weights")
        w /= w.sum()
        # Smoothly discount close misses. The explicit bonus favors recovery at 2 A.
        logq = -0.5 * np.square(y / 1.30) + np.log(3.0) * (y <= 2)
        target, _ = distribution(logq, starts, which)
        logq -= np.maximum.reduceat(logq, starts)[which]
        x = np.ascontiguousarray(np.concatenate(arrays), dtype=np.float32)
        if not np.isfinite(x).all() or x.ndim != 2:
            raise ValueError("Non-finite contact measurements")
        gram = np.zeros((x.shape[1], x.shape[1]))
        scale = np.sqrt(w / lengths)
        for i, n in enumerate(lengths):
            q = x[starts[i] : starts[i] + n]
            q -= q.mean(axis=0)
        for j in range(0, len(x), 16384):
            sl = slice(j, j + 16384)
            xw = x[sl] * scale[which[sl], None].astype(np.float32)
            gram += xw.T @ xw
        penalty = ridge * np.maximum(0.04, np.diag(gram))
        chol = cholesky(gram + np.diag(penalty), lower=True)
        return cls(x, starts, which, w, logq, target, penalty, chol)

    def coef(self, z):
        return solve_triangular(self.chol, z, trans="T", lower=True, check_finite=False)

    def objective(self, z, marginal):
        beta = self.coef(z)
        logits = (self.x @ beta.astype(np.float32)).astype(float)
        p, logz = distribution(logits, self.starts, self.which)
        residual = p - (1 - marginal) * self.target
        loss = logz - (1 - marginal) * np.add.reduceat(
            self.target * logits, self.starts
        )
        if marginal:
            posterior, success = distribution(
                logits + self.logmatch, self.starts, self.which
            )
            residual -= marginal * posterior
            loss -= marginal * success
        residual *= self.weights[self.which]
        grad = self.x.T @ residual.astype(np.float32) + self.diag * beta
        cost = self.weights @ loss + 0.5 * (self.diag * beta) @ beta
        return cost, solve_triangular(self.chol, grad, lower=True, check_finite=False)

    def fit(self, start, marginal):
        if not 0 <= marginal <= 1:
            raise ValueError("Invalid loss mixture")
        z = np.zeros(self.x.shape[1]) if start is None else self.chol.T @ start
        result = minimize(
            self.objective,
            z,
            args=(marginal,),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=90, ftol=2.0e-8, gtol=1.0e-5),
        )
        grad = float(np.abs(result.jac).max())
        if not np.isfinite(result.fun) or not np.isfinite(grad) or grad > 0.005:
            raise RuntimeError(f"Poor convergence {result.message} gradient={grad}")
        return self.coef(result.x), dict(
            iterations=int(result.nit), loss=float(result.fun), gradient=grad
        )


def train(job):
    fold, kit, root, dest, ridge = job
    from docking.rapids.cairn import reduce_pairs
    from research.rapids.current import registered
    from research.tributary.sample import validate_store, read_case, search_sources
    from research.tributary.training import checked_table
    from docking.tributary.observables import names

    start = monotonic()
    with Training(kit) as t:
        fit, check = t.folds[fold - 1]
        pool, rows = validate_store(root / "reach", t)
        source, refs = checked_table(root / "reach-x", t, pool, rows)
        labels, label_proof = registered(t, root / "reach")
        if (
            pool["fitted"]
            or source["features"] != names()
            or source["machine"]["source"] != search_sources()
        ):
            raise ValueError("Unexpected measurements")
        lookup = {r["id"]: r for r in refs}

        def feature(i):
            return reduce_pairs(read_case(root / "reach-x", lookup[i])["x"])

        model = Likelihood.build(
            [feature(i) for i in fit],
            [labels[i] for i in fit],
            [t.data.rows[i]["weight"] for i in fit],
            ridge,
        )
        print(
            "Fold",
            fold,
            "poses",
            len(model.x),
            "ready",
            round(monotonic() - start, 2),
            flush=True,
        )
        names_and_stats = {}
        beta = None
        for key, strength in (("soft", 0.0), ("lode", 0.75)):
            beta, stats = model.fit(beta, strength)
            names_and_stats[key] = dict(
                coefficients=beta.tolist(), stats=stats, marginal=strength
            )
            print(fold, key, stats, round(monotonic() - start, 2), flush=True)
        record = dict(
            data=t.provenance(),
            fold=fold,
            fit=digest(fit),
            check=digest(check),
            ridge=ridge,
            pool=digest(pool),
            features=digest(source),
            labels=label_proof,
            source=sha(__file__),
            models=names_and_stats,
        )
        write(dest / f"fold-{fold}.json", record)
        return digest(record)


def run(kit, root, dest, ridge, workers):
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        hashes = list(
            executor.map(train, [(k, kit, root, dest, ridge) for k in range(1, 6)])
        )
    write(
        dest / "manifest.json",
        dict(source=sha(__file__), hashes=hashes, ridge=ridge, scope="folds"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--ridge", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
