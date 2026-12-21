"""Fit the shell potential on a prepared training bank."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, log_softmax
from benchmarks.gpu.check_panel import difference
from pathlib import Path
import sys


def main(D):
    D = Path(D)
    with np.load(D / "bank.npz") as z:
        x = z["x"]
        rms = z["rms"]
        hold = z["hold"]
        acc = z["acc"]
    print(x.shape, np.isfinite(rms).all(), len(set(acc[~hold])), len(set(acc[hold])))
    if set(acc[hold]) & set(acc[~hold]) or not np.isfinite(rms).all():
        raise ValueError("Invalid training split or labels")
    p = np.exp(-0.5 * (rms[~hold] / 1.25) ** 2)
    p = np.column_stack((np.ones(len(p)), p))
    p /= p.sum(1, keepdims=True)
    _, ii, n = np.unique(acc[~hold], return_counts=True, return_inverse=True)
    weights = n[ii] ** (-0.5)
    weights /= weights.mean()
    p *= weights[:, None]
    result = {}
    for channels in (1, 3):
        X = x[~hold, :, :channels].reshape(len(p) * 25, -1).astype(float)

        def fun(w):
            s = (X @ w).reshape(-1, 25)
            reg = w.reshape(-1, 9)
            diff = np.diff(reg, axis=1, append=0.0)
            loss = (
                -(p * log_softmax(s, axis=1)).sum()
                + 4 * np.sum(w * w)
                + 10 * np.sum(diff**2)
            )
            grad = (
                X.T @ (softmax(s, axis=1) * weights[:, None] - p).ravel()
                + 8 * w
                - 20 * np.diff(diff, axis=1, prepend=0.0).ravel()
            )
            return loss, grad

        fit = minimize(
            fun,
            np.zeros(X.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 100},
        )
        print(channels, fit.nit, fit.fun, flush=True)
        np.save(D / f"w{channels}.npy", fit.x.reshape(channels, 10, 10, 9))
        result[channels] = x[hold, 1:, :channels].reshape(hold.sum(), 24, -1) @ fit.x

    def hits(s):
        idx = np.argsort(-s, axis=1, kind="stable")
        r = np.take_along_axis(rms[hold], idx, 1)
        return r[:, 0] < 2, (r[:, :9] < 2).any(1)

    for prior in [0, 0.5]:
        vals = [
            hits(s - prior * np.log(np.arange(1, 25)))
            for s in [result[1] * 0, result[1], result[3]]
        ]
        print(
            prior,
            [(a.sum(), b.sum()) for a, b in vals],
            difference(vals[2][0], vals[1][0], acc[hold]),
            difference(vals[2][0], vals[0][0], acc[hold]),
        )


if __name__ == "__main__":
    main(sys.argv[1])
