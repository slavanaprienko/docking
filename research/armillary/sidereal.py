"""Fit a smooth pair potential to hard orientation errors.

Sidereal fits and deploys linear coefficients on a distance basis. The extra
regularizer couples nearby knots of the same chemical pair. Each parameter
can be read as a signed change in preference per observed interaction.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from research.tributary.kit import Training, digest, sha, write
from .samples import read, require
from .measure import measured
from .after import matched, recalculate
from .compass import support, contests, take


def shape(h):
    # 6 x 6 pooled prior plus one deviation for each full chemical pair.
    lig = np.array([0, 1, 2, 2, 3, 4, 3, 4, 3, 4, 5, 5, 5])
    pro = np.array([0, 1, 2, 3, 3, 3, 4, 3, 4, 5, 5, 4])
    a, b = np.nonzero(np.ones((13, 12)))
    group = lig[a] * 6 + pro[b]
    return (np.eye(36, dtype=np.float32)[group].T @ h.reshape(-1, 156, 9)).reshape(
        -1, 324
    )


def smooth(x, pools):
    # Smooth contrasts before fitting. Folding this symmetric filter back
    # into the coefficients keeps the inference representation unchanged.
    if not pools:
        return x
    m = x.reshape(-1, 9)
    y = 0.56 * m
    y[:, 1:] += 0.22 * m[:, :-1]
    y[:, :-1] += 0.22 * m[:, 1:]
    y[:, [0, 8]] += 0.22 * m[:, [0, 8]]
    return y.reshape(x.shape)


def solve(z, w, y, penalty):
    # Avoid building a dense quadratic Hessian for every fold.
    def func(beta):
        a = z @ beta
        err = np.logaddexp(0, a) - y * a
        return w @ err + 0.5 * penalty @ (beta * beta), z.T @ (
            w * (expit(a) - y)
        ) + penalty * beta

    fit = minimize(
        func,
        np.zeros(z.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=200, ftol=1.0e-10, gtol=3.0e-6),
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def basis(A, indices, parts):
    pieces = []
    for key in parts:
        if key == "coarse":
            part = smooth(shape(A["radial"][indices]), True)
        elif key == "fine":
            part = smooth(A["radial"][indices], True)
        elif key == "surface":
            part = A["empirical"][indices, 373:609]
        elif key == "compact":
            part = A["empirical"][indices, :373]
        else:
            part = A[key][indices]
        pieces.append(part)
    return np.concatenate(pieces, axis=1)


BLOCKS = dict(
    small=("shared", "coarse"),
    surface=("shared", "surface", "coarse"),
    typed=("shared", "fine"),
    chemistry=("shared", "surface", "local", "coarse", "compact"),
    pair=("shared", "local", "coarse"),
)


def train(s, a, rows, parts, reg, kind):
    i, u, v, y, w = contests(s, rows, kind)
    left, right = s.row[i, u], s.row[i, v]
    z = basis(a, right, parts) - basis(a, left, parts)
    dim = a["shared"].shape[-1]
    # Pool scale over rare contacts to avoid huge energies for chemistry
    # present in only one nested protein family.
    z = z.astype("d")
    scale = np.maximum(np.sqrt(w @ (z * z)), 0.12)
    scale[:dim] = np.maximum(np.sqrt(w @ (z[:, :dim] ** 2)), 0.005)
    z /= scale
    penalty = np.full(len(scale), reg)
    penalty[:dim] = 0.075
    val = solve(z, w, y, penalty)
    return val / scale


def run(kit, jade, root, cache, folder, out):
    with Training(kit) as t:
        s = read(t, cache)
        a = measured(s, folder)
        records, assignment = matched(t, s, jade, root)
        energy = recalculate(s, a["empirical"], records, assignment)
        valid = s.row >= 0
        common = s.common[np.maximum(s.row, 0)]
        h = support(valid, common, a["overlap"], True)
        a["shared"] = np.column_stack((h[valid], energy))
        choices, models = {}, {}
        for name, parts in BLOCKS.items():
            for reg in (0.35, 2.0):
                tag = f"{name}.{reg}"
                z = np.full((len(s.check), 19), -np.inf)
                folds = {}
                for k in range(1, 6):
                    training, test = s.split(k)
                    beta = train(s, a, training, parts, reg, "first")
                    require(len(beta) + 2593 <= 4096, "Excess coefficients")
                    folds[str(k)] = beta.tolist()
                    for begin in range(0, len(test), 256):
                        block = test[begin : begin + 256]
                        i, j = np.nonzero(valid[block])
                        ids = s.row[block[i], j]
                        z[s.case[block[i]], j] = basis(a, ids, parts) @ beta
                require(
                    np.array_equal(np.isfinite(z), valid[s.check]), "Missing prediction"
                )
                take(z, tag, choices)
                models[tag] = dict(
                    inputs=list(parts),
                    two=1594 + len(beta),
                    three=2593 + len(beta),
                    folds=folds,
                )
                print(
                    tag,
                    len(beta),
                    sum(i != 18 for i in choices[tag + ".reserve"]),
                    "changes",
                    flush=True,
                )
        write(
            out,
            dict(
                source=sha(__file__),
                cache=digest(s.certificate),
                features=sha(folder / "measure.json"),
                models=models,
                choices=choices,
                predictions=digest(choices),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "jade", "root", "cache", "folder", "out"):
        p.add_argument(field, type=Path)
    run(**vars(p.parse_args()))
