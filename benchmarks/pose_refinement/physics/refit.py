"""Refit the 0.9 geometry coefficients from the published normal equations."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from fixed_dock.refine.physics import NAMES
from fixed_dock.refine.precision import coefficients


HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "weights/refinement"
NORMAL_SHA = "cd585abfdb9046cf539e5c524871f7ad6c2784c324a7b34491bac631b4375951"
TRAINING_SHA = "8f7e12d03860a9a28319f05ba58135adb78b319111fe9983a2ec816aacb0b52d"
DEFAULT_RIDGE = .20


def checked(name, expected):
    path = HERE / name
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected training data in {name}")
    return path


def training():
    with checked("training.csv", TRAINING_SHA).open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    return len(rows), len({r["accession"] for r in rows})


def fit(ridge=DEFAULT_RIDGE):
    """Solve a diagonally regularized system in the observed feature subspace."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Use a finite positive ridge penalty")
    with np.load(checked("normal.npz", NORMAL_SHA), allow_pickle=False) as archive:
        active, upper, target = (archive[k] for k in ("feature", "upper", "target"))
    gram = np.zeros((len(active), len(active)))
    row, col = np.triu_indices(len(active))
    gram[row, col] = gram[col, row] = upper
    system = gram + np.diag(ridge * np.maximum(gram.diagonal(), .01))
    values = np.zeros(len(NAMES))
    values[active] = solve(system, target, assume_a="pos")
    residual = np.max(np.abs(system @ values[active] - target))
    if not np.isfinite(values).all() or residual >= 1.e-7:
        raise ArithmeticError("Unstable normal equation solve")
    return values, len(active), residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ridge", type=float, default=DEFAULT_RIDGE)
    parser.add_argument("--out", type=Path, help="Write a new model JSON without overwriting a file")
    args = parser.parse_args()
    if args.ridge != DEFAULT_RIDGE and not args.out:
        parser.error("Supply --out when changing the penalty")
    n, proteins = training()
    fitted, width, error = fit(args.ridge)
    print(f"Refit {width} active terms from {n} complexes on {proteins} proteins")
    print(f"Maximum absolute residual {error:.3g}")
    if args.ridge == DEFAULT_RIDGE:
        reference = coefficients(MODELS)
        np.testing.assert_allclose(fitted, reference, atol=1.e-10, rtol=1.e-8)
        print(f"Maximum coefficient difference from 0.9 {np.max(np.abs(fitted - reference)):.3g}")
    if args.out:
        spec = dict(format="fixed-dock-physics-v1", width=len(NAMES),
                    feature_sha256=sha256(json.dumps(NAMES).encode("ascii")).hexdigest(),
                    retained_complexes=n, proteins=proteins, normal_sha256=NORMAL_SHA,
                    ridge=args.ridge, coefficients=fitted.tolist())
        with args.out.open("x", encoding="utf-8") as target:
            json.dump(spec, target, indent=2, allow_nan=False)
            target.write("\n")


if __name__ == "__main__":
    main()
