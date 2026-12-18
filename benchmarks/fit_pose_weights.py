#!/usr/bin/env python3
"""Fit nonnegative Fixed Dock interaction coefficients on native pose decoys."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


RECEPTOR_TERMS = (
    "steric", "dispersion", "hydrophobic", "metal_coordination", "salt_attraction", "charge_repulsion",
    "hydrogen_bond", "backbone_hydrogen_bond", "aromatic_packing", "polar_burial", "charged_burial",
)
STRAIN_TERMS = ("ligand_nonbonded", "ligand_torsion", "ligand_one_four")
CONTACT_TERMS = ("short_range_contact", "long_range_contact", "hydrophobic_plateau")
SATURATION_TERMS = ("dispersion_saturation", "hydrophobic_saturation")
ADDITIVE_TERMS = (*RECEPTOR_TERMS, *CONTACT_TERMS, *STRAIN_TERMS)
TERMS = (*RECEPTOR_TERMS, *CONTACT_TERMS, *SATURATION_TERMS, *STRAIN_TERMS)
WEIGHT_FORMATS = {RECEPTOR_TERMS: "FDWEIGHTS1", RECEPTOR_TERMS + STRAIN_TERMS: "FDWEIGHTS2",
                  ADDITIVE_TERMS: "FDWEIGHTS3", TERMS: "FDWEIGHTS4"}


def training_pairs(data, names, bad_threshold, *, require_zero_internal=False):
    training = []
    for case in data["cases"]:
        terms = np.asarray(case["features"], dtype=float)
        internal = np.asarray(case["fixed_internal"], dtype=float)
        rmsd = np.asarray(case["rmsd"], dtype=float)
        if (rmsd.ndim != 1 or terms.shape != (len(rmsd), len(names)) or internal.shape != rmsd.shape
                or not case["accession"] or not all(np.isfinite(x).all() for x in (terms, internal, rmsd))
                or np.any(rmsd < 0)):
            raise ValueError(f"Invalid training features for {case['id']}")
        if require_zero_internal and np.any(internal != 0):
            raise ValueError(f"Prior refit requires zero fixed_internal offsets for {case['id']}")
        good, bad = rmsd < 2.0, rmsd >= bad_threshold
        if good.any() and bad.any():
            delta = terms[good, None] - terms[None, bad]
            shift = internal[good, None] - internal[None, bad]
            training.append((case["accession"], delta.reshape(-1, len(names)), shift.ravel()))
    return training


def fit(data, legacy_only=False):
    """Require near-native decoys to score below distant ones within each complex."""
    names = tuple(data["terms"])
    if names not in WEIGHT_FORMATS:
        raise ValueError("Unexpected interaction terms or order")
    reference = {*RECEPTOR_TERMS[:7], *STRAIN_TERMS[:2]}
    prior = np.array([1. if name in reference else 0. for name in names])
    training = training_pairs(data, names, 2.5)
    groups = Counter(accession for accession, _, _ in training)
    if len(groups) < 2:
        raise ValueError("Need ranked pose pairs from at least two receptor accessions")

    design = np.vstack([delta for _, delta, _ in training])
    fixed = np.concatenate([shift for _, _, shift in training])
    importance = np.concatenate([
        np.full(len(shift), 1.0 / (len(shift) * groups[accession] * len(groups)))
        for accession, _, shift in training
    ])

    def objective(weights):
        logits = (design @ weights + fixed) / 1.5
        penalty = weights - prior
        loss = importance @ np.logaddexp(0, logits) + 0.04 * (penalty @ penalty)
        gradient = design.T @ (importance * expit(logits)) / 1.5 + 0.08 * penalty
        return loss, gradient

    bounds = [(0.5, 3.0)] + [(0.15, 3.0)] * 6 + [(0., 0. if legacy_only else 3.)] * 4
    if names in (ADDITIVE_TERMS, TERMS):
        bounds.extend([(0., 0. if legacy_only else 3.)] * len(CONTACT_TERMS))
    if names == TERMS:
        bounds.extend([(0., 0. if legacy_only else 3.)] * len(SATURATION_TERMS))
    if names[-len(STRAIN_TERMS):] == STRAIN_TERMS:
        bounds.extend([(1., 1.), (1., 1.), (0., 0.)] if legacy_only else [(0.5, 5.), (0.15, 6.), (0., 4.)])
    result = minimize(objective, prior, method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 250})
    if not result.success:
        raise RuntimeError(str(result.message))
    return result.x, {
        "weighted_complexes": len(training), "receptor_accessions": len(groups), "pairs": len(fixed),
        "legacy_loss": float(objective(prior)[0]), "fitted_loss": float(result.fun),
    }


def validate_prior(prior):
    values = np.asarray(prior, dtype=float)
    if (values.shape != (len(TERMS),) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 20) or values[0] <= 0):
        raise ValueError("Prior must have finite native coefficients from 0 to 20 and positive steric weight")
    return values


def read_prior(path):
    """Read native FDWEIGHTS1–4 into the complete term order."""
    tokens = path.read_text(encoding="utf-8").split()
    formats = {fmt: names for names, fmt in WEIGHT_FORMATS.items()}
    if not tokens or tokens[0] not in formats:
        raise ValueError("Expected a prior coefficient file in FDWEIGHTS1–4 format")
    names = formats[tokens[0]]
    if len(tokens) != 1 + 2 * len(names) or set(tokens[1::2]) != set(names):
        raise ValueError(f"Expected every {tokens[0]} coefficient exactly once")
    weights = {name: float(value) for name, value in zip(tokens[1::2], tokens[2::2], strict=True)}
    default_internal = dict.fromkeys(STRAIN_TERMS[:2], 1.0)
    return validate_prior([weights.get(name, default_internal.get(name, 0.0)) for name in TERMS])


def refit_prior(data, prior):
    """Refit receptor terms around a native prior while holding saturation and strain fixed."""
    if tuple(data["terms"]) != TERMS:
        raise ValueError("Prior refit requires the complete FDWEIGHTS4 interaction term order")
    prior = validate_prior(prior)
    training = training_pairs(data, TERMS, 2.0, require_zero_internal=True)
    if not training:
        raise ValueError("Need at least one complex with both successful and unsuccessful poses")

    design = np.vstack([delta for _, delta, _ in training])
    importance = np.concatenate([np.full(len(delta), 1.0 / len(delta)) for _, delta, _ in training])

    def objective(weights):
        logits = design @ weights
        penalty = weights - prior
        loss = importance @ np.logaddexp(0, logits) + penalty @ penalty
        gradient = design.T @ (importance * expit(logits)) + 2 * penalty
        return loss, gradient

    fitted_terms = RECEPTOR_TERMS + CONTACT_TERMS
    bounds = [(0., 2.)] * len(fitted_terms) + [(value, value) for value in prior[len(fitted_terms):]]
    bounds[0] = (0.6, 1.5)
    bounds[4:6] = [(0.25, 2.)] * 2
    result = minimize(objective, prior, method="L-BFGS-B", jac=True, bounds=bounds)
    if not result.success:
        raise RuntimeError(str(result.message))
    return result.x, {
        "weighted_complexes": len(training), "receptor_accessions": len({a for a, _, _ in training}),
        "pairs": len(design), "prior_loss": float(objective(prior)[0]), "fitted_loss": float(result.fun),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--legacy-only", action="store_true", help="Fix the four new coefficients at zero for an ablation")
    mode.add_argument("--refit-prior", type=Path, help="Refit receptor terms around an existing native coefficient file")
    args = parser.parse_args()
    try:
        data = json.loads(args.data.read_text())
        if args.refit_prior is None:
            weights, metrics = fit(data, args.legacy_only)
            precision = ".8f"
        else:
            weights, metrics = refit_prior(data, read_prior(args.refit_prior))
            precision = ".9g"
        with args.output.open("x") as stream:
            stream.write(WEIGHT_FORMATS[tuple(data["terms"])] + "\n")
            for name, value in zip(data["terms"], weights, strict=True):
                stream.write(f"{name} {value:{precision}}\n")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps({**metrics, "coefficients": dict(zip(data["terms"], map(float, weights), strict=True))}, indent=2))


if __name__ == "__main__":
    main()
