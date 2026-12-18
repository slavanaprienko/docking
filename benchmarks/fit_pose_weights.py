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


def fit(data, legacy_only=False):
    """Require near-native decoys to score below distant ones within each complex."""
    names = tuple(data["terms"])
    if names not in WEIGHT_FORMATS:
        raise ValueError("Unexpected interaction terms or order")
    reference = {*RECEPTOR_TERMS[:7], *STRAIN_TERMS[:2]}
    prior = np.array([1. if name in reference else 0. for name in names])
    training = []
    for case in data["cases"]:
        terms = np.asarray(case["features"], dtype=float)
        internal = np.asarray(case["fixed_internal"], dtype=float)
        rmsd = np.asarray(case["rmsd"], dtype=float)
        if (rmsd.ndim != 1 or terms.shape != (len(rmsd), len(names)) or internal.shape != rmsd.shape
                or not case["accession"] or not all(np.isfinite(x).all() for x in (terms, internal, rmsd))
                or np.any(rmsd < 0)):
            raise ValueError(f"Invalid training features for {case['id']}")
        good, bad = rmsd < 2.0, rmsd >= 2.5
        if good.any() and bad.any():
            delta = terms[good, None] - terms[None, bad]
            shift = internal[good, None] - internal[None, bad]
            training.append((case["accession"], delta.reshape(-1, len(names)), shift.ravel()))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--legacy-only", action="store_true", help="Fix the four new coefficients at zero for an ablation")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    weights, metrics = fit(data, args.legacy_only)
    with args.output.open("x") as stream:
        stream.write(WEIGHT_FORMATS[tuple(data["terms"])] + "\n")
        for name, value in zip(data["terms"], weights, strict=True):
            stream.write(f"{name} {value:.8f}\n")
    print(json.dumps({**metrics, "coefficients": dict(zip(data["terms"], map(float, weights), strict=True))}, indent=2))


if __name__ == "__main__":
    main()
