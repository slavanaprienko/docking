"""Summarize fixed-profile geometric recovery in the paired human pose archives."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "results/comparison"
ARMS = ("default", "thorough", "thorough_fitted", "iterative", "iterative_fitted")
ENDPOINTS = ("first", "top9")


def exact_mcnemar(wins, losses):
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    lower_tail = sum(math.comb(discordant, count) for count in range(min(wins, losses) + 1))
    return min(1.0, 2.0 * lower_tail / (2 ** discordant))


def score_pair(rows, arm, endpoint, draws):
    delta = np.array([int(row["arms"][arm][endpoint]) - int(row["arms"]["vina"][endpoint])
                      for row in rows])
    wins, losses = int(np.sum(delta == 1)), int(np.sum(delta == -1))
    differences_pp = 100 * delta[draws].mean(axis=1)
    return {
        "paired_accessions": len(rows),
        "native_hits": sum(row["arms"][arm][endpoint] for row in rows),
        "vina_hits": sum(row["arms"]["vina"][endpoint] for row in rows),
        "native_only": wins,
        "vina_only": losses,
        "both_hit": sum(row["arms"][arm][endpoint] and row["arms"]["vina"][endpoint] for row in rows),
        "both_miss": sum(not (row["arms"][arm][endpoint] or row["arms"]["vina"][endpoint]) for row in rows),
        "difference_pp": float(100 * delta.mean()),
        "paired_bootstrap_95_ci_pp": np.quantile(differences_pp, [0.025, 0.975]).tolist(),
        "exact_mcnemar_p": exact_mcnemar(wins, losses),
    }


def index_panel(rows, name, expected_size):
    panel = [row for row in rows if row["panel"] == name]
    indexed = {row["accession"]: row for row in panel}
    if len(panel) != expected_size or len(indexed) != expected_size:
        raise ValueError(f"{name}: expected {expected_size} unique accessions")
    if len({row["id"] for row in panel}) != expected_size:
        raise ValueError(f"{name}: repeated structural case")
    for row in panel:
        for arm in (*ARMS, "vina"):
            record = row["arms"][arm]
            rmsds = record["rmsd_A"]
            if len(rmsds) != record["modes"] or len(rmsds) > 9 or not all(
                math.isfinite(value) and value >= 0 for value in rmsds
            ):
                raise ValueError(f"{row['id']}/{arm}: invalid archived mode data")
            expected = (bool(rmsds and rmsds[0] < 2), any(value < 2 for value in rmsds))
            if any(record[key] is not outcome for key, outcome in zip(ENDPOINTS, expected)):
                raise ValueError(f"{row['id']}/{arm}: archived hit disagrees with RMSD")
            if bool(rmsds) != (row["site"] is not None):
                raise ValueError(f"{row['id']}/{arm}: unexpected missingness")
    return indexed


def paired_report(holo, apo, n_draws=20_000, seed=4318192):
    if n_draws < 1:
        raise ValueError("At least one bootstrap draw is required")
    holo = index_panel(holo, "holo", 38)
    known = index_panel(apo, "known", 21)
    predicted = index_panel(apo, "predicted", 21)
    if set(known) != set(predicted) or set(holo) & set(known):
        raise ValueError("Expected 38 distinct holo and the same 21 separate apo accessions")
    if any(known[key]["id"] != predicted[key]["id"] for key in known):
        raise ValueError("Known and predicted apo conditions must use the same structures")
    if {row["id"] for row in holo.values()} & {row["id"] for row in known.values()}:
        raise ValueError("A structural case occurs in both cohorts")
    missing = sorted(row["id"] for row in predicted.values() if row["site"] is None)
    if len(missing) != 1 or any(row["site"] is None for row in (*holo.values(), *known.values())):
        raise ValueError("Expected exactly one absent apo predicted site")

    comparisons = {}
    for name, conditions in (("holo_plus_known_apo", known), ("holo_plus_predicted_apo", predicted)):
        combined = {**holo, **conditions}
        rows = [combined[accession] for accession in sorted(combined)]
        draws = np.random.default_rng(seed).integers(0, len(rows), size=(n_draws, len(rows)))
        comparisons[name] = {
            "paired_accessions": len(rows),
            "missing_site_both_miss": missing if name == "holo_plus_predicted_apo" else [],
            "arms": {
                arm: {endpoint: score_pair(rows, arm, endpoint, draws) for endpoint in ENDPOINTS}
                for arm in ARMS
            },
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holo", type=Path, default=DATA / "holo.json")
    parser.add_argument("--apo", type=Path, default=DATA / "apo.json")
    parser.add_argument("--draws", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=4318192)
    args = parser.parse_args()
    holo, apo = args.holo.read_bytes(), args.apo.read_bytes()
    report = {
        "inputs": {"holo_sha256": hashlib.sha256(holo).hexdigest(),
                   "apo_sha256": hashlib.sha256(apo).hexdigest()},
        "unit": "One paired observation per accession in each comparison, with apo conditions reported separately",
        "criterion": "Geometric RMSD strictly below 2 angstrom within the reported rank window",
        "inference": "Paired percentile interval and exact, unadjusted two-sided McNemar test per profile",
        "bootstrap_draws": args.draws,
        "bootstrap_seed": args.seed,
        "comparisons": paired_report(json.loads(holo)["cases"], json.loads(apo)["cases"], args.draws, args.seed),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
