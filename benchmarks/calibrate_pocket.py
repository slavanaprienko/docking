#!/usr/bin/env python3
"""Fit native docking coefficients for one receptor from known ligand poses."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess

import gemmi
import numpy as np
from rdkit import Chem
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from fit_pose_weights import ADDITIVE_TERMS, SATURATION_TERMS, TERMS, WEIGHT_FORMATS
from pose_reference import compare
from run import XYZ, place, read_ccd, read_ccd_block, rows


TORSION = TERMS.index("ligand_torsion")
STERIC = TERMS.index("steric")
FORMATS = {version: names for names, version in WEIGHT_FORMATS.items()}


def read_weights(path):
    tokens = path.read_text().split()
    if not tokens or len(tokens) % 2 != 1:
        raise ValueError(f"Invalid weights file {path}")
    version = tokens[0]
    entries = list(zip(tokens[1::2], tokens[2::2], strict=True))
    values = {name: float(value) for name, value in entries}
    if (len(entries) != len(values) or set(values) != set(FORMATS.get(version, ()))
            or not values or values["steric"] <= 0
            or any(not math.isfinite(v) or not 0 <= v <= 20 for v in values.values())):
        raise ValueError(f"Invalid weights file {path}")
    values.setdefault("ligand_nonbonded", 1.)
    values.setdefault("ligand_torsion", 1.)
    return np.array([values.get(term, 0.) for term in TERMS])


def write_weights(path, weights):
    values = dict(zip(TERMS, weights, strict=True))
    names = TERMS if any(values[name] for name in SATURATION_TERMS) else ADDITIVE_TERMS
    with path.open("x") as stream:
        stream.write(WEIGHT_FORMATS[names] + "\n")
        for name in names:
            stream.write(f"{name} {values[name]:.8f}\n")


@dataclass
class PosePool:
    features: np.ndarray
    rmsd: np.ndarray
    deposited: np.ndarray
    native_rmsd: np.ndarray | None = None

    def metrics(self, weights):
        scores = self.features @ weights
        good = self.rmsd < 2.
        bad = self.rmsd >= 2.5
        docked = self.rmsd[~self.deposited][np.argsort(scores[~self.deposited], kind="stable")]
        known_score = scores[self.deposited].min()
        bad_scores = scores[bad]
        return {
            "first_rmsd": float(docked[0]),
            "best9_rmsd": float(docked[:9].min()),
            "best_rmsd": float(docked.min()),
            "best_known_margin": float(bad_scores.min() - known_score) if bad.any() else None,
            "known_beats_decoys": int(np.sum(bad_scores > known_score)),
            "known_decoy_count": len(bad_scores),
            "known_decoy_win_fraction": float(np.mean(bad_scores > known_score)) if bad.any() else None,
            "near_native_poses": int(np.sum(good & ~self.deposited)),
        }


def fit_pocket(pools, prior, regularization, compound_decoys=None, reference_weight=0.5):
    """Favor the most favorable docked and deposited positives over hard decoys."""
    training = []
    for name, pool in pools.items():
        negatives = pool.features[pool.rmsd >= 2.5]
        compounds = (compound_decoys or {}).get(name, ())
        experimental = pool.features[pool.deposited]
        near_native = pool.features[(pool.rmsd < 2.) & ~pool.deposited]
        positives = [(experimental, reference_weight if len(near_native) else 1.)]
        if len(near_native) and reference_weight < 1.:
            positives.append((near_native, 1. - reference_weight))
        if len(negatives) or compounds:
            training.append((positives, negatives, compounds))
    if not training:
        raise ValueError("Calibration requires wrong poses at or above 2.5 Å RMSD or matched compound decoys")

    temperature = 0.75
    strength = 1.5
    margin = 0.5
    scales = np.maximum(prior, 0.7)

    def soft_min(features, weights, normalize):
        logits = -(features @ weights) / temperature
        total = logsumexp(logits)
        value = -temperature * (total - (math.log(len(logits)) if normalize else 0.))
        return value, np.exp(logits - total) @ features

    def objective(weights):
        loss, gradient = 0., np.zeros_like(weights)
        for positives, decoys, compounds in training:
            reference_scores = [(soft_min(examples, weights, True), fraction)
                                for examples, fraction in positives if fraction]
            competitors = [(soft_min(decoys, weights, False), 1.)] if len(decoys) else []
            if compounds:
                competitors.extend((soft_min(features, weights, True), 1. / len(compounds))
                                   for features in compounds)
            share = 1. / (bool(len(decoys)) + bool(compounds))
            for (decoy_score, decoy_grad), importance in competitors:
                for (positive_score, positive_grad), fraction in reference_scores:
                    gap = (positive_score - decoy_score + margin) / strength
                    loss += importance * share * fraction * np.logaddexp(0., gap)
                    gradient += importance * share * fraction * expit(gap) * (positive_grad - decoy_grad) / strength
        shift = (weights - prior) / scales
        return (loss / len(training) + regularization * (shift @ shift),
                gradient / len(training) + 2 * regularization * shift / scales)

    bounds = [(max(0., p - 0.75 * s), min(20., p + 0.75 * s)) for p, s in zip(prior, scales, strict=True)]
    for name in SATURATION_TERMS:
        index = TERMS.index(name)
        if prior[index] == 0.:
            bounds[index] = (0., 0.)
    bounds[STERIC] = (max(0.5, bounds[STERIC][0]), max(0.5, bounds[STERIC][1]))
    start = prior.copy()
    start[STERIC] = max(0.5, start[STERIC])
    result = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"ftol": 1e-11, "gtol": 1e-6, "maxiter": 300})
    if not result.success:
        raise RuntimeError(f"Pocket fit failed ({result.message})")
    return result.x


def ligand_model(path):
    graph, _ = read_ccd(path)
    return _heavy_ligand(graph, path)


def ligand_model_from_block(block):
    graph, _ = read_ccd_block(block)
    return _heavy_ligand(graph, block.name)


def _heavy_ligand(graph, path):
    hydrogens = Chem.RemoveHsParameters()
    hydrogens.removeIsotopes = True
    hydrogens.removeDefiningBondStereo = True
    graph = Chem.RemoveHs(graph, hydrogens)
    names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
    if not names or len(names) != len(set(names)) or any(atom.GetAtomicNum() <= 1 for atom in graph.GetAtoms()):
        raise ValueError(f"Invalid CCD atom names or elements in {path}")
    return graph, names


def load_ligand(spec, base):
    path = base / spec["ligand"]
    graph, names = ligand_model(path)
    references = []
    for pose in spec["references"]:
        if set(pose) != set(names):
            raise ValueError(f"Reference atom names do not match the CCD for {spec['id']}")
        points = np.array([pose[name] for name in names], dtype=float)
        if points.shape != (len(names), 3) or not np.isfinite(points).all():
            raise ValueError(f"Invalid reference coordinates for {spec['id']}")
        references.append(points)
    if not references:
        raise ValueError(f"No known pose supplied for {spec['id']}")
    return path, graph, names, np.asarray(references)


def read_poses(path, names):
    block = gemmi.cif.read_file(str(path)).sole_block()
    data = {}
    for model, score in rows(block, "_fixed_dock_pose.", ("model_id", "score")):
        data[int(model)] = (float(score), {})
    for model, name, *xyz in rows(block, "_atom_site.", ("pdbx_PDB_model_num", "label_atom_id", *XYZ)):
        data[int(model)][1][name] = tuple(map(float, xyz))
    if not data:
        raise ValueError(f"No docked poses in {path}")
    scores, points = zip(*[(score, [atoms[name] for name in names])
                           for _, (score, atoms) in sorted(data.items())])
    return np.asarray(scores), np.asarray(points)


def run_command(command, **kwargs):
    process = subprocess.run(command, text=True, capture_output=True, **kwargs)
    if process.returncode:
        raise RuntimeError(f"{Path(command[0]).name} failed ({process.stderr.strip()})")
    return process.stdout


def water_arguments(pocket, base=Path()):
    if not pocket.get("water_sites"):
        return []
    return ["--water-sites", str(base / pocket["water_sites"]),
            "--water-weight", str(pocket.get("water_weight", 1.)),
            "--water-bridge", str(pocket.get("water_bridge", 0.))]


def contact_triplet_arguments(pocket, base=Path()):
    file = pocket.get("contact_triplets")
    return ["--contact-triplets", str(base / file)] if file else []


def dock(args, pocket, base, ligand, seed, weights, output, guide=None):
    command = [str(args.binary), "--receptor", str(base / pocket["receptor"]), "--ligand", str(ligand),
               "--center", *map(str, pocket["center"]), "--size", *map(str, pocket["size"]),
               "--score-weights", str(weights), "--seed", str(seed), "--out", str(output),
               "--starts", str(args.starts), "--box-restart", str(args.box_restart),
               "--modes", str(args.modes), "--grid-cache", str(args.output / "grid-cache"),
               "--threads", str(args.threads)]
    if pocket.get("chain"):
        command.extend(("--chain", pocket["chain"]))
    if pocket.get("hotspots"):
        command.extend(("--hotspots", pocket["hotspots"]))
    command.extend(water_arguments(pocket, base))
    command.extend(contact_triplet_arguments(pocket, base))
    if guide is not None:
        command.extend(("--guide", str(guide)))
    run_command(command)


def export_features(args, pocket, base, ligand_path, coordinates):
    command = [str(args.pose_terms), str(base / pocket["receptor"]), pocket.get("chain", ""),
               str(ligand_path), *map(str, (*pocket["center"], *pocket["size"]))]
    points = "\n".join(" ".join(map(str, pose.ravel())) for pose in coordinates)
    header, *lines = run_command(command, input=f"{len(coordinates)}\n{points}\n").splitlines()
    values = np.array([line.split("\t") for line in lines], dtype=float)
    columns = header.split("\t")
    names = tuple(columns[2:])
    if (columns[:2] != ["legacy", "in_box"] or names not in (ADDITIVE_TERMS, TERMS)
            or values.shape != (len(coordinates), len(names) + 2) or not np.isfinite(values).all()):
        raise ValueError(f"Invalid feature export for {ligand_path}")
    features = values[:, 2:]
    if names == ADDITIVE_TERMS:
        first = TERMS.index(SATURATION_TERMS[0])
        features = np.concatenate((features[:, :first], np.zeros((len(features), len(SATURATION_TERMS))),
                                   features[:, first:]), axis=1)
    return features, values[:, 1] == 1


def recover_docked_torsions(features, scores, weights):
    # Match the optimizer's strain on docked conformers, including alternate
    # ring geometries whose ideal torsions differ from the original CCD.
    if weights[TORSION] > 0.01:
        residual = scores - features @ weights + weights[TORSION] * features[:, TORSION]
        features[:, TORSION] = np.maximum(0., residual / weights[TORSION])


def measure_pool(args, pocket, base, ligand, path, weights):
    ligand_path, graph, names, references = ligand
    scores, poses = read_poses(path, names)
    coordinates = np.concatenate((references, poses))
    features, in_box = export_features(args, pocket, base, ligand_path, coordinates)
    first_docked = len(references)
    deposited = np.arange(len(coordinates)) < first_docked
    if not in_box[deposited].all() or not in_box[~deposited].any():
        raise ValueError(f"All reference poses and at least one docked pose must be in the box for {path}")
    recover_docked_torsions(features[first_docked:], scores, weights)
    ref_mols = {index: place(graph, pose) for index, pose in enumerate(references)}
    ranks = compare([place(graph, pose) for pose in poses], ref_mols)
    native_rmsd = np.array([pose["rmsd_A"] for pose in ranks])
    rmsd = np.concatenate((np.zeros(first_docked), native_rmsd))
    return PosePool(features[in_box], rmsd[in_box], deposited[in_box], native_rmsd)


def measure_compound(args, pocket, base, ligand, path, weights):
    block = gemmi.cif.read_file(str(ligand)).sole_block()
    names = [name for name, element in rows(block, "_chem_comp_atom.", ("atom_id", "type_symbol"))
             if element.upper() not in ("H", "D")]
    scores, poses = read_poses(path, names)
    features, in_box = export_features(args, pocket, base, ligand, poses)
    recover_docked_torsions(features, scores, weights)
    if not in_box.any():
        raise ValueError(f"No docked poses in the box for {path}")
    return features[in_box]


def native_first_score(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    return float(next(rows(block, "_fixed_dock_pose.", ("score",)))[0])


def write_training_guide(path, names, pose, mode):
    version = "FDGUIDE2" if mode == "articulated" else "FDGUIDE1"
    path.write_text(f"{version} {len(names)} 1\n"
                    + "\n".join(" ".join(map(str, point)) for point in pose)
                    + "\n" + " ".join(names) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--pose-terms", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for weights, poses, and report")
    parser.add_argument("--holdout", action="append", default=[], help="Ligand ID used only for fresh evaluation")
    parser.add_argument("--starts", type=int, default=144)
    parser.add_argument("--box-restart", type=int, default=48)
    parser.add_argument("--modes", type=int, default=48)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=2, help="Initial fit plus rounds of mining new decoys")
    parser.add_argument("--seed-training-poses", nargs="?", const="articulated", choices=("rigid", "articulated"),
                        help="Also refine from known poses during calibration")
    parser.add_argument("--regularization", type=float, default=0.10)
    parser.add_argument("--reference-weight", type=float, default=0.50,
                        help="Fraction of positive loss from deposited poses when near-native docked poses exist")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--validation-seed", type=int, default=1729)
    args = parser.parse_args()
    if (min(args.starts, args.modes, args.threads, args.rounds) < 1 or args.box_restart < 0
            or args.starts + args.box_restart > 100000 or args.threads > 256
            or not math.isfinite(args.regularization) or args.regularization <= 0
            or not 0 <= args.reference_weight <= 1
            or not 0 <= args.seed <= (1 << 64) - args.rounds or not 0 <= args.validation_seed < 1 << 64
            or args.seed <= args.validation_seed < args.seed + args.rounds):
        parser.error("Invalid search, fit or seed settings. Validation needs a seed outside the training rounds.")
    return args


def train_native(args, pocket, base, ligands, compounds):
    # Fit the base scoring model before adding optional search and hydration profiles.
    pocket = {key: value for key, value in pocket.items() if key not in ("water_sites", "contact_triplets")}
    prior = weights = read_weights(args.prior)
    current = args.prior
    training = {name: [] for name in ligands}
    training_compounds = {name: [[] for _ in compounds[name]] for name in training}
    for iteration in range(args.rounds):
        stage = args.output / f"train-{iteration + 1}"
        stage.mkdir()
        decoy_dir = stage / "compounds"
        if any(training_compounds.values()):
            decoy_dir.mkdir()
        for name, pools in training.items():
            path = stage / f"{name}.cif"
            ligand = ligands[name]
            dock(args, pocket, base, ligand[0], args.seed + iteration, current, path)
            pools.append(measure_pool(args, pocket, base, ligand, path, weights))
            minimum_guide_atoms = 8 if args.seed_training_poses == "rigid" else 3
            if args.seed_training_poses and len(ligand[2]) >= minimum_guide_atoms:
                guide = stage / f"{name}.guide"
                write_training_guide(guide, ligand[2], ligand[3][iteration % len(ligand[3])],
                                     args.seed_training_poses)
                guided = stage / f"{name}.guided.cif"
                dock(args, pocket, base, ligand[0], args.seed + iteration, current, guided, guide=guide)
                pools.append(measure_pool(args, pocket, base, ligand, guided, weights))
            if compounds[name]:
                folder = decoy_dir / name
                folder.mkdir()
                for i, decoy in enumerate(compounds[name]):
                    path = folder / f"{i + 1}.cif"
                    dock(args, pocket, base, decoy, args.seed + iteration, current, path)
                    features = measure_compound(args, pocket, base, decoy, path, weights)
                    training_compounds[name][i].append(features)
        combined = {}
        for name, pools in training.items():
            masks = [np.ones_like(pools[0].deposited), *(~pool.deposited for pool in pools[1:])]
            combined[name] = PosePool(*(np.concatenate([getattr(pool, key)[mask]
                                                        for pool, mask in zip(pools, masks, strict=True)])
                                        for key in ("features", "rmsd", "deposited")))
        weights = fit_pocket(combined, prior, args.regularization,
                             {name: [np.vstack(poses) for poses in decoys]
                              for name, decoys in training_compounds.items()}, args.reference_weight)
        current = stage / "weights.fdweights"
        write_weights(current, weights)

    fitted = args.output / "pocket.fdweights"
    write_weights(fitted, weights)
    return fitted, weights, combined


def main():
    args = parse_args()
    base = args.manifest.resolve().parent
    pocket = json.loads(args.manifest.read_text())
    for name in ("center", "size"):
        if len(pocket[name]) != 3 or not all(math.isfinite(x) for x in pocket[name]):
            raise ValueError(f"Pocket {name} must have three finite coordinates")
    if min(pocket["size"]) <= 0:
        raise ValueError("Pocket size must be positive")
    ids = [record["id"] for record in pocket["ligands"]]
    if (not all(name and name not in (".", "..") and Path(name).name == name for name in ids)
            or len(set(ids)) != len(ids) or not set(args.holdout) < set(ids)):
        raise ValueError("Provide distinct ligand IDs and hold out a proper subset")
    ligands = {record["id"]: load_ligand(record, base) for record in pocket["ligands"]}
    compounds = {record["id"]: [base / path for path in record.get("compound_decoys", [])]
                 for record in pocket["ligands"]}
    for name, paths in compounds.items():
        if len({path.resolve() for path in paths}) != len(paths) or any(
                path.resolve() == ligands[name][0].resolve() for path in paths):
            raise ValueError(f"Repeated compound decoy or active ligand in the decoys for {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    train = {name: ligand for name, ligand in ligands.items() if name not in args.holdout}
    fitted, weights, combined = train_native(args, pocket, base, train, compounds)
    prior = read_weights(args.prior)
    report = {
        "training": {name: {"prior": pool.metrics(prior), "fitted": pool.metrics(weights)}
                     for name, pool in combined.items()},
        "validation_seed": args.validation_seed,
        "fresh_docking": {},
    }
    for label, profile, coefficients in (("prior", args.prior, prior), ("fitted", fitted, weights)):
        stage = args.output / label
        stage.mkdir()
        for name, ligand in ligands.items():
            path = stage / f"{name}.cif"
            dock(args, pocket, base, ligand[0], args.validation_seed, profile, path)
            pool = measure_pool(args, pocket, base, ligand, path, coefficients)
            measured = pool.metrics(coefficients)
            # Preservation of file rank is independent of reconstructed scores.
            in_order = pool.native_rmsd
            measured.update(first_rmsd=float(in_order[0]), best9_rmsd=float(in_order[:9].min()),
                            best_rmsd=float(in_order.min()))
            if compounds[name]:
                active_score = native_first_score(path)
                folder = stage / "compounds" / name
                folder.mkdir(parents=True)
                decoy_scores = []
                for i, decoy in enumerate(compounds[name]):
                    path = folder / f"{i + 1}.cif"
                    dock(args, pocket, base, decoy, args.validation_seed, profile, path)
                    decoy_scores.append(native_first_score(path))
                measured.update(compound_active_score=active_score, compound_decoy_scores=decoy_scores,
                                compound_decoys_beaten=sum(active_score < score for score in decoy_scores))
            report["fresh_docking"].setdefault(name, {"held_out": name in args.holdout})[label] = measured
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(fitted)


if __name__ == "__main__":
    main()
