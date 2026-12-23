"""Reuse pinned verification results only for identical saved ligand geometries."""

from pathlib import Path
import json

from rdkit import Chem


ROOT = Path("build/frontier")


def pose_key(molecule):
    atoms = tuple((atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsotope(),
                   int(atom.GetChiralTag()), atom.GetNumExplicitHs()) for atom in molecule.GetAtoms())
    bonds = tuple(sorted((min(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
                          max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()), str(bond.GetBondType()),
                          int(bond.GetStereo()), tuple(bond.GetStereoAtoms())) for bond in molecule.GetBonds()))
    return atoms, bonds, molecule.GetConformer().GetPositions().tobytes()


def record(cache, molecule, score):
    if molecule is not None and score and "error" not in score and "joint" in score:
        cache[pose_key(molecule)] = score


def single(cache, file, score):
    if file.is_file():
        try:
            record(cache, Chem.SDMolSupplier(str(file))[0], score)
        except (IndexError, OSError, ValueError):
            pass


def folder_scores(cache, folder):
    file = folder / "scores.json"
    if file.is_file():
        for name, score in json.loads(file.read_text()).items():
            single(cache, folder / (name + ".sdf"), score)


def cached_scores(panel, key):
    cache = {}
    if panel == "posex":
        for variant in ("trim-frontier-posex", "trim-final-quay", "trim-final-wide"):
            directory = Path("..") / variant / "frozen" / key
            file = directory / "raw.json"
            if file.is_file():
                single(cache, directory / (key + "_model_ligand.sdf"), json.loads(file.read_text()))
        oracle = ROOT / "posex-oracle" / key / "scores.json"
        predictions = ROOT / "full-pools/posex" / key / "poses.sdf"
        if oracle.is_file() and predictions.is_file():
            poses = Chem.SDMolSupplier(str(predictions))
            for score in json.loads(oracle.read_text()):
                if 1 <= score["rank"] <= len(poses):
                    record(cache, poses[score["rank"] - 1], score)
    else:
        for variant in ("released", "full-pools"):
            directory = ROOT / variant / panel / key
            file = directory / "score.json"
            if file.is_file():
                single(cache, directory / "poses.sdf", json.loads(file.read_text()))
        folder_scores(cache, ROOT / "final-rankers" / panel / key)
    for experiment in ("release-replay014", "remote/results/fender-pilot", "ballast-full-pilot", "ballast-full-checkpoint",
                       "remote/results/shape-site-pilot", "remote/results/draft-pilot-8000",
                       "remote/results/synthesis-checkpoint", "remote/results/synthesis-secondary",
                       "remote/results/synthesis-expanded", "remote/results/synthesis-shoal",
                       "remote/results/synthesis-beacon", "remote/results/synthesis-recombined",
                       "remote/results/synthesis-keel", "remote/results/synthesis-spinnaker",
                       "remote/results/synthesis-spinnaker-ensemble", "remote/results/synthesis-tessera",
                       "remote/results/synthesis-compass", "remote/results/synthesis-flotilla"):
        folder_scores(cache, ROOT / experiment / panel / key)
    return cache
