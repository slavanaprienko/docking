"""Fit a supervised Morgan model and a companion native-energy hybrid for one assay."""

import argparse
from dataclasses import dataclass
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression

if __package__:
    from .activity_ranking import LR, NFOLDS, RINGLESS, group_folds, morgan_generator, sparse_fp
else:
    from activity_ranking import LR, NFOLDS, RINGLESS, group_folds, morgan_generator, sparse_fp


@dataclass
class PocketScreen:
    """A matched pair of ligand-only and ligand-plus-energy classifiers."""

    ligand: LogisticRegression | None
    hybrid: LogisticRegression | None
    energy_center: float
    energy_scale: float
    fallback: float

    def predict(self, smiles, native_energy):
        """Return high-is-better ligand and hybrid margins in input order."""
        _, fingerprints = ligand_features(smiles)
        energy = _energy_vector(native_energy, fingerprints.shape[0])
        return self._predict_features(fingerprints, energy)

    def _predict_features(self, fingerprints, energy):
        if fingerprints.shape[0] == 0:
            return np.empty(0), np.empty(0)
        if self.ligand is None:
            baseline = np.full(fingerprints.shape[0], self.fallback)
        else:
            baseline = self.ligand.decision_function(fingerprints)
        combined = baseline.copy()
        available = np.isfinite(energy)
        if self.hybrid is not None and available.any():
            features = _with_energy(fingerprints[available], energy[available],
                                    self.energy_center, self.energy_scale)
            combined[available] = self.hybrid.decision_function(features)
        return baseline, combined


def ligand_features(smiles):
    """Return parsed structures and achiral sparse radius-two Morgan count features."""
    mols = []
    for index, value in enumerate(smiles, 1):
        mol = Chem.MolFromSmiles(value)
        if mol is None or not mol.GetNumHeavyAtoms() or len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError(f"Expected a connected heavy-atom SMILES at row {index}")
        mols.append(mol)
    return mols, sparse_fp(mols, morgan_generator(), counts=True)


def _energy_vector(values, n):
    energy = np.asarray(values, dtype=float)
    if energy.shape != (n,) or np.isinf(energy).any():
        raise ValueError("Provide one finite native energy or missing value per molecule")
    return energy


def _label_vector(values, n):
    labels = np.asarray(values)
    if labels.shape != (n,) or n == 0 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Provide one binary measured label per molecule")
    return labels.astype(int)


def _with_energy(fingerprints, energy, center, scale):
    feature = np.zeros(len(energy))
    available = np.isfinite(energy)
    feature[available] = np.clip((-energy[available] - center) / scale, -4., 4.)
    return hstack((fingerprints, csr_matrix(feature[:, None])), format="csr")


def _fit_features(fingerprints, labels, energy):
    positives = int(labels.sum())
    fallback = float(np.log((positives + .5) / (len(labels) - positives + .5)))
    if positives in (0, len(labels)):
        return PocketScreen(None, None, 0., 1., fallback)

    ligand = LogisticRegression(**LR).fit(fingerprints, labels)
    scored = -energy[np.isfinite(energy)]
    if not scored.size:
        return PocketScreen(ligand, None, 0., 1., fallback)

    lower, center, upper = np.quantile(scored, [.25, .5, .75])
    scale = float(upper - lower) or 1.
    hybrid = LogisticRegression(**LR).fit(
        _with_energy(fingerprints, energy, center, scale), labels,
    )
    return PocketScreen(ligand, hybrid, float(center), scale, fallback)


def fit_screen(smiles, labels, native_energy):
    """Fit on measured labels and optionally available native docking energies."""
    _, fingerprints = ligand_features(smiles)
    n = fingerprints.shape[0]
    return _fit_features(fingerprints, _label_vector(labels, n), _energy_vector(native_energy, n))


def scaffold_groups(mols):
    """Join achiral scaffold groups sharing a parent connectivity."""
    scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or RINGLESS
                 for mol in mols]
    links = {scaffold: scaffold for scaffold in scaffolds}
    first_scaffold = {}

    def root(scaffold):
        while links[scaffold] != scaffold:
            links[scaffold] = links[links[scaffold]]
            scaffold = links[scaffold]
        return scaffold

    for mol, scaffold in zip(mols, scaffolds, strict=True):
        parent = Chem.MolToInchiKey(mol).partition("-")[0]
        if not parent:
            raise ValueError("Could not identify a connectivity parent for scaffold assignment")
        other = first_scaffold.setdefault(parent, scaffold)
        first, last = sorted((root(scaffold), root(other)))
        links[last] = first
    return [root(scaffold) for scaffold in scaffolds]


def held_out_scores(smiles, labels, native_energy):
    """Predict every compound exactly once from outside its achiral scaffold group."""
    mols, features = ligand_features(smiles)
    n = len(mols)
    y = _label_vector(labels, n)
    energy = _energy_vector(native_energy, n)
    folds = group_folds(scaffold_groups(mols))
    ligand = np.empty(n)
    hybrid = np.empty(n)
    fallback_folds = []
    for fold in range(NFOLDS):
        test = folds == fold
        train = ~test
        model = _fit_features(features[train], y[train], energy[train])
        if model.ligand is None:
            fallback_folds.append(fold)
        ligand[test], hybrid[test] = model._predict_features(features[test], energy[test])
    return folds, ligand, hybrid, fallback_folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assay", type=Path, help="TSV with id, smiles, active (0 or 1), and native_energy (optional value)")
    parser.add_argument("predictions", type=Path, help="New held-out scores TSV in cohort input order")
    args = parser.parse_args()
    with args.assay.open(newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        needed = {"id", "smiles", "active", "native_energy"}
        if not reader.fieldnames or not needed <= set(reader.fieldnames):
            parser.error("Assay TSV requires id, smiles, active, and native_energy columns")
        rows = list(reader)
    ids = [row["id"] for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        parser.error("Assay TSV requires unique nonempty compound IDs")
    labels = [int(row["active"]) for row in rows]
    energies = [float(row["native_energy"]) if row["native_energy"] not in ("", "NA") else np.nan
                for row in rows]
    folds, ligand, hybrid, fallback_folds = held_out_scores(
        [row["smiles"] for row in rows], labels, energies,
    )
    with NamedTemporaryFile("w", dir=args.predictions.parent, newline="") as file:
        table = csv.writer(file, delimiter="\t", lineterminator="\n")
        table.writerow(("id", "fold", "ligand_score", "hybrid_score", "single_class_train"))
        table.writerows((key, fold, ligand_score, hybrid_score, int(fold in fallback_folds))
                        for key, fold, ligand_score, hybrid_score
                        in zip(ids, folds, ligand, hybrid, strict=True))
        file.flush()
        os.link(file.name, args.predictions)


if __name__ == "__main__":
    main()
