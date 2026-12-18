"""Fixed ligand ensemble with optional Fixed Dock ranking for an unlabeled pool.

Fit with measured active/inactive SMILES, then predict the complete candidate
pool in one call. Ensemble percentiles depend on the pool under consideration.
"""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

if __package__:
    from .activity_ranking import descriptors, morgan_generator
    from .pocket_screen import PocketScreen, _energy_vector, _fit_features, _label_vector, ligand_features
else:
    from activity_ranking import descriptors, morgan_generator
    from pocket_screen import PocketScreen, _energy_vector, _fit_features, _label_vector, ligand_features


@dataclass
class EnsembleFeatures:
    """Prepared ligand chemistry that can be reused across fitted panels."""

    counts: csr_matrix
    binary: csr_matrix
    descriptor: np.ndarray
    fingerprints: tuple

    def subset(self, selection):
        indices = np.atleast_1d(np.arange(len(self.fingerprints))[selection])
        return EnsembleFeatures(self.counts[indices], self.binary[indices], self.descriptor[indices],
                                tuple(self.fingerprints[i] for i in indices))


@dataclass
class EnsembleScores:
    """High-is-better scores in candidate order."""

    morgan: np.ndarray
    nearest_active: np.ndarray
    nonlinear: np.ndarray
    ligand: np.ndarray
    ligand_native: np.ndarray


@dataclass
class LigandEnsemble:
    """A fitted model that uses no candidate labels."""

    morgan: PocketScreen
    active_fingerprints: tuple
    gradient: HistGradientBoostingClassifier | None
    gradient_columns: np.ndarray

    def predict(self, smiles, native_energy=None):
        """Score the complete candidate SMILES pool with optional lower-is-better energies."""
        return self.predict_prepared(prepare_features(smiles), native_energy)

    def predict_prepared(self, features, native_energy=None):
        """Score reusable ligand features, preserving the input positions."""
        n = len(features.fingerprints)
        energy = _energy_vector(native_energy, n) if native_energy is not None else np.full(n, np.nan)
        if not n:
            return EnsembleScores(*(np.empty(0) for _ in range(5)))
        morgan, _ = self.morgan._predict_features(features.counts, np.full(n, np.nan))
        if self.active_fingerprints:
            nearest = np.asarray([max(DataStructs.BulkTanimotoSimilarity(fp, self.active_fingerprints))
                                  for fp in features.fingerprints])
        else:
            nearest = np.zeros(n)
        if self.gradient is None:
            nonlinear = np.zeros(n)
        else:
            with threadpool_limits(limits=2):
                nonlinear = self.gradient.decision_function(_nonlinear_features(features, self.gradient_columns))
        ligand = .50 * _percentile(morgan) + .25 * _percentile(nearest) + .25 * _percentile(nonlinear)
        combined = ligand.copy()
        known = np.isfinite(energy)
        if known.any():
            combined[known] = .80 * ligand[known] + .20 * _percentile(-energy[known])
        return EnsembleScores(morgan, nearest, nonlinear, ligand, combined)


def prepare_features(smiles):
    """Prepare sparse Morgan counts, binary Morgan bits, and physicochemical descriptors."""
    mols, counts = ligand_features(smiles)
    binary = counts.copy()
    binary.data[:] = 1.
    descriptor = np.asarray([descriptors(mol) for mol in mols], dtype=float)
    if not np.isfinite(descriptor).all():
        raise ValueError("Nonfinite ligand descriptors")
    fingerprints = tuple(morgan_generator().GetFingerprints(mols, numThreads=2))
    return EnsembleFeatures(counts, binary, descriptor, fingerprints)


def _percentile(scores):
    return (rankdata(scores, method="average") - .5) / len(scores)


def _nonlinear_features(features, columns):
    return np.column_stack((features.descriptor, features.binary[:, columns].toarray()))


def fit_prepared(features, labels):
    """Fit the fixed ligand model with one measured binary label per training compound."""
    n = len(features.fingerprints)
    y = _label_vector(labels, n)
    actives = tuple(features.fingerprints[i] for i in np.flatnonzero(y))
    with threadpool_limits(limits=2):
        morgan = _fit_features(features.counts, y, np.full(n, np.nan))
        if not actives or len(actives) == n:
            return LigandEnsemble(morgan, actives, None, np.empty(0, dtype=int))

        frequency = features.binary.getnnz(axis=0) / n
        variance = frequency * (1 - frequency)
        columns = np.lexsort((np.arange(variance.size), -variance))[:64]
        gradient = HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, learning_rate=.06, l2_regularization=1.,
            min_samples_leaf=20, early_stopping=False, class_weight="balanced", random_state=6209,
        )
        gradient.fit(_nonlinear_features(features, columns), y)
    return LigandEnsemble(morgan, actives, gradient, columns)


def fit_ensemble(smiles, labels):
    """Fit the fixed ligand model on labeled SMILES without any docking inputs."""
    return fit_prepared(prepare_features(smiles), labels)


_OUTPUT_COLUMNS = (
    "rank", "id", "smiles", "ligand_score", "ligand_native_score", "native_energy",
    "morgan_score", "nearest_active_tanimoto", "nonlinear_score", "training_overlap",
)


def _read_pool(path, measured):
    required = {"id", "smiles", "active"} if measured else {"id", "smiles"}
    records = []
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        header = reader.fieldnames or []
        if not required <= set(header):
            raise ValueError(f"{path}: requires TSV columns {', '.join(sorted(required))}")
        if len(header) != len(set(header)) or any(not field.strip() for field in header):
            raise ValueError(f"{path}: TSV column names must be nonempty and unique")
        for row in reader:
            location = f"{path}:{reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{location}: row does not match the TSV header")
            identifier = row["id"].strip()
            if not identifier or identifier in seen:
                raise ValueError(f"{location}: expected a unique nonempty id")
            seen.add(identifier)
            smiles = row["smiles"].strip()
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(smiles)
                if mol is None or not mol.GetNumHeavyAtoms() or len(Chem.GetMolFrags(mol)) != 1:
                    raise ValueError(f"{location}: expected a connected heavy-atom SMILES")
                identity = Chem.MolToInchiKey(mol)
            if not identity:
                raise ValueError(f"{location}: could not determine exact chemical identity")
            if measured:
                label = row["active"].strip()
                if label not in ("0", "1"):
                    raise ValueError(f"{location}: active must be 0 or 1")
                records.append((identifier, smiles, identity, int(label)))
            else:
                energy = row.get("native_energy", "").strip()
                if energy.upper() in ("", "NA"):
                    value = None
                else:
                    try:
                        value = float(energy)
                    except ValueError as error:
                        raise ValueError(f"{location}: native_energy must be a finite number, blank, or NA") from error
                    if not math.isfinite(value):
                        raise ValueError(f"{location}: native_energy must be a finite number, blank, or NA")
                records.append((identifier, smiles, identity, value))
    if not records:
        raise ValueError(f"{path}: expected at least one compound")
    return records


def _rank_library(args):
    if os.path.lexists(args.out):
        raise FileExistsError(f"output already exists: {args.out}")
    training = _read_pool(args.train, measured=True)
    library = _read_pool(args.library, measured=False)
    labels = [label for _, _, _, label in training]
    if len(set(labels)) != 2:
        raise ValueError("training requires both active classes (0 and 1)")
    ids, smiles, identities, energies = zip(*library)
    if args.rank_by == "ligand_native" and all(energy is None for energy in energies):
        raise ValueError("--rank-by ligand_native requires at least one finite library native_energy")

    training_identities = {identity for _, _, identity, _ in training}
    overlaps = [identity in training_identities for identity in identities]
    if any(overlaps):
        message = f"{sum(overlaps)} library compounds match a training compound by full Standard InChIKey"
        if not args.allow_training_overlap:
            raise ValueError(f"{message}. To include them explicitly, use --allow-training-overlap.")
        print(f"warning: {message}. Including them as requested.", file=sys.stderr)

    model = fit_ensemble([smiles for _, smiles, _, _ in training], labels)
    scores = model.predict(smiles, energies)
    ranking_scores = getattr(scores, args.rank_by)
    neutral = [hashlib.sha256(f"fixed-dock-ligand-ensemble-v1:{identifier}".encode()).digest()
               for identifier in ids]
    ranks = sorted(range(len(ids)), key=lambda i: (-ranking_scores[i], neutral[i], ids[i]))
    with NamedTemporaryFile("w", dir=args.out.parent, newline="", encoding="utf-8") as stream:
        output = csv.writer(stream, delimiter="\t", lineterminator="\n")
        output.writerow(_OUTPUT_COLUMNS)
        output.writerows(
            (rank, ids[i], smiles[i], scores.ligand[i], scores.ligand_native[i], energies[i],
             scores.morgan[i], scores.nearest_active[i], scores.nonlinear[i], int(overlaps[i]))
            for rank, i in enumerate(ranks, 1)
        )
        stream.flush()
        try:
            os.link(stream.name, args.out)
        except FileExistsError as error:
            raise FileExistsError(f"output already exists: {args.out}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Measured TSV with id, smiles and active (0 or 1)")
    parser.add_argument("--library", type=Path, required=True,
                        help="Unlabeled TSV with id, smiles and optional lower-is-better native_energy")
    parser.add_argument("--out", type=Path, required=True, help="Write a new ranked TSV")
    parser.add_argument("--rank-by", choices=("ligand", "ligand_native"), default="ligand",
                        help="Rank by ligand ensemble alone (default), or include available native energies")
    parser.add_argument("--allow-training-overlap", action="store_true",
                        help="Include and flag library compounds with a full Standard InChIKey match to training")
    args = parser.parse_args(argv)
    try:
        _rank_library(args)
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        parser.exit(2, f"ligand_ensemble: {error}\n")


if __name__ == "__main__":
    main()
