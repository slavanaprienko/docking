"""Box-only ranking shared by the inference command and the archive experiments."""

from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
from io import BytesIO

import numpy as np

from . import accurate, fulmar, gannet, osprey, precision as P, sounder, tern
from .context import atom_features, ensemble_choice


@dataclass(frozen=True)
class Network:
    version: str
    weights: dict

    def predict(self, environment, edges, features, xyz, *, explain=False):
        if self.version == tern.VERSION:
            return tern.predict(self.weights, environment, edges, features, xyz, explain=explain)
        if self.version == osprey.VERSION:
            return osprey.predict(self.weights, environment, edges, features, xyz, explain=explain)
        if self.version == fulmar.VERSION:
            return fulmar.predict(self.weights, environment, edges, explain=explain)
        if self.version == gannet.VERSION:
            return gannet.predict(self.weights, environment, edges, features, explain=explain)
        raise ValueError("Unsupported box network")


@lru_cache(maxsize=6)
def network(path, expected):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected box network checksum")
    with np.load(BytesIO(data), allow_pickle=False) as package:
        version = str(package["version"])
    for module in (gannet, osprey, fulmar, tern):
        if version == module.VERSION:
            return Network(version, module.load(path, expected))
    raise ValueError("Incompatible box network version")


@dataclass(frozen=True)
class Confidence:
    forests: tuple
    graphs: tuple

    def scores(self, archive):
        if not self.forests:
            raise ValueError("A box scorer needs a numerical forest")
        return np.mean([standard(m.predict(archive.matrix)) for m in self.forests], axis=0)


def standard(values, floor=0.15):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or not len(values):
        raise ValueError("Expected finite, one-dimensional pose scores")
    return np.clip((values - values.mean()) / max(values.std(), floor), -8.0, 8.0)


def propose(native, pool, archive, score, *, mixing=0.45):
    """Add promising high-confidence placements to the existing modes.

    The first nine retain the search's coverage penalty. Further positions
    preserve strong modes that would otherwise be discarded by either scorer.
    """
    x, _, ev, pr, *_ = P.validate(pool)
    if not 0 <= mixing <= 1 or score.shape != (len(x),) or not np.isfinite(score).all():
        raise ValueError("Invalid pool probabilities")
    correction = mixing * archive.adjustment + (1.0 - mixing) * 2.3 * score
    proposed = sounder.cover(native, x, mixing * ev, mixing * pr, correction)
    combined = np.r_[proposed[:9], score.argmax(), archive.ordinary[:9], proposed[9:], archive.ordinary[9:]]
    return np.asarray(list(dict.fromkeys(combined.tolist()))[:24], dtype=np.intp)


def adjust(receptor, ligand, pool, archive, order, model_dir, library_path, chain=None):
    x, energy, _, _, names, _, original = P.validate(pool)
    ids = np.asarray(order, np.intp)
    if (
        ids.ndim != 1
        or not 1 <= len(ids) <= 24
        or len(np.unique(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= len(x)
    ):
        raise ValueError("Invalid set of box candidates")
    initial = x[ids].astype(float)
    moved, detail = P.rigid.adjust(
        receptor, ligand, names, initial, Path(model_dir) / "rigid", chain, library_path=library_path
    )
    info = dict(
        fallback=None,
        pool_size=len(x),
        original_order=original.tolist(),
        order=ids.tolist(),
        unassisted_order=archive.ordinary.tolist(),
        selected=ids.tolist(),
        rescored_candidates=len(x),
        atom_adjustment=archive.atom[ids].tolist(),
        step_factor=detail["factors"],
        displacement_A=detail["rmsd"],
        wide_rank=True,
        sounder=True,
    )
    return P.Refined(ids, initial, moved, energy[ids].copy(), info)


def graph_votes(models, receptor, ligand, names, archive, adjusted, native, chain, *, steers=()):
    # The new networks see the original coordinates for which archive chemistry
    # was computed. The existing selector sees their rigid adjustments.
    if not models.graphs and not steers:
        return []
    local, edges = atom_features(receptor, ligand, names, adjusted.input_xyz, native=native, chain=chain)
    local = local.astype(np.float16).astype(np.float32)
    descriptors = archive.matrix[adjusted.indices]
    if steers:
        votes, corrections = [], []
        directions = {}
        for model in steers:
            if model.version != tern.VERSION:
                raise ValueError("Only Tern checkpoints predict directional votes")
            vote, _, field = model.predict(local, edges, descriptors, adjusted.input_xyz, explain=True)
            directions[id(model.weights)] = vote
            corrections.append(field)
        for model in models.graphs:
            value = directions.get(id(model.weights))
            if value is None:
                value = model.predict(local, edges, descriptors, adjusted.input_xyz)
            votes.append(value)
        return votes, np.mean(corrections, axis=0)
    return [model.predict(local, edges, descriptors, adjusted.input_xyz) for model in models.graphs]


def neural_votes(model_dir, receptor, ligand, names, adjusted, elements, native, chain):
    rankings = accurate.ensemble_rankings(
        model_dir, receptor, ligand, names, adjusted, elements, native, chain=chain, portable=True
    )
    calibrated = [
        P._scaled(values - penalty * np.log1p(np.arange(len(values))), 0.2) for values, penalty, _ in rankings
    ]
    return np.mean(calibrated, axis=0), ensemble_choice(rankings)


def combine(neural, tree, graph, *, influence=0.5):
    """Give a family of related checkpoints one vote, regardless of its size."""
    candidates = [standard(tree)]
    if graph:
        candidates.append(np.mean(list(map(standard, graph)), axis=0))
    return (1.0 - influence) * standard(neural) + influence * np.mean(candidates, axis=0)


def lanyard(neural, trees, graph, coefficients):
    """Undo double counting of initial rank when comparing wider shortlists."""
    order = -np.log1p(np.arange(len(neural)))
    matrix = np.column_stack([standard(v) for v in (neural, *trees, *graph, order)])
    weights = np.asarray(coefficients, float)
    if weights.shape != (matrix.shape[1],) or not np.isfinite(weights).all():
        raise ValueError("Expected one coefficient per vote and the search order")
    return matrix @ weights


def wing(neural, graph):
    if not graph:
        raise ValueError("The spatial vote requires a graph network")
    return 0.5 * standard(neural) + 0.5 * np.mean(list(map(standard, graph)), axis=0)


def choose(adjusted, chosen, modes, *, method):
    if not 1 <= modes <= 9 or not 0 <= chosen < len(adjusted.indices):
        raise ValueError("Invalid first pose or output count")
    result = accurate.promote(adjusted, int(chosen), modes)
    result.diagnostics.update(box_selector=method, ensemble_threshold=0.0)
    return result
