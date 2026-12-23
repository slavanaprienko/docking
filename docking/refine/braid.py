"""Second-stage chemical ranking on the actual expanded Sieve candidate union."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from . import precision as P, quay, sieve


VERSION = "braid-sieve-union-v1"


def feature_signature():
    return hashlib.sha256(json.dumps([VERSION, P.physics.NAMES, P.choice.SUMMARY_FEATURES]).encode()).hexdigest()


@lru_cache(maxsize=2)
def weights_hash(directory):
    directory = Path(directory)
    paths = [directory / "physics.json", *sorted(path for path in (directory / "choice").rglob("*") if path.is_file())]
    return hashlib.sha256("\n".join(str(path.relative_to(directory)) + ":" + hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in paths).encode()).hexdigest()


def local_inputs(receptor, ligand, pool, ids, cold, model_dir, native, *, chain=None, threads=1):
    """Share native 890-term and Choice computations between inference and training."""
    xyz, _, _, _, names, _, _ = P.validate(pool)
    matrix = P.physics.encode(receptor, ligand, tuple(names), xyz[ids], native=native, chain=chain).matrix()
    if not np.isfinite(matrix).all() or np.max(np.abs(matrix)) > 65504:
        raise ValueError("Physical interaction features outside the trained range")
    matrix = matrix.astype(np.float16).astype(np.float64)
    atom, summary = P.choice.shift(receptor, ligand, pool, ids, Path(model_dir) / "choice", chain,
                                  native=native, threads=threads, return_summary=True)
    linear = (matrix * np.sqrt(25. / len(names))) @ P.coefficients(model_dir)
    reference = linear[np.searchsorted(ids, cold)]
    adjustment = .45 * np.clip((linear - reference.mean()) / max(reference.std(), .08), -2.5, 2.5)
    return matrix, atom, summary, adjustment


def features(poses, elements, marker, marker_elements, energy, interactions,
             evidence, preference, atom, linear, prior, atom_summary,
             full_features, learned, ids, cold, added):
    """Combine full-pool evidence, exact native chemistry, and selection provenance."""
    # Existing Quay/Sextant context also supports a masked marker-free input.
    context = quay.features(poses, elements, marker, marker_elements, energy, interactions,
                            evidence, preference, atom, linear, prior)
    terms = interactions / len(elements)
    # Full-pool ranks and relative statistics must remain relative to the
    # complete archive, rather than being re-estimated on this selected union.
    learned = np.asarray(learned)
    rank = np.zeros(len(learned), dtype=float)
    rank[added] = np.log1p(np.arange(1, len(added) + 1))
    provenance = np.column_stack((np.isin(ids, cold), np.isin(ids, added), rank[ids],
                                  learned[ids], sieve.relative(learned[:, None])[ids, 0],
                                  sieve.percentiles(learned)[ids],
                                  np.full(len(ids), len(cold) / len(learned)),
                                  np.full(len(ids), len(added) / len(learned))))
    result = np.column_stack((context, terms, atom_summary, sieve.relative(atom_summary),
                              full_features[ids], provenance))
    if not np.isfinite(result).all() or np.max(np.abs(result)) > 65504:
        raise ValueError("Braid features outside the float16 storage range")
    # Quantize identically at training and inference. The native terms are
    # already quantized in Trim, and half-precision keeps the cache compact.
    return np.ascontiguousarray(result, dtype=np.float16)


def order(xyz, evidence, preference, correction, scores, weight, first, *, squared=None):
    """Select 24 diverse poses from the whole expanded candidate set."""
    learned = weight * P._scaled(scores, .2)
    mass, vote = evidence + correction + learned, preference + correction + learned
    chosen = int(np.argmax(scores)) if first else None
    return sieve.cover(xyz, mass, vote, first=chosen, squared=squared)


@lru_cache(maxsize=2)
def load(path):
    import lightgbm
    return lightgbm.Booster(model_file=str(Path(path)))


def predict_features(path, values):
    model = load(str(Path(path).resolve()))
    if model.num_feature() != values.shape[1]:
        raise ValueError("Incompatible Braid feature width")
    return model.predict(values.astype(np.float32), num_threads=1)


@lru_cache(maxsize=2)
def configuration(path, sieve_path, model_dir):
    model = Path(path)
    spec = json.loads(model.with_suffix(".json").read_text())
    if (spec["format"] != VERSION or spec["feature_sha256"] != feature_signature()
            or spec["model_sha256"] != hashlib.sha256(model.read_bytes()).hexdigest()
            or spec["sieve_sha256"] != hashlib.sha256(Path(sieve_path).read_bytes()).hexdigest()
            or spec["weights_sha256"] != weights_hash(str(Path(model_dir).resolve()))):
        raise ValueError("Braid model or Sieve checkpoint does not match its training receipt")
    weight, first = spec["weight"], spec["first"]
    if not np.isfinite(weight) or weight < 0 or type(first) is not bool:
        raise ValueError("Invalid Braid coverage policy")
    return weight, first
