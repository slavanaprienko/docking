"""Rank independent candidate poses using native atom environments and optional site geometry."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .choice import _native
from .choice._environment import AtomEnvironment, FEATURE_INDEX, FEATURE_NAMES as ATOM_NAMES


GROUPS = ("ligand_donor", "ligand_acceptor", "ligand_hydrophobic")
GROUP_FEATURES = (
    "nearest_receptor_A", "nearest_polar_receptor_A", "near_contact_mass",
    "shell_enclosure", "hydrophobic_contact_compatibility", "max_vdw_overlap_A",
    "buried_ligand_polar_unsatisfied", "available_buried_receptor_polar_max",
    "uncompensated_polar_occlusion_max", "salt_contact_max",
)
STATISTICS = ("mean", "max", "min")
MARKER_WIDTH = 15
FEATURE_NAMES = (
    tuple(f"atom_{stat}_{name}" for stat in STATISTICS for name in ATOM_NAMES)
    + tuple(f"{group}_{stat}_{name}" for group in GROUPS for stat in STATISTICS for name in GROUP_FEATURES)
    + tuple(f"marker_{i}" for i in range(MARKER_WIDTH)) + ("marker_present",)
)
WIDTH = len(FEATURE_NAMES)
MARKER_START = WIDTH - MARKER_WIDTH - 1
GATE_SCALE_FLOOR = .2


def summarize(atom_environment, marker_geometry=None):
    """Build one row per pose from the archived native atom feature tensor.

    The final 16 columns are the first 15 raw Sextant spatial features and
    their presence flag. No pose-order or energy features enter the matrix.
    """
    atom = np.asarray(atom_environment)
    if (atom.ndim != 3 or not atom.shape[0] or not atom.shape[1]
            or atom.shape[2] != len(ATOM_NAMES) or not np.isfinite(atom).all()
            or np.max(np.abs(atom)) >= 64000):
        raise ValueError("Expected finite native atom environment (poses, heavy atoms, 160)")
    # The archived Binnacle features have float16 storage precision.
    atom = atom.astype(np.float16, copy=False).astype(np.float32)
    result = [atom.mean(1), atom.max(1), atom.min(1)]
    grouped = atom[:, :, [FEATURE_INDEX[name] for name in GROUP_FEATURES]]
    for group in GROUPS:
        mask = atom[:, :, FEATURE_INDEX[group]] > .5
        count = mask.sum(1).astype(np.float32)[:, None]
        mean = grouped.sum(1, where=mask[..., None]) / np.maximum(count, 1.)
        high = grouped.max(1, where=mask[..., None], initial=-np.inf)
        low = grouped.min(1, where=mask[..., None], initial=np.inf)
        result.extend((mean, np.where(count, high, 0.), np.where(count, low, 0.)))
    if marker_geometry is None:
        result.append(np.zeros((len(atom), MARKER_WIDTH + 1), dtype=np.float32))
    else:
        geometry = np.asarray(marker_geometry, dtype=np.float32)
        if geometry.shape != (len(atom), MARKER_WIDTH) or not np.isfinite(geometry).all():
            raise ValueError("Expected 15 finite raw marker geometry columns per pose")
        result.extend((geometry, np.ones((len(atom), 1), dtype=np.float32)))
    return np.ascontiguousarray(np.column_stack(result), dtype=np.float32)


def marker_features(poses, elements, marker, marker_elements):
    """Compute raw Sextant geometry independently for each candidate.

    Sextant normally uses the first pose's intraligand distances for all
    candidates. Each pose supplies its own distances here so its score is
    independent of which arm or candidate is listed first.
    """
    from . import sextant

    xyz = np.asarray(poses)
    elements, marker, marker_elements = map(np.asarray, (elements, marker, marker_elements))
    if (xyz.ndim != 3 or xyz.shape[1:] != (len(elements), 3) or not len(xyz)
            or marker.shape != (len(marker_elements), 3) or not len(marker)
            or not np.isfinite(xyz).all() or not np.isfinite(marker).all()):
        raise ValueError("Invalid query or marker geometry")
    return np.asarray([sextant.spatial_features(pose[None], elements, marker, marker_elements,
                                                np.zeros(1))[0][0, :MARKER_WIDTH]
                       for pose in xyz], dtype=np.float32)


def features(receptor, ligand, names, poses, *, native, elements=None, marker=None,
             marker_elements=None, chain=None):
    # Binnacle uses this same native transform. Flotilla does not need the
    # graph-network edges or its PyTorch runtime.
    environment = AtomEnvironment.from_files(receptor, ligand, chain=chain)
    atom = _native.transform(_native.kernels(native), environment, np.asarray(poses), names, 1)
    geometry = None
    if marker is not None:
        if elements is None or marker_elements is None:
            raise ValueError("Marker geometry requires query and marker elements")
        geometry = marker_features(poses, elements, marker, marker_elements)
    return summarize(atom, geometry)


@lru_cache(maxsize=3)
def load(path):
    import lightgbm

    model = lightgbm.Booster(model_file=str(path))
    if model.num_feature() != WIDTH or tuple(model.feature_name()) != FEATURE_NAMES:
        raise ValueError("Incompatible Flotilla feature schema")
    return model


def predict(path, values, *, threads=1):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != WIDTH or not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid Flotilla feature rows")
    return load(str(Path(path).resolve())).predict(values, num_threads=threads)


def scores(path, receptor, ligand, names, poses, *, native, elements=None,
           marker=None, marker_elements=None, chain=None, threads=1):
    values = features(receptor, ligand, names, poses, native=native, elements=elements,
                      marker=marker, marker_elements=marker_elements, chain=chain)
    return predict(path, values, threads=threads)


def choose(values, scores, poses=None):
    """Choose by learned score, with feature/geometry tie-breaking independent of rank."""
    scores = np.asarray(scores)
    if scores.shape != (len(values),) or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per candidate")
    candidates = np.flatnonzero(scores == scores.max())
    if len(candidates) == 1:
        return int(candidates[0])
    return int(min(candidates, key=lambda i: (values[i].tobytes(),
                                              b"" if poses is None else poses[i].tobytes())))


def gate_margins(scores, incumbent, candidate, pool=None):
    """Compare two candidates on the same absolute and pool-scaled score axes."""
    scores = np.asarray(scores, dtype=np.float64)
    if pool is None:
        values = scores
    else:
        # The incumbent can be outside an individual search arm. Include it
        # once in that arm's pool so the scaling describes both alternatives.
        values = scores[np.unique(np.r_[pool, incumbent])]
    absolute = float(scores[candidate] - scores[incumbent])
    return {"absolute": absolute, "standardized": absolute / max(GATE_SCALE_FLOOR, float(values.std()))}


def gate_accepts(rule, margins):
    threshold = rule["threshold"]
    return threshold is not None and margins["absolute"] > 0. and margins[rule["metric"]] >= threshold
