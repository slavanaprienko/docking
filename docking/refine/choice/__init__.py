"""Atom-environment correction for Docking pose-pool rankings."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from . import _native
from ._environment import (AtomEnvironment, FEATURE_INDEX, LIGAND_CONTEXT_NAMES, PACKING_NAMES,
                           DIRECTION_NAMES, COMPETITION_NAMES, ELECTROSTATIC_NAMES, AROMATIC_NAMES)
from ._trees import load_forests

__all__ = ["shift"]

SUMMARY_FEATURES = (LIGAND_CONTEXT_NAMES + PACKING_NAMES + DIRECTION_NAMES + COMPETITION_NAMES
                    + ELECTROSTATIC_NAMES + AROMATIC_NAMES)
SUMMARY_INDICES = np.asarray([FEATURE_INDEX[name] for name in SUMMARY_FEATURES], dtype=np.intp)


def _indices(values, count, label, *, allow_empty=False):
    indices = np.asarray(values)
    if indices.ndim == 1 and indices.size == 0 and allow_empty:
        return np.empty(0, dtype=np.intp)
    if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
            or (indices < 0).any() or (indices >= count).any()):
        raise ValueError(f"Invalid {label} in choice pose pool")
    return indices.astype(np.intp, copy=False)


def _controls(energy, baseline):
    count = len(energy)
    ordered = np.argsort(energy, kind="stable")
    spaced = ordered[np.linspace(0, min(count, max(20, count // 5)) - 1,
                                 min(24, count), dtype=int)]
    selected = np.zeros(count, dtype=bool)
    selected[np.r_[baseline, ordered[:48], spaced]] = True
    return ordered[selected[ordered]]


def _normalize(scores, controls):
    z = scores.astype(np.float32)
    relative = (z - z[controls].mean(0)) / np.maximum(.25, z[controls].std(0))
    pooled = np.clip(relative, -4., 4.).mean(1)
    return np.clip((pooled - pooled[controls].mean()) / max(.25, pooled[controls].std()),
                   -2.5, 2.5)


def shift(receptor: str | Path, ligand: str | Path, pool: Mapping,
          indices: Sequence[int] | np.ndarray, model_dir: str | Path,
          chain: str | None = None, *, native=None, threads=1, return_summary=False):
    """Return float32 corrections in the order of the supplied candidate indices.

    Supply the prepared receptor mmCIF, prepared ligand CCD, and native pose pool.
    The coordinates and CCD names must use the prepared CCD's heavy-atom order.
    Pass a receptor mmCIF label_asym_id as chain to restrict the environment.
    """
    if type(threads) is not int or not 1 <= threads <= 256:
        raise ValueError("Use 1 to 256 threads")
    if chain is not None and (not isinstance(chain, str) or not chain):
        raise ValueError("Expected a nonempty receptor chain label")
    try:
        poses = np.asarray(pool["poses_A"])
        energy = np.asarray(pool["native_energy"])
        base = pool["baseline_indices"]
        names = pool["ccd_names"]
    except KeyError as exc:
        raise ValueError(f"Missing choice pose-pool field: {exc.args[0]}") from exc
    if (poses.ndim != 3 or poses.shape[2] != 3 or not poses.shape[1]
            or poses.dtype.kind != "f" or not np.isfinite(poses).all()):
        raise ValueError("Expected finite floating poses_A with shape (pose, atom, 3)")
    if (energy.shape != (len(poses),) or energy.dtype.kind not in "if"
            or not np.isfinite(energy).all()):
        raise ValueError("Expected finite numeric native_energy aligned with poses_A")
    baseline = _indices(base, len(poses), "baseline_indices")
    if len(np.unique(baseline)) != len(baseline):
        raise ValueError("Expected distinct baseline_indices")
    atom_names = np.asarray(names)
    if atom_names.shape != (poses.shape[1],) or atom_names.dtype.kind != "U":
        raise ValueError("Expected ccd_names in the prepared CCD heavy-atom order")
    chosen = _indices(indices, len(poses), "candidate indices", allow_empty=True)
    if not len(chosen):
        correction = np.empty(0, dtype=np.float32)
        if return_summary:
            return correction, np.empty((0, 3 * len(SUMMARY_INDICES)), dtype=np.float32)
        return correction
    controls = _controls(energy, baseline)
    ids = np.union1d(controls, chosen)
    anchors = np.searchsorted(ids, controls)

    env = AtomEnvironment.from_files(receptor, ligand, chain=chain)
    kernels = _native.kernels(native)
    xyz = np.ascontiguousarray(poses[ids])
    table = (env.transform(xyz, atom_names=atom_names) if kernels is None else
             _native.transform(kernels, env, xyz, atom_names, threads))
    if not np.isfinite(table).all() or np.max(np.abs(table)) >= 64000:
        raise ValueError("Choice atom-environment features exceed the supported range")
    values = table.reshape(-1, table.shape[-1]).astype(np.float16).astype(np.float32)
    folds = []
    for model in load_forests(Path(model_dir).resolve()):
        raw = (model.predict(values) if kernels is None else
               _native.scores(kernels[1], values, model, threads))
        folds.append(_normalize(raw.reshape(table.shape[:2]), anchors))
    correction = .55 * np.mean(folds, axis=0)
    positions = np.searchsorted(ids, chosen)
    if return_summary:
        # Reuse the quantized native atom table already used by Choice. These
        # pose-level summaries retain local contact extremes and means.
        selected = values.reshape(table.shape)[positions][:, :, SUMMARY_INDICES]
        summary = np.column_stack((selected.mean(1), selected.min(1), selected.max(1)))
        return correction[positions], summary
    return correction[positions]
