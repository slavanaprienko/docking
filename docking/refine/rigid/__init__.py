"""Apply the guarded five-fold rigid pose adjustment to prepared native poses."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ._inputs import ordered_rows
from ._map import apply
from ._models import load
from ._native import library

__all__ = ["adjust"]


def adjust(receptor: str | Path, ligand: str | Path, names: Sequence[str],
           xyz: np.ndarray, model_dir: str | Path, chain: str | None = None,
           *, library_path: str | Path | None = None) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Return adjusted float64 poses and per-pose factors and RMS displacements in Å.

    The inputs are a prepared receptor mmCIF and a prepared ligand CCD mmCIF.
    Supply 1–24 poses with named heavy atoms. The result follows input atom order.
    The optional chain selects a receptor mmCIF label_asym_id.
    """
    if chain is not None and (not isinstance(chain, str) or not chain):
        raise ValueError("Expected a nonempty receptor chain label")
    atom_names = np.asarray(names)
    coordinates = np.asarray(xyz)
    if (atom_names.ndim != 1 or atom_names.dtype.kind != "U" or not len(atom_names)
            or coordinates.ndim != 3 or not 1 <= len(coordinates) <= 24
            or coordinates.shape[1:] != (len(atom_names), 3) or coordinates.dtype.kind not in "fiu"
            or not np.isfinite(coordinates).all()):
        raise ValueError("Expected 1 to 24 finite poses with named heavy atoms")
    coordinates = coordinates.astype(np.float64, copy=False)
    if not np.isfinite(coordinates).all():
        raise ValueError("Coordinates exceed float64 range")
    native = library(library_path)
    models = load(Path(model_dir).resolve())
    rec, poses, ordered, inverse = ordered_rows(native, receptor, ligand, tuple(atom_names),
                                                coordinates, chain)
    adjusted, diagnostic = apply(native, rec, poses, ordered, models)
    return np.ascontiguousarray(adjusted[:, inverse, :]), diagnostic
