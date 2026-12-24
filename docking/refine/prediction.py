"""Portable inference over a prepared heavy-atom archive for one ligand."""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import choice, rigid
from .rigid._native import library


@dataclass(frozen=True)
class Refined:
    """Original archive indices, adjusted coordinates and the corresponding input poses."""

    indices: np.ndarray
    input_xyz: np.ndarray
    xyz: np.ndarray
    input_energy: np.ndarray
    diagnostics: dict


def candidates(evidence, preference):
    """Keep the same subset throughout both passes of diversity selection."""
    return np.union1d(np.argsort(-preference, kind="stable")[:128],
                      np.argsort(-evidence, kind="stable")[:248])


def cover(native, xyz, evidence, preference):
    """Call the same fixed-subset selection rule as the native archive ranker."""
    points, mass, pref = [np.ascontiguousarray(x, dtype=np.float32) for x in (xyz, evidence, preference)]
    if (points.ndim != 3 or points.shape[2] != 3 or not 24 <= len(points) <= 376 or
            not 1 <= points.shape[1] <= 2048 or mass.ndim != 2 or mass.shape != pref.shape or
            mass.shape[1] != len(points) or not 1 <= len(mass) <= 8 or
            any(not x.flags.aligned or not np.isfinite(x).all() for x in (points, mass, pref))):
        raise ValueError("Invalid candidate or score arrays for diversity selection")
    result = np.empty((len(mass), 24), np.uint32)
    real = np.ctypeslib.ndpointer(np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    indices = np.ctypeslib.ndpointer(np.uint32, flags=("C_CONTIGUOUS", "ALIGNED"))
    try:
        select = native.docking_rigid_cover
    except AttributeError as exc:
        raise ValueError("Rebuild the native refinement library with pose selection enabled") from exc
    select.argtypes = [ct.c_uint] * 3 + [real] * 3 + [indices]
    select.restype = ct.c_int
    if select(len(points), points.shape[1], len(mass), points, mass, pref, result):
        raise ValueError("Native diversity selection failed")
    if np.any(result >= len(points)) or any(len(set(row)) != 24 for row in result):
        raise ValueError("Invalid selected indices")
    return result


def validate(pool):
    """Reject misaligned score arrays before computing the local features."""
    keys = ("poses_A", "native_energy", "evidence", "preference",
            "ccd_names", "baseline_indices", "ranked_indices")
    try:
        xyz, energy, mass, pref, names, base, ranked = [np.asarray(pool[k]) for k in keys]
    except KeyError as exc:
        raise ValueError(f"Missing ranked archive field {exc.args[0]}") from exc
    maximum = 1728 if bool(pool.get("site_extra", False)) else 1152
    if bool(pool.get("shape_extra", False)):
        maximum += 288
    if (xyz.ndim != 3 or not 1 <= len(xyz) <= maximum or xyz.shape[2] != 3 or
            not 1 <= xyz.shape[1] <= 2048 or names.shape != (xyz.shape[1],) or
            names.dtype.kind != "U" or len(set(names)) != len(names) or
            any(not n or n.strip() != n or not n.isprintable() for n in names) or
            any(x.shape != (len(xyz),) for x in (mass, pref, energy)) or
            any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (xyz, energy, mass, pref))):
        if (names.ndim == 1 and names.size and xyz.shape == (0, names.size, 3)
                and all(x.shape == (0,) for x in (mass, pref, energy, base, ranked))):
            raise ValueError("Native search returned no poses. Try a different --seed or a larger --search-budget.")
        raise ValueError("Invalid ranked archive coordinates, atom names or scores")
    for order in (base, ranked):
        if (order.ndim != 1 or order.dtype.kind not in "iu" or
                not 1 <= len(order) <= min(len(xyz), 24) or
                np.any(order < 0) or np.any(order >= len(xyz)) or len(set(order)) != len(order)):
            raise ValueError("Invalid native or learned archive order")
    return xyz, energy, mass, pref, names, base, ranked


def refine(receptor, ligand, pool, model_dir, library_path, *, chain=None, modes=9,
           rerank=True, move=True, threads=1):
    """Refine a thorough, ranked native archive. No reference coordinates are required.

    Receptor and ligand paths must describe the exact inputs to the supplied archive.
    Input energies refer exclusively to input_xyz. An undersized archive retains
    the ordinary learned order and coordinates, as reported in diagnostics.
    """
    if type(threads) is not int or not 1 <= threads <= 256:
        raise ValueError("Use 1 to 256 threads")
    if type(modes) is not int or not 1 <= modes <= 9:
        raise ValueError("Request between one and nine poses")
    if not (rerank or move):
        raise ValueError("Enable at least one refinement step")
    model_dir = Path(model_dir)
    xyz, energy, mass, pref, names, base, ranked = validate(pool)
    changes = np.zeros(len(xyz), dtype=np.float32)
    fallback = min(len(base), len(ranked)) < 24
    info = dict(fallback="fewer_than_24_modes" if fallback else None,
                pool_size=len(xyz), original_order=ranked.tolist())
    order = ranked
    if rerank and not fallback:
        selected = candidates(mass, pref)
        changes[selected] = choice.shift(receptor, ligand, pool, selected, model_dir / "choice",
                                         chain, native=library(library_path), threads=threads)
        delta = np.stack([np.zeros(len(selected), np.float32), changes[selected]])
        picks = cover(library(library_path), xyz[selected], mass[selected][None, :] + delta,
                      pref[selected][None, :] + delta)
        replay, order = selected[picks]
        if not np.array_equal(replay, ranked):
            raise ValueError("Ranked pool does not reproduce the native selection. Check model and build versions")
        info["rescored_candidates"] = len(selected)
    indices = order[:modes].astype(np.intp)
    source = xyz[indices].astype(np.float64)
    info.update(order=order.tolist(), selected=indices.tolist(), atom_adjustment=changes[indices].tolist())
    updated = source.copy()
    movement = dict(factors=[0.] * len(indices), rmsd=[0.] * len(indices))
    if move and not fallback:
        # Match the canonical order used when adjusting several selections at once.
        sorted_ids, inverse = np.unique(indices, return_inverse=True)
        shifted, details = rigid.adjust(receptor, ligand, names, xyz[sorted_ids].astype(np.float64),
                                         model_dir / "rigid", chain, library_path=library_path)
        updated = shifted[inverse]
        movement = {key: np.asarray(details[key])[inverse].tolist() for key in ("factors", "rmsd")}
    info.update(step_factor=movement["factors"], displacement_A=movement["rmsd"])
    return Refined(indices, source, updated, energy[indices].copy(), info)
