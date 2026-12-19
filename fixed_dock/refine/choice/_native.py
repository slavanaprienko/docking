"""Optional CPU kernels for the frozen atom environment and tree models."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from . import _environment as env
from ._trees import MAX_LEAVES, MAX_NODES, TREE_COUNT


def _array(dtype, dimensions, shape=None):
    return np.ctypeslib.ndpointer(dtype=dtype, ndim=dimensions, shape=shape,
                                flags=("C_CONTIGUOUS", "ALIGNED"))


@lru_cache(maxsize=4)
def kernels(native):
    """Allow a v0.8 library to use the original NumPy path."""
    if (native is None or not hasattr(native, "fixed_dock_choice_contacts")
            or not hasattr(native, "fixed_dock_choice_context")
            or not hasattr(native, "fixed_dock_choice_predict")):
        return None
    contacts = native.fixed_dock_choice_contacts
    contacts.argtypes = [
        ct.c_size_t, _array(np.float64, 2), _array(np.float64, 2),
        ct.c_size_t, _array(np.float64, 2), ct.c_size_t,
        _array(np.float64, 3), _array(np.float64, 3), _array(np.float32, 3), ct.c_uint,
    ]
    contacts.restype = ct.c_int
    predict = native.fixed_dock_choice_predict
    nodes = (TREE_COUNT, MAX_NODES)
    predict.argtypes = [
        ct.c_size_t, _array(np.float32, 2), _array(np.uint8, 2, nodes),
        _array(np.float64, 2, nodes), _array(np.int8, 2, nodes), _array(np.int8, 2, nodes),
        _array(np.float64, 2, (TREE_COUNT, MAX_LEAVES)), _array(np.float64, 1), ct.c_uint,
    ]
    predict.restype = ct.c_int
    context = native.fixed_dock_choice_context
    context.argtypes = [
        ct.c_size_t, _array(np.float64, 2), _array(np.uint8, 2), ct.c_size_t,
        _array(np.float64, 3), ct.c_size_t, _array(np.float64, 2), _array(np.float32, 3),
        ct.c_uint,
    ]
    context.restype = ct.c_int
    return contacts, predict, context


def _receptor(rec):
    bits = rec.types.astype(np.uint16) @ (2 ** np.arange(12, dtype=np.uint16))
    data = np.column_stack((
        rec.axes, rec.normal, rec.hydrogen.reshape(len(rec.xyz), 9), rec.degree, rec.lone_pair,
        rec.radius, rec.charge, rec.donor, rec.acceptor, rec.backbone, rec.metal, rec.hydrophobic,
        rec.h_donor, rec.h_acceptor, rec.burial, rec.residue, bits,
    ))
    if data.shape != (len(rec.xyz), 29) or rec.xyz.shape != (len(rec.xyz), 3):
        raise ValueError("Invalid receptor site dimensions")
    return np.ascontiguousarray(data, np.float64)


def _ligand(lig):
    desc = lig.description
    lookup = env.FEATURE_INDEX
    data = np.column_stack((
        desc[:, lookup["heavy_degree"]], lig.lone_pair, desc[:, lookup["vdw_radius_A"]],
        desc[:, lookup["formal_charge"]], lig.donor, lig.acceptor, lig.hydrophobic,
    ))
    if data.shape != (len(lig.atom_names), 7):
        raise ValueError("Invalid ligand site dimensions")
    return np.ascontiguousarray(data, np.float64)


def transform(kernels, environment, xyz, atom_names, threads):
    """Preserve the trained column order and final quantization in choice.shift."""
    contacts, _, surroundings = kernels
    rec, lig = environment.receptor, environment.ligand
    if tuple(atom_names) != environment.atom_names:
        raise ValueError("Input atom names must equal heavy CCD atom order")
    if xyz.shape != (len(xyz), len(lig.atom_names), 3):
        raise ValueError("Unexpected pose shape")
    rxyz = np.ascontiguousarray(rec.xyz, np.float64)
    rmeta, lmeta = _receptor(rec), _ligand(lig)
    rings = np.ascontiguousarray(np.column_stack((rec.ring_center, rec.ring_normal)), np.float64)
    local = np.ascontiguousarray(lig.exclude_local, np.uint8)
    if rings.shape != (len(rings), 6) or local.shape != (len(lmeta), len(lmeta)):
        raise ValueError("Invalid ring geometry or ligand connectivity")
    context = len(env.CHEMISTRY_NAMES)
    first = context + len(env.LIGAND_CONTEXT_NAMES)
    last = len(env.FEATURE_NAMES) - len(env.AROMATIC_NAMES)
    if last - first != 117 or len(env.FEATURE_NAMES) != 160:
        raise ValueError("Unsupported contact feature count")
    out = np.empty((*xyz.shape[:2], len(env.FEATURE_NAMES)), np.float32)
    out[:, :, :context] = lig.description
    for start in range(0, len(xyz), 64):
        batch = slice(start, start + 64)
        pos = np.ascontiguousarray(xyz[batch], np.float64)
        center, normal, by_atom = env.ring_geometry(pos, lig.rings)
        axis, _, confidence = env.bond_axes(pos, lig.edges)
        geometry = np.ascontiguousarray(np.concatenate((axis, by_atom), axis=-1), np.float64)
        if geometry.shape != (*pos.shape[:2], 6):
            raise ValueError("Invalid directional features")
        middle = np.empty((*pos.shape[:2], last - first), np.float32)
        if contacts(len(rxyz), rxyz, rmeta, len(lmeta), lmeta, len(pos), pos,
                    geometry, middle, threads):
            raise ValueError("Native atom contact calculation failed")
        out[batch, :, first:last] = middle
        extra = np.empty((*pos.shape[:2], 10), np.float32)
        if surroundings(len(lmeta), lmeta, local, len(pos), pos, len(rings), rings, extra, threads):
            raise ValueError("Native ligand context calculation failed")
        out[batch, :, context] = confidence
        out[batch, :, context + 1:context + 8] = extra[..., :7]
        out[batch, :, context + 8] = np.linalg.norm(by_atom, axis=-1) > .5
        # The pose archive holds heavy atoms only.
        out[batch, :, context + 9] = 0.
        out[batch, :, last:] = env.aromatic_environment(lig, rec, pos, center, normal, include_atoms=False)
        out[batch, :, last + 4:last + 7] = extra[..., 7:]
    return out


def scores(predict, values, model, threads):
    if values.shape != (len(values), 160):
        raise ValueError("Expected 160 atom features")
    out = np.empty(len(values), np.float64)
    arrays = [np.require(a, requirements=["C", "A"]) for a in (
        model.feature, model.threshold, model.left, model.right, model.value,
    )]
    if predict(len(values), values, *arrays, out, threads):
        raise ValueError("Native choice prediction failed")
    return out
