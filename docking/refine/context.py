"""Numerical inputs and selection rules shared by CPU inference and training."""
import numpy as np

from . import precision, quay, sextant
from .choice import _native
from .choice._environment import AtomEnvironment


def atom_features(receptor, ligand, names, poses, *, native, chain=None):
    environment = AtomEnvironment.from_files(receptor, ligand, chain=chain)
    features = _native.transform(_native.kernels(native), environment, np.asarray(poses), names, 1)
    edges = environment.ligand.edges
    if not np.isfinite(features).all() or np.max(np.abs(features)) >= 64000:
        raise ValueError("Invalid local atom-environment features")
    return features, edges


def adjacency(edges, atoms):
    links = np.zeros((atoms, atoms), dtype=np.float32)
    links[edges[:, 0], edges[:, 1]] = links[edges[:, 1], edges[:, 0]] = 1
    return links / np.maximum(links.sum(1, keepdims=True), 1)


ATOM_WIDTH = 160
BOX_WIDTH = 2 * (1 + len(sextant._terms())) + 3
MARKER_WIDTH = 15


def common_features(atom_features, short_box, marker_geometry=None):
    atom = np.asarray(atom_features)
    box = np.asarray(short_box, dtype=np.float32)
    if (atom.ndim != 3 or not atom.shape[0] or not atom.shape[1] or atom.shape[2] != ATOM_WIDTH
            or box.shape != (len(atom), BOX_WIDTH) or not np.isfinite(atom).all()
            or not np.isfinite(box).all() or np.max(np.abs(atom)) >= 64000):
        raise ValueError("Invalid Rigging atom or box context features")
    geometry = (np.zeros((len(atom), MARKER_WIDTH), dtype=np.float32) if marker_geometry is None
                else np.asarray(marker_geometry, dtype=np.float32))
    if geometry.shape != (len(atom), MARKER_WIDTH) or not np.isfinite(geometry).all():
        raise ValueError("Invalid Rigging marker context features")
    return atom.astype(np.float16, copy=False), box, geometry


def coordinate_contexts(receptor, ligand, names, poses, elements, energy=None, atom_adjustment=None, displacement=None,
                        *, native, marker=None, marker_elements=None, chain=None):
    """Share native atom and interaction features between Rigging and Ballast."""
    xyz = np.asarray(poses)
    metadata_available = all(value is not None for value in (energy, atom_adjustment, displacement))
    if not metadata_available:
        if any(value is not None for value in (energy, atom_adjustment, displacement)):
            raise ValueError("Supply all shortlist metadata or omit it entirely")
        energy, atom_adjustment, displacement = (np.zeros(len(xyz)) for _ in range(3))
    energy, atom_adjustment, displacement = map(np.asarray, (energy, atom_adjustment, displacement))
    if any(value.shape != (len(xyz),) or not np.isfinite(value).all()
           for value in (energy, atom_adjustment, displacement)):
        raise ValueError("Saved shortlist metadata must contain original energy, adjustment and displacement per pose")
    atom, edges = atom_features(receptor, ligand, names, xyz, native=native, chain=chain)
    physical = precision.physics.encode(receptor, ligand, names, xyz, native=native, chain=chain).matrix()
    short_box = quay.shortlist_features(xyz, elements, energy, physical, atom_adjustment, displacement)
    geometry = None
    ballast_context = short_box if metadata_available else None
    if marker is not None:
        if marker_elements is None:
            raise ValueError("Site geometry requires marker elements")
        if metadata_available:
            ballast_context = quay.shortlist_features(xyz, elements, energy, physical, atom_adjustment, displacement,
                                                       marker, marker_elements)
            geometry = ballast_context[:, :MARKER_WIDTH]
        else:
            from . import flotilla
            geometry = flotilla.marker_features(xyz, elements, marker, marker_elements)
    return atom, edges, short_box, geometry, ballast_context


def ensemble_choice(rankings, *, threshold=.15):
    """Choose from equally weighted, standardized model scores and rank costs."""
    from .precision import _scaled

    adjusted = [_scaled(values - penalty * np.log1p(np.arange(len(values))), .2)
                for values, penalty, _ in rankings]
    average = np.mean(adjusted, axis=0)
    best = int(np.argmax(average))
    return best if average[best] - average[0] >= threshold else 0
