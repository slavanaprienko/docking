"""Condition a mixture of native pair fields on pocket and ligand chemistry."""

from functools import lru_cache
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Lipinski, rdMolDescriptors

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from .choice._site_inputs import RESIDUES, Receptor
from .tessera import WIDTH


ELEMENTS = (6, 7, 8, 15, 16, 9, 17, 35, 53)


def element_fractions(elements):
    return np.array([np.mean(elements == z) for z in ELEMENTS], dtype=np.float32)


@lru_cache(maxsize=128)
def ligand_context(path):
    graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(path)).sole_block())[0])
    atoms = list(graph.GetAtoms())
    n = len(atoms)
    elements = np.array([atom.GetAtomicNum() for atom in atoms])
    charge = np.array([atom.GetFormalCharge() for atom in atoms])
    ring = max(map(len, graph.GetRingInfo().AtomRings()), default=0)
    values = np.r_[np.log1p(n), rdMolDescriptors.CalcNumRotatableBonds(graph) / n,
                   rdMolDescriptors.CalcNumRings(graph) / n, rdMolDescriptors.CalcNumAromaticRings(graph) / n,
                   rdMolDescriptors.CalcFractionCSP3(graph), Lipinski.NumHDonors(graph) / n,
                   Lipinski.NumHAcceptors(graph) / n, rdMolDescriptors.CalcTPSA(graph) / n,
                   Crippen.MolLogP(graph) / np.sqrt(n), charge.sum(), np.abs(charge).mean(), ring / 12.,
                   np.mean([atom.GetIsAromatic() for atom in atoms]), element_fractions(elements)]
    return values.astype(np.float32), n


@lru_cache(maxsize=128)
def pocket_context(path, center, size):
    receptor = Receptor.from_cif(path)
    center, size = np.asarray(center), np.asarray(size)
    inside = (np.abs(receptor.xyz - center) <= size / 2. + 2.).all(axis=1)
    if not inside.any():
        raise ValueError("No receptor atoms around the search pocket")
    offset = (receptor.xyz[inside] - center) / (size / 2. + 2.)
    covariance = np.cov(offset.T) if len(offset) > 2 else np.zeros((3, 3))
    residue = receptor.residue[inside]
    charge = receptor.charge[inside]
    buried = receptor.burial[inside]
    values = np.r_[np.log1p(inside.sum()), inside.sum() / np.prod(size + 4.),
                   receptor.types[inside].mean(0),
                   [np.mean(residue == i) for i in range(len(RESIDUES))],
                   charge.mean(), np.abs(charge).mean(), buried.mean(), buried.std(),
                   np.mean(np.linalg.norm(receptor.axes[inside], axis=1) > .5),
                   np.sqrt(np.maximum(0., np.linalg.eigvalsh(covariance))),
                   np.linalg.norm(offset.mean(0)), np.sort(size) / 20.]
    return values.astype(np.float32)


def marker_context(points, elements, query_atoms):
    if points is None or len(points) < 2:
        return np.zeros(6 + len(ELEMENTS), dtype=np.float32)
    points, elements = np.asarray(points), np.asarray(elements)
    spread = np.sqrt(np.maximum(0., np.linalg.eigvalsh(np.cov(points.T))))
    return np.r_[1., np.log1p(len(points)), np.log(len(points) / query_atoms), spread / 5.,
                 element_fractions(elements)].astype(np.float32)


def context(receptor, ligand, center, size, points=None, elements=None):
    query, atoms = ligand_context(str(Path(ligand).resolve()))
    pocket = pocket_context(str(Path(receptor).resolve()), tuple(map(float, center)), tuple(map(float, size)))
    return np.r_[query, pocket, marker_context(points, elements, atoms)].astype(np.float32)


def gate(features, mean, scale, coefficients):
    values = np.clip((features - mean) / scale, -6., 6.)
    design = np.column_stack((values, np.ones(len(values))))
    logits = design @ coefficients
    weights = np.exp(logits - logits.max(1, keepdims=True))
    return design, weights / weights.sum(1, keepdims=True)


@lru_cache(maxsize=2)
def load(path):
    with np.load(path) as data:
        model = dict(data)
    if model["experts"].shape[0] != WIDTH:
        raise ValueError("Incompatible Compass field basis")
    return model


def write_field(model_path, features, destination):
    model = load(str(Path(model_path).resolve()))
    _, weights = gate(np.asarray(features)[None], model["mean"], model["scale"], model["gate"])
    coefficients = model["experts"] @ weights[0]
    if not np.isfinite(coefficients).all() or np.max(np.abs(coefficients)) > 2.:
        raise ValueError("Invalid conditioned field coefficients")
    with Path(destination).open("w") as file:
        file.write("FDPAIR1\n")
        np.savetxt(file, coefficients.reshape(-1, 13), fmt="%.7g")
    return weights[0]
