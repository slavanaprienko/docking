"""Explain training failures only after the out-of-fold predictions are fixed.

The observational strata deliberately separate input descriptors from those
requiring the training answer. They must never be consumed by a predictor or
used to choose per-case weights.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
from rdkit.Chem import rdMolDescriptors as desc
from docking.tributary import chemistry
from docking.rapids import sluice
from research.tributary.kit import Training, digest, write, sha
from research.tributary.sample import packet

METAL = chemistry.K["M"]


def category(v, edges):
    return int(np.searchsorted(edges, v, side="left"))


def inputs(s):
    mol = s.mol
    center, span = s.box
    rec = s.protein
    dr = np.linalg.norm(rec[:, :3] - center, axis=1)
    core = dr <= 8.0
    elements = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    charges = np.array([a.GetFormalCharge() for a in mol.GetAtoms()])
    shape = np.linalg.eigvalsh(np.cov(s.ligand[:, :3].T))
    rings = mol.GetRingInfo().AtomRings()
    return dict(
        heavy=category(len(elements), [17, 25, 34, 45]),
        rotors=category(len(s.hinges), [2, 5, 8, 12]),
        rb=category(desc.CalcNumRotatableBonds(mol), [2, 5, 8, 12]),
        halogen=bool(np.isin(elements, [17, 35, 53]).any()),
        donor=category(desc.CalcNumHBD(mol), [0, 2, 4]),
        acceptor=category(desc.CalcNumHBA(mol), [2, 5, 8]),
        polar_area=category(desc.CalcTPSA(mol), [45, 90, 140]),
        aromatic=category(desc.CalcNumAromaticRings(mol), [0, 1, 3]),
        nonaromatic=category(desc.CalcNumAliphaticRings(mol), [0, 1]),
        large_ring=any(len(r) >= 8 for r in rings),
        flat=bool(shape[0] < 0.09 * max(shape.sum(), 0.01)),
        positive=bool((charges > 0).any()),
        negative=bool((charges < 0).any()),
        charge=int(np.sign(charges.sum())),
        metal=bool(((rec[:, 3] == METAL) & core).any()),
        cofactor=bool(((rec[:, 3] != METAL) & (rec[:, 7] != 0) & core).any()),
        crowding=category(int(core.sum()), [40, 70, 100]),
        box=category(float(np.cbrt(span.prod())), [16, 20, 24]),
        symmetries=category(len(s.symmetry), [1, 4, 20]),
        size_ratio=category(
            float(np.max(np.ptp(s.ligand[:, :3], axis=0)) / max(span)), [0.4, 0.65, 0.9]
        ),
    )


def diagnostic(s, x):
    g = sluice.Clearance(s)
    center = s.box[0]
    d = np.linalg.norm(x[:, None] - g.rec, axis=-1)
    v = d / g.scale
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("Invalid native overlaps")
    i, j = np.unravel_index(np.argmin(v), v.shape)
    nearest = s.protein[j]
    if v[i, j] >= 0.75:
        clash = "none"
    elif nearest[3] == METAL:
        clash = "metal"
    elif nearest[7]:
        clash = "cofactor"
    else:
        clash = "backbone" if nearest[5] else "sidechain"
    contacts = d < 4.5
    return dict(
        overlap=clash,
        minimum=category(float(v.min()), [0.55, 0.75, 0.85, 0.95]),
        displaced=category(
            float(np.linalg.norm(x.mean(0) - center)), [1.0, 2.0, 3.0, 5.0]
        ),
        outside=bool((np.abs(x - center) > s.box[1] / 2).any()),
        exposed=category(float(np.mean(~contacts.any(1))), [0.05, 0.20, 0.4]),
        coordination=bool(np.any(d[:, g.metal] < 2.85)),
        touched_residues=category(
            len(np.unique(s.protein[contacts.any(0), 6])), [5, 9, 14]
        ),
    )


def extract(task):
    kit, i = task
    t = packet(kit)
    s = chemistry.prepare(*t.inputs(i))
    fields = inputs(s)
    x = np.asarray(t.targets.example(t.data, i).coordinates)
    return dict(id=i, inputs=fields, label_only=diagnostic(s, x))


def run(kit, out, workers):
    with Training(kit) as t:
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows = list(pool.map(extract, [(kit, i) for i in t.ids], chunksize=6))
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete strata")
        write(out.with_suffix(".private.json"), rows)
        write(
            out,
            dict(
                source=sha(__file__),
                data=t.provenance(),
                purpose="post_prediction_diagnostic",
                rows=digest(rows),
            ),
        )
        print("Measured input and diagnostic strata", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
