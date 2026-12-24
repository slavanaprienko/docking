"""Per-atom labels for Gannet, computed only on the external training complexes."""

from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import gemmi
import numpy as np
from rdkit import RDLogger

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine.context import adjacency
from docking.refine.sounder import schema
from .learn import WIDTH

RDLogger.DisableLog("rdApp.*")


@dataclass
class Example:
    group: str
    key: str
    redock: bool
    atom: np.ndarray
    edge: np.ndarray
    pose: np.ndarray
    label: np.ndarray
    error: np.ndarray
    xyz: np.ndarray | None = None
    augmented: int = 0
    displacement: np.ndarray | None = None


@lru_cache(maxsize=2048)
def symmetries(corpus, query):
    path = corpus / query / "ligand.cif"
    mol = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(path)).sole_block())[0])
    matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=True, maxMatches=4096)
    if not matches or len(matches) >= 4096:
        raise ValueError("Inconsistent ligand automorphisms")
    return np.asarray(matches, dtype=np.intp)


def matched_errors(x, reference, permutations, *, vectors=False):
    """Choose one chemically equivalent atom mapping per pose, never per atom."""
    best = np.full(len(x), np.inf)
    errors = np.empty(x.shape[:2], np.float32)
    if vectors:
        target = np.empty(x.shape, np.float32)
    for order in permutations:
        residual = reference[order] - x
        squared = np.square(residual).sum(2)
        rms = squared.mean(1)
        changed = rms < best
        if vectors:
            target[changed] = residual[changed]
        errors[changed] = squared[changed]
        best = np.minimum(best, rms)
    return (np.sqrt(errors), target) if vectors else np.sqrt(errors)


def read(row, *, root, limit, signature, positions=False, pairs=None, atom_only=False, vectors=False):
    key = row["pair"]
    with np.load(root / "decoys" / row["split"] / (key + ".npz")) as data:
        if (
            str(data["pair"]) != key
            or str(data["family"]) != row["family"]
            or str(data["schema"]) != signature
        ):
            raise ValueError("Unregistered graph data")
        n = min(limit, len(data["atom"]))
        xyz = data["xyz"][:n]
        perm = symmetries(root / "corpus", key.split("__")[0])
        if vectors:
            if not positions or pairs is not None:
                raise ValueError("Motion training requires unmodified sets of coordinates")
            error, displacement = matched_errors(xyz, data["reference"], perm, vectors=True)
        else:
            error, displacement = matched_errors(xyz, data["reference"], perm), None
        labels = data["label"][:n]
        if n < 24 or not np.allclose(np.sqrt(np.square(error).mean(1)), labels, atol=1.0e-4):
            raise ValueError(f"Per-atom labels disagree with pose label for {key}")
        atom = data["atom"][:n].copy()
        features = np.empty((n, 0)) if atom_only else data["features"][:n].copy()
        edges = data["edges"]
    if (
        atom.shape != (*xyz.shape[:2], 160)
        or features.shape != (n, 0 if atom_only else WIDTH)
        or not np.isfinite(atom).all()
        or not np.isfinite(features).all()
    ):
        raise ValueError(f"Invalid graph features for {key}")
    augmented = 0
    if pairs is not None and row["split"] == "train":
        from .augment import VERSION

        if positions or not atom_only:
            raise ValueError("Matched pairs are for the contact model")
        with np.load(pairs / (key + ".npz")) as added:
            if str(added["version"]) != VERSION or str(added["key"]) != key:
                raise ValueError("Mismatched augmentation")
            counts = added["label"]
            extra, delta = added["atom"], added["error"]
        if (
            counts.shape != (10,)
            or extra.shape != (10, *atom.shape[1:])
            or delta.shape != extra.shape[:2]
            or not np.isfinite(extra).all()
            or not np.isfinite(delta).all()
            or np.min(delta) < 0
            or not np.allclose(np.sqrt(np.square(delta).mean(1)), counts)
        ):
            raise ValueError("Invalid matched placements")
        augmented = len(counts)
        atom = np.concatenate((atom, extra))
        error = np.concatenate((error, delta))
        labels = np.concatenate((labels, counts))
        features = np.empty((len(labels), 0))
    return Example(
        row["family"],
        key,
        row["redock"],
        atom,
        edges.astype(np.int32),
        features,
        labels,
        error,
        xyz.copy() if positions else None,
        augmented,
        displacement,
    )


def read_all(root, rows, limit, workers, *, positions=False, pairs=None, atom_only=False, vectors=False):
    load = partial(
        read,
        root=root,
        limit=limit,
        signature=schema(),
        positions=positions,
        pairs=pairs,
        atom_only=atom_only,
        vectors=vectors,
    )
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(load, rows, chunksize=8))


def moments(examples, name):
    """Estimate scales from training examples alone, sampling poses uniformly."""
    mean = squares = 0.0
    total = 0
    for start in range(0, len(examples), 512):
        rows = [getattr(item, name) for item in examples[start : start + 512]]
        matrix = np.concatenate([a[::4].reshape(-1, a.shape[-1]) for a in rows]).astype(np.float64)
        mean += matrix.sum(0)
        squares += np.square(matrix).sum(0)
        total += len(matrix)
    mean /= total
    scale = np.sqrt(np.maximum(0.0, squares / total - mean * mean))
    return mean.astype(np.float32), 1.0 / np.maximum(scale, 0.03).astype(np.float32)


def batches(examples, count, batch_size, *, rng=None, variable=False):
    """Pad only across ligands of similar size, and preserve the true atom mask."""
    order = sorted(range(len(examples)), key=lambda i: examples[i].atom.shape[1])
    if rng is not None:
        # Shuffle within size buckets to change the batch composition each epoch.
        for offset in range(0, len(order), batch_size * 5):
            values = order[offset : offset + batch_size * 5]
            rng.shuffle(values)
            order[offset : offset + len(values)] = values
    blocks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if rng is not None:
        rng.shuffle(blocks)
    for ids in blocks:
        cases = [examples[i] for i in ids]
        b = len(cases)
        n = min(count, min(len(ex.label) for ex in cases))
        if variable and rng is not None:
            n = min(n, int(rng.choice([9, 16, count, count, count])))
        m = max(ex.atom.shape[1] for ex in cases)
        atom = np.zeros((b, n, m, 160), dtype=np.float32)
        link = np.zeros((b, m, m), np.float32)
        mask = np.zeros((b, 1, m, 1), np.float32)
        pose = np.empty((b, n, cases[0].pose.shape[-1]), np.float32)
        error = np.zeros((b, n, m), np.float32)
        label = np.empty((b, n), np.float32)
        xyz = np.zeros((b, n, m, 3), np.float32) if cases[0].xyz is not None else None
        target = np.zeros_like(xyz) if cases[0].displacement is not None else None
        for k, ex in enumerate(cases):
            j = ex.atom.shape[1]
            idx = np.arange(n)
            if rng is not None:
                # No labels enter subset selection. A matched example always
                # arrives together with its same-shape counterpart.
                added = min(ex.augmented // 2, n // 4) if ex.augmented and rng.random() < 0.75 else 0
                real = n - 2 * added
                fixed = min(real, 6)
                end = len(ex.label) - ex.augmented
                idx[fixed:real] = rng.choice(np.arange(fixed, end), real - fixed, replace=False)
                if added:
                    near = end + rng.choice(ex.augmented // 2, added, replace=False)
                    idx[real:] = np.r_[near, near + ex.augmented // 2]
                rng.shuffle(idx)
            atom[k, :, :j] = ex.atom[idx]
            link[k, :j, :j] = adjacency(ex.edge, j)
            mask[k, :, :j] = 1.0
            pose[k] = ex.pose[idx]
            label[k] = ex.label[idx]
            error[k, :, :j] = ex.error[idx]
            if xyz is not None:
                xyz[k, :, :j] = ex.xyz[idx]
            if target is not None:
                target[k, :, :j] = ex.displacement[idx]
        inputs = (atom, link, mask, pose)
        labels = (label, error) if target is None else (label, error, target)
        yield np.array(ids), inputs if xyz is None else (*inputs, xyz), labels
