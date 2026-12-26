"""Hawser estimates a chemical preference for each atom's alternative sites.

Fit a linear contact potential by contrasting positions of the same ligand
atom in competing poses. Test whether this extra information can separate
otherwise similar poses. This study sees only the registered external corpus.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.box.graph_data import matched_errors, symmetries
from docking.plumbline.basins import Basins
from docking.plumbline.caravel import CLASSES, classes
from docking.plumbline.model import CAP, Score
from docking.plumbline.rank import RULES, parameter_count
from docking.refine.choice import _native as contact
from docking.refine.choice._environment import AtomEnvironment, RECEPTOR_CLASSES, RADIAL_KNOTS
from docking.refine.rigid._native import library

from .extend import read_graph, specification
from .forces import inputs
from .generate import roster, ROSTER
from .validate import metric, read

MEASURES = (
    "enclosure",
    "direction",
    "hydrophobic",
    "overlap",
    "void",
    "metal",
    "occluded",
    "bb_polar",
    "side_polar",
    "excess_polar",
    "competitor",
    "salt",
    "field",
    "repulsion",
    "face",
    "edge",
)
COLUMNS = tuple(f"{a}.{k:.2f}" for a in RECEPTOR_CLASSES for k in RADIAL_KNOTS[:3]) + MEASURES
SIZE = len(CLASSES) * len(COLUMNS)
SCALES = (0.25, 0.5, 1.0, 2.0)


def describe(local):
    """Return one row of radial occupancy and directional terms per site."""
    a = np.asarray(local, dtype=np.float64)
    if a.ndim != 3 or a.shape[-1] != 160 or min(a.shape) < 1 or not np.isfinite(a).all():
        raise ValueError("Invalid local contacts")
    radial = a[..., 35:83].reshape(*a.shape[:2], 12, 4)[..., :3].reshape(*a.shape[:2], 36)
    bb = np.maximum(a[..., 124], a[..., 130])
    side = np.maximum(a[..., 127], a[..., 133])
    polar = np.maximum(a[..., 11], a[..., 12])
    sat = np.maximum.reduce((bb, side, a[..., 119], a[..., 148]))
    local = np.stack(
        (
            a[..., 109],
            a[..., 108],
            np.log1p(a[..., 115]),
            a[..., 117],
            np.maximum(a[..., 104] - 3.8, 0),
            a[..., 119],
            polar * a[..., 109] ** 2 * (1.0 - np.clip(sat, 0, 1)),
            bb,
            side,
            np.maximum(0, a[..., 123] + a[..., 126] + a[..., 129] + a[..., 132] - np.maximum(bb, side)),
            a[..., 138],
            a[..., 148],
            a[..., 146] / (1.0 + np.abs(a[..., 146])),
            a[..., 150],
            a[..., 152],
            a[..., 153],
        ),
        axis=-1,
    )
    features = np.concatenate((np.log1p(np.maximum(radial, 0)), local), axis=-1)
    return classes(a[0]), features


def sufficient(labels, features, errors):
    """Centre every atom separately to remove ligand-only information.

    The response is a smooth preference for being close to the experimental
    site. Use one coherent symmetry assignment per pose. Equal weight per
    complex prevents a large ligand or a long list dominating the estimate.
    """
    n, k, d = features.shape
    if labels.shape != (k,) or errors.shape != (n, k) or d != len(COLUMNS):
        raise ValueError("Inconsistent atom descriptors")
    y = np.exp(-0.5 * np.square(errors / 1.4))
    y -= y.mean(0, keepdims=True)
    x = features - features.mean(0, keepdims=True)
    stats = np.zeros((len(CLASSES), d + 1, d + 1))
    for group in np.unique(labels):
        ix = labels == group
        design = np.column_stack([x[:, ix].reshape(-1, d), y[:, ix].ravel()])
        stats[group] = design.T @ design / (k * n)
    return stats


def potential(sums, ridge):
    gram = sums[:, :-1, :-1]
    count = gram.shape[1]
    penalty = np.diagonal(gram, axis1=-2, axis2=-1)
    regularized = gram + ridge * np.eye(count)[None, :, :] * np.maximum(1.0e-6, penalty[:, None, :])
    beta = np.linalg.solve(regularized, sums[:, :-1, -1:])
    return beta[:, :, 0]


def compare_sites(labels, features, weights):
    predicted = np.einsum("pad,ad->pa", features, weights[labels])
    centered = predicted - predicted.mean(0, keepdims=True)
    # Contrast among placements of a given atom, then across whole poses.
    standardized = centered / np.maximum(0.03, centered.std(0, keepdims=True))
    responses = dict(
        linear=centered.sum(1),
        normalized=standardized.sum(1),
        robust=np.arcsinh(standardized).sum(1),
        weak=np.minimum(0.0, standardized).sum(1),
    )
    return {name: z / max(z.std(), 1.0e-4) for name, z in responses.items()}


def case(row, *, root, corpus, model, spec, weights=None):
    train = weights is None
    if (train and row["split"] != "train") or (not train and row["split"] != "valid"):
        raise ValueError("Wrong data split")
    key = row["pair"]
    data = read(root, row, spec)
    if data is None:
        return row, None
    terms, y, _ = data
    scores = model(terms)
    ids = np.argsort(-scores, kind="stable")[: RULES["mode"].limit]
    query, donor = key.split("__")
    ligand = root / "ligands" / (query + ".cif")
    graph = read_graph(ligand)
    with np.load(root / "pools" / (key + ".npz")) as z:
        if str(z["pair"]) != key:
            raise ValueError("Unexpected pair")
        xyz = z["poses_A"][ids].astype(float)
        env = AtomEnvironment.from_files(corpus / donor / "receptor.cif", ligand)
        a = contact.transform(contact.kernels(library()), env, xyz, tuple(z["ccd_names"]), 1)
        labels, x = describe(a)
        if train:
            _, _, reference = inputs(root, corpus, key, z, ids)
            errors = matched_errors(xyz, reference, symmetries(corpus, query))
            if not np.allclose(np.sqrt(np.square(errors).mean(1)), y[ids], atol=2.0e-4):
                raise ValueError("Training alignment disagrees with pose labels")
            return row, sufficient(labels, x, errors)
    value = scores[ids]
    energy = dict(raw=value)
    for kind, proposal in compare_sites(labels, x, weights).items():
        for scale in SCALES:
            energy[kind + "/" + str(scale)] = value + scale * proposal
    # Keep the same candidate set and geometry for every score.
    rule = RULES["mode"]
    geom = Basins(xyz, np.arange(len(ids), 0, -1), graph=graph, limit=len(ids))
    d2 = geom.distance2
    duplicates = np.exp(-0.5 * d2 / rule.duplicate**2).sum(0) ** rule.attenuation
    kernel = np.exp(-0.5 * d2 / rule.width**2)
    s = np.stack(list(energy.values())).T
    s = (s - s.max(0)) / rule.temperature
    support = kernel @ (np.exp(s) / duplicates[:, None])
    grouped = (1.0 - rule.fraction) * s + rule.fraction * np.log(np.maximum(support, 1.0e-100))
    outputs = {}
    for label, table in (("first", s), ("mode", grouped)):
        for name, idx in zip(energy, table.argmax(0), strict=True):
            outputs[name + "/" + label] = float(y[ids[idx]])
    return row, outputs


def main(args):
    rows = roster()[: args.limit]
    model = Score.load(args.model)
    count = parameter_count(model, basin="mode") + SIZE + 1
    if count > CAP or args.ridge <= 0:
        raise ValueError("Invalid parameter count or regularization strength")
    job = partial(
        case, root=args.root, corpus=args.corpus, model=model, spec=specification(args.root, ("wake",))
    )
    RDLogger.DisableLog("rdApp.*")
    args.output.mkdir(exist_ok=False, parents=True)
    start = perf_counter()
    keys = []
    stats = np.zeros((len(CLASSES), len(COLUMNS) + 1, len(COLUMNS) + 1))
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (row, gram) in enumerate(
            pool.map(job, [r for r in rows if r["split"] == "train"], chunksize=6), 1
        ):
            if gram is not None:
                keys.append(row["pair"])
                stats += gram
            if i % 250 == 0:
                print("training", i, len(keys), round(perf_counter() - start, 2), flush=True)
        if not keys:
            raise ValueError("No training examples")
        w = potential(stats / len(keys), args.ridge)
        names = [g + "." + k for g in CLASSES for k in COLUMNS]
        receipt = dict(
            model=sha256(args.model.read_bytes()).hexdigest(),
            limit=args.limit,
            train=len(keys),
            selection=sha256("\n".join(keys).encode()).hexdigest(),
            roster=ROSTER,
            ridge=args.ridge,
            total_parameters=count,
            weights=dict(zip(names, w.ravel().tolist(), strict=True)),
        )
        (args.output / "contact.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        results = []
        for i, record in enumerate(
            pool.map(partial(job, weights=w), [r for r in rows if r["split"] == "valid"], chunksize=4), 1
        ):
            results.append(record)
            if i % 250 == 0:
                print("validation", i, round(perf_counter() - start, 2), flush=True)
    methods = list(next(v for _, v in results if v))
    table = metric(results, methods)
    for name in methods:
        print(
            name,
            *(z["scores"][name]["correct"] for z in table.values()),
            table["all"]["scores"][name]["per_protein"],
        )
    (args.output / "validation.json").write_text(json.dumps(dict(geometry=table, rows=results)) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ridge", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=4800)
    main(p.parse_args())
