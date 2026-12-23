"""Early full-archive candidate preservation using transferable cheap geometry."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import sextant
from .choice._site_inputs import Ligand, Receptor


ADDITIONAL = 128
VERSION = "sieve-full-v1"


def relative(values, floor=.06):
    """Robust within-archive normalization, with bounded sensitivity to outliers."""
    values = np.asarray(values, dtype=float)
    median = np.median(values, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(values - median), axis=0), floor)
    return np.clip((values - median) / scale, -8., 8.)


def percentiles(values):
    """Mid-rank percentiles; ties do not depend on archive order."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    mid = np.cumsum(counts) - .5 * counts
    return mid[inverse] / len(values)


def contacts(poses, receptor, ligand, names):
    """Summarize nearby receptor interactions with a bounded nearest-neighbor lookup."""
    lookup = {name: index for index, name in enumerate(ligand.atom_names)}
    order = np.array([lookup[name] for name in names])
    q_radius = ligand.description[order, 2]
    q_charge = ligand.description[order, 1]
    q_donor = ligand.donor[order]
    q_acceptor = ligand.acceptor[order]
    q_hydro = ligand.hydrophobic[order]
    width = min(8, len(receptor.xyz))
    if width < 1:
        raise ValueError("Sieve requires receptor heavy atoms")
    result = []
    for start in range(0, len(poses), 64):
        xyz = poses[start:start + 64]
        distances, indices = receptor.tree.query(xyz, k=width, workers=1)
        if width == 1:
            distances, indices = distances[..., None], indices[..., None]
        nearest = distances[..., 0]
        gap = distances - receptor.radius[indices] - q_radius[None, :, None]
        min_gap = gap.min(2)
        nearby = distances <= 4.5
        toward_acceptor = q_donor[None, :, None] & receptor.acceptor[indices]
        toward_donor = q_acceptor[None, :, None] & receptor.donor[indices]
        polar = toward_acceptor | toward_donor
        hbond = np.where(polar, np.exp(-.5 * ((distances - 2.9) / .55) ** 2), 0.)
        polar_fit = hbond.max(2)
        available = np.maximum(toward_acceptor * (1. - receptor.h_acceptor[indices]),
                               toward_donor * (1. - receptor.h_donor[indices]))
        free_polar = (hbond * available * receptor.burial[indices]).max(2)
        hydro_fit = (q_hydro[None, :, None] & receptor.hydrophobic[indices] & nearby).any(2)
        charge = q_charge[None, :, None] * receptor.charge[indices] * np.exp(-distances / 3.)
        residue = receptor.residue_index[indices[..., 0]]
        competition = np.asarray([max(np.unique(v, return_counts=True)[1]) / len(names) for v in residue])
        distinct = np.asarray([len(np.unique(v)) / len(names) for v in residue])
        values = (nearest.mean(1), nearest.min(1), np.quantile(nearest, .9, axis=1),
                  min_gap.mean(1), min_gap.min(1), (min_gap < -.7).mean(1), (min_gap < -.3).mean(1),
                  np.maximum(-min_gap, 0.).mean(1), (nearest < 3.5).mean(1), (nearest < 4.5).mean(1),
                  nearby.sum(2).mean(1), polar_fit.mean(1), (polar_fit > .5).mean(1),
                  hydro_fit.mean(1), np.maximum(-charge, 0.).sum((1, 2)) / len(names),
                  np.maximum(charge, 0.).sum((1, 2)) / len(names),
                  receptor.metal[indices[..., 0]].mean(1), distinct, competition,
                  free_polar.mean(1), (free_polar > .3).mean(1), receptor.burial[indices[..., 0]].mean(1))
        result.append(np.column_stack(values))
    return np.concatenate(result)


def features(poses, elements, energy, evidence, preference, receptor, ligand, names,
             *, marker=None, marker_elements=None, site_adjustment=None, chain=None):
    """Calculate identical label-free features on every native archive candidate."""
    poses = np.asarray(poses, dtype=float)
    elements = np.asarray(elements)
    if poses.ndim != 3 or poses.shape[1:] != (len(elements), 3) or not len(poses):
        raise ValueError("Invalid full-archive pose array")
    if len(names) != len(elements):
        raise ValueError("Sieve ligand atom names differ from the archive")
    if marker is None:
        geometry = np.zeros((len(poses), 16))
        geometry[:, -1] = np.asarray(energy) / len(elements)
        context = np.zeros((len(poses), 14))
        context[:, 0] = np.log1p(len(elements))
        site_adjustment = np.zeros(len(poses))
    else:
        geometry, context = sextant.spatial_features(poses, elements, marker, marker_elements, energy)
        if site_adjustment is None:
            site_adjustment = 28. * (geometry[:, 0] - geometry[:, 0].mean())
    native = np.column_stack((energy, evidence, preference, site_adjustment))
    rec = Receptor.from_cif(receptor, chain=chain) if isinstance(receptor, (str, Path)) else receptor
    lig = Ligand.from_ccd(ligand) if isinstance(ligand, (str, Path)) else ligand
    interactions = contacts(poses, rec, lig, names)
    raw = np.column_stack((geometry, native, interactions))
    ranks = np.column_stack([percentiles(native[:, i]) for i in range(native.shape[1])])
    has_site = np.full(len(poses), marker is not None)
    sizes = np.column_stack((np.log1p(np.full(len(poses), len(poses))), has_site))
    result = np.ascontiguousarray(np.column_stack((raw, relative(raw), context, ranks, sizes)), dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite full-archive Sieve feature")
    return result


def select(poses, scores, ordinary, *, additional=ADDITIONAL, diversity=.75, distances=None):
    """Keep the complete ordinary subset, adding high-scoring diverse raw poses."""
    xyz, scores, ordinary = np.asarray(poses), np.asarray(scores), np.unique(ordinary).astype(np.intp)
    if scores.shape != (len(xyz),) or not np.isfinite(scores).all() or additional < 0 or diversity < 0:
        raise ValueError("Invalid Sieve candidate selection")
    if np.any(ordinary < 0) or np.any(ordinary >= len(xyz)):
        raise ValueError("Ordinary candidate indices are outside the archive")
    order = np.argsort(-scores, kind="stable")
    remaining = order[~np.isin(order, ordinary)]
    limit = min(additional, len(remaining))
    if not limit:
        return ordinary, np.empty(0, dtype=np.intp)
    if diversity == 0:
        added = remaining[:limit]
        return np.union1d(ordinary, added), added
    # Atom-order RMSD is inexpensive on the same ligand graph. Distance to
    # all ordinary poses is computed once; subsequent picks update it in place.
    flat = np.asarray(xyz.reshape(len(xyz), -1), dtype=float)
    scale = np.sqrt(xyz.shape[1])
    if distances is not None and np.shape(distances) != (len(xyz), len(xyz)):
        raise ValueError("Invalid cached candidate distances")
    if not len(ordinary):
        nearest = np.full(len(remaining), np.inf)
    elif distances is None:
        nearest = cdist(flat[remaining], flat[ordinary]).min(1) / scale
    else:
        nearest = distances[np.ix_(remaining, ordinary)].min(1)
    picked = []
    for i, index in enumerate(remaining):
        if nearest[i] < diversity:
            continue
        picked.append(int(index))
        if len(picked) == limit:
            break
        distance = (np.linalg.norm(flat[remaining[i + 1:]] - flat[index], axis=1) / scale if distances is None
                    else distances[index, remaining[i + 1:]])
        nearest[i + 1:] = np.minimum(nearest[i + 1:], distance)
    if len(picked) < limit:
        used = set(picked)
        picked.extend(int(index) for index in remaining if int(index) not in used)
    added = np.asarray(picked[:limit], dtype=np.intp)
    return np.union1d(ordinary, added), added


def cover(poses, evidence, preference, *, first=None, squared=None):
    """Use the existing coverage rule on an expanded set beyond the native ABI limit."""
    from benchmarks.pose_ranking.history import _cover

    xyz = np.asarray(poses, dtype=np.float32)
    if squared is None:
        flat = xyz.reshape(len(xyz), -1).astype(float)
        squared = cdist(flat, flat, metric="sqeuclidean") / xyz.shape[1]
    mass, vote = (np.asarray(values, dtype=np.float32).astype(float) for values in (evidence, preference))
    return np.asarray(_cover(squared, mass, vote, first=first), dtype=np.intp)


@lru_cache(maxsize=2)
def load(path):
    import lightgbm
    return lightgbm.Booster(model_file=str(Path(path)))


@lru_cache(maxsize=2)
def configuration(path):
    model = Path(path)
    spec = json.loads(model.with_suffix(".json").read_text())
    if spec["format"] != VERSION or spec["model_sha256"] != hashlib.sha256(model.read_bytes()).hexdigest():
        raise ValueError("Sieve model does not match its full-archive training receipt")
    budget, diversity = spec["additional"], spec["diversity"]
    if type(budget) is not int or not 1 <= budget <= 376 or not np.isfinite(diversity) or diversity < 0:
        raise ValueError("Invalid Sieve candidate budget or diversity threshold")
    return budget, diversity


def predict_features(path, values):
    model = load(str(Path(path).resolve()))
    if model.num_feature() != values.shape[1]:
        raise ValueError("Incompatible Sieve feature definition")
    return model.predict(values, num_threads=1)


def scores(path, *args, **kwargs):
    return predict_features(path, features(*args, **kwargs))
