"""Rerank native candidates with geometry, aligned ligands and local contrasts."""

from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.pose_ranking import history

from . import choice, physics, rigid
from .prediction import Refined, candidates, cover, refine, validate
from .rigid._native import library


def coefficients(model_dir):
    """Load the geometry model after checking the ordered feature definition."""
    path = Path(model_dir) / "physics.json"
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("Oversized physics model")
    return _parse_coefficients(raw)


@lru_cache(maxsize=2)
def _parse_coefficients(raw):
    try:
        spec = json.loads(raw)
        values = np.asarray(spec["coefficients"], dtype=np.float64)
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid physics model") from exc
    if not isinstance(spec["coefficients"], list) or any(type(x) not in (float, int) for x in spec["coefficients"]):
        raise ValueError("Expected an array of numeric coefficients")
    signature = sha256(json.dumps(physics.NAMES).encode("ascii")).hexdigest()
    if (spec.get("format") != "fixed-dock-physics-v1" or spec.get("feature_sha256") != signature
            or spec.get("width") != 890 or values.shape != (len(physics.NAMES),)
            or not np.isfinite(values).all() or np.max(np.abs(values)) > 1.e6):
        raise ValueError("Incompatible physics model or feature order")
    return np.frombuffer(values.tobytes(), dtype=values.dtype)


def _scaled(values, floor=.08):
    if not np.isfinite(values).all():
        raise ValueError("Non-finite refinement scores")
    return np.clip((values - values.mean()) / max(values.std(), floor), -2.5, 2.5)


def _references(plan, examples):
    """Match selected templates by identifier, without changing the supplied order."""
    anchors, donors = [], []
    if plan is None or not examples:
        return anchors, donors
    for record, points in zip(plan.templates, plan.coordinates, strict=True):
        data = examples.get(record.source_id)
        if data is None:
            continue
        names = tuple(data["names"])
        if len(names) != len(points) or len(set(names)) != len(names):
            raise ValueError("Calibration atom names disagree with the template")
        weight = float(np.exp(4 * record.priority))
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid template priority")
        args = dict(names=names, weight=weight, ccd=Path(data["ccd"]))
        anchors.append(dict(args, xyz=points))
        if data.get("alternatives") is not None:
            other = np.asarray(data["alternatives"], float)
            if (other.ndim != 3 or not 2 <= len(other) <= 9
                    or other.shape[1:] != (len(names), 3) or not np.isfinite(other).all()):
                raise ValueError("Expected two to nine redocked poses per calibrated ligand")
            donors.append(dict(args, poses=np.concatenate([points[None], other])))
    return anchors, donors


def _assisted(receptor, ligand, names, native, chain, xyz, evidence, preference,
              geometry, combined, anchors, donors):
    """Choose the first pose by observed contacts, then cover alternative modes."""
    scores = combined
    if anchors:
        from ._anchors import setup
        matched = setup(ligand, names, anchors).score(xyz)["score"]
        scores = scores + .60 * _scaled(matched, .035)
    static, local = scores, scores
    calibration = None
    if donors:
        from ._field import fit
        query = dict(poses=xyz.astype(float), names=names, ccd=ligand, geom=geometry)
        learned, calibration = fit(receptor, donors, query, native=native, chain=chain)
        static = scores + .60 * _scaled(learned["static"], .035)
        local = scores + .60 * _scaled(learned["local"], .035)
    d2 = history._distances(xyz)
    order = history._cover(d2, evidence + static, preference + static)
    if donors:
        order = history._cover(d2, evidence + local, preference + local, first=order[0])
    return np.asarray(order, dtype=np.intp), calibration


def _shift(receptor, ligand, names, xyz, selected, cold, model_dir, library_path, chain):
    # One common reference frame for both orders. Always adjust the complete
    # shortlist so reporting fewer poses preserves their exact coordinates.
    unique, inverse = np.unique(np.r_[cold[:9], selected[:9]], return_inverse=True)
    coords, diag = rigid.adjust(receptor, ligand, names, xyz[unique].astype(float),
                                model_dir / "rigid", chain, library_path=library_path)
    return coords[inverse[9:]], {k: np.asarray(diag[k])[inverse[9:]] for k in ("factors", "rmsd")}


def predict(receptor, ligand, pool, model_dir, library_path, *, chain=None, modes=9,
            threads=1, plan=None, examples=None, inlay=None, elements=None, compass=False):
    """Rank a prepared native pose archive using the 0.9 accuracy workflow.

    `plan` is an optional HistoryPlan for this query. The examples mapping
    contains earlier CCDs and optional native redocks in the receptor frame.
    Both can be obtained from a prepared pocket. The query requires no
    observed pose, interaction fingerprint, activity measurement or affinity.
    """
    if type(modes) is not int or not 1 <= modes <= 9:
        raise ValueError("Request between one and nine poses")
    if type(threads) is not int or not 1 <= threads <= 256:
        raise ValueError("Use 1 to 256 threads")
    model_dir = Path(model_dir).resolve()
    xyz, energy, evidence, preference, names, base, ranked = validate(pool)
    if compass and (inlay is None or plan is not None):
        raise ValueError("Compass requires a site ligand and cannot use a history plan")
    if min(len(base), len(ranked)) < 24:
        return refine(receptor, ligand, pool, model_dir, library_path, chain=chain,
                      modes=modes, threads=threads)
    native = library(library_path)
    cold = candidates(evidence, preference)
    prior = np.zeros(len(xyz), dtype=np.float32)
    confidence = 0.
    if plan is not None and plan.templates:
        earlier = history.rank_prepared(plan, pool)
        confidence = earlier.confidence
        if confidence:
            prior, _ = history._history_prior(energy, earlier.scores, confidence)
    mass = evidence + prior
    vote = preference + 1.3 * prior
    assisted = candidates(mass, vote)
    if compass:
        # Choose expensive evaluations only after seeing the independent site.
        guidance = inlay.adjustment(xyz, elements)
        assisted = np.union1d(np.argsort(-(evidence + guidance), kind="stable")[:80],
                              np.argsort(-(preference + guidance), kind="stable")[:48])
    ids = assisted if compass else np.union1d(cold, assisted)
    a, s = np.searchsorted(ids, cold), np.searchsorted(ids, assisted)
    delta = choice.shift(receptor, ligand, pool, ids, model_dir / "choice", chain,
                         native=native, threads=threads)
    matrix = physics.encode(receptor, ligand, tuple(names), xyz[ids], native=native,
                            chain=chain).matrix()
    if not np.isfinite(matrix).all() or np.max(np.abs(matrix)) > 65504:
        raise ValueError("Physical interaction features outside the trained range")
    geometry = matrix.astype(np.float16)
    g = geometry.astype(np.float64)
    coef = coefficients(model_dir)
    size = np.sqrt(25. / len(names))
    if compass:
        a = s
    correction = delta[a] + .45 * _scaled((g[a] * size) @ coef)
    if compass:
        correction += guidance[ids]
    elif inlay is not None:
        correction += inlay.adjustment(xyz[cold], elements)
    if compass:
        replay = cold[cover(native, xyz[cold], evidence[cold][None], preference[cold][None])[0]]
        indices = cover(native, xyz[ids], (evidence[ids] + correction)[None],
                        (preference[ids] + correction)[None])
        unassisted = ids[indices[0]]
    else:
        steps = np.stack([np.zeros(len(a)), correction])
        indices = cover(native, xyz[cold], evidence[cold][None, :] + steps,
                        preference[cold][None, :] + steps)
        replay, unassisted = cold[indices]
    if not np.array_equal(replay, ranked):
        raise ValueError("Native ranking replay failed. Check the pose model and library versions")
    anchors, donors = _references(plan, examples)
    order, calibration = unassisted, None
    if anchors or np.any(prior):
        combined = delta[s] + .45 * _scaled((g[s] @ coef) * size)
        selection, calibration = _assisted(
            receptor, ligand, tuple(names), native, chain, xyz[assisted], mass[assisted],
            vote[assisted], geometry[s], combined, anchors, donors,
        )
        order = assisted[selection]
    updated, movement = _shift(receptor, ligand, names, xyz, order, unassisted,
                               model_dir, library_path, chain)
    picks = order[:modes].astype(np.intp)
    info = dict(fallback=None, pool_size=len(xyz), original_order=ranked.tolist(),
                unassisted_order=unassisted.tolist(), order=order.tolist(), selected=picks.tolist(),
                rescored_candidates=len(ids), atom_adjustment=delta[np.searchsorted(ids, picks)].tolist(),
                step_factor=movement["factors"][:modes].tolist(),
                displacement_A=movement["rmsd"][:modes].tolist(), history_confidence=confidence,
                typed_ligands=len(anchors), calibrated_ligands=len(donors), calibration=calibration)
    if plan is not None:
        info.update(templates=[asdict(t) for t in plan.templates],
                    rejected=[asdict(t) for t in plan.rejected])
    return Refined(picks, xyz[picks].astype(float), updated[:modes], energy[picks].copy(), info)
