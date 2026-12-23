"""Trim candidate selection with broad box ranking or learned site ranking."""

from pathlib import Path

import numpy as np

from . import precision as P, quay


def predict(receptor, ligand, pool, model_dir, library_path, *, chain=None, modes=9,
            threads=1, inlay=None, elements=None, wide_rank=False):
    """Rescore the ordinary shortlist with Quay, or the full archive for a box."""
    if type(modes) is not int or not 1 <= modes <= 9:
        raise ValueError("Request between one and nine poses")
    if type(threads) is not int or not 1 <= threads <= 256:
        raise ValueError("Use 1 to 256 threads")
    if wide_rank == (inlay is not None):
        raise ValueError("Choose either wide box ranking or a positioned site marker")
    model_dir = Path(model_dir).resolve()
    x, e, ev, pr, names, base, ranked = P.validate(pool)
    if min(len(base), len(ranked)) < 24:
        return P.refine(receptor, ligand, pool, model_dir, library_path, chain=chain,
                        modes=modes, threads=threads)
    native = P.library(library_path)
    cold = P.candidates(ev, pr)
    prior = np.zeros(len(x))
    if wide_rank:
        ids = np.arange(len(x), dtype=np.intp)
    else:
        ids = cold
        prior[ids] = inlay.adjustment(x[ids], elements)
    replay = cold[P.cover(native, x[cold], ev[cold][None], pr[cold][None])[0]]
    if not np.array_equal(replay, ranked):
        raise ValueError("Native ranking replay failed")
    matrix = P.physics.encode(receptor, ligand, tuple(names), x[ids], native=native, chain=chain).matrix()
    if not np.isfinite(matrix).all() or np.max(np.abs(matrix)) > 65504:
        raise ValueError("Physical interaction features outside the trained range")
    features = matrix.astype(np.float16).astype(np.float64)
    atom = P.choice.shift(receptor, ligand, pool, ids, model_dir / "choice", chain,
                          native=native, threads=threads)
    linear = (features * np.sqrt(25. / len(names))) @ P.coefficients(model_dir)
    if wide_rank:
        reference = linear[np.searchsorted(ids, cold)]
        linear = np.clip((linear - reference.mean()) / max(reference.std(), .08), -2.5, 2.5)
    else:
        linear = P._scaled(linear)
    linear_adjustment = .45 * linear
    correction = atom + linear_adjustment + prior[ids]
    if inlay is not None:
        prediction = quay.scores(model_dir / "quay.txt", x[ids], elements, inlay.points, inlay.elements,
                                 e[ids], features, ev[ids], pr[ids], atom, linear_adjustment, prior[ids])
        correction += 1.6 * P._scaled(prediction, .2)
    mass, preference = ev[ids] + correction, pr[ids] + correction
    if wide_rank:
        covered = P.candidates(mass, preference)
        order = ids[covered[P.cover(native, x[ids[covered]], mass[covered][None],
                                    preference[covered][None])[0]]]
    else:
        order = ids[P.cover(native, x[ids], mass[None], preference[None])[0]]
    moved, details = P._shift(receptor, ligand, names, x, order, order, model_dir, library_path, chain)
    picked = order[:modes].astype(np.intp)
    info = dict(fallback=None, pool_size=len(x), original_order=ranked.tolist(), order=order.tolist(),
                unassisted_order=order.tolist(), selected=picked.tolist(), rescored_candidates=len(ids),
                atom_adjustment=atom[np.searchsorted(ids, picked)].tolist(),
                step_factor=details["factors"][:modes].tolist(), displacement_A=details["rmsd"][:modes].tolist(),
                wide_rank=wide_rank, quay=inlay is not None)
    return P.Refined(picked, x[picked].astype(float), moved[:modes], e[picked].copy(), info)
