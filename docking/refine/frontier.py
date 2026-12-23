"""Candidate selection experiments using site scoring and independent nonlinear ranking."""

from pathlib import Path
import numpy as np

from . import precision as P, meridian, sextant


def predict(receptor, ligand, pool, model_dir, library_path, *, chain=None, modes=9,
            threads=1, plan=None, examples=None, inlay=None, elements=None,
            site_early=False, meridian_model=None, sextant_model=None, wide_rank=False):
    if plan is not None:
        raise ValueError("Frontier ranking currently requires an ordinary independent pocket")
    model_dir = Path(model_dir).resolve()
    x,e,ev,pr,names,base,ranked = P.validate(pool)
    if min(len(base),len(ranked)) < 24:
        return P.refine(receptor,ligand,pool,model_dir,library_path,chain=chain,modes=modes,threads=threads)
    native = P.library(library_path)
    cold = P.candidates(ev,pr)
    prior = np.zeros(len(x))
    if wide_rank:
        ids = np.arange(len(x), dtype=np.intp)
        if inlay is not None:
            prior = inlay.adjustment(x, elements)
    elif site_early:
        if inlay is None:
            raise ValueError("Early site scoring requires a marker")
        prior = inlay.adjustment(x,elements)
        ids = P.candidates(ev+prior,pr+prior)
    else:
        ids = cold
        if inlay is not None:
            prior[ids] = inlay.adjustment(x[ids],elements)
    replay = cold[P.cover(native,x[cold],ev[cold][None],pr[cold][None])[0]]
    if not np.array_equal(replay,ranked):
        raise ValueError("Native ranking replay failed")
    matrix = P.physics.encode(receptor,ligand,tuple(names),x[ids],native=native,chain=chain).matrix()
    if not np.isfinite(matrix).all() or np.max(np.abs(matrix)) > 65504:
        raise ValueError("Physical interaction features outside the trained range")
    features = matrix.astype(np.float16).astype(np.float64)
    atom = P.choice.shift(receptor,ligand,pool,ids,model_dir/"choice",chain,native=native,threads=threads)
    linear = (features*np.sqrt(25./len(names)))@P.coefficients(model_dir)
    if wide_rank:
        reference = linear[cold]
        linear = np.clip((linear-reference.mean()) / max(reference.std(), .08), -2.5, 2.5)
    else:
        linear = P._scaled(linear)
    correction = atom + .45 * linear + prior[ids]
    if meridian_model is not None:
        prediction=meridian.scores(meridian_model,features,e[ids],len(names))
        correction += 1.4 * P._scaled(prediction,.2)
    if sextant_model is not None:
        prediction = sextant.scores(sextant_model, x[ids], elements, inlay.points, inlay.elements, e[ids], features)
        correction += 1.6 * P._scaled(prediction, .2)
    if wide_rank:
        covered = P.candidates(ev + correction, pr + correction)
        order = covered[P.cover(native, x[covered], (ev[covered]+correction[covered])[None],
                                (pr[covered]+correction[covered])[None])[0]]
    else:
        order = ids[P.cover(native,x[ids],(ev[ids]+correction)[None],(pr[ids]+correction)[None])[0]]
    moved, details = P._shift(receptor,ligand,names,x,order,order,model_dir,library_path,chain)
    picked = order[:modes].astype(np.intp)
    info=dict(fallback=None,pool_size=len(x),original_order=ranked.tolist(),order=order.tolist(),
              unassisted_order=order.tolist(),selected=picked.tolist(),rescored_candidates=len(ids),
              atom_adjustment=atom[np.searchsorted(ids,picked)].tolist(),
              step_factor=details["factors"][:modes].tolist(),
              displacement_A=details["rmsd"][:modes].tolist(),
              site_early=site_early,meridian=meridian_model is not None,
              sextant=sextant_model is not None, wide_rank=wide_rank)
    return P.Refined(picked,x[picked].astype(float),moved[:modes],e[picked].copy(),info)
