"""Candidate selection experiments using site scoring and independent nonlinear ranking."""

from pathlib import Path
import numpy as np

from . import precision as P, meridian, sextant, quay, draft, shoal, sieve, braid


def predict(receptor, ligand, pool, model_dir, library_path, *, chain=None, modes=9,
            threads=1, plan=None, examples=None, inlay=None, elements=None,
            site_early=False, meridian_model=None, sextant_model=None, wide_rank=False,
            quay_model=None, draft_model=None, shoal_model=None, shoal_threshold=0., spinnaker_model=None,
            sieve_model=None, braid_model=None, compact_quay=False, portable=False):
    if plan is not None:
        raise ValueError("Frontier ranking currently requires an ordinary independent pocket")
    if shoal_model is not None and (quay_model is None or wide_rank or draft_model is not None):
        raise ValueError("Shoal requires the ordinary site-guided Quay candidate set")
    if spinnaker_model is not None and (quay_model is None or wide_rank or draft_model is not None or shoal_model is not None):
        raise ValueError("Spinnaker requires the ordinary site-guided Quay candidate set")
    if sieve_model is not None and (wide_rank or draft_model is not None or shoal_model is not None or spinnaker_model is not None):
        raise ValueError("Sieve requires an independent full archive and ordinary downstream candidate ranking")
    if braid_model is not None and (sieve_model is None or site_early or meridian_model is not None or sextant_model is not None):
        raise ValueError("Braid requires its frozen Sieve union and ordinary physical correction")
    model_dir = Path(model_dir).resolve()
    x,e,ev,pr,names,base,ranked = P.validate(pool)
    if min(len(base),len(ranked)) < 24:
        return P.refine(receptor,ligand,pool,model_dir,library_path,chain=chain,modes=modes,threads=threads)
    native = P.library(library_path)
    cold = P.candidates(ev,pr)
    prior = np.zeros(len(x))
    sieve_info = {}
    if sieve_model is not None:
        if elements is None:
            raise ValueError("Sieve requires ligand heavy-atom elements")
        if site_early and inlay is None:
            raise ValueError("Early site scoring requires a marker")
        settings = sieve.configuration(str(Path(sieve_model).resolve()))
        marker, marker_elements = None, None
        ordinary = cold
        if inlay is not None:
            prior = inlay.adjustment(x, elements)
            marker, marker_elements = inlay.points, inlay.elements
            if site_early:
                ordinary = np.union1d(cold, P.candidates(ev + prior, pr + prior))
        full_features = sieve.features(x, elements, e, ev, pr, receptor, ligand, tuple(names),
                                       marker=marker, marker_elements=marker_elements, site_adjustment=prior, chain=chain)
        learned = sieve.predict_features(sieve_model, full_features)
        ids, added = sieve.select(x, learned, ordinary, additional=settings[0], diversity=settings[1])
        if inlay is not None and not site_early:
            prior -= prior[cold].mean()
        sieve_info.update(sieve=True, sieve_additional=added.tolist(), sieve_retained=ids.tolist(),
                          sieve_budget=settings[0], sieve_diversity=settings[1])
    elif wide_rank:
        ids = np.arange(len(x), dtype=np.intp)
        if inlay is not None:
            prior = inlay.adjustment(x, elements)
    elif draft_model is not None:
        if inlay is None:
            raise ValueError("Template-aware candidate selection requires a site marker")
        prior = inlay.adjustment(x, elements)
        learned = draft.scores(draft_model, x, elements, inlay.points, inlay.elements,
                               e, ev, pr, prior)
        shift = prior + 1.6 * P._scaled(learned, .2)
        alternate = P.candidates(ev + shift, pr + shift)
        ids = np.union1d(cold, alternate)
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
    if braid_model is not None:
        features, atom, atom_summary, linear_adjustment = braid.local_inputs(
            receptor, ligand, pool, ids, cold, model_dir, native, chain=chain, threads=threads)
    else:
        matrix = P.physics.encode(receptor,ligand,tuple(names),x[ids],native=native,chain=chain).matrix()
        if not np.isfinite(matrix).all() or np.max(np.abs(matrix)) > 65504:
            raise ValueError("Physical interaction features outside the trained range")
        features = matrix.astype(np.float16).astype(np.float64)
        atom = P.choice.shift(receptor,ligand,pool,ids,model_dir/"choice",chain,native=native,threads=threads)
        linear = (features*np.sqrt(25./len(names)))@P.coefficients(model_dir)
        if wide_rank or draft_model is not None or sieve_model is not None:
            reference = linear[np.searchsorted(ids, cold)]
            linear = np.clip((linear-reference.mean()) / max(reference.std(), .08), -2.5, 2.5)
        else:
            linear = P._scaled(linear)
        linear_adjustment = .45 * linear
    correction = atom + linear_adjustment + prior[ids]
    if meridian_model is not None:
        prediction=meridian.scores(meridian_model,features,e[ids],len(names))
        correction += 1.4 * P._scaled(prediction,.2)
    if sextant_model is not None:
        prediction = sextant.scores(sextant_model, x[ids], elements, inlay.points, inlay.elements, e[ids], features)
        correction += 1.6 * P._scaled(prediction, .2)
    if braid_model is not None:
        braid_settings = braid.configuration(str(Path(braid_model).resolve()), str(Path(sieve_model).resolve()), str(model_dir))
        braid_features = braid.features(x[ids], elements, marker, marker_elements, e[ids], features,
                                        ev[ids], pr[ids], atom, linear_adjustment, prior[ids], atom_summary,
                                        full_features, learned, ids, cold, added)
        prediction = braid.predict_features(braid_model, braid_features)
    elif quay_model is not None:
        quay_features = quay.features(x[ids], elements, inlay.points, inlay.elements, e[ids], features,
                                     ev[ids], pr[ids], atom, linear_adjustment, prior[ids])
        model = quay.load(str(Path(quay_model).resolve()), compact=compact_quay)
        prediction = model.predict(quay_features, num_threads=1)
        correction += 1.6 * P._scaled(prediction, .2)
    if braid_model is not None:
        covered = braid.order(x[ids], ev[ids], pr[ids], correction, prediction, *braid_settings)
        order = ids[covered]
        sieve_info.update(sieve_covered=ids.tolist(), braid=True, braid_weight=braid_settings[0],
                          braid_first=braid_settings[1], braid_scores=prediction[covered[:modes]].tolist())
    elif sieve_model is not None:
        mass, preference = ev[ids] + correction, pr[ids] + correction
        if len(ids) <= 376:
            covered = P.cover(native, x[ids], mass[None], preference[None])[0]
        else:
            covered = sieve.cover(x[ids], mass, preference)
        order = ids[covered]
        sieve_info["sieve_covered"] = ids.tolist()
    elif wide_rank or draft_model is not None:
        mass, preference = ev[ids] + correction, pr[ids] + correction
        covered = P.candidates(mass, preference)
        order = ids[covered[P.cover(native, x[ids[covered]], mass[covered][None],
                                    preference[covered][None])[0]]]
    else:
        order = ids[P.cover(native,x[ids],(ev[ids]+correction)[None],(pr[ids]+correction)[None])[0]]
    if shoal_model is not None:
        selected = ids[shoal.choose(shoal_model, x[ids], quay_features, prediction,
                                    np.searchsorted(ids, order), threshold=shoal_threshold)]
        order = np.r_[selected, order[order != selected]][:24]
    if spinnaker_model is not None:
        from . import spinnaker
        selected = ids[spinnaker.choose(spinnaker_model, receptor, ligand, tuple(names), x[ids],
                                        quay_features, prediction, np.searchsorted(ids, order), native, chain=chain,
                                        portable=portable)]
        order = np.r_[selected, order[order != selected]][:24]
    moved, details = P._shift(receptor,ligand,names,x,order,order,model_dir,library_path,chain)
    picked = order[:modes].astype(np.intp)
    info=dict(fallback=None,pool_size=len(x),original_order=ranked.tolist(),order=order.tolist(),
              unassisted_order=order.tolist(),selected=picked.tolist(),rescored_candidates=len(ids),
              atom_adjustment=atom[np.searchsorted(ids,picked)].tolist(),
              step_factor=details["factors"][:modes].tolist(),
              displacement_A=details["rmsd"][:modes].tolist(),
              site_early=site_early,meridian=meridian_model is not None,
              sextant=sextant_model is not None, wide_rank=wide_rank, quay=quay_model is not None and braid_model is None,
              draft=draft_model is not None, shoal=shoal_model is not None, spinnaker=spinnaker_model is not None)
    info.update(sieve_info)
    return P.Refined(picked,x[picked].astype(float),moved[:modes],e[picked].copy(),info)
