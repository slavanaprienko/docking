"""Check combinations of search, surface energy and post-movement selection."""

from pathlib import Path
import argparse
import numpy as np

from docking.keystone import dovetail
from docking.rapids import sluice
from docking.tributary import eddy
from docking.tributary.output import as_sdf
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import run_jobs
from research.quartz import pools
from research.rapids import course
from . import anchor, library, shoal, tissue, choose, concert

MODEL = "balance-duel-9"
CONDITIONS = {
    "jade": ("jade", "basic"),
    "pellicle": ("shell", "basic"),
    "foil": ("jade", "added"),
    "coupled": ("shell", "added"),
    "rigid": ("cover", "added"),
    "strong": ("shell-tight", "added"),
    "mixed": ("blend", "added"),
    "short": ("shell", "short"),
    "long": ("shell", "long"),
}


def selection(t, root):
    evidence = load(root / "tissue.json")
    fit = load(root / "tissue.private.json")
    model = fit["models"][MODEL]
    if (
        fit["training"] != t.provenance()
        or evidence["trials"] != digest(fit)
        or evidence["results"][MODEL] != digest(model)
        or evidence["code"]["tissue"] != sha(tissue.__file__)
        or tuple(choose.SIMPLE) != dovetail.SIMPLE
        or evidence["ratings"][MODEL]["parameters"] != 929
    ):
        raise ValueError("Unverified surface selector")
    return model, evidence["results"][MODEL]


def combine(jade, shell):
    if len(jade) != 373 or len(shell) != 609:
        raise ValueError("Wrong dimensions")
    v = 0.60 * shell
    v[: len(jade)] += 0.40 * jade
    return v


def sources(t, root):
    req, meta = anchor.roster(t, root)
    weights, refs, stamp = shoal.verified(t, root, root / "shoal-fit.json", meta)
    if stamp["extended"]:
        raise ValueError("Unexpected large model")
    concert.validate(t, root)
    alt, ec = pools.roster(t, root, ("folio",))
    _, rows, terms = library.extra(t, root, "folio", shoal.FAMILIES)
    select, evidence = selection(t, root)
    jobs = []
    for r, a, b, c in zip(req, refs, alt, rows, strict=True):
        if r.key != b.key or r.fold != b.fold:
            raise ValueError("Different alternatives")
        model = select["coefficients"][str(r.fold)]
        jobs.append((r, a, b, c, weights[r.fold], model))
    return (
        jobs,
        dict(**meta, raw=stamp, selector=evidence, conformer=ec["pools"], more=terms),
        select["choice"],
    )


def inputs(job):
    req, addons, extra, ext, models, selector = job
    s, base, x = shoal.assemble(req, addons, False)
    _, other, x1 = shoal.assemble(extra, [ext], False)
    f = eddy.Field(s)
    g = sluice.Clearance(s)
    pools_xyz = np.concatenate((base, other))
    design = np.concatenate((x, x1))
    sizes = [r["poses"] for _, r, _ in req.heads + extra.heads]
    origins = np.repeat([0, 1, 2], sizes)
    return s, pools_xyz, design, origins, f, g


def indices(origins):
    return {
        "basic": origins != 2,
        "added": origins >= 0,
        "short": origins != 1,
        "long": origins != 0,
    }


def predict(job):
    desc, out = job
    req, _, _, _, models, selector = desc
    s, xyz, x, origin, f, g = inputs(desc)
    pocket = s.native()
    masks = indices(origin)
    vectors = dict(models, jade=req.rank, blend=combine(req.rank, models["shell"]))
    seq = []
    choices = {}
    for name, (rank, mode) in CONDITIONS.items():
        keep = masks[mode]
        v = vectors[rank]
        fixed, features, terms, _, _ = dovetail.table(
            s,
            pocket,
            f,
            g,
            xyz[keep],
            np.ascontiguousarray(x[keep, : len(v)]),
            v,
            req.force,
        )
        pick = int(dovetail.margin(features, terms, selector).argmax())
        choices[name] = pick
        seq.extend([fixed[0], fixed[pick]])
        if name == "jade":
            with np.load(
                req.root / "jasper" / (req.key + ".npz"), allow_pickle=False
            ) as prior:
                original = prior["xyz"][prior["outer"] == req.fold]
                anchor.verify(fixed[0], original[0])
                # Compare the actual written control predictions. Near-singular
                # projections can differ beyond ten decimals between CPUs.
                delta = float(np.max(np.abs(fixed - original)))
                if not np.isfinite(delta) or delta > 1.0e-6:
                    raise ValueError(f"Changed orientation, delta {delta}")
                serial = all(
                    as_sdf(s.mol, fixed[i]) == as_sdf(s.mol, original[i])
                    for i in {0, pick}
                )
    return course.save(
        g,
        out,
        req.key,
        req.fold,
        np.stack(seq),
        choices=choices,
        control_delta=delta,
        control_sdf=serial,
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        data, meta, expected = sources(t, root)
        out.mkdir(exist_ok=False)
        rows = run_jobs([(args, out) for args in data], predict, out, workers)
        if [r["id"] for r in rows] != t.ids or [
            r["choices"]["jade"] for r in rows
        ] != expected:
            raise ValueError("Changed control choices")
        if not all(r["control_sdf"] for r in rows):
            raise ValueError(
                "An emitted control SDF changed. Re-evaluate it before comparison."
            )
        names = [n + s for n in CONDITIONS for s in ("", "-select")]
        counts = {
            n + s: (679 if k == "jade" else 915) + offset
            for n, (k, _) in CONDITIONS.items()
            for s, offset in [("", 0), ("-select", 250)]
        }
        write(
            out / "manifest.json",
            dict(
                **meta,
                names=names,
                parameters=counts,
                source=sha(__file__),
                implementation=sha(dovetail.__file__),
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=10)
    run(**vars(p.parse_args()))
