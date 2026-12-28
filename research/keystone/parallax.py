"""Parallax. Learn whether local stability distinguishes two competing orientations."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import argparse
import multiprocessing
import numpy as np

from docking.keystone import resonance as probe
from research.tributary.kit import Training, load, sha, digest, write
from research.tributary.sample import read_jobs, read_case
from research.tributary.training import checked_table
from . import braid, choose, optic, resonance


def blocks(names):
    major = tuple(
        k
        for k in probe.NAMES
        if k.split(".")[2] in ("total", "contacts", "polar_score", "area_score")
    )
    small = tuple(k for k in probe.NAMES if k.split(".")[2] == "total")
    energy = tuple(
        k for k in major if k.split(".")[3] in ("rise", "best", "slope", "weak")
    )
    support = (
        choose.SIMPLE + choose.COARSE + tuple("skin.patch." + k for k in braid.PATCH)
    )
    subsets = {
        "overall": support + small,
        "gradient": support + energy,
        "component": choose.SIMPLE + major,
        "broad": optic.vocabulary(names)["mixed"] + tuple(probe.NAMES),
        "full": optic.vocabulary(names)["joint"] + tuple(probe.NAMES),
    }
    for k, terms in subsets.items():
        if set(terms) - set(names) or len(set(terms)) != len(terms):
            raise ValueError("Missing probe terms")
        cap = 2000 if k in ("broad", "full") else 999
        if len(terms) + 916 > cap:
            raise ValueError("Exceeded model budget")
        for how, n, p in (("duel", 5, 0.1), ("pair", 9, 0.1), ("ridge", 5, 0.14)):
            yield f"{k}-{how}-{n}", choose.Trial(k, how, p, n, cap=cap), terms


def train(job):
    name, cfg, terms = job
    pick, coef = choose.exercise(_t, _b, cfg, terms)
    info = dict(
        settings=asdict(cfg),
        columns=terms,
        parameters=916 + len(terms),
        coefficients=coef,
    )
    if any(len(v) + 915 != info["parameters"] for v in coef.values()):
        raise ValueError("Changed coefficient count")
    print(name, info["parameters"], int((pick > 0).sum()), flush=True)
    return name, info, dict(choice=pick.tolist())


def run(kit, root, out, workers):
    global _b, _t
    with Training(kit) as _t:
        _b, _ = braid.assemble(_t, root)
        origin = load(root / "tandem/manifest.json")
        rows = read_jobs(root / "tandem")
        meta, extra = checked_table(root / "resonance", _t, origin, rows)
        if (
            meta["source"] != sha(resonance.__file__)
            or meta["method"] != sha(probe.__file__)
            or meta["names"] != probe.NAMES
            or meta["nested"] != origin["nested"]
            or meta["models"]["models"]["score"]
            != digest(load(root / "shoal-fit.json"))
        ):
            raise ValueError("Unknown stability features")
        data = []
        for r, v in zip(rows, extra, strict=True):
            x = read_case(root / "resonance", v)["x"]
            if x.shape != (r["poses"], len(probe.NAMES)) or not np.isfinite(x).all():
                raise ValueError("Unexpected probe rows")
            data.append(x)
        _b.x = np.column_stack((_b.x, np.concatenate(data)))
        _b.names = _b.names + probe.NAMES
        jobs = list(blocks(_b.names))
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            result = list(pool.map(train, jobs))
        record = dict(
            **_b.reference,
            source_stability=sha(__file__),
            terms=digest(meta),
            models={name: m for name, m, _ in result},
        )
        pred = dict(
            models=digest(record),
            size=_b.size[_b.held].tolist(),
            predictions={k: r for k, _, r in result},
        )
        out.mkdir(exist_ok=False)
        write(out / "fits.json", record)
        write(out / "outer.private.json", pred)
        write(
            out / "manifest.json",
            dict(data=_t.provenance(), models=digest(record), predictions=digest(pred)),
        )
        print("Predictions sealed", digest(record), flush=True)


def sealed(t, root, data, prior, proof):
    folder = root / "parallax"
    model = load(folder / "fits.json")
    r = load(folder / "outer.private.json")
    m = load(folder / "manifest.json")
    source = load(root / "resonance/manifest.json")
    if (
        m["data"] != t.provenance()
        or m["models"] != digest(model)
        or r["models"] != m["models"]
        or m["predictions"] != digest(r)
        or r["size"] != data["size"]
        or model["terms"] != digest(source)
        or model["source_stability"] != sha(__file__)
        or source["source"] != sha(resonance.__file__)
        or source["method"] != sha(probe.__file__)
        or source["pool"] != prior["poses"]
        or any(
            model[k] != prior[k]
            for k in ("source", "train", "poses", "distances", "fit")
        )
        or set(model["models"]) != set(r["predictions"])
    ):
        raise ValueError("Different nested poses or scores")
    return dict(r, rmsd=data["rmsd"]), model, dict(m, anchor=digest(proof))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
