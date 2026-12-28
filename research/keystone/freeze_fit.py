"""Fit one Truss candidate after a verified, complete training-fold evaluation.

The only training inputs are the authenticated development handoff, its
stored searches and the selector's out-of-fold examples. The decision file
is a gate only. No evaluation label or score is a predictor or fit weight.
"""

import argparse
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from research.quartz import verify
from research.tributary import eddy as force_fit
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import machine
from . import braid, census, choose, fanfare, optic, truss

POSES = "2457e230576b2092f5adf16994bf69349028686e55b95a3ad30ce8e6cc5e9a87"
FOLDS = "04fd1aa79e94acd36cbbbc0cb74b442ad31fb0013e492840ae2feb63a86dcbb1"
INPUTS = {
    "first/manifest.json": "368f3db9ee1497bd114f650fc1bd110d666079e61851b21d61f3d7174f06dcf8",
    "first-labels/manifest.json": "b7b54a6e83cb2a6594f65226605086236ae68c1ea5fddc69686f2875e47c39c5",
    "tandem/manifest.json": "25a90bb9b1e9b2fb4e0347a12e1565eb1f5d14b918c1999abf641e7b0f9e12fc",
    "tandem/channel/manifest.json": "36ca89d3a24639688441ffe9062c708484a10d8ca5deaaad9a253e36d268f856",
    "truss-fit.json": FOLDS,
    "truss/manifest.json": POSES,
}
COUNT = {"energy": 609, "force": 306, "selector": 84}
SPEC = choose.Trial("mixed", "duel", 0.10, 5)


def check_selection(decision, training, physical):
    series = decision["scores"]["truss"]
    result = series["results"]["truss"]
    if not (
        decision["train"] == training
        and training["role"] == "train"
        and training["cases"] == 4469
        and decision["source"] == sha(census.__file__)
        and decision["control"] == census.BASE
        and series["poses"] == POSES
        and series["score"] == digest(physical)
        and physical["data"] == training
        and physical["input"] == POSES
        and result["parameters"] == sum(COUNT.values()) == 999
        and result["qualifies"]
        and verify.qualify(result)
    ):
        raise ValueError("No qualified Truss decision")
    for task, n, groups in (("cross", 3521, 92), ("redock", 948, 145)):
        item = result[task]
        if (
            item["cases"] != n
            or item["groups"] != groups
            or len(item["folds"]) != 5
            or any(item[k] != v for k, v in physical["metrics"]["truss"][task].items())
        ):
            raise ValueError("Incomplete training assessment")


def selector(t, root, *, final):
    b, _ = braid.assemble(t, root)
    terms = optic.vocabulary(b.names)[SPEC.block]
    proof = load(root / "optic/fits.json")["models"]["mixed-duel-5"]
    expected, _ = fanfare.selectors(t, root)
    if (
        asdict(SPEC) != proof["settings"]
        or list(terms) != proof["columns"]
        or not np.array_equal(b.case[b.held], np.arange(len(t.ids)))
    ):
        raise ValueError("Incorrect selector lineage")
    _, check = choose.exercise(t, b, SPEC, terms)
    for k in range(1, 6):
        known, limit = expected[k]["mixed"]
        new = check[str(k)]
        if limit != 5 or set(known) != set(new):
            raise ValueError("Different selector")
        np.testing.assert_allclose(
            [new[x] for x in known], [known[x] for x in known], rtol=0, atol=1.0e-9
        )
    print("Verified all five nested selector fits", flush=True)
    if not final:
        return None
    # A single out-of-fold list per example. Never fit on that example's
    # in-sample proposals, or on the outer joint evaluation outcomes.
    coefficients = choose.fit(b, b.held, SPEC, terms)
    return dict(zip(["switch", *terms], coefficients.tolist(), strict=True))


def run(kit, root, decision, out, workers):
    final = decision is not None
    with Training(kit) as t:
        t.data.verify()
        for path, pin in INPUTS.items():
            if digest(load(root / path)) != pin:
                raise ValueError("Training inputs changed: " + path)
        if final:
            record = load(decision)
            check_selection(
                record, t.provenance(), load(root / "truss-pb/manifest.json")
            )
            out.mkdir(exist_ok=False)
        _, _, stamps = truss.models(t, root, root / "truss-fit.json")
        if stamps != load(root / "truss/manifest.json")["models"]:
            raise ValueError("Different sources for the folded model")
        rule = selector(t, root, final=final)
        if not final:
            return
        fitted = out / "energy.json"
        truss.fit(kit, root, fitted, final=True)
        energy = load(fitted)
        if (
            energy["terms"] != load(root / "truss-fit.json")["terms"]
            or energy["data"] != t.provenance()
            or energy["mode"] != "all"
            or energy["models"]["0"]["fit"] != digest(t.ids)
            or energy["models"]["0"]["check"] != digest([])
        ):
            raise ValueError("Different energy equation")
        eq = force_fit.normal_equations(kit, t, root / "first", workers, final=True)[0]
        force = force_fit.fit(eq, 0.02)
        model = dict(
            energy=dict(
                zip(energy["terms"], energy["models"]["0"]["score"], strict=True)
            ),
            force=force.tolist(),
            selector=rule,
        )
        if {k: len(v) for k, v in model.items()} != COUNT:
            raise ValueError("Wrong model size")
        path = out / "truss.json"
        write(path, model)
        write(
            out / "training.json",
            dict(
                candidate=digest(model),
                sha256=sha(path),
                training=t.provenance(),
                decision=digest(record),
                coefficients=COUNT,
                code={
                    m.__name__: sha(m.__file__)
                    for m in (braid, choose, optic, fanfare, force_fit, truss)
                },
                source=sha(__file__),
                lineage=INPUTS,
                selector=asdict(SPEC),
                force_examples=eq[2],
                energy=digest(energy),
                versions={
                    name: version(name)
                    for name in ("numpy", "scipy", "rdkit", "pybind11")
                },
                machine=machine(),
            ),
        )
        print("Frozen coefficients", digest(model), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root"):
        p.add_argument(n, type=Path)
    p.add_argument("--decision", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    if (a.decision is None) != (a.out is None):
        p.error(
            "Supply both --decision and --out for one training fit, or neither for a replay"
        )
    run(**vars(a))
