"""Refit the chosen energy and projected force on Headwaters training only.

An authenticated training handoff and the unfitted training searches suffice.
The fit reads no older model, no folded weights, and no validation files.
"""

import argparse
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np

from docking.rapids import jade, sounding
from docking.tributary import eddy
from research.tributary import eddy as force_fit
from research.tributary.kit import Training, digest, load, write, sha
from research.tributary.sample import machine, validate_store
from . import loom


def sources():
    root = Path(__file__).resolve().parents[2]
    files = [
        "research/tributary/" + n + ".py"
        for n in ("kit", "sample", "labels", "features", "training", "eddy", "flint")
    ]
    files += [
        "research/rapids/" + n + ".py" for n in ("channel", "current", "loom", "fit")
    ]
    files += [
        "docking/tributary/" + n + ".py"
        for n in ("build", "chemistry", "sampling", "observables", "output", "eddy")
    ]
    files += [
        "docking/rapids/" + n + ".py"
        for n in (
            "jade",
            "brim",
            "cairn",
            "sounding",
            "ford",
            "sluice",
            "wick",
            "__main__",
        )
    ]
    return {name: sha(root / name) for name in files}


def validate_selection(record, train):
    if (
        record["training"] != digest(train.provenance())
        or record["ranking"] != ["reduced", "raw", 0.03, "registered"]
        or record["rank_searches"] != ["reach"]
        or record["force_search"] != "first"
        or record["force_ridge"] != 0.02
        or record["policy"] not in ("local", "strong")
        or not isinstance(record["hydrogens"], bool)
        or record["coefficients"] != 679
        or record["improvement"] < 0.05
        or record["control"] != 1604
        or record["cases"] != 3521
        or not record["search"]
    ):
        raise ValueError("Expected the qualified Headwaters design")


def run(kit, base, selection, out, workers):
    start = monotonic()
    decision = load(selection)
    with Training(kit) as t:
        validate_selection(decision, t)
        t.data.verify()
        out.mkdir(exist_ok=False)
        raw, rows = validate_store(base / "first", t)
        if raw["fitted"] or raw["settings"] != decision["force_budget"]:
            raise ValueError("Force search changed")
        examples, lineage = loom.join(
            t, [base / name for name in decision["rank_searches"]], False
        )
        if [s["search"] for s in lineage] != decision["rank_budget"]:
            raise ValueError("Energy search changed")
        if [
            digest([h["sha256"] for h in rows]),
            *[s["coordinates"] for s in lineage],
        ] != decision["coordinates"]:
            raise ValueError("Training candidate coordinates changed")
        print(f"Verified {len(examples)} examples, fitting energy", flush=True)
        score = loom.fit_one(t, examples, decision["ranking"], final=True)[0]
        n = sum(len(e.x) for e in examples.values())
        del examples
        eq = force_fit.normal_equations(kit, t, base / "first", workers, final=True)[0]
        forces = force_fit.fit(eq, decision["force_ridge"])
        provenance = dict(
            suite=t.suite,
            role="train",
            scope="complete",
            fit_ids=digest(t.ids),
            cases=len(t.ids),
            force_cases=eq[2],
            files=t.files,
        )
        recipe = dict(
            format="jade/1",
            policy=decision["policy"],
            hydrogens=decision["hydrogens"],
            provenance=provenance,
            search=decision["search"],
            decision=digest(decision),
            score=dict(zip(sounding.names(), score.tolist(), strict=True)),
            force=dict(zip(eddy.names(), forces.tolist(), strict=True)),
        )
        model = dict(candidate=digest(recipe), **recipe)
        path = out / "jade.json"
        write(path, model)
        deployed = jade.Engine(path)
        np.testing.assert_array_equal(deployed.score, score)
        np.testing.assert_array_equal(deployed.force, forces)
        write(
            out / "training.json",
            dict(
                candidate=deployed.candidate,
                sha256=sha(path),
                decision=digest(decision),
                environment=machine(),
                versions={
                    p: version(p) for p in ("numpy", "rdkit", "pybind11", "scipy")
                },
                code=sources(),
                training=t.provenance(),
                lineage=lineage,
                force_pool=digest(raw),
                rank_examples=n,
                force_examples=eq[2],
                coefficients={"score": len(score), "force": len(forces)},
            ),
        )
        print(
            f"Verified {len(score) + len(forces)} coefficients in {monotonic() - start:.1f}s."
        )
        print(deployed.candidate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "base", "selection", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
