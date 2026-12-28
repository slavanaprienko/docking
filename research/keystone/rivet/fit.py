"""Reproduce the historical selector and freeze five nested alternatives."""

import argparse
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, sha, digest, write, load
from .. import braid, choose, optic
from . import measure


def designs(names, study):
    # Keep the upstream score and original duel fixed. The extra terms enter
    # only after the coordinates of all alternatives have been determined.
    original = optic.vocabulary(names)["mixed"]
    drop = [
        n
        for n in original
        if n.startswith("skin.facing.") or n in ("skin.pressed.all", "skin.pressed.oil")
    ]
    keep = tuple(n for n in original if n not in drop)
    labels = measure.module(study).NAMES
    local = tuple("reuse." + n for n in labels)
    fixed = tuple(study + "." + n for n in labels)
    blocks = {
        "optic": original,
        "remove": keep,
        **({"occupancy": keep + fixed[:8]} if study == "dewpoint" else {}),
        "reuse": keep + local,
        "assign": keep + fixed,
        "extended": original + fixed,
    }
    if (len(original), len(drop), len(keep), len(fixed)) != (83, 16, 67, 16):
        raise ValueError("Wrong parameter budget")
    return blocks, [*names, *local, *fixed]


def calculate(t, b, measurements, original, study):
    if (
        b.joint.size
        or b.strict.size
        or b.x.shape[0] != len(measurements)
        or measurements.shape[1:] != (32,)
    ):
        raise ValueError("Only nested features and training distances allowed")
    blocks, names = designs(b.names, study)
    b.names = names
    b.x = np.column_stack((b.x, measurements))
    if not np.isfinite(b.x).all() or len(b.names) != len(set(b.names)):
        raise ValueError("Bad input measurements")
    results = {}
    for name, terms in blocks.items():
        count = braid.BASE + len(terms) + 1
        if count > 999 and name != "extended":
            raise ValueError("Too many fitted terms")
        # Same hyperparameters, including regularisation of the incumbent
        # switch and the original pose-support term.
        config = choose.Trial(
            "mixed", "duel", 0.10, 5, 0.5, cap=2000 if count > 999 else 999
        )
        picks, fits = choose.exercise(t, b, config, terms)
        if (
            (picks >= b.size[b.held]).any()
            or (picks >= 5).any()
            or not all(len(v) + braid.BASE == count for v in fits.values())
        ):
            raise ValueError("Imperfect coverage or unknown features")
        if name == "optic" and not np.array_equal(picks, original):
            raise ValueError("Could not recover the original Optic choices")
        results[name] = dict(count=count, choices=picks.tolist(), folds=fits)
        print(
            name,
            count,
            "coefficients",
            int(np.sum(picks != original)),
            "different choices",
            flush=True,
        )
    return results


def run(kit, root, cache, out):
    if out.exists():
        raise FileExistsError(out)
    with Training(kit) as t:
        t.data.verify()
        b, _ = braid.assemble(t, root)
        proof = load(cache / "measure.json")
        study = proof["study"]
        optic_proof = load(root / "optic/manifest.json")
        earlier = load(root / "optic/outer.private.json")
        matrix = cache / "chemistry.npy"
        if (
            proof["inputs"] != t.provenance()
            or proof["source"] != measure.program(study)
            or proof["columns"] != list(measure.module(study).NAMES)
            or proof["upstream"] != b.reference["poses"]
            or proof["matrix"] != sha(matrix)
            or optic_proof["data"] != t.provenance()
            or optic_proof["predictions"] != digest(earlier)
            or earlier["size"] != b.size[b.held].tolist()
        ):
            raise ValueError("Changed measurements or upstream data")
        original = np.asarray(earlier["predictions"]["mixed-duel-5"]["choice"])
        x = np.load(matrix, allow_pickle=False)
        fits = calculate(t, b, x, original, study)
        write(
            out,
            dict(
                program=sha(__file__),
                measure=digest(proof),
                reference=b.reference,
                roster=digest(t.ids),
                predictions=fits,
                models=digest(fits),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "cache", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
