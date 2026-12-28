"""A self-contained ranking artifact for one specific Headwaters fit."""

from pathlib import Path

import numpy as np

from docking.tributary import eddy, observables
from .kit import digest, sha, write


def make_package(
    out, search, protocol, coefficients, forest, forces, *, fraction=0.5, scale=1.0
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    if not 0 <= fraction <= 1 or not 0 <= scale <= 1:
        raise ValueError("Invalid mix or step")
    features = observables.names()
    if len(features) != len(coefficients) or len(forces) != len(eddy.names()):
        raise ValueError("Inconsistent coefficient counts")
    # Store a single prediction function. No molecule records, per-protein
    # tuning or data-dependent transformers are needed by the wrapper.
    flint = {
        name: float(v)
        for name, v in zip(features, coefficients, strict=True)
        if not name.startswith("residue.")
    }
    if any(float(v) != 0 for n, v in zip(features, coefficients) if n not in flint):
        raise ValueError("Excluded features cannot carry weights")
    if (
        len(flint) + len(forces) >= 1000
        or not np.isfinite(coefficients).all()
        or not np.isfinite(forces).all()
    ):
        raise ValueError("Invalid fitted score")
    write(out / "flint.json", flint)
    write(out / "canopy.json", forest)
    write(out / "eddy.json", dict(zip(eddy.names(), map(float, forces), strict=True)))
    files = {f: sha(out / f) for f in ("flint.json", "eddy.json", "canopy.json")}
    updates = dict(updates=int(scale > 0), scale=scale)
    spec = dict(
        format="tributary/1",
        study="headwaters/1.0.0",
        search=search,
        provenance=protocol,
        sha256=files,
        profiles={
            "rill": {},
            "flint": updates,
            "canopy": dict(**updates, fraction=fraction),
        },
    )
    write(out / "recipe.json", dict(**spec, candidate=digest(spec)))
    return digest(spec)
