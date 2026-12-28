"""Predict one molecular pose on one CPU thread."""

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="jade", description="Dock one query conformer into a known binding site."
    )
    p.add_argument("protein", type=Path, help="Receptor PDB without the query ligand.")
    p.add_argument("query", type=Path, help="One connected 3D conformer in SDF.")
    p.add_argument(
        "box",
        type=Path,
        help="JSON [[cx,cy,cz],[sx,sy,sz]] in angstroms. Supply full side lengths.",
    )
    p.add_argument("output", type=Path, help="New SDF file for the first pose.")
    p.add_argument(
        "--explain",
        type=Path,
        help="New JSON file with the score terms and choice of pose.",
    )
    p.add_argument(
        "--model", type=Path, help="Use an independently rebuilt Jade model."
    )
    a = p.parse_args(argv)
    for var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"
    try:
        from .jade import Engine
    except ImportError as exc:
        p.error(
            f"{exc}. Install NumPy and RDKit, then run python -m docking.tributary.build"
        )
    try:
        if (
            a.output.exists()
            or a.explain
            and (a.explain.exists() or a.explain.resolve() == a.output.resolve())
        ):
            p.error("Choose new, distinct output files")
        prediction = Engine(a.model).predict(
            a.protein.read_bytes(), a.query.read_bytes(), a.box.read_bytes()
        )
        if a.explain:
            with a.explain.open("x") as stream:
                json.dump(
                    prediction.decision,
                    stream,
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                )
                stream.write("\n")
        with a.output.open("x") as stream:
            stream.write(prediction.sdf)
    except (
        ValueError,
        RuntimeError,
        OSError,
        TypeError,
        KeyError,
        OverflowError,
    ) as exc:
        p.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
