"""The four-path Headwaters interface. Keep startup and preparation inside the call."""

import argparse
import json
import os
from pathlib import Path


def main(argv, *, engine):
    parser = argparse.ArgumentParser(
        prog=f"docking {engine}",
        description="Predict poses of one query conformer in a receptor box on one CPU thread.",
    )
    parser.add_argument(
        "--poses", type=int, default=1, help="Up to this many distinct poses (1 to 32)."
    )
    parser.add_argument(
        "--explain", type=Path, help="Write the ranking decision as JSON."
    )
    parser.add_argument(
        "--models", type=Path, help="Use a locally rebuilt Tributary model package."
    )
    parser.add_argument(
        "protein", type=Path, help="Receptor PDB, without the query ligand."
    )
    parser.add_argument(
        "query", type=Path, help="Single connected 3D conformer in SDF."
    )
    parser.add_argument(
        "box",
        type=Path,
        help="JSON [[cx,cy,cz],[sx,sy,sz]] in angstroms, full edge lengths.",
    )
    parser.add_argument(
        "output", type=Path, help="New output SDF, best prediction first."
    )
    args = parser.parse_args(argv)
    for k in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = "1"
    try:
        from .engine import Engine
    except ImportError as e:
        parser.error(
            f"{e}. Install NumPy and RDKit, then build with python -m docking.tributary.build"
        )
    try:
        if (
            args.output.exists()
            or args.explain
            and (
                args.explain.exists() or args.output.resolve() == args.explain.resolve()
            )
        ):
            parser.error("Choose new, distinct output files")
        candidate = Engine(engine, args.models)
        result = candidate.predict(
            args.protein.read_bytes(),
            args.query.read_bytes(),
            args.box.read_bytes(),
            count=args.poses,
        )
        if args.explain:
            with args.explain.open("x") as f:
                json.dump(result.decision, f, indent=2, sort_keys=True, allow_nan=False)
                f.write("\n")
        with args.output.open("x") as f:
            f.write(result.sdf)
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))
    return 0
