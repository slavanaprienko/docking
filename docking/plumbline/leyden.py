"""Box-only docking with fixed receptor charges and oriented polar hydrogens."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.plumbline.galvani import fields, leyden as study, sample
from docking.refine._prepared import reuse_receptor
from . import logbook
from .basins import Basins
from .basis import Terms
from .engine import BINARY, Input, diverse
from .laws import project
from .rank import parameter_count, rule
from .spindrift import move

ROOT = Path(__file__).resolve().parents[2]
AMBER = ROOT / "third_party/pdb2pqr/AMBER.DAT"


def reduce_path(explicit):
    if explicit:
        return explicit
    if os.environ.get("DOCKING_REDUCE"):
        return os.environ["DOCKING_REDUCE"]
    bundled = ROOT / "build/reduce"
    return bundled if bundled.is_file() else "reduce"


def counts(eq, weights):
    """Distinguish the final equation from the independent shortlist score."""
    original = weights["lugsail"]
    force = weights["astrolabe-force"]
    nomination = len(original.weights)
    if len(eq.contact) != nomination:
        raise ValueError("Incomplete calibration of the original contact basis")
    final = len(eq.residual) + parameter_count(
        original,
        basin="mode",
        force=force,
        drift=True,
        current=study.SEARCH["current"],
        strain_guard=True,
        cofactors=True,
    )
    return dict(
        parameters=final,
        nomination_coefficients=nomination,
        fitted_parameters=nomination
        + len(eq.contact)
        + len(eq.residual)
        + len(force.weights),
        total_parameters=final + nomination,
    )


def explain(case, pool, arrays, base, eq, wall, order, ids, values, scores):
    """Keep the double precision nomination and single precision refit separate."""
    selected = logbook.rivals(ids, values, scores)
    kept = arrays["ids"][order]
    rows = order[selected]
    indices = kept[selected]
    terms = project(case.features(pool, base), base.family, base.use_box)
    names = fields.names(sample.PARTS)
    x = Terms(
        (
            *("nomination." + n for n in terms.names),
            *("adjustment." + n for n in terms.names),
            *(names[j] for j in eq.columns),
        ),
        np.column_stack(
            (
                terms.matrix[indices],
                arrays["base"][rows],
                arrays["field"][rows][:, eq.columns],
            )
        ),
    )
    weights = np.concatenate((list(base.weights.values()), eq.contact, eq.residual))
    linear = values[selected] + wall[indices]
    return logbook.report(
        x, weights, linear, selected, kept, values, scores, rule("mode")
    )


def rank(case, pool, weights, env, eq, modes, explain_terms):
    """Vote on the original nominees. Move each selected pose only after ranking."""
    wall = case.obstacles.penalty(case.graph, pool["poses_A"])
    arrays = sample.design(case, pool, weights, env, wall)
    score, missing = eq.score(arrays)
    if missing:
        raise ValueError("The receptor lacks the fields needed for Leyden")
    order = np.argsort(arrays["ids"])
    xyz = arrays["xyz"][order]
    values = score[order]
    basins = Basins(xyz, values, graph=case.graph, limit=sample.LIMIT)
    scores = basins.free_energy(rule("mode"))
    ids = diverse(xyz, scores, modes)
    members = basins.ids
    positions = np.argsort(members)
    corrected = arrays["corrected"][order[members]]
    points = np.stack(
        [move(case.graph, corrected, values[members], int(positions[i])) for i in ids]
    )
    info = dict(
        candidates=len(pool["poses_A"]),
        nominees=len(order),
        selected=arrays["ids"][order[ids]].tolist(),
        scores=scores[ids].tolist(),
        ligand_charge_fallback=bool(arrays["ligand_fallback"]),
    )
    if explain_terms:
        info["explanation"] = explain(
            case, pool, arrays, weights["lugsail"], eq, wall, order, ids, values, scores
        )
    return points, info


def dock(args):
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Choose a new output file. Already exists: {args.out}")
    if not BINARY.is_file():
        raise FileNotFoundError(
            "Build docking-pose-archive or install the full CPU download"
        )
    eq, weights, digest, _ = study.equation()
    start = perf_counter()
    cached = args.receptor.is_dir()
    with TemporaryDirectory() as folder, reuse_receptor():
        work = Path(folder)
        cache = args.receptor if cached else work / "protein"
        if cached:
            if args.reduce:
                raise ValueError("Use --reduce when preparing the receptor")
        else:
            study.build(
                args.receptor, cache, AMBER, reduce_path(args.reduce), chain=args.chain
            )
        path, env, stamp = study.read_cache(cache)
        chain = stamp.get("chain")
        if args.chain is not None and args.chain != chain:
            raise ValueError(
                "The cached receptor was prepared for a different chain selection"
            )
        case = Input.prepare(
            path, args.ligand, args.center, args.size, work, chain, cofactors=True
        )
        pool = case.search(**study.SEARCH, force=weights["force"])
        points, info = rank(case, pool, weights, env, eq, args.modes, args.explain)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.out.parent) as staging:
            result = Path(staging) / "poses.sdf"
            adjusted = case.write(
                result, points, range(len(points)), guard=True, strain_guard=True
            )
            # An existing target, including a dangling symlink, must never be replaced.
            os.link(result, args.out)
    return dict(
        profile="leyden",
        **counts(eq, weights),
        calibration=digest,
        receptor=stamp["receptor"],
        chain=chain,
        cached=cached,
        polar_h=stamp["polar_h"],
        center=args.center,
        size=args.size,
        search=study.SEARCH,
        poses=len(points),
        strain_adjusted_ranks=adjusted,
        output=str(args.out),
        seconds=round(perf_counter() - start, 6),
        **info,
    )


def main(argv, *, prog=None):
    from .__main__ import add_inputs

    prepare = argv[0] == "prepare"
    prog = prog or "python -m benchmarks.plumbline"
    p = ArgumentParser(
        prog=prog + " " + argv[0],
        description=(
            "Cache receptor charges and hydrogen positions for Leyden. "
            "This calculation uses only the protein structure."
            if prepare
            else "Dock one ligand in a numerical box (Å). Supply a PDB or mmCIF receptor "
            "or a directory made by 'plumbline prepare'."
        ),
        allow_abbrev=False,
    )
    p.add_argument(
        "--reduce",
        help="Path to Reduce (overrides DOCKING_REDUCE, bundled Reduce and PATH)",
    )
    if prepare:
        p.add_argument(
            "--receptor", type=Path, required=True, help="PDB or mmCIF structure"
        )
        p.add_argument(
            "--chain", help="Limit preparation and docking to one protein chain"
        )
        p.add_argument("--out", type=Path, required=True, help="New receptor directory")
    else:
        add_inputs(p)
        p.add_argument(
            "--modes",
            type=int,
            choices=range(1, 10),
            default=9,
            help="Maximum number of ranked poses to write (default 9)",
        )
    args = p.parse_args(argv[1:])
    try:
        with threadpool_limits(limits=1):
            if prepare:
                study.build(
                    args.receptor,
                    args.out,
                    AMBER,
                    reduce_path(args.reduce),
                    chain=args.chain,
                )
                result = json.loads((args.out / "report.json").read_bytes())
                result["output"] = str(args.out)
            else:
                result = dock(args)
        print(json.dumps(result, allow_nan=False))
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
        EOFError,
    ) as exc:
        p.error(str(exc))
    except (KeyError, TypeError) as exc:
        p.error(f"Invalid receptor data or cache ({exc})")
