"""Dock one molecule in a numerical search box using Plumbline's analytical score."""

from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile

from threadpoolctl import threadpool_limits
from benchmarks.pose_ranking.archive import BUDGETS
from .engine import Input, SAMPLING
from .model import Score
from .rank import RULES, rule, adjust, parameter_count
from .spindrift import Drift
from .leeway import Leeway
from .undertow import CURRENTS
from .bollard import BOX_POLICY, Wall
from .archipelago import REPEATS, protocol, validate_grid
from .weir import VARIANTS, protocol as coverage_protocol


def run(args):
    if args.native and args.explain:
        raise ValueError("A fitted equation is required for --explain")
    logbook = {} if args.explain else None
    if args.native and args.cofactors:
        raise ValueError("Cofactor exclusion requires a scoring function")
    if args.native and (
        args.basin
        or args.force
        or args.drift
        or args.shortlist is not None
        or args.strain_guard
        or args.repeats
        or args.coverage
    ):
        raise ValueError(
            "Basin integration and contact forces require a scoring function"
        )
    if args.native and args.sampling == "mixed":
        raise ValueError("Combining searches requires a scoring function")
    if (args.steps != 1 or args.flexible) and not args.force:
        raise ValueError("Force updates require --force")
    if args.current and (args.sampling != "mixed" or not args.force):
        raise ValueError("The third pass requires --sampling mixed and --force")
    if args.fraction is not None and not (args.flexible and args.steps == 2):
        raise ValueError("Backstay requires --flexible and --steps 2")
    validate_grid(
        args.repeats or args.coverage,
        args.budget,
        args.sampling,
        args.spacing,
        args.flexible,
        args.steps,
    )
    model = None if args.native else Score.load(args.weights)
    if (
        model
        and args.fraction is None
        and any(key.startswith("capstan.") for key in model.weights)
    ):
        raise ValueError(
            "Mechanical scores require --fraction, --basin, --force, --steps 2 and --flexible"
        )
    force = Leeway.load(args.force) if args.force else None
    count = (
        parameter_count(
            model,
            basin=args.basin,
            force=force,
            drift=args.drift,
            shortlist=args.shortlist,
            current=args.current,
            fraction=args.fraction,
            strain_guard=args.strain_guard,
            cofactors=args.cofactors,
            repeats=args.repeats,
            coverage=args.coverage,
        )
        if model
        else 0
    )
    if args.out.exists():
        raise FileExistsError(f"Choose a new output path: {args.out}")
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(1):
        case = Input.prepare(
            args.receptor,
            args.ligand,
            args.center,
            args.size,
            Path(tmp),
            args.chain,
            cofactors=args.cofactors,
        )
        if args.repeats:
            from .archipelago import predict

            x, ids, scores, kept, poses, rounds = predict(
                case,
                model,
                force,
                seed=args.seed,
                modes=args.modes,
                repeats=args.repeats,
                coverage=args.coverage,
                logbook=logbook,
            )
        elif args.coverage == "weir":
            from .weir import pools

            pool = pools(case, model, args.seed)[1]
            x = pool["poses_A"]
            poses = len(x)
        else:
            pool = case.search(
                budget=args.budget,
                seed=args.seed,
                sampling=args.sampling,
                spacing=args.spacing,
                current=args.current,
                force=force,
            )
            x = pool["poses_A"]
            poses = len(x)
        if args.repeats:
            selected = kept[ids].tolist()
            parameters = len(model.weights)
        elif args.native:
            ids = list(map(int, pool["baseline_indices"][: args.modes]))
            scores, parameters = None, 0
            selected = ids
        elif args.fraction is not None:
            from .backstay import predict

            x, ids, scores, kept = predict(
                case,
                pool,
                model,
                force,
                modes=args.modes,
                basin=args.basin,
                drift=args.drift,
                fraction=args.fraction,
                logbook=logbook,
            )
            selected = kept[ids].tolist()
            parameters = len(model.weights)
        else:
            x, ids, scores, kept = adjust(
                case,
                pool,
                model,
                force,
                modes=args.modes,
                basin=args.basin,
                steps=args.steps,
                flexible=args.flexible,
                drift=args.drift,
                shortlist=args.shortlist,
                logbook=logbook,
                coverage=args.coverage,
            )
            selected = kept[ids].tolist()
            parameters = len(model.weights)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        repaired = case.write(
            args.out,
            x,
            ids,
            scores,
            guard=not args.native,
            strain_guard=args.strain_guard,
        )
    print(
        json.dumps(
            dict(
                poses=poses,
                evaluated=len(x),
                shortlist=args.shortlist,
                spacing=args.spacing,
                current=vars(CURRENTS[args.current]) if args.current else None,
                fraction=args.fraction,
                strain_guard=args.strain_guard,
                strain_adjusted_ranks=repaired,
                wall=vars(Wall()) if args.cofactors else None,
                box_policy=BOX_POLICY if args.cofactors else None,
                structural_atoms=len(case.obstacles.radius)
                if case.obstacles is not None
                else 0,
                selected=selected,
                coefficients=parameters,
                total_parameters=count,
                forces=len(force.weights) if force else 0,
                basin=vars(rule(args.basin)) if args.basin else None,
                drift=vars(Drift()) if args.drift else None,
                steps=args.steps,
                flexible=args.flexible,
                seed=args.seed,
                sampling=args.sampling,
                budget=args.budget,
                center=case.center.tolist(),
                size=case.size.tolist(),
                output=str(args.out),
                **(
                    {"repeats": protocol(args.repeats), "rounds": rounds}
                    if args.repeats
                    else {}
                ),
                **(
                    {"coverage": coverage_protocol(args.coverage)}
                    if args.coverage
                    else {}
                ),
                **({"explanation": logbook} if logbook is not None else {}),
            )
        )
    )


def add_inputs(p):
    """Arguments that refer to the user's molecules and output only."""
    p.add_argument("--receptor", type=Path, required=True)
    p.add_argument("--ligand", type=Path, required=True)
    p.add_argument("--chain")
    p.add_argument(
        "--explain",
        action="store_true",
        help="Report each term's contribution to the winning pose and its closest scoring rival",
    )
    p.add_argument("--center", type=float, nargs=3, required=True)
    p.add_argument("--size", type=float, nargs=3, required=True)
    p.add_argument("--out", type=Path, required=True)


def add_settings(p):
    p.add_argument("--budget", choices=BUDGETS, default="full")
    p.add_argument(
        "--spacing",
        type=float,
        help="Grid spacing in Å. For mixed search this affects the second pass only.",
    )
    p.add_argument(
        "--shortlist",
        type=int,
        help="Evaluate detailed geometry on this many high-scoring pair potentials",
    )
    p.add_argument(
        "--coverage",
        choices=VARIANTS,
        help="Choose distinct binding modes after rank one. Weir also explores alternative torsions before voting.",
    )
    p.add_argument(
        "--repeats",
        choices=REPEATS,
        help="Combine three independent searches or stop early when the poses agree",
    )
    p.add_argument(
        "--current",
        choices=tuple(CURRENTS),
        help="Add a third pass on the conformers from mixed sampling",
    )
    p.add_argument(
        "--fraction",
        type=float,
        choices=(0.0, 0.5, 1.0),
        help="Fraction of contact energy measured after two flexible force steps",
    )
    p.add_argument("--seed", type=int, default=17)
    p.add_argument(
        "--sampling",
        choices=SAMPLING,
        default="standard",
        help="Use the starting ligand, an expanded conformer search or both",
    )
    p.add_argument("--modes", type=int, choices=range(1, 10), default=9)
    p.add_argument("--force", type=Path, help="Leeway contact-force coefficients")
    p.add_argument(
        "--cofactors",
        action="store_true",
        help="Avoid structural cofactors and metals, excluding box-defining cofactors",
    )
    p.add_argument(
        "--strain-guard",
        action="store_true",
        help="Use restrained ligand-only UFF minimization for severely strained poses",
    )
    p.add_argument(
        "--steps", type=int, choices=(1, 2, 3), default=1, help="Bounded force updates"
    )
    p.add_argument(
        "--flexible", action="store_true", help="Allow rotation about flexible bonds"
    )
    p.add_argument(
        "--drift",
        action="store_true",
        help="Estimate a local displacement from force-corrected neighbors",
    )
    p.add_argument(
        "--basin",
        nargs="?",
        const="equal",
        choices=tuple(RULES),
        help="Integrate support from neighboring poses",
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--weights", type=Path)
    g.add_argument(
        "--native", action="store_true", help="Only report native energy minima"
    )


def main():
    p = ArgumentParser(description=__doc__)
    add_inputs(p)
    add_settings(p)
    args = p.parse_args()
    try:
        run(args)
    except (OSError, RuntimeError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
