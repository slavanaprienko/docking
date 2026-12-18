#!/usr/bin/env python3
"""Select an exact 2D–3D shortlist by docking only unresolved compounds."""

from argparse import ArgumentParser
from contextlib import ExitStack
from functools import partial
from hashlib import file_digest, sha256
from heapq import nsmallest
import json
import math
from pathlib import Path
import platform
from shutil import which
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from rdkit import Chem

if __package__:
    from . import dock_shortlist
    from .certified_topk import select
    from .dock_calibration import ResidualPercentile, midranks_twice
    from .source_index import add_source_argument
else:
    import dock_shortlist
    from certified_topk import select
    from dock_calibration import ResidualPercentile, midranks_twice
    from source_index import add_source_argument


# Exact release replays verified score compatibility for these Apple builds.
_EQUIVALENT_ENGINES = {
    "6bbac81f6e91b4be05ab5896bd1c19c431a5a42909e6ab99dc77ca56cc22b8bb":
        "03b7b251433fb7774405a2b7bfe0a99eb70c148330d24e0d3f98f1cdf51e74d4",
    "01aebf04705e2a9e30676948d7d814930cc262c2bf2d2196aea246e52d954e70":
        "03b7b251433fb7774405a2b7bfe0a99eb70c148330d24e0d3f98f1cdf51e74d4",
}


def rank_percentiles(raw):
    return midranks_twice(raw) / (2 * len(raw))


def known_scores(ranked, smiles, args):
    heavy = []
    for row in ranked:
        molecule = Chem.MolFromSmiles(smiles[row["id"]], sanitize=False)
        heavy.append(sum(atom.GetAtomicNum() > 1 for atom in molecule.GetAtoms()) if molecule else 0)
    heavy = np.asarray(heavy)
    size_rank = rank_percentiles(heavy)
    if args.size_only:
        return heavy, size_rank

    raw = np.asarray([row.get("score", np.nan) for row in ranked], dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("each shortlist entry needs a finite 2D score")
    if args.score_is_percentile and (raw.min() < 0 or raw.max() > 1):
        raise ValueError("2D percentiles must be between zero and one")
    scores = raw if args.score_is_percentile else rank_percentiles(raw)
    return heavy, (4 * scores + size_rank) / 5


class DockScores:
    def __init__(self, ranked, smiles, directory, pool, cache, command, stack, *, embedding_iterations=None):
        self.ranked = ranked
        self.smiles = smiles
        self.directory = directory
        self.pool = pool
        self.cache = cache
        self.command = command
        self.stack = stack
        self.prepare_ligand = partial(dock_shortlist.prepare, embedding_iterations=embedding_iterations)
        self.worker = None
        self.records = {}
        self.preparation = self.docking = 0.

    def __call__(self, indices):
        chunk = [(i + 1, self.ranked[i]) for i in indices]
        start = perf_counter()
        jobs = dock_shortlist.queue_preparation(chunk, self.smiles, self.directory, self.pool, self.cache,
                                                self.prepare_ligand)
        prepared = dock_shortlist.finish_preparation(chunk, self.smiles, self.directory, jobs, self.cache)
        self.preparation += perf_counter() - start
        paths = [path for path, _ in prepared if path is not None]
        results = iter(())
        if paths:
            start = perf_counter()
            if self.worker is None:
                self.worker = self.stack.enter_context(dock_shortlist.DockWorker(self.command))
            results = iter(self.worker.query(paths))
            self.docking += perf_counter() - start
        favorable = []
        for (index, row), (path, error) in zip(chunk, prepared, strict=True):
            heavy, score = next(results) if path is not None else (None, None)
            self.records[index - 1] = dock_shortlist.score_outcome(index, row, heavy, score, error)
            favorable.append(-score if score is not None else -np.inf)
            if path is not None:
                path.unlink()
        return np.asarray(favorable)


def recipe(args, center):
    executable = which(args.fixed_dock)
    if not executable:
        raise ValueError(f"cannot find native engine {args.fixed_dock}")
    def digest(path):
        with Path(path).open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    engine_sha = digest(executable)
    iterations = getattr(args, "embedding_iterations", None)
    signature = {"engine": _EQUIVALENT_ENGINES.get(engine_sha, engine_sha), "receptor": digest(args.receptor),
                 "preparation": sha256(dock_shortlist.preparation_source(iterations)).hexdigest(),
                 "chain": args.chain, "center": list(center), "size": list(args.size), "starts": args.starts or 96,
                 "rdkit": dock_shortlist.rdBase.rdkitBuild, "gemmi": dock_shortlist.gemmi.__version__,
                 "python": platform.python_version(), "machine": platform.machine()}
    if iterations is not None:
        signature["embedding_iterations"] = iterations
    return signature, engine_sha


def read_calibration(path, expected):
    document = json.loads(path.read_text())
    payload = document.get("calibration") if isinstance(document, dict) else None
    if not isinstance(payload, dict) or payload.get("recipe") != expected:
        raise ValueError("calibration needs the same receptor, pocket, preparation and native search recipe")
    try:
        residuals = np.asarray(payload.get("residuals"), dtype=float)
        coefficients = [float(payload[key]) for key in ("center", "intercept", "slope")]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid fixed docking calibration") from error
    if (residuals.ndim != 1 or len(residuals) < 3 or not np.isfinite(residuals).all()
            or np.any(residuals[1:] < residuals[:-1]) or not all(map(math.isfinite, coefficients))):
        raise ValueError("invalid fixed docking calibration")
    return ResidualPercentile(*coefficients, residuals)


def run(args):
    started = perf_counter()
    ranked, smiles, source_hash = dock_shortlist.load_candidates(
        args.shortlist, args.source, source_index=args.source_index)
    n = len(ranked)
    if not 1 <= args.keep <= n:
        raise ValueError("the shortlist must cover the requested budget")
    center = dock_shortlist.pocket_center(args)
    if not all(map(math.isfinite, center)) or not all(math.isfinite(v) and v > 0 for v in args.size):
        raise ValueError("the pocket needs a finite center and positive, finite widths")
    heavy, cheap = known_scores(ranked, smiles, args)
    ties = [entry["id"] for entry in ranked]
    preparation_recipe, engine_sha = recipe(args, center)
    calibration_ids = []
    calibration = None
    if args.calibration_result:
        calibration = read_calibration(args.calibration_result, preparation_recipe)
    else:
        if min(n, args.calibration_count) < 3:
            raise ValueError("cold calibration requires at least three calibration compounds")
        calibration_ids = nsmallest(args.calibration_count, range(n), key=lambda i: (
            sha256(("calibration-v1|" + ties[i]).encode()).digest(), ties[i]))
    command = dock_shortlist.native_command(args, center)
    unit = 100_000_000
    with TemporaryDirectory(prefix="fixed-dock-bounded-") as work, ExitStack() as stack:
        iterations = getattr(args, "embedding_iterations", None)
        cache = (dock_shortlist.PreparationCache(args.prep_cache, stack, embedding_iterations=iterations)
                 if args.prep_cache else None)
        pool = dock_shortlist.preparation_pool(args, n, stack)
        query = DockScores(ranked, smiles, Path(work), pool, cache, command, stack, embedding_iterations=iterations)
        observed = query(calibration_ids) if calibration_ids else np.array([])
        if calibration is None:
            calibration = ResidualPercentile.fit(heavy[calibration_ids], observed)
        bins = calibration.denominator
        base = np.rint(cheap * unit).astype(np.int64) * (100 * bins)
        per_step = unit * args.dock_weight_percent
        span = np.full(n, bins * per_step, dtype=np.int64)
        prior = dict(zip(calibration_ids, calibration.evaluate(heavy[calibration_ids], observed) * per_step,
                         strict=True))
        known = dict(prior)

        def boost(indices):
            steps = calibration.evaluate(heavy[indices], query(indices)) * per_step
            known.update(zip(indices, steps, strict=True))
            return steps

        if args.exhaustive:
            other = [i for i in range(n) if i not in prior]
            for begin in range(0, len(other), args.wave_size):
                boost(other[begin:begin + args.wave_size])
            result = select(base, span, ties, args.keep, boost, prior=known, ordered=args.ordered)
        else:
            result = select(base, span, ties, args.keep, boost, prior=prior,
                            wave_size=args.wave_size, ordered=args.ordered)
        assert set(known) == query.records.keys()
        denominator = unit * bins * 100
        # Membership-only output uses the original input order.
        chosen = result.indices if args.ordered else sorted(result.indices)
        winners = []
        midpoint = args.dock_weight_percent / 200
        for index in chosen:
            lower = (int(base[index]) + int(known.get(index, 0))) / denominator - midpoint
            upper = (int(base[index]) + int(known.get(index, span[index]))) / denominator - midpoint
            winners.append({"id": ties[index], "lower": lower, "upper": upper,
                            "docking": query.records.get(index)})
        metadata = {"method": "bounded_residual_docking", "source_sha256": source_hash,
                    "input_candidates": n, "ordered": args.ordered, "native_command": command,
                    "native_sha256": engine_sha,
                    "dock_weight_percent": args.dock_weight_percent,
                    "calibration_ids": [ties[i] for i in calibration_ids],
                    "calibration_reused": args.calibration_result is not None,
                    "calibration": {"recipe": preparation_recipe, "center": calibration.center,
                                    "intercept": calibration.intercept, "slope": calibration.slope,
                                    "residuals": calibration.residuals.tolist()},
                    "queried": len(known), "undocked_winners": sum(w["docking"] is None for w in winners),
                    "additional_waves": result.waves, "selected": winners,
                    "observations": list(query.records.values()),
                    "timing": {"preparation_wall": query.preparation, "docking_wall": query.docking}}
    metadata["timing"]["total_wall"] = perf_counter() - started
    if query.worker:
        metadata["native_summary"] = query.worker.diagnostic
    return metadata


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--shortlist", type=Path, required=True)
    add_source_argument(parser)
    parser.add_argument("--keep", type=dock_shortlist.positive, required=True)
    parser.add_argument("--receptor", type=Path, required=True)
    parser.add_argument("--chain")
    site = parser.add_mutually_exclusive_group(required=True)
    site.add_argument("--center", nargs=3, type=float)
    site.add_argument("--site-residues", nargs="+")
    site.add_argument("--cocrystal-instance")
    site.add_argument("--predicted-pockets", type=Path)
    parser.add_argument("--pocket-rank", type=dock_shortlist.positive, default=1)
    parser.add_argument("--size", nargs=3, type=float, default=(20, 20, 20))
    parser.add_argument("--fixed-dock", default="fixed-dock")
    parser.add_argument("--threads", type=dock_shortlist.positive, default=4)
    parser.add_argument("--workers", type=dock_shortlist.positive, default=4)
    dock_shortlist.add_embedding_argument(parser)
    parser.add_argument("--starts", type=dock_shortlist.positive)
    parser.add_argument("--grid-cache", type=Path)
    parser.add_argument("--prep-cache", type=Path)
    parser.add_argument("--calibration-count", type=dock_shortlist.positive, default=24)
    parser.add_argument("--calibration-result", type=Path, help="Reuse calibration from a previous matching screen")
    parser.add_argument("--wave-size", type=dock_shortlist.positive, default=8)
    parser.add_argument("--dock-weight-percent", type=dock_shortlist.positive, default=10)
    parser.add_argument("--size-only", action="store_true", help="Use heavy-atom count for the cheap score")
    parser.add_argument("--score-is-percentile", action="store_true", help="Keep the input 2D percentiles as supplied")
    parser.add_argument("--ordered", action="store_true", help="Require exact rank order as well as membership")
    parser.add_argument("--exhaustive", action="store_true", help="Score every input as a comparison")
    parser.set_defaults(staged=False)
    args = parser.parse_args()
    if args.dock_weight_percent > 100:
        parser.error("--dock-weight-percent must be at most 100")
    try:
        result = run(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"dock_screen_bounded: {error}\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
