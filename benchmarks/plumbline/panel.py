"""One-pass box-only comparisons with shared native pools. No reference access."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from rdkit import RDLogger

from benchmarks.box.arena import problems
from benchmarks.pareto.stage import PANELS, sha
from docking.plumbline.basis import VERSION
from docking.plumbline.engine import BINARY, Input, diverse, feature_groups
from docking.plumbline.model import Score
from docking.plumbline.rank import BASIN, evaluate


def trial(task, *, args, models):
    panel, key, path = task
    dest = args.out / panel
    start = monotonic()
    result = dict(panel=panel, case=key)
    with TemporaryDirectory() as tmp:
        try:
            center, size = json.loads((path / "box.json").read_text())
            request = Input.prepare(
                path / "protein.pdb", path / "query.sdf", center, size, Path(tmp)
            )
            after_prep = monotonic()
            pool = request.search(budget=args.budget, seed=args.seed)
            after_search = monotonic()
            xyz = pool["poses_A"]
            bases = {}
            for model in models.values():
                flag = feature_groups(model)
                if flag not in bases:
                    bases[flag] = request.features(pool, model)
            after_terms = monotonic()
            results = {}
            for name, model in models.items():
                terms = bases[feature_groups(model)]
                values = evaluate(terms, model, request.graph, pool, basin=args.basin)
                ids = diverse(xyz, values, args.modes)
                sdf = dest / name / (key + ".sdf")
                request.write(sdf, xyz, ids, values)
                results[name] = dict(sha256=sha(sdf), selected=ids)
            if args.native:
                ids = list(map(int, pool["baseline_indices"][: args.modes]))
                sdf = dest / "native" / (key + ".sdf")
                request.write(sdf, xyz, ids, guard=False)
                results["native"] = dict(sha256=sha(sdf), selected=ids)
            result.update(
                candidates=len(xyz),
                methods=results,
                prepare=after_prep - start,
                search=after_search - after_prep,
                terms=after_terms - after_search,
            )
        except Exception as exc:
            result["error"] = repr(exc)
    result.update(seconds=monotonic() - start)
    (dest / (key + ".json")).write_text(json.dumps(result, sort_keys=True))
    return result


def run(args):
    rows = problems(args.inputs, PANELS, args.limit)
    models = {path.stem: Score.load(path) for path in args.weights}
    methods = list(models) + (["native"] if args.native else [])
    if (
        len(models) != len(args.weights)
        or not methods
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("Use distinct method names")
    args.out.mkdir(parents=True, exist_ok=False)
    for panel in PANELS:
        for method in methods:
            (args.out / panel / method).mkdir(parents=True)
    spec = dict(
        panels={p: sha(args.inputs / p / "panel.json") for p in PANELS},
        rows=[(p, k) for p, k, _ in rows],
        methods=methods,
        seed=args.seed,
        budget=args.budget,
        modes=args.modes,
        basin=vars(BASIN) if args.basin else None,
        search=sha(BINARY),
        version=VERSION,
        weights={p.stem: sha(p) for p in args.weights},
    )
    (args.out / "study.json").write_text(json.dumps(spec, sort_keys=True))
    worker = partial(trial, args=args, models=models)
    RDLogger.DisableLog("rdApp.*")
    start, errors, poses = monotonic(), 0, 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(worker, rows), 1):
            if "error" in result:
                errors += 1
                if errors <= 8:
                    print("Error", result, flush=True)
            poses += result.get("candidates", 0)
            if i <= 3 or i % 100 == 0 or i == len(rows):
                print(
                    i,
                    round(monotonic() - start, 2),
                    "poses",
                    poses,
                    "errors",
                    errors,
                    flush=True,
                )
    (args.out / "finished").write_text(str(len(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="*")
    p.add_argument("--basin", action="store_true")
    p.add_argument("--native", action="store_true")
    p.add_argument("--budget", default="full")
    p.add_argument("--limit", type=int, default=0, help="Pilot cases per panel")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--modes", type=int, choices=(1, 9), default=9)
    run(p.parse_args())
