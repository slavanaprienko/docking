"""Run box-only archive experiments on the independently registered inputs.

The caller supplies the sealed inputs only. No answers, site files, or
per-case model selection enter search, ranking or preparation. A separate
process verifies predictions after the full run finishes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from hashlib import sha256
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from os import getpid
from time import monotonic
from types import SimpleNamespace

import gemmi
import numpy as np
from rdkit import Chem, RDLogger

from benchmarks.pareto.stage import PANELS, sha
from benchmarks.pareto.run import order as digest
from benchmarks.pose_ranking.archive import BUDGETS, predict
from benchmarks.run import place, read_ccd_block
from docking.inputs import heavy_graph, prepare_library, receptor_input
from docking.refine import accurate, box, crosswind, fender, kestrel, precision as P, sounder, sounder_tree
from docking.refine._prepared import reuse_receptor
from docking.refine import passage, shearwater
from .generate import BINARY, LIBRARY, WEIGHTS

MODEL = WEIGHTS / "refinement"
MOVEMENT = {
    "slip": {},
    "team": dict(steering=1.0, support=0.0),
    "dual": dict(steering=1.0, support=0.45),
    "joint": dict(steering=1.0, support=0.0, learned=1.0, stiffness=5.0),
    "half": dict(steering=0.5, support=0.0, learned=1.0, stiffness=5.0),
    "drive": dict(strength=1.5, support=0.0),
    "turn": dict(learned=1.0, support=0.65, stiffness=5.0),
    "helm": dict(learned=1.0, support=0.0, stiffness=5.0),
    "swell": dict(learned=1.0, strength=1.3, support=0.65, stiffness=5.0),
}
PASSAGE = {
    "rigid-support": passage.Rule(move=False),
    "predicted": passage.Rule(posterior=False),
    "supported": passage.Rule(),
    "coupled": passage.Rule(support=0.65),
    "rescore": passage.Rule(corrected_vote=1.0),
    "stagger": passage.Rule(corrected_vote=0.5),
    "rescore-plain": passage.Rule(corrected_vote=1.0, posterior=False),
}
METHODS = (
    *PASSAGE,
    "release",
    "wide",
    "keep",
    "keep9",
    "tree",
    "graph",
    "blend",
    "blend9",
    "trust",
    "bayes",
    "wing",
    "flock",
    "argmax",
    "taper",
    "lanyard",
    "posterior",
    *MOVEMENT,
)
RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class Problem:
    receptor: Path
    chain: str | None
    ligand: Path
    graph: Chem.Mol
    names: tuple
    elements: np.ndarray
    center: list
    size: list


def prepare(source, work):
    center, size = json.loads((source / "box.json").read_text())
    sounder.region(np.zeros((1, 1, 3)), center, size)
    receptor, chain = receptor_input(source / "protein.pdb", work, None)
    args = SimpleNamespace(
        ligand=[source / "query.sdf"], smiles=[], regenerate_3d=False, ligand_protonation="auto"
    )
    rows, prepared, _ = prepare_library(args, work)
    if len(rows) != 1 or len(prepared) != 1:
        raise ValueError("Expected one prepared query")
    ligand, _ = prepared[0]
    block = gemmi.cif.read_file(str(ligand)).sole_block()
    graph = heavy_graph(read_ccd_block(block, ligand.name)[0])
    names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
    elements = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
    return Problem(receptor, chain, ligand, graph, names, elements, center, size)


def problems(inputs, panels, limit):
    seen, rows = set(), []
    for panel in panels:
        root = inputs / panel
        spec = json.loads((root / "panel.json").read_text())
        hashes = spec["sha256"]
        if spec["panel"] != panel or sha(root / "roster.csv") != hashes["roster.csv"]:
            raise ValueError(f"Panel mismatch for {panel}")
        with (root / "roster.csv").open() as stream:
            roster = sorted(csv.DictReader(stream), key=lambda row: digest(panel + "/" + row["target"]))
        for i, row in enumerate(roster):
            key = row["target"]
            if (
                (panel, key) in seen
                or row["status"] != "included"
                or Path(key).name != key
                or key in (".", "..")
            ):
                raise ValueError("Invalid query identifier")
            seen.add((panel, key))
            rel = Path("inputs") / key
            for name in ("protein.pdb", "query.sdf", "box.json"):
                if sha(root / rel / name) != hashes[str(rel / name)]:
                    raise ValueError(f"Registered input mismatch {key}/{name}")
            if not limit or i < limit:
                rows.append((panel, key, root / rel))
    if set(panels) == set(PANELS) and len(seen) != 2772:
        raise ValueError("Expected the full 2,772 case registration")
    return sorted(rows, key=lambda r: digest("schedule/" + r[0] + "/" + r[1]))


def signature(problem, budget, seed, kind="ordinary"):
    if kind != "ordinary":
        budget = [kind, budget]
    return sha256(
        json.dumps(
            [
                sha(problem.receptor),
                sha(problem.ligand),
                problem.chain,
                problem.center,
                problem.size,
                budget,
                seed,
                sounder.schema(),
                sha(BINARY),
                sha(LIBRARY),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()


def alternate(problem, work, seed, kind):
    if kind not in ("kestrel", "shapes"):
        return problem, {}
    target = work / "kestrel.cif"
    info = kestrel.append(problem.ligand, target, seed=seed)
    return replace(problem, ligand=target), info


def search(problem, budget, seed, native, cache=None, kind="ordinary"):
    if cache is not None and cache.is_file():
        with np.load(cache) as z:
            if str(z["signature"]) != signature(problem, budget, seed, kind):
                raise ValueError("Saved archive differs from registered input")
            pool = {k[2:]: z[k] for k in z if k.startswith("p_")}
            if tuple(P.validate(pool)[4]) != problem.names:
                raise ValueError("Saved query has a different atom order")
            arch = (
                None
                if "matrix" not in z
                else sounder.Archive(
                    z["matrix"].astype(np.float32), z["atom"], z["adjustment"], z["ordinary"], z["anchors"]
                )
            )
        return pool, arch
    pool = predict(
        BINARY,
        problem.receptor,
        problem.ligand,
        problem.center,
        problem.size,
        chain=problem.chain or "",
        seed=seed,
        ranker=WEIGHTS / "pose-pool.fdpose",
        budget=budget,
        timeout=180,
        pocket_triplets=kind in ("contacts", "kestrel"),
        fragment_beam=kind in ("contacts", "kestrel"),
    )
    _, _, _, _, names, base, ranked = P.validate(pool)
    if tuple(names) != problem.names:
        raise ValueError("The search changed atom order")
    arch = None
    if min(len(base), len(ranked)) >= 24:
        arch = sounder.describe(
            problem.receptor,
            problem.ligand,
            pool,
            problem.elements,
            problem.center,
            problem.size,
            MODEL,
            native,
            chain=problem.chain,
        )
    if cache is not None:
        cache.parent.mkdir(exist_ok=True, parents=True)
        tmp = cache.with_suffix(f".{getpid()}.pending.npz")
        details = (
            {}
            if arch is None
            else dict(
                matrix=arch.matrix.astype(np.float16),
                atom=arch.atom,
                adjustment=arch.adjustment,
                ordinary=arch.ordinary,
                anchors=arch.anchors,
            )
        )
        np.savez_compressed(
            tmp,
            signature=signature(problem, budget, seed, kind),
            **{"p_" + k: v for k, v in pool.items()},
            **details,
        )
        tmp.replace(cache)
    return pool, arch


@lru_cache(maxsize=2)
def load_models(trees, graphs):
    return box.Confidence(
        tuple(sounder_tree.load(str(path), identity) for path, identity in trees),
        tuple(box.network(str(path), identity) for path, identity in graphs),
    )


def evaluate(
    problem,
    pool,
    archive,
    models,
    native,
    methods,
    fusion=None,
    coefficients=None,
    helm=(),
    tern=(),
    contact=(),
):
    rec, chain, lig, els = problem.receptor, problem.chain, problem.ligand, problem.elements
    if archive is None:
        fallback = accurate.predict(
            rec, lig, problem.graph, pool, MODEL, LIBRARY, chain=chain, modes=9, portable=True
        )
        return {name: fallback for name in methods}
    result = {}
    alternatives = set(methods) & PASSAGE.keys()
    if alternatives:
        adjusted = box.adjust(rec, lig, pool, archive, archive.ordinary, MODEL, LIBRARY, chain)
        source = None if fusion is None else fusion.source[adjusted.indices]
        prepared = passage.Passage(
            MODEL,
            rec,
            lig,
            problem.graph,
            chain,
            problem.center,
            native,
            archive,
            adjusted,
            models,
            tuple(coefficients),
            helm,
            contact,
            source,
        )
        for method in sorted(alternatives):
            result[method] = prepared.select(PASSAGE[method], 9, method)
        methods = set(methods) - alternatives
        if not methods:
            return result
    estimate = set(methods) & {"keep9", "keep", "tree", "graph", "blend9", "blend", "trust", "bayes"}
    tree = models.scores(archive) if models.forests and estimate else np.zeros(len(archive.matrix))
    if fusion is not None:
        tree = fusion.scores
    for expanded, width, keys in (
        (False, 9, ("release", "keep9")),
        (False, 24, ("wide", "keep", "wing", "flock", "argmax", "taper", "lanyard", "posterior", *MOVEMENT)),
        (True, 9, ("blend9",)),
        (True, 24, ("tree", "graph", "blend", "trust", "bayes")),
    ):
        requested = set(keys) & set(methods)
        if not requested:
            continue
        order = box.propose(native, pool, archive, tree) if expanded and fusion is None else archive.ordinary
        ranked = box.adjust(rec, lig, pool, archive, order[:width], MODEL, LIBRARY, chain)
        neural, selected = box.neural_votes(MODEL, rec, lig, problem.names, ranked, els, native, chain)
        graph, steering = [], None
        if requested - {"release", "wide", "tree", "argmax", "taper"}:
            voters = tuple(box.network(f, s) for f, s in tern)
            graph = box.graph_votes(
                models, rec, lig, problem.names, archive, ranked, native, chain, steers=voters
            )
            if voters:
                graph, steering = graph
        scores = tree[ranked.indices]
        calibration = movement = None
        if requested & MOVEMENT.keys():
            movement = shearwater.prepare(
                native, rec, lig, problem.graph, ranked.input_xyz, MODEL, chain, problem.center, helm
            )
        if requested & {"lanyard", "posterior", *MOVEMENT}:
            forest = [t.predict(archive.matrix[ranked.indices]) for t in models.forests]
            calibration = box.lanyard(neural, forest, graph, coefficients)
        for name in sorted(requested):
            if name in ("release", "wide"):
                best = selected
            elif name in ("argmax", "taper"):
                coefficient = -0.2 if name == "taper" else 0.0
                best = box.lanyard(neural, [], [], (1.0, coefficient)).argmax()
            elif name == "tree":
                best = scores.argmax()
            elif name == "graph":
                best = np.mean(graph, axis=0).argmax()
            else:
                if name in ("lanyard", "posterior", *MOVEMENT):
                    votes = calibration
                elif name in ("wing", "flock"):
                    votes = box.wing(neural, graph)
                else:
                    votes = box.combine(neural, scores, graph, influence=0.7 if name == "trust" else 0.5)
                if name in ("bayes", "flock", "posterior"):
                    distance = crosswind.distances(ranked.xyz, problem.graph)
                    source = None if fusion is None else fusion.source[ranked.indices]
                    votes = crosswind.agreement(distance, votes, source=source)
                best = votes.argmax()
            candidate = ranked
            if name in MOVEMENT:
                scale = sum(coefficients[:-1])
                candidate = shearwater.correct(
                    native, movement, ranked, calibration / scale, proposal=steering, **MOVEMENT[name]
                )
            result[name] = box.choose(candidate, int(best), 9, method=name)
    return result


def infer(row, *, args):
    panel, key, source = row
    dest = args.output / panel
    summary = dest / (key + ".json")
    start = monotonic()
    try:
        with TemporaryDirectory() as tmp, reuse_receptor():
            native = P.library(LIBRARY)
            prep = prepare(source, Path(tmp))
            prep, extra = alternate(prep, Path(tmp), args.seed, args.search)
            cache = args.cache / panel / (key + ".npz") if args.cache else None
            pool, archive = search(prep, args.budget, args.seed, native, cache, kind=args.search)
            models = load_models(args.trees, args.graphs)
            fusion = None
            if args.other_cache is not None and archive is not None:
                other, extra = alternate(prep, Path(tmp), args.other_seed, "kestrel")
                cache = args.other_cache / panel / (key + ".npz")
                alternate_pool = search(other, args.budget, args.other_seed, native, cache, "kestrel")
                if alternate_pool[1] is not None:
                    fusion = crosswind.unite(native, ((pool, archive), alternate_pool), models)
                    pool, archive = fusion.pool, fusion.archive
                    extra["sources"] = fusion.source[fusion.archive.ordinary].tolist()
            ranked = evaluate(
                prep,
                pool,
                archive,
                models,
                native,
                args.methods,
                fusion,
                args.coefficients,
                args.helm,
                args.tern,
                args.contact,
            )
            corrected, results = {}, {}
            for name in args.methods:
                result = ranked[name]
                path = dest / name / (key + ".sdf")
                # Repeated decisions share the exact physical correction.
                ids = tuple(map(int, result.indices[: args.modes]))
                key_pose = (ids, result.xyz[: args.modes].tobytes())
                if key_pose not in corrected:
                    cut = replace(
                        result,
                        indices=result.indices[: args.modes],
                        input_xyz=result.input_xyz[: args.modes],
                        xyz=result.xyz[: args.modes],
                        input_energy=result.input_energy[: args.modes],
                    )
                    final = fender.refine_result(prep.receptor, prep.graph, cut, prep.chain)
                    corrected[key_pose] = "".join(
                        Chem.MolToMolBlock(place(prep.graph, points)) + "$$$$\n" for points in final.xyz
                    )
                path.write_text(corrected[key_pose])
                results[name] = dict(sha256=sha(path), selected=ids)
        record = dict(
            panel=panel,
            case=key,
            candidates=len(pool["poses_A"]),
            fallback=archive is None,
            methods=results,
            extra=extra,
            seconds=monotonic() - start,
        )
    except Exception as exc:
        record = dict(panel=panel, case=key, error=repr(exc), seconds=monotonic() - start)
    summary.write_text(json.dumps(record, sort_keys=True))
    return record


def run(args):
    if args.other_cache is not None and (
        args.search != "ordinary"
        or args.cache == args.other_cache
        or set(args.methods)
        - {*PASSAGE, "blend", "bayes", "trust", "tree", "graph", "lanyard", "posterior", *MOVEMENT}
    ):
        raise ValueError("Use separate caches and joint scoring methods for paired searches")
    if args.contact and set(args.methods) - PASSAGE.keys():
        raise ValueError("Receptor-side votes require Passage")
    if any(PASSAGE[k].move for k in set(args.methods) & PASSAGE.keys()) and not args.helm:
        raise ValueError("Supply Helm weights for local corrections")
    if set(args.methods) & {"lanyard", "posterior", *MOVEMENT, *PASSAGE}:
        if not args.coefficients or len(args.coefficients) != 2 + len(args.graphs) + len(args.trees) + len(
            args.contact
        ):
            raise ValueError("Supply the fitted model weights in ensemble order")
        if sum(args.coefficients[:-1]) <= 0 or not np.isfinite(args.coefficients).all():
            raise ValueError("Calibration must use finite weights with positive overall influence")
    if any(MOVEMENT[k].get("learned") for k in set(args.methods) & MOVEMENT.keys()) and not args.helm:
        raise ValueError("Provide a trained Helm model for learned corrections")
    if any(MOVEMENT[k].get("steering") for k in set(args.methods) & MOVEMENT.keys()) and not args.tern:
        raise ValueError("Supply Tern weights for an atom-level recommendation")
    if not args.trees and set(args.methods) & {
        "keep9",
        "keep",
        "tree",
        "graph",
        "blend9",
        "blend",
        "trust",
        "bayes",
    }:
        raise ValueError("Learned shortlist experiments require a frozen forest")
    if not args.graphs and set(args.methods) & {"graph", "wing", "flock"}:
        raise ValueError("Missing graph checkpoint")
    rows = problems(args.inputs, args.panels, args.limit)
    args.trees = tuple((str(p), sha(p)) for p in args.trees)
    args.graphs = tuple((str(p), sha(p)) for p in args.graphs)
    args.helm = tuple((str(p), sha(p)) for p in args.helm)
    args.contact = tuple((str(p), sha(p)) for p in args.contact)
    args.tern = tuple((str(p), sha(p)) for p in args.tern)
    args.output.mkdir(parents=True, exist_ok=False)
    for panel in args.panels:
        for method in args.methods:
            (args.output / panel / method).mkdir(exist_ok=True, parents=True)
    config = dict(
        coefficients=args.coefficients,
        helm=[k[1] for k in args.helm],
        tern=[k[1] for k in args.tern],
        contact=[k[1] for k in args.contact],
        trees=[k[1] for k in args.trees],
        graphs=[k[1] for k in args.graphs],
        budget=args.budget,
        seed=args.seed,
        search=args.search,
        other_seed=args.other_seed if args.other_cache else None,
        methods=args.methods,
        modes=args.modes,
        rows=[[p, k] for p, k, _ in rows],
        panels={k: sha(args.inputs / k / "panel.json") for k in args.panels},
    )
    (args.output / "study.json").write_text(json.dumps(config, sort_keys=True))
    start = monotonic()
    errors = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(partial(infer, args=args), rows), 1):
            if "error" in result:
                print(result["panel"], result["case"], result["error"], flush=True)
                errors += 1
            if i < 4 or i % 200 == 0 or i == len(rows):
                print(i, "errors", errors, "elapsed", round(monotonic() - start, 1), flush=True)
            if i >= 10 and errors / i > 0.5:
                raise RuntimeError("Most initial searches failed")
    (args.output / "finished").write_text(str(len(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--other-cache", type=Path, help="Combine the primary and Kestrel searches")
    p.add_argument("--other-seed", type=int, default=918)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=("release", "wide"))
    p.add_argument("--coefficients", type=float, nargs="+")
    p.add_argument("--trees", type=Path, action="append", default=[])
    p.add_argument("--graphs", type=Path, action="append", default=[])
    p.add_argument("--helm", type=Path, action="append", default=[])
    p.add_argument("--contact", type=Path, action="append", default=[])
    p.add_argument("--tern", type=Path, action="append", default=[])
    p.add_argument("--search", choices=["ordinary", "kestrel", "shapes", "contacts"], default="ordinary")
    p.add_argument("--budget", choices=BUDGETS, default="full")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--limit", type=int)
    p.add_argument("--modes", type=int, choices=(1, 9), default=1)
    p.add_argument("--workers", type=int, default=4)
    run(p.parse_args())
