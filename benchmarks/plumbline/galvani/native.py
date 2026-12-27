"""Measure protein preparation with the frozen Plumbline engines.

For each treatment, replay the unchanged control search first, including the
old search energy. Then regenerate the search using the prepared receptor.
Nothing here imports the evaluator or looks up experimental ligand poses.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.box.arena import problems
from benchmarks.pareto.stage import PANELS, sha
from benchmarks.plumbline.waterline import SEARCH, moves
from docking.plumbline.bollard import BOX_POLICY
from docking.plumbline.engine import Input, BINARY, feature_groups
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import expanded
from docking.refine._prepared import reuse_receptor

from .prepare import digest

ENGINES = ("lanyard", "lugwall", "meridian")
WEIGHTS = ("force", "astrolabe-force", "lugsail", "lanyard")


def models(root):
    weights = {
        k: (Leeway if k.endswith("force") else Score).load(root / (k + ".json"))
        for k in WEIGHTS
    }
    if feature_groups(weights["lugsail"]) != feature_groups(weights["lanyard"]):
        raise ValueError("Cannot share contact measurements")
    return weights


def load_record(root, manifest, source):
    raw = sha(source)
    folder = root / raw
    path = folder / "descriptor.json"
    if sha(path) != manifest["records"][raw]:
        raise ValueError("Prepared receptor changed")
    desc = json.loads(path.read_bytes())
    if desc["source"] != raw or tuple(sorted(desc["methods"])) != tuple(
        sorted(manifest["names"])
    ):
        raise ValueError("Invalid preparation record")
    return desc, folder


def stage(case, pool, weight, emit, *, fixed=False):
    terms = case.features(pool, weight["lugsail"])
    xyz = pool["poses_A"]
    wall = case.obstacles.penalty(case.graph, xyz)
    compact = weight["lugsail"](terms) - wall
    if not fixed:
        large = weight["lanyard"]
        detailed = large(expanded(terms, large, case.graph, pool)) - wall
        idx, _, point = moves(case, xyz, detailed, weight["force"])
        emit("lanyard", idx, point)
        idx, _, point = moves(case, xyz, compact, weight["force"])
        emit("lugwall", idx, point)
    idx, _, point = moves(case, xyz, compact, weight["astrolabe-force"])
    emit("fixed" if fixed else "meridian", idx, point)
    return np.argsort(-compact, kind="stable")[:128]


def method_names(treatments):
    return [
        mode + "-" + model
        for mode in ("native", *treatments)
        for model in (*ENGINES, *(() if mode == "native" else ("fixed",)))
    ]


def save(case, folder, key, name, idx, point):
    dest = folder / name / (key + ".sdf")
    strain = case.write(dest, point[None], [0], guard=True, strain_guard=True)
    return dict(selected=[int(idx)], sha256=sha(dest), strain=bool(strain))


def trial(row, *, args, manifest, weight):
    panel, key, source = row
    out = args.output / panel
    receipt = out / (key + ".json")
    if receipt.exists():
        r = json.loads(receipt.read_bytes())
        if set(r["methods"]) != set(method_names(manifest["names"])):
            raise ValueError("Invalid partial result")
        for name, data in r["methods"].items():
            if sha(out / name / (key + ".sdf")) != data["sha256"]:
                raise ValueError("Corrupt partial result")
        return 0
    receptor = source / "protein.pdb"
    desc, folder = load_record(args.preparations, manifest, receptor)
    metrics = dict(
        panel=panel,
        case=key,
        source=desc["source"],
        protein=desc["protein"],
        methods={},
        treatments={},
    )
    start = perf_counter()
    with TemporaryDirectory() as work, reuse_receptor():
        center, size = json.loads((source / "box.json").read_bytes())
        bare = Input.prepare(
            receptor, source / "query.sdf", center, size, Path(work), cofactors=True
        )
        initial = None
        for mode in ("native", *manifest["names"]):
            stream = {}
            trial_start = perf_counter()
            if mode == "native":
                case = bare
            else:
                info = desc["methods"][mode]
                if info.get("fallback") or info.get("unchanged"):
                    for model in (*ENGINES, "fixed"):
                        ref = "native-" + ("meridian" if model == "fixed" else model)
                        name = mode + "-" + model
                        copyfile(
                            out / ref / (key + ".sdf"), out / name / (key + ".sdf")
                        )
                        metrics["methods"][name] = metrics["methods"][ref]
                    metrics["treatments"][mode] = (
                        dict(unchanged=True)
                        if info.get("unchanged")
                        else dict(fallback=info["fallback"])
                    )
                    continue
                prepared = folder / (mode + ".cif")
                if sha(prepared) != info["sha256"]:
                    raise ValueError("Corrupt prepared receptor")
                case = replace(bare, receptor=prepared)

            def emit(model, idx, point):
                name = mode + "-" + model
                if name in metrics["methods"]:
                    raise ValueError("Repeated prediction")
                metrics["methods"][name] = save(case, out, key, name, idx, point)

            if initial is not None:
                stage(case, initial, weight, emit, fixed=True)
                stream["fixed_seconds"] = perf_counter() - trial_start
            search_start = perf_counter()
            pool = case.search(**SEARCH, force=weight["force"])
            xyz = pool["poses_A"]
            stream.update(
                search_seconds=perf_counter() - search_start,
                candidates=len(xyz),
                pool=digest(xyz.tobytes()),
                energy=digest(pool["native_energy"].tobytes()),
            )
            rank_start = perf_counter()
            ids = stage(case, pool, weight, emit)
            stream.update(
                rank_seconds=perf_counter() - rank_start, first128=digest(ids.tobytes())
            )
            if digest(xyz.tobytes()) != stream["pool"]:
                raise ValueError("Candidate mutation")
            if args.archive:
                path = args.archive / panel / mode / (key + ".npz")
                np.savez(path, xyz=xyz.astype(np.float32), ids=ids.astype(np.int32))
                stream["archive"] = sha(path)
            metrics["treatments"][mode] = stream
            if mode == "native":
                initial = pool
        if metrics["treatments"]["native"]["pool"] != digest(
            initial["poses_A"].tobytes()
        ):
            raise ValueError("Control search mutated")
    if set(metrics["methods"]) != set(method_names(manifest["names"])):
        raise ValueError("Missing prediction")
    metrics["seconds"] = perf_counter() - start
    tmp = receipt.with_suffix(".partial")
    tmp.write_text(json.dumps(metrics, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(receipt)
    return metrics["seconds"]


def run(args):
    rows = problems(args.inputs, PANELS, args.limit)
    source = args.preparations / "manifest.json"
    manifest = json.loads(source.read_bytes())
    names = manifest["names"]
    if (
        not names
        or len(names) != len(set(names))
        or any(not n.isalnum() or n == "native" for n in names)
    ):
        raise ValueError("Invalid preparation names")
    methods = method_names(names)

    def spec():
        return dict(
            panels={p: sha(args.inputs / p / "panel.json") for p in PANELS},
            rows=[[p, k] for p, k, _ in rows],
            methods=methods,
            modes=1,
            **SEARCH,
            search=sha(BINARY),
            preparation=sha(source),
            box_policy=BOX_POLICY,
            weights={k: sha(args.weights / (k + ".json")) for k in WEIGHTS},
            recipe=sha(Path(__file__)),
            archive=bool(args.archive),
        )

    study = spec()
    root = args.output
    root.mkdir(parents=True, exist_ok=args.resume)
    check = root / "study.json"
    if args.resume:
        if json.loads(check.read_bytes()) != study or (root / "finished").exists():
            raise ValueError("Different recipe or finished panel")
    else:
        check.write_text(json.dumps(study, sort_keys=True) + "\n")
    for panel in PANELS:
        if args.archive:
            for mode in ("native", *names):
                (args.archive / panel / mode).mkdir(parents=True, exist_ok=args.resume)
        for name in methods:
            (root / panel / name).mkdir(parents=True, exist_ok=args.resume)
    RDLogger.DisableLog("rdApp.*")
    job = partial(trial, args=args, manifest=manifest, weight=models(args.weights))
    # Put the largest searches first to reduce the final idle tail.
    order = sorted(rows, key=lambda row: -(row[2] / "query.sdf").stat().st_size)
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        from concurrent.futures import as_completed

        todo = {pool.submit(job, row): row[:2] for row in order}
        for i, f in enumerate(as_completed(todo), 1):
            try:
                seconds = f.result()
            except Exception:
                print("Failed", todo[f], flush=True)
                for task in todo:
                    task.cancel()
                raise
            if i <= 4 or i % 40 == 0 or i == len(rows):
                print(
                    "completed",
                    i,
                    len(rows),
                    round(perf_counter() - start, 1),
                    round(seconds, 1),
                    flush=True,
                )
    if rows != problems(args.inputs, PANELS, args.limit) or study != spec():
        raise ValueError("Study inputs changed during prediction")
    (root / "finished").write_text(str(len(rows)) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("inputs", "preparations", "weights", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
