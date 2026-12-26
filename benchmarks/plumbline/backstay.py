"""Train Backstay on the same two box-only searches used for inference.

Cache the initial and corrected contact measurements for each training
candidate. Choose them with one prior, then refit the whole score. Regenerate
the full search on validation rows to measure shortlist changes as well.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.box.generate import target, train_box
from benchmarks.cpu.frontier.generate_sieve import independent_ligand, label_rmsd
from docking.plumbline import capstan, clasp, seiche
from docking.plumbline.backstay import path
from docking.plumbline.basins import Basins
from docking.plumbline.basis import Terms
from docking.plumbline.engine import Input, BINARY
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import RULES, expanded, parameter_count
from .extend import read_graph
from .generate import ROSTER, roster
from .regatta import optimize
from .validate import metric

LIMIT = 128
SEARCH = dict(sampling="mixed", spacing=0.60, budget="half", seed=17)


def signature(file):
    return sha256(file.read_bytes()).hexdigest()


def settings(model, force, *, articulated=False):
    recipe = dict(
        roster=ROSTER,
        mechanics=Terms(capstan.NAMES, np.empty(0)).signature,
        search=SEARCH,
        force=signature(force),
        model=signature(model),
        limit=LIMIT,
        steps=2,
        flexible=True,
        binary=signature(BINARY),
    )
    if articulated:
        recipe["vang"] = Terms(capstan.VANG, np.empty(0)).signature
    return recipe


def request(row, corpus, root):
    pair = row["pair"]
    query, donor = pair.split("__")
    original = read_graph(corpus / query / "ligand.cif")
    ligand = independent_ligand(original, root / "ligands", query)
    case = Input(
        corpus / donor / "receptor.cif",
        None,
        ligand,
        read_graph(ligand),
        *train_box(corpus, donor, pair, row["redock"]),
    )
    return case, original


def reference(row, original, corpus):
    query, donor = row["pair"].split("__")
    elements = np.array([a.GetAtomicNum() for a in original.GetAtoms()])
    return target(corpus, query, donor, original, elements)


def nominate(row, *, corpus, root, energy, force, articulated=False, retain_xyz=False):
    if row["split"] != "train":
        raise ValueError("Validation pairs cannot enter the fit")
    key = row["pair"]
    dest = root / "candidates" / (key + ".npz")
    if dest.exists():
        if retain_xyz:
            with np.load(dest) as data:
                if "xyz" not in data:
                    raise ValueError("Archived candidates do not contain coordinates")
        return key, "cached"
    try:
        case, original = request(row, corpus, root)
        pool = case.search(**SEARCH)
        state = path(case, pool, energy, force, limit=LIMIT)
        m = len(state.ids)
        bank = Basins(state.original, -np.arange(m), graph=case.graph, limit=m)
        constraints = capstan.measure(case, state.corrected, articulated=articulated)
        # The first access to the aligned training label occurs after all
        # search, ranking, contact updates and force corrections.
        ref = reference(row, original, corpus)
        dist = label_rmsd(
            np.concatenate([state.original, state.corrected]), ref, original
        )
        temporary = dest.with_suffix(".partial.npz")
        np.savez(
            temporary,
            pair=key,
            signature=state.start.signature,
            indices=state.ids,
            start=state.start.matrix,
            finish=state.finish.matrix,
            constraints=constraints,
            distances=bank.distance2.astype(np.float32),
            labels=dist.reshape(2, m),
            **({"xyz": state.original} if retain_xyz else {}),
        )
        spec = root / "terms.json"
        if not spec.exists():
            tmp = dest.with_suffix(".schema")
            tmp.write_text(
                json.dumps(
                    dict(names=state.start.names, signature=state.start.signature)
                )
                + "\n"
            )
            tmp.replace(spec)
        temporary.replace(dest)
        return (
            key,
            "ok",
            len(pool["poses_A"]),
            m,
            float(dist[:m].min()),
            float(dist[m:].min()),
        )
    except Exception as e:
        return key, "error", repr(e)


def prepare(args):
    root = args.root
    (root / "candidates").mkdir(parents=True, exist_ok=True)
    (root / "ligands").mkdir(exist_ok=True)
    energy = Score.load(args.model)
    force = Leeway.load(args.force)
    params = parameter_count(energy, force=force, drift=True, basin="mode")
    if params + 1 >= 1000:
        raise ValueError("No room to blend contacts")
    config = settings(args.model, args.force, articulated=args.vang)
    info = root / "setup.json"
    if info.exists():
        if json.loads(info.read_bytes()) != config:
            raise ValueError("Do not mix searches, force fields or nomination models")
    else:
        if any((root / "candidates").iterdir()):
            raise ValueError("Candidate files predate search configuration")
        info.write_text(json.dumps(config, indent=2) + "\n")
    rows = [r for r in roster()[: args.limit] if r["split"] == "train"]
    work = partial(
        nominate,
        corpus=args.corpus,
        root=root,
        energy=energy,
        force=force,
        articulated=args.vang,
        retain_xyz=args.retain_xyz,
    )
    start = perf_counter()
    counts = Counter()
    with (
        ProcessPoolExecutor(args.workers) as workers,
        (root / "prepare.jsonl").open("a") as f,
    ):
        for i, record in enumerate(workers.map(work, rows, chunksize=1), 1):
            if record[0] != rows[i - 1]["pair"]:
                raise ValueError("Candidate assignment changed")
            counts[record[1]] += 1
            f.write(json.dumps(record) + "\n")
            if record[1] == "error":
                print(record, flush=True)
            if i <= 3 or i % 100 == 0 or i == len(rows):
                f.flush()
                print(
                    "Nominated",
                    i,
                    len(rows),
                    dict(counts),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
            if i >= 8 and counts["error"] > max(3, i * 0.05):
                raise RuntimeError("Too many missing training examples")


def sample(
    row,
    *,
    root,
    spec,
    rule,
    fraction,
    mechanics=False,
    articulated=False,
    no_wake=False,
    response=None,
    clasp_corpus=None,
    latch=False,
):
    if row["split"] != "train":
        raise ValueError("Nontraining row")
    key = row["pair"]
    source = root / "candidates" / (key + ".npz")
    if not source.exists():
        return None
    with np.load(source) as z:
        if str(z["pair"]) != key or str(z["signature"]) != spec["signature"]:
            raise ValueError("A different example or column order was cached")
        y = z["labels"][1]
        if len(y) < 2 or np.ptp(y) < 0.25 or y.min() > 4:
            return None
        d2 = z["distances"].astype(float)
        kernel = np.exp(-0.5 * d2 / rule.width**2)
        start, finish = z["start"], z["finish"]
        matrix = (1 - fraction) * start + fraction * finish
        if (response or clasp_corpus) and (not mechanics or not no_wake or articulated):
            raise ValueError("Expected a mechanical control without Wake")
        if mechanics:
            field = z["constraints"]
            if not articulated:
                field = field[:, : len(capstan.NAMES)]
            terms = capstan.attach(
                Terms(tuple(spec["names"]), matrix),
                field,
                articulated=articulated,
                no_wake=no_wake,
            )
            if clasp_corpus:
                if "xyz" not in z or response:
                    raise ValueError(
                        "Clasp needs retained coordinates and no surface response"
                    )
                case, _ = request(row, clasp_corpus, root)
                terms = clasp.attach(
                    terms, clasp.measure(case, z["xyz"], latch=latch), latch=latch
                )
            if response:
                columns = seiche.measure(response, spec["names"], start, finish, kernel)
                terms = seiche.append(terms, response, columns)
            matrix = terms.matrix
    if (
        not np.isfinite(matrix).all()
        or not np.isfinite(y).all()
        or not np.isfinite(d2).all()
    ):
        raise ValueError("Non-finite training values")
    repeated = np.exp(-0.5 * d2 / rule.duplicate**2).sum(0) ** rule.attenuation
    return row, matrix, y, kernel.astype(np.float32), repeated


def fit(args):
    initial, force = Score.load(args.model), Leeway.load(args.force)
    if args.latch and not args.clasp_corpus:
        raise ValueError("Latch needs the original coordinates and receptor")
    if (args.vang or args.no_wake) and not args.mechanics:
        raise ValueError("Vang and its control require a mechanical score")
    if args.response and (not args.no_wake or args.vang):
        raise ValueError("A surface response uses --mechanics --no-wake without Vang")
    if args.clasp_corpus and (not args.no_wake or args.vang or args.response):
        raise ValueError(
            "Clasp uses --mechanics --no-wake without Vang or a surface response"
        )
    config = json.loads((args.root / "setup.json").read_bytes())
    recipe = settings(args.model, args.force, articulated="vang" in config)
    if config != recipe or (args.vang and "vang" not in recipe):
        raise ValueError("Cached nominations use different settings")
    spec = json.loads((args.root / "terms.json").read_bytes())
    names = tuple(spec["names"])
    if Terms(names, np.empty(0)).signature != spec["signature"]:
        raise ValueError("Bad term list")
    if set(names) != set(initial.weights):
        raise ValueError("Nomination features differ from the initial score")
    additions = [
        k
        for k in ("wake", "caravel", "nacre", "cove", "littoral")
        if any(name.startswith(k + ".") for name in names)
    ]
    if args.mechanics:
        kept, extra = capstan.layout(names, articulated=args.vang, no_wake=args.no_wake)
        names = kept + extra + seiche.names(args.response)
        if args.clasp_corpus:
            names += clasp.LATCH if args.latch else clasp.NAMES
        initial = capstan.prior(
            initial,
            articulated=args.vang,
            no_wake=args.no_wake,
            response=args.response,
            competition=bool(args.clasp_corpus),
            latch=args.latch,
        )
    rule = RULES[args.basin]
    total = parameter_count(initial, force=force, basin=args.basin, drift=True) + 1
    rows = [r for r in roster()[: args.limit] if r["split"] == "train"]
    absent = sum(
        not (args.root / "candidates" / (r["pair"] + ".npz")).is_file() for r in rows
    )
    if absent > len(rows) * 0.05:
        raise ValueError("Training cohort incomplete")
    job = partial(
        sample,
        root=args.root,
        spec=spec,
        rule=rule,
        fraction=args.fraction,
        mechanics=args.mechanics,
        articulated=args.vang,
        no_wake=args.no_wake,
        response=args.response,
        clasp_corpus=args.clasp_corpus,
        latch=args.latch,
    )
    if args.vang or args.no_wake:
        additions = [k for k in additions if k != "wake"]
    args.add = additions + (["capstan"] if args.mechanics else [])
    if args.vang:
        args.add.append("vang")
    if args.response:
        args.add.append(args.response)
    if args.clasp_corpus:
        args.add.append("latch" if args.latch else "clasp")
    optimize(
        args,
        initial,
        total,
        rule,
        rows,
        job,
        names,
        fraction=args.fraction,
        sampling=SEARCH,
        missing=absent,
        mechanics=args.mechanics,
        drift=True,
    )


def check(row, *, corpus, root, models, force):
    if row["split"] != "valid":
        raise ValueError("Validation only")
    try:
        case, original = request(row, corpus, root)
        pool = case.search(**SEARCH)
        initial = next(iter(models.values()))
        terms = expanded(case.features(pool, initial), initial, case.graph, pool)
        predictions = {}
        ids_by_model = {}
        for key, energy in models.items():
            scores = capstan.select(terms, energy)
            state = path(
                case, pool, energy, force, limit=LIMIT, terms=terms, scores=scores
            )
            ids_by_model[key] = state.ids
            for label, fraction in (("start", 0.0), ("average", 0.5), ("finish", 1.0)):
                for basin in ("mode", "medoid"):
                    xyz, ids, _, _ = state.choose(
                        case.graph, energy, fraction=fraction, basin=basin, drift=True
                    )
                    predictions[f"{key}/{label}/{basin}"] = xyz[ids[0]]
        ref = reference(row, original, corpus)
        rmsd = label_rmsd(np.stack(list(predictions.values())), ref, original)
        distances = label_rmsd(pool["poses_A"], ref, original)
        out = dict(zip(predictions, rmsd.tolist(), strict=True))
        out["pool"] = float(distances.min())
        for key, ids in ids_by_model.items():
            out[key + "/available"] = float(distances[ids].min())
            out[key + "/raw"] = float(distances[ids[0]])
        return row, out, None
    except Exception as e:
        return row, None, repr(e)


def validate(args):
    (args.root / "ligands").mkdir(parents=True, exist_ok=True)
    models = {file.parent.name: Score.load(file) for file in args.models}
    if not models or len(models) != len(args.models):
        raise ValueError("Use different folders for the models")
    force = Leeway.load(args.force)
    rows = [r for r in roster()[args.offset :] if r["split"] == "valid"][: args.count]
    if len(rows) != args.count:
        raise ValueError("Wrong validation count")
    work = partial(
        check, corpus=args.corpus, root=args.root, models=models, force=force
    )
    start = perf_counter()
    records = []
    with (
        ProcessPoolExecutor(args.workers) as pool,
        args.out.with_suffix(".jsonl").open("x") as f,
    ):
        for i, (row, result, error) in enumerate(pool.map(work, rows, chunksize=1), 1):
            records.append((row, result))
            f.write(json.dumps([row, result, error]) + "\n")
            if error:
                print(row["pair"], error, flush=True)
            if i <= 4 or i % 50 == 0 or i == len(rows):
                f.flush()
                print(i, round(perf_counter() - start, 1), flush=True)
            if i == 8 and not any(r for _, r in records):
                raise ValueError("All initial predictions failed")
    methods = tuple(next(result for _, result in records if result))
    table = metric(records, methods)
    report = dict(
        geometry=table,
        rows=records,
        search=SEARCH,
        offset=args.offset,
        models={p.parent.name: signature(p) for p in args.models},
        force=signature(args.force),
    )
    args.out.write_text(json.dumps(report, allow_nan=False) + "\n")
    for key in methods:
        print(
            key,
            table["all"]["scores"][key]["correct"],
            table["all"]["scores"][key]["per_protein"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name, fn in (("prepare", prepare), ("fit", fit), ("validate", validate)):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        q.add_argument("root", type=Path)
        q.add_argument("force", type=Path)
        q.add_argument("--workers", type=int, default=1)
        if name in ("prepare", "fit"):
            q.add_argument("model", type=Path)
            q.add_argument("--vang", action="store_true")
            q.add_argument("--limit", type=int, default=10000)
        if name in ("prepare", "validate"):
            q.add_argument("corpus", type=Path)
        if name == "prepare":
            q.add_argument("--retain-xyz", action="store_true")
        if name in ("fit", "validate"):
            q.add_argument("out", type=Path)
        if name == "fit":
            q.add_argument(
                "--latch",
                action="store_true",
                help="Fit equal-size independent capacities for the two polar sites",
            )
            q.add_argument("--basin", choices=tuple(RULES), default="mode")
            q.add_argument(
                "--fraction", type=float, choices=(0.0, 0.5, 1.0), default=0.5
            )
            objectives = q.add_mutually_exclusive_group()
            objectives.add_argument("--pennant", action="store_true")
            objectives.add_argument(
                "--vernier",
                action="store_true",
                help="Fit the margin at 1, 1.5 and 2 Å on the Pennant training lists",
            )
            q.add_argument("--mechanics", action="store_true")
            q.add_argument("--no-wake", action="store_true")
            q.add_argument("--response", choices=seiche.KINDS)
            q.add_argument(
                "--clasp-corpus",
                type=Path,
                help="Use retained query coordinates with this external corpus",
            )
            q.add_argument("--ridge", type=float, default=0.075)
            q.add_argument("--marginal", type=float, default=0.70)
            q.add_argument("--steps", type=int, default=100)
            q.add_argument("--threads", type=int, default=1)
        if name == "validate":
            q.add_argument("models", type=Path, nargs="+")
            q.add_argument("--offset", type=int, default=10000)
            q.add_argument("--count", type=int, default=1600)
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    args.fn(args)
