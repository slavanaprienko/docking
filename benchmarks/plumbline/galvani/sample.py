"""Generate a shared set of Plumbline nominations on the external corpus.

Only training lists contain pose labels. Validation predictions can be made
from the saved arrays and an independently generated ligand, before loading
any coordinates of the experimental complex.
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.cpu.frontier.generate_sieve import label_rmsd
from benchmarks.pareto.stage import sha
from benchmarks.plumbline.backstay import request, reference
from benchmarks.plumbline.generate import ROSTER, roster
from benchmarks.plumbline.waterline import SEARCH
from docking.plumbline.basins import Basins
from docking.plumbline.engine import BINARY
from docking.plumbline.laws import project
from docking.plumbline.rank import rule
from docking.refine._prepared import reuse_receptor

from .prepare import digest
from .fields import measurements, probe, GEOMETRY, ELECTRIC, names
from .native import models
from .reservoir import Reservoir

PARTS = (*ELECTRIC, "shift", *GEOMETRY)
LIMIT = 128


def design(case, pool, coefs, env, wall=None):
    """Freeze the 128 original nominees, their energy and their corrected positions."""
    xyz = pool["poses_A"]
    base = coefs["lugsail"]
    terms = case.features(pool, base)
    raw = base(terms)
    values = raw if wall is None else raw - wall
    ids = np.argsort(-values, kind="stable")[:LIMIT]
    before = xyz[ids]
    after = case.correct(
        xyz, np.sort(ids), coefs["astrolabe-force"], steps=2, flexible=True
    )[ids]
    cols = project(terms, base.family, base.use_box)
    if tuple(cols.names) != tuple(base.weights):
        raise ValueError("Unregistered order of contact terms")
    start = perf_counter()
    ligand = probe(case.graph)
    measured, availability = measurements(env, ligand, before)
    seconds = perf_counter() - start
    return dict(
        ids=ids,
        xyz=before,
        corrected=after,
        score=values[ids],
        base=cols.matrix[ids].astype(np.float32),
        supplied=np.array([availability[g] for g in PARTS], bool),
        field=np.column_stack([measured[g] for g in PARTS]),
        ligand_fallback=ligand.fallback,
        field_seconds=seconds,
    )


def example(row, *, corpus, storage, coefs, cache):
    t0 = perf_counter()
    pair = row["pair"]
    output = storage / row["split"] / (pair + ".npz")
    if output.exists():
        return dict(pair=pair, status="cached", sha=sha(output))
    try:
        donor = pair.split("__")[1]
        raw = corpus / donor / "receptor.cif"
        protein, env = cache.load(raw)
        with reuse_receptor():
            case, original = request(row, corpus, storage)
            if raw != case.receptor:
                raise ValueError("Wrong donor")
            pool = case.search(**SEARCH, force=coefs["force"])
            x = design(case, pool, coefs, env)
        info = dict(
            pair=pair,
            protein=protein,
            pool=digest(pool["poses_A"].tobytes()),
            candidates=len(pool["poses_A"]),
            status="ok",
            fallback=bool(x["ligand_fallback"]),
            field_seconds=x["field_seconds"],
            n=len(x["ids"]),
        )
        record = dict(
            pair=pair,
            split=row["split"],
            pool=info["pool"],
            protein=protein,
            ligand=sha(case.ligand),
            roster=ROSTER,
        )
        if row["split"] == "train":
            # An external training pose is first read here. Neither search nor
            # feature extraction has access to a label or a reference ligand.
            correct = reference(row, original, corpus)
            y = label_rmsd(x["corrected"], correct, original)
            target = (y <= 2.0).any() and (y > 2.0).any()
            record["labels"] = y
            info.update(eligible=bool(target), minimum=float(min(y)))
            m = len(y)
            bank = Basins(x.pop("xyz"), -np.arange(m), graph=case.graph, limit=m)
            x.pop("corrected")
            x["d2"] = bank.distance2.astype(np.float32)
        elif row["split"] != "valid":
            raise ValueError("Unknown training partition")
        temp = output.with_suffix(".tmp.npz")
        np.savez(temp, **record, **x)
        temp.replace(output)
        return dict(info, seconds=perf_counter() - t0, sha=sha(output))
    except (FileNotFoundError, KeyError):
        raise
    except Exception as error:
        if isinstance(error, ValueError) and str(error) in (
            "Unregistered order of contact terms",
            "Wrong donor",
            "Changed receptor field",
            "Invalid analytical field",
            "Unknown training partition",
        ):
            raise
        return dict(pair=pair, status="failed", message=repr(error)[:240])


def select(split, limit=None):
    if split not in ("train", "valid"):
        raise ValueError("Invalid training partition")
    rows = roster()
    f1, f2 = (
        {r["family"] for r in rows if r["split"] == s} for s in ("train", "valid")
    )
    if f1 & f2 or (len(f1), len(f2)) != (699, 181):
        raise ValueError("Family partition changed")
    return [r for r in rows if r["split"] == split][:limit]


def run(a):
    rows = select(a.split, a.limit)
    cache = Reservoir(a.fields)
    energy = models(a.weights)
    folder = a.output
    for name in ("ligands", a.split):
        (folder / name).mkdir(parents=True, exist_ok=True)

    def spec():
        return dict(
            roster=ROSTER,
            panel=a.split,
            n=len(rows),
            fields=cache.seal,
            weights={k: sha(a.weights / (k + ".json")) for k in energy},
            limit=LIMIT,
            **SEARCH,
            search=sha(BINARY),
            contact=list(energy["lugsail"].weights),
            analytical=list(names(PARTS)),
            width=rule("mode").width,
            code={
                k: sha(Path(__file__).with_name(k + ".py"))
                for k in ("sample", "fields", "reservoir")
            },
        )

    record = spec()
    name = folder / (a.split + ".json")
    if name.exists() and json.loads(name.read_bytes()) != record:
        raise ValueError("Refusing to mix different candidate sets")
    name.write_text(json.dumps(record, sort_keys=True) + "\n")
    RDLogger.DisableLog("rdApp.*")
    op = partial(example, corpus=a.corpus, storage=folder, coefs=energy, cache=cache)
    counters = Counter()
    start = perf_counter()
    path = folder / (a.split + ".jsonl")
    # A single parameter set is common to every job. Pass it through the
    # initializer, not with every small work item in the multiprocessing queue.
    with (
        path.open("a") as log,
        ProcessPoolExecutor(a.workers, initializer=initialize, initargs=(op,)) as pool,
    ):
        todo = {pool.submit(worker, row): row["pair"] for row in rows}
        for i, f in enumerate(as_completed(todo), 1):
            try:
                item = f.result()
                if item["pair"] != todo[f]:
                    raise ValueError("Wrong candidate assignment")
                counters[item["status"]] += 1
                if item["status"] == "failed":
                    print("failure", item, flush=True)
                if item.get("eligible"):
                    counters["eligible"] += 1
                if i >= 16 and counters["failed"] > max(5, i * 0.02):
                    raise ValueError("Unexpected number of sampling failures")
            except Exception:
                for task in todo:
                    task.cancel()
                raise
            log.write(json.dumps(item, allow_nan=False, sort_keys=True) + "\n")
            if i <= 3 or i % 200 == 0 or i == len(rows):
                log.flush()
                print(
                    a.split,
                    i,
                    len(rows),
                    dict(counters),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
    if record != spec():
        raise ValueError("Measurements changed during generation")
    (folder / (a.split + ".seal")).write_text(sha(path) + "\n" + sha(name) + "\n")


def initialize(op):
    global _sample
    _sample = op


def worker(row):
    return _sample(row)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("corpus", "fields", "weights", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("split", choices=("train", "valid"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
