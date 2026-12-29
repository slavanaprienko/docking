"""Re-solve the 999 shared coefficients from the Headwaters training handoff.

Package the inputs of the three original fits without any deployed weights.
Keep one excluded selector list per case. Do the actual fit on a CPU worker
only after the full standalone replay. Compare digests on the data host.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing
from pathlib import Path

import numpy as np
from docking.tributary import chemistry
from docking.saros import require
from research.tributary import eddy, labels
from research.tributary.kit import Training, digest, sha, load, write
from research.tributary.sample import packet
from research.rapids import current, loom
from research.keystone import choose, truss
from . import capsule


def stage(kit, work, control, folder):
    from research.keystone import braid, freeze_fit
    from . import equinox

    with Training(kit) as t:
        t.data.verify()
        ref, _, raw, tags, sources = equinox.setup(t, work)
        archived = load(work / "equinox.json")
        require(
            sources == archived["evidence"]
            and archived["data"] == t.provenance()
            and len(archived["error"]) == 5
            and max(archived["error"].values()) < 1e-5,
            "Fold scores do not agree",
        )
        b, _ = braid.assemble(t, control)
        terms = freeze_fit.optic.vocabulary(b.names)[freeze_fit.SPEC.block]
        require(
            b.reference["poses"] == freeze_fit.INPUTS["tandem/manifest.json"]
            and b.reference["distances"]
            == freeze_fit.INPUTS["tandem/channel/manifest.json"]
            and np.array_equal(b.case[b.held], np.arange(len(t.ids)))
            and np.all(b.inspect[b.held])
            and len(ref["terms"]) == 609
            and len(terms) == 83,
            "Changed out-of-fold lists",
        )
        folder.mkdir(exist_ok=False)
        seq = b.held
        ids, start, size, _, _ = choose.packed(b, seq, freeze_fit.SPEC.limit)
        np.savez(
            folder / "choices.npz",
            x=b.x[ids],
            labels=b.labels[ids],
            start=start,
            size=size,
            fold=b.fold[seq],
        )
        rows = []
        for i, (r, q) in enumerate(zip(raw, tags, strict=True)):
            sample = capsule.get(work / "orrery", r)
            target = capsule.get(work / "quadrant", q)
            a, n = map(int, sample["counts"][:2])
            part = slice(a, a + n)
            require(
                i == r["index"] == q["index"]
                and r["sha256"] == q["case"]
                and n == len(target["y"])
                and a > 0
                and n > 0,
                "Misaligned first or second search",
            )
            x = truss.project(sample["x"][:, part].T.copy())
            rows.append(
                capsule.put(
                    folder,
                    i,
                    x=x.T.copy(),
                    y=target["y"],
                    d=target["d"][part],
                    first=sample["xyz"][:a],
                )
            )
            if (i + 1) % 500 == 0:
                print(i + 1, len(raw), flush=True)
        record = dict(
            training=t.provenance(),
            fields=ref["terms"],
            terms=list(terms),
            settings=asdict(freeze_fit.SPEC),
            names=b.names,
            sources=sources,
            table=b.reference,
            rows=rows,
            choices=sha(folder / "choices.npz"),
            method=sha(__file__),
        )
        write(folder / "manifest.json", record)
        print("Prepared shared-stage training examples", len(rows), digest(record))


def motion_chunk(item):
    kit, folder, rows = item
    t = packet(kit)
    total = None
    for row in rows:
        key = t.ids[row["index"]]
        xyz = capsule.get(folder, row)["first"]
        system = chemistry.prepare(*t.inputs(key))
        target = np.asarray(t.targets.example(t.data, key).coordinates)
        mol, _ = t.targets.molecule(t.data.read(key, "query.sdf"))
        d = labels.distances(mol, xyz, target)
        result = eddy.statistics(system, xyz, target, d)
        if result is None:
            continue
        weight = np.sqrt(t.data.rows[key]["weight"])
        if total is None:
            total = [np.zeros_like(result[0]), np.zeros_like(result[1]), 0]
        total[0] += result[0] * weight
        total[1] += result[1] * weight
        total[2] += 1
    return total


def motion(kit, folder, rows, workers):
    chunks = [(kit, folder, rows[i : i + 96]) for i in range(0, len(rows), 96)]
    total = [np.zeros((306, 306)), np.zeros(306), 0]
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for block in pool.map(motion_chunk, chunks):
            if block is not None:
                for j, v in enumerate(block):
                    total[j] += v
    return eddy.fit(total, 0.02), total[-1]


def energy(t, folder, rows):
    by_id = dict(zip(t.ids, rows, strict=True))

    def load_one(key):
        data = capsule.get(folder, by_id[key])
        design = data["x"].T.copy()
        case = loom.Alternative(
            design, data["y"], t.data.rows[key]["weight"], data["d"], None
        )
        return current.preference(case, design, data["d"])

    g, b = current.fold_equations(t, load_one, 609, final=True)[0]
    return truss.fit_score(g, b[:, 1])


def selector(t, folder, record):
    from research.keystone.vault import Tables

    spec = choose.Trial(**record["settings"])
    require(spec == choose.Trial("mixed", "duel", 0.10, 5), "Unexpected selector")
    weights = np.array([t.data.rows[key]["weight"] for key in t.ids])
    membership = {key: k for k, (_, ids) in enumerate(t.folds, 1) for key in ids}
    ids = np.arange(len(t.ids))
    with np.load(folder / "choices.npz", allow_pickle=False) as z:
        size, start = z["size"], z["start"]
        require(
            np.array_equal(z["fold"], [membership[key] for key in t.ids])
            and len(start) == len(size) == len(t.ids)
            and np.all((size >= 1) & (size <= spec.limit))
            and np.array_equal(start, np.cumsum(np.r_[0, size[:-1]]))
            and len(z["x"]) == len(z["labels"]) == size.sum(),
            "Mismatched exclusion or missing choices",
        )
        table = Tables(
            names=record["names"],
            x=z["x"],
            labels=z["labels"],
            fold=z["fold"],
            case=ids,
            start=start,
            size=size,
            inspect=np.ones(len(ids), bool),
            held=ids,
            weight=weights,
            joint=np.array([], bool),
            strict=np.array([], bool),
            task=np.array([t.data.rows[key]["task"] for key in t.ids]),
            group=np.array([t.data.rows[key]["group"] for key in t.ids]),
            reference=record["table"],
        )
    return choose.fit(table, ids, spec, record["terms"])


def refit(kit, folder, replay, output, workers):
    with Training(kit) as t:
        t.data.verify()
        proof = load(replay / "verified.json")
        record = load(folder / "manifest.json")
        rows = record["rows"]
        require(
            workers >= 1
            and not output.exists()
            and record["training"] == t.provenance()
            and record["method"] == sha(__file__)
            and record["choices"] == sha(folder / "choices.npz")
            and [r["index"] for r in rows] == list(range(len(t.ids)))
            and (proof["replayed"], proof["cases"], proof["comparisons"])
            == (4719, 4469, 250)
            and not proof["smoke"]
            and proof["outputs"] == sha(replay / "progress.jsonl"),
            "Missing training inputs or replay",
        )
        head = selector(t, folder, record)
        print("Fitted orientation decision", len(head), flush=True)
        score = energy(t, folder, rows)
        print("Fitted energy", len(score), flush=True)
        force, total = motion(kit, folder, rows, workers)
        print("Fitted local correction", len(force), total, flush=True)
        model = dict(
            energy=dict(zip(record["fields"], score.tolist(), strict=True)),
            force=force.tolist(),
            selector=dict(
                zip(["switch", *record["terms"]], head.tolist(), strict=True)
            ),
        )
        require(
            [len(model[k]) for k in ("energy", "force", "selector")] == [609, 306, 84],
            "Different model size",
        )
        output.mkdir(exist_ok=False)
        write(output / "base.json", model)
        result = dict(
            training=t.provenance(),
            candidate=digest(model),
            replay=digest(proof),
            sha256=sha(output / "base.json"),
            table=digest(record),
            source=sha(__file__),
            force_examples=total,
            selector_lists=len(rows),
            settings=record["settings"],
            code={
                m.__name__: sha(m.__file__)
                for m in (capsule, eddy, labels, truss, choose, current, loom)
            },
        )
        write(output / "shared.json", result)
        print("Refitted", result["sha256"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    cli = p.add_subparsers(dest="task", required=True)
    for fn, names in (
        (stage, ("kit", "work", "control", "folder")),
        (refit, ("kit", "folder", "replay", "output")),
    ):
        sub = cli.add_parser(fn.__name__)
        for name in names:
            sub.add_argument(name, type=Path)
        if fn == refit:
            sub.add_argument("--workers", type=int, default=1)
        sub.set_defaults(call=fn)
    args = vars(p.parse_args())
    args.pop("task")
    args.pop("call")(**args)
