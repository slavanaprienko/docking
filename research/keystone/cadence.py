"""Fit an empirical energy on multiple starting shapes and recurring contacts.

The contact statistics for a pose depend only on other attempts for that
input. Every equation is accumulated strictly within the relevant fit split.
"""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import argparse
import numpy as np
from docking.tributary import eddy, chemistry
from docking.rapids import sluice
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary import training, flint
from research.tributary.sample import run_jobs, read_case, packet, read_jobs
from research.quartz import pools
from research.rapids import current, course
from . import anchor, rhythm, views

MODES = ("shared", "tempered", "competition", "balanced")
BASE = 609
FULL = 689


def preference(x, r, counts, prior, mode):
    if (
        mode not in MODES
        or len(x) != len(r)
        or len(r) != sum(counts)
        or len(counts) != 3
        or min(counts) < 1
    ):
        raise ValueError("Unmatched inputs")
    power = {"shared": 0.5, "tempered": 0.2, "competition": 0.5, "balanced": 0.5}[mode]
    scale = prior**power
    w = np.ones(len(x))
    if mode == "competition":
        # Put more weight on hard negatives that do well in the *unfitted*
        # physical search. No preliminary trained predictor is used.
        u = x[:, 0]
        tail = np.exp(np.maximum(-20.0, (u.min() - u) / 2.0))
        w += len(w) * tail / tail.sum()
    if mode == "balanced":
        w = np.repeat(1.0 / np.array(counts), counts)
    w /= w.sum()
    y = np.stack(
        [
            training.target(r),
            np.exp(-0.5 * (r / 1.4) ** 2),
            1.0 / (1.0 + (r / 2.25) ** 4),
        ],
        axis=1,
    )
    y -= w @ y
    y /= np.sqrt(np.maximum(0.075**2, w @ (y * y)))
    quality = np.exp(min(0.0, 0.86 * (2.5 - r.min())))
    return x - w.astype("f") @ x, y, w * scale * quality, scale


def plans(mode):
    paths = {
        "base": (BASE, 0.01, 0),
        "chime": (FULL, 0.01, 0),
        "smooth": (FULL, 0.01, 1),
    }
    if mode == "shared":
        paths.update(tight=(FULL, 0.003, 0), soft=(FULL, 0.03, 0), wide=(FULL, 0.01, 2))
    return paths


def solve(mode):
    def example(i):
        return preference(*_cases[i], mode)

    eq = current.fold_equations(_train, example, FULL)
    outputs = {}
    for key, (size, penalty, target) in plans(mode).items():
        methods = {}
        for k, (fit, check) in enumerate(_train.folds, 1):
            g, h = eq[k]
            v = flint.solve_score((g[:size, :size], h[:size, target]), penalty)
            if v.size + 306 > 999 or not np.isfinite(v).all():
                raise ValueError("Wrong score")
            methods[str(k)] = dict(
                fit=digest(fit), check=digest(check), coefficients=v.tolist()
            )
        outputs[mode + "-" + key] = dict(
            mode=mode,
            parameters=306 + size,
            ridge=penalty,
            target=target,
            folds=methods,
        )
    print("Fitted", mode, flush=True)
    return outputs


def train(kit, root, out, workers):
    global _train, _cases
    with Training(kit) as _train:
        records, meta, _ = rhythm.verified(_train, root)
        labels, trace = pools.targets(_train, root, ("first", "reach", "folio"))
        _cases = {}
        for i, r in zip(_train.ids, records, strict=True):
            x = read_case(root / "rhythm", r)["x"].astype("f", copy=False)
            y = labels[i]
            if (
                x.shape != (len(y), FULL)
                or not np.isfinite(y).all()
                or not np.isfinite(x).all()
            ):
                raise ValueError("Incomplete design")
            _cases[i] = (x, y, r["counts"], _train.data.rows[i]["weight"])
        print("Collected", sum(len(v[1]) for v in _cases.values()), "poses", flush=True)
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            by_mode = list(pool.map(solve, MODES))
        methods = {k: v for group in by_mode for k, v in group.items()}
        write(
            out,
            dict(
                data=_train.provenance(),
                source=sha(__file__),
                columns=digest(meta["names"]),
                inputs=digest(meta),
                labels=trace,
                models=methods,
            ),
        )


def verified(t, root, path):
    rows, meta, data = rhythm.verified(t, root)
    run = load(path)
    trace = pools.targets(t, root, ("first", "reach", "folio"))[1]
    if (
        run["source"] != sha(__file__)
        or run["data"] != t.provenance()
        or run["inputs"] != digest(meta)
        or run["labels"] != trace
        or run["columns"] != digest(meta["names"])
    ):
        raise ValueError("Unverified energy")
    models = {}
    for k, (fit, check) in enumerate(t.folds, 1):
        bank = {}
        for mode in MODES:
            for key, (size, penalty, loss) in plans(mode).items():
                label = mode + "-" + key
                r = run["models"][label]
                m = r["folds"][str(k)]
                v = np.asarray(m["coefficients"])
                if (
                    m["fit"] != digest(fit)
                    or m["check"] != digest(check)
                    or v.shape != (size,)
                    or not np.isfinite(v).all()
                    or r["target"] != loss
                    or r["ridge"] != penalty
                    or r["parameters"] != size + 306
                ):
                    raise ValueError("Incorrect fold score")
                bank[label] = v
        models[k] = bank
    return rows, data, models, digest(run)


def place(job):
    kit, root, desc, models, ref, chosen, out = job
    r, rank, force = desc
    system = chemistry.prepare(*packet(kit).inputs(r["id"]))
    vals = read_case(root / "rhythm", r)
    xyz, x = vals["xyz"], vals["x"]
    core = np.ascontiguousarray(x[:, :BASE])
    g = sluice.Clearance(system)
    f = eddy.Field(system)
    v = views.focus(system, xyz, core @ rank, f, g, force, "density")
    anchor.verify(v, read_case(root / "dovetail", ref)["xyz"][chosen])
    seq = [v]
    for score in models.values():
        z = (x if len(score) == FULL else core) @ score
        seq.append(views.focus(system, xyz, z, f, g, force, "density"))
    return course.save(g, out, r["id"], r["fold"], np.stack(seq))


def evaluate(kit, root, fit, out, workers):
    with Training(kit) as t:
        rows, desc, models, stamp = verified(t, root, fit)
        m = load(root / "dovetail/manifest.json")
        prior = read_jobs(root / "dovetail")
        if (
            m["data"] != t.provenance()
            or digest(prior) != m["jobs_sha256"]
            or [r["id"] for r in prior] != t.ids
        ):
            raise ValueError("Incorrect control")
        tasks = []
        for r, d, c in zip(rows, desc, prior, strict=True):
            descriptor = (r, d[4]["shell-tight"], d[0].force)
            tasks.append(
                (
                    kit,
                    root,
                    descriptor,
                    models[r["fold"]],
                    c,
                    m["names"].index("strong"),
                    out,
                )
            )
        out.mkdir(exist_ok=False)
        log = run_jobs(tasks, place, out, workers)
        if [r["id"] for r in log] != t.ids:
            raise ValueError("Incomplete winners")
        counts = {"strong": 915, **{k: len(v) + 306 for k, v in models[1].items()}}
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                fit=stamp,
                control=digest(m),
                names=list(counts),
                parameters=counts,
                jobs_sha256=digest(log),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "fit"):
        p.add_argument(k, type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.place:
        evaluate(a.kit, a.root, a.fit, a.place, a.workers)
    else:
        train(a.kit, a.root, a.fit, a.workers)
