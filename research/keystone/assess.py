"""Evaluate predictions on the audited, unmoved nested training lists only."""

from dataclasses import asdict
from pathlib import Path
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from research.tributary.kit import Training, digest, sha, write
from . import vault, choose


def trials():
    T = choose.Trial
    baseline = [
        T(k, "duel", 0.10)
        for k in (
            "thin",
            "simple",
            "fixed",
            "flex",
            "induced",
            "context",
            "coarse",
            "full",
        )
    ]
    varied = [
        T(k, h, p)
        for k in ("thin", "induced", "context", "coarse", "full")
        for h, p in (
            ("pair", 0.10),
            ("ridge", 0.14),
            ("inside", 0.055),
            ("smooth", 0.055),
        )
    ]
    deep = [
        T(k, h, p, 9)
        for k in ("thin", "fixed", "induced", "coarse", "full")
        for h, p in (("duel", 0.1), ("inside", 0.055), ("ridge", 0.14))
    ]
    return {f"{r.block}-{r.how}-{r.limit}": r for r in baseline + varied + deep}


def observations(b, choice):
    if (
        choice.shape != b.held.shape
        or choice.dtype.kind not in "iu"
        or np.any(choice < 0)
        or np.any(choice >= b.size[b.held])
    ):
        raise ValueError("Pose outside its assigned list")
    ids = np.cumsum(np.r_[0, b.size[b.held][:-1]]) + choice
    return b.joint[ids], b.strict[ids]


def summary(b, choice):
    hit, strict = observations(b, choice)
    old, old1 = observations(b, np.zeros(len(choice), int))
    folds = b.fold[b.held]
    report = {}
    for task in ("cross", "redock"):
        mask = b.task == task
        groups, first, indices = np.unique(
            b.group[mask], return_index=True, return_inverse=True
        )
        f = folds[mask][first]
        if not np.array_equal(f[indices], folds[mask]):
            raise ValueError("Protein group divided")

        def counts(v):
            return np.bincount(indices, weights=v[mask].astype(float)).astype(int)

        n = counts(np.ones(len(mask)))
        wins = counts(hit)
        ref = counts(old)
        strict_hits = counts(strict)
        delta = (wins - ref) / n
        gen = np.random.default_rng(17)
        boot = gen.integers(0, len(n), size=(10000, len(n)))

        def interval(a):
            return np.quantile(a[boot].mean(axis=1), [0.025, 0.975]).tolist()

        report[task] = dict(
            hits=int(wins.sum()),
            cases=int(n.sum()),
            groups=len(n),
            group=float((wins / n).mean()),
            interval=interval(wins / n),
            switched=int((choice[mask] != 0).sum()),
            within_1=int(strict_hits.sum()),
            from_1=int(counts(old1).sum()),
            strict_mean=float((strict_hits / n).mean()),
            versus_jade=dict(
                group_difference=float(delta.mean()),
                interval=interval(delta),
                gains=int((hit & ~old & mask).sum()),
                losses=int((old & ~hit & mask).sum()),
                groups_up=int((wins > ref).sum()),
                groups_down=int((wins < ref).sum()),
            ),
            folds=[
                dict(
                    fold=k,
                    delta=float(np.mean(delta[f == k])),
                    net=int((wins - ref)[f == k].sum()),
                )
                for k in range(1, 6)
            ],
            counts=np.stack([n, ref, wins, strict_hits, f], axis=1).tolist(),
        )
    return report


def line(name, stat):
    c = stat["cross"]
    d = c["versus_jade"]
    return f"{name:25s} {100 * c['group']:6.2f}% {c['hits']:4d} {c['within_1']:4d} {d['gains']:3d} {d['losses']:3d} {100 * stat['redock']['group']:6.2f}%"


def control(b):
    out = summary(b, np.zeros(len(b.held), int))
    c = out["cross"]
    if not (
        c["hits"] == 1846
        and c["within_1"] == 760
        and abs(c["group"] - 0.567590033705) < 1e-9
        and out["redock"]["hits"] == 642
    ):
        raise ValueError("Jade changed")
    return out


def audit(t, b, revision, out, records, *, cap=999):
    if cap not in (999, 2000):
        raise ValueError("Unregistered budget")
    if len(set(k for k, *_ in records)) != len(records):
        raise ValueError("Duplicate model")
    root = control(b)
    panels = {"jade": root}
    private = {}
    folders = {}
    print(line("jade", root))
    for name, choice, models, settings in records:
        n = {len(m) for m in models.values()}
        if not n or set(models) != {str(j) for j in range(1, 6)}:
            raise ValueError("Missing fit")
        total = choose.BASE + max(n)
        if total > cap:
            raise ValueError("Too many fitted parameters")
        stats = summary(b, choice)
        panels[name] = dict(
            **stats,
            parameters=total,
            settings=settings,
            folded_parameters=[choose.BASE + len(models[str(j)]) for j in range(1, 6)],
        )
        print(line(name, stats), flush=True)
        private[name] = dict(choice=choice.tolist(), coefficients=models)
        folders[name] = digest(private[name])
    raw = dict(training=t.provenance(), models=private)
    write(out.with_suffix(".private.json"), raw)
    write(
        out,
        dict(
            inputs=b.reference,
            code=revision,
            ratings=panels,
            results=folders,
            source=sha(__file__),
            cap=cap,
            trials=digest(raw),
        ),
    )


def contest(item):
    name, r = item
    choices, models = choose.exercise(_t, _b, r)
    return name, choices, models, asdict(r)


def run(kit, root, out, extra, workers):
    global _t, _b
    with Training(kit) as _t:
        _b = vault.assemble(_t, root, extra)
        print(
            "Verified pose lists",
            _b.x.shape,
            "control",
            line("jade", control(_b)),
            flush=True,
        )
        if workers == 1:
            rows = list(map(contest, trials().items()))
        else:
            # Read-only view of an in-memory feature matrix, on the Linux CPU host.
            with ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("fork")
            ) as ex:
                rows = list(ex.map(contest, trials().items()))
        audit(
            _t,
            _b,
            dict(vault=sha(vault.__file__), choose=sha(choose.__file__)),
            out,
            rows,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--extra", type=Path, nargs="*", default=[])
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
