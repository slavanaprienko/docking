"""Fit a six-search selector on predictions made without both relevant folds.

No selected pose moves in this step. The distance targets for outer check
examples are masked before any selector sees a row. A held-out result requires
a separate run of the evaluation programs on the sealed files.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
from docking.keystone import filament
from research.tributary.kit import Training, digest, sha, write
from research.tributary.training import checked_table
from research.tributary.sample import numeric_save, read_case
from research.rapids import delta, channel
from research.quartz import selector
from . import choose, optic, braid, vault, mantle, lattice, refraction, anchor


def designs(names):
    basic = choose.SIMPLE + choose.COARSE
    patch = tuple("skin.patch." + k for k in braid.PATCH)
    total = tuple(
        k
        for k in names
        if k.startswith("response_probe.") and k.split(".")[2] == "total"
    )

    def terms(*families):
        return tuple(k for k in names if k.split(".")[0] in families)

    blocks = {
        "mixed": optic.vocabulary(names)["mixed"],
        "core": basic + patch,
        "shake": basic + patch + total,
        "competition": basic + patch + terms("bond"),
        "multisite": basic + patch + terms("bond", "brace"),
        "framing": basic + patch + terms("chain", "placement"),
        "dry": basic + patch + terms("cage", "bond"),
        "response": basic + patch + total + terms("bond"),
        "angular": choose.SIMPLE + total + terms("cage", "bond", "brace"),
        "large": optic.vocabulary(names)["mixed"]
        + total
        + terms("bond", "brace", "cage", "chain", "placement"),
        "all": tuple(names),
    }
    for key, columns in blocks.items():
        cap = 2000 if key in ("large", "all") else 999
        if (
            len(set(columns)) != len(columns)
            or set(columns) - set(names)
            or len(total) != 16
            or len(columns) + 916 > cap
        ):
            raise ValueError("Selector budget or feature identity")
        for how, n, p in (("duel", 5, 0.10), ("pair", 9, 0.10), ("ridge", 5, 0.14)):
            yield f"{key}-{how}-{n}", choose.Trial(key, how, p, n, cap=cap), columns


def assemble(t, root):
    folder = root / "mantle"
    m, rows = delta.records(t, folder)
    h, labels = checked_table(folder / "channel", t, m, rows)
    _, members, stamp = lattice.verified(t, root)
    base, prior = delta.records(t, root / "crown")
    if (
        m["code"] != mantle.code()
        or m["nested"] != stamp
        or m["member"] != digest(members)
        or m["control"] != digest(base)
        or h["source"] != sha(channel.__file__)
        or h["key"] != "xyz"
    ):
        raise ValueError("Unrecognized nested placements")
    v, dist, fold, case, size, inspect, outer, inc = [], [], [], [], [], [], [], []
    names = m["names"]
    index = base["names"].index("surface-six-mixed")
    for j, (r, d, control) in enumerate(zip(rows, labels, prior, strict=True)):
        key = r["id"]
        a = read_case(folder, r)
        if (
            r["fold"] != control["fold"]
            or r["columns"] != digest(names)
            or r["poses"] != len(a["xyz"])
        ):
            raise ValueError("Different feature table")
        parts = selector.slices({**r, "rmsd": d["rmsd"]}, a, members[key], names)
        y = np.array(d["rmsd"])
        off = 0
        for k, idx in sorted(parts.items(), key=lambda kv: kv[1][0]):
            if not np.array_equal(idx, np.arange(off, off + len(idx))):
                raise ValueError("Discontinuous list")
            check = k == r["fold"]
            if check:
                y[idx] = np.nan
                outer.append(a["xyz"][idx])
                inc.append(read_case(root / "crown", control)["xyz"][index])
            off += len(idx)
            fold.append(k)
            case.append(j)
            size.append(len(idx))
            inspect.append(check)
        v.append(a["x"])
        dist.extend(y)
    ref = dict(
        train=t.provenance(),
        poses=digest(m),
        distances=digest(h),
        learn=sha(choose.__file__),
        source=sha(__file__),
    )
    b = vault.Tables(
        names,
        np.concatenate(v),
        np.asarray(dist),
        np.array(fold),
        np.array(case),
        np.cumsum([0] + size[:-1]),
        np.array(size),
        np.array(inspect),
        np.flatnonzero(inspect),
        np.array([], bool),
        np.array([], bool),
        np.array([t.data.rows[i]["weight"] for i in t.ids]),
        np.array([t.data.rows[i]["task"] for i in t.ids]),
        np.array([t.data.rows[i]["group"] for i in t.ids]),
        ref,
    )
    if not np.array_equal(b.case[b.held], np.arange(len(t.ids))) or not np.array_equal(
        np.isnan(b.labels), np.repeat(b.inspect, b.size)
    ):
        raise ValueError("Exposed or absent label")
    for k in range(1, 6):
        b.fitting(t, k)
    return b, outer, inc


def experiment(job):
    name, rule, columns = job
    picks, coef = choose.exercise(_t, _b, rule, columns)
    if any(len(v) != len(columns) + 1 for v in coef.values()):
        raise ValueError("Wrong size")
    print(name, int((picks > 0).sum()), flush=True)
    return (
        name,
        dict(
            rule=asdict(rule),
            parameters=len(columns) + 916,
            columns=columns,
            coefficients=coef,
        ),
        picks,
    )


def run(kit, root, out, workers):
    global _b, _t
    with Training(kit) as _t:
        _b, positions, controls = assemble(_t, root)
        rules, costs = refraction.coefficients(_t, root)
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            design = list(pool.map(experiment, list(designs(_b.names))))
        out.mkdir(exist_ok=False)
        fit = dict(**_b.reference, models={k: v for k, v, _ in design})
        write(out / "fits.json", fit)
        params = {
            "first": 915,
            **{"transfer-" + k: n + 915 for k, n in costs.items()},
            **{k: v["parameters"] for k, v, _ in design},
        }
        saved = []
        with (out / "jobs.jsonl").open("x") as stream:
            for j, (row, xyz, control) in enumerate(
                zip(_b.held, positions, controls, strict=True)
            ):
                i = _t.ids[j]
                k = int(_b.fold[row])
                a = _b.x[_b.start[row] : _b.start[row] + _b.size[row]]
                selected = [0] + [
                    filament.pick(a, _b.names, w, limit)
                    for w, limit in rules[k].values()
                ]
                anchor.verify(control, xyz[selected[1]])
                for _, r, choices in design:
                    w = r["coefficients"][str(k)]
                    idx = filament.pick(a, _b.names, w, r["rule"]["limit"])
                    if idx != choices[j]:
                        raise ValueError("Prediction cannot be replayed")
                    selected.append(idx)
                if len(selected) != len(params):
                    raise ValueError("Incomplete replay")
                fp = numeric_save(out / (i + ".npz"), xyz=xyz[selected])
                gaps = (a[selected, _b.names.index("move.gap")] >= 0.75).tolist()
                result = dict(
                    id=i,
                    fold=k,
                    poses=len(selected),
                    sha256=fp,
                    steric=gaps,
                    choices=selected,
                )
                saved.append(result)
                stream.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
        write(
            out / "manifest.json",
            dict(
                data=_t.provenance(),
                fits=digest(fit),
                names=list(params),
                parameters=params,
                source=sha(__file__),
                transfer=refraction.PRIOR,
                jobs_sha256=digest(saved),
            ),
        )
        print("Wrote all held out poses", len(saved), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=10)
    run(**vars(p.parse_args()))
