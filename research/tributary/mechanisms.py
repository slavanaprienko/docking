"""Training-only diagnostic of what helps Flint select poses before Eddy.

Refit every ablation. Compare each with the full score on exactly the same
held-out candidates. The controls remove measurements from the linear ranker,
leaving search (including its use of the box and the receptor) unchanged.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from docking.tributary.observables import names
from .diagnose import paired
from .flint import design, equations, solve_score
from .kit import Training, digest, sha, write
from .training import Dataset, aggregate, display, record


def components():
    terms = names()
    pool = set(design("nores"))
    groups = {
        "box": {
            "pose." + f
            for f in (
                "box_offset",
                "offset_sq",
                "offset_max",
                "center_atom_mean",
                "outer",
                "inner",
                "wall",
            )
        },
        "internal": {"pose.strain", "pose.end_to_end", "pose.radius"},
        "energies": {"pose.energy", "pose.external"},
    }
    for group, classes in (
        ("internal", ("intra.", "torsion.")),
        ("contacts", ("contact.", "geometry.")),
        ("depth", ("site.", "packing.")),
        ("pairs", ("pair.",)),
        ("atoms", ("atom.",)),
    ):
        groups.setdefault(group, set()).update(
            t for t in terms if t.startswith(classes)
        )
    if set.union(*groups.values()) != {terms[i] for i in pool} or sum(
        map(len, groups.values())
    ) != len(pool):
        raise ValueError("Every Flint term must have exactly one diagnostic block")
    subsets = {"full": sorted(pool)}
    for name, block in groups.items():
        idx = {j for j in pool if terms[j] in block}
        subsets["drop_" + name] = sorted(pool - idx)
        subsets["only_" + name] = sorted(idx)
    return subsets


def subsamples(training, cases, number):
    yield "cross_fit_only", [c for c in cases if c.task == "cross"]
    yield "redock_fit_only", [c for c in cases if c.task == "redock"]
    yield (
        "pdb_fit_only",
        [c for c in cases if training.data.rows[c.key]["source"] == "pdb"],
    )
    groups = sorted({c.group for c in cases})
    for rep in range(3):
        order = np.random.default_rng([17, number, rep]).permutation(groups)
        for percent in (25, 50, 75):
            keep = set(order[: len(groups) * percent // 100])
            yield f"groups_{percent}_seed_{rep}", [c for c in cases if c.group in keep]


def train(data, number, subsets, output):
    fit, check = data.split(number)
    all_ids = {c.key for c in fit}
    eq = equations(fit, 0.5)
    beta = {name: solve_score(eq, 0.03, ids) for name, ids in subsets.items()}
    extra = {}
    for name, selected in subsamples(data.train, fit, number):
        keys = [c.key for c in selected]
        if len(keys) != len(set(keys)) or not set(keys) <= all_ids:
            raise ValueError("Bad diagnostic subset")
        extra[name] = dict(
            fit_ids=digest(keys),
            cases=len(keys),
            groups=len({c.group for c in selected}),
        )
        beta[name] = solve_score(equations(selected, 0.5), 0.03, subsets["full"])
    write(
        output / f"fold{number}.json",
        dict(
            fit_ids=digest([c.key for c in fit]),
            check_ids=digest([c.key for c in check]),
            additional=extra,
            coefficients={k: v.tolist() for k, v in beta.items()},
        ),
    )
    return check, beta, extra


def main(kit, samples, output):
    with Training(kit) as t:
        d = Dataset(t, samples)
        subsets = components()
        output.mkdir(parents=True, exist_ok=False)
        predicted = {}
        folds = []
        for n in range(1, 6):
            check, beta, extra = train(d, n, subsets, output)
            folds.append(dict(portions=extra, model=sha(output / f"fold{n}.json")))
            for c in check:
                record(predicted, c, ((k, c.x @ v) for k, v in beta.items()))
            print(f"Checked {len(check)} cases of fold {n}", flush=True)
        metrics = aggregate(d, predicted)
        display(metrics)
        groups = {i: c.group for i, c in d.cases.items()}
        differences = {}
        for task in ("cross", "redock"):
            ids = [i for i, c in d.cases.items() if c.task == task]
            hits = {
                k: {i: d.cases[i].y[rows[i]] <= 2 for i in ids}
                for k, rows in predicted.items()
            }
            differences[task] = {
                k: paired(ids, groups, v, hits["full"])
                for k, v in hits.items()
                if k != "full"
            }
        write(output / "selection.json", predicted)
        write(output / "metrics.json", metrics)
        write(
            output / "manifest.json",
            dict(
                **d.provenance,
                folds=folds,
                source=sha(__file__),
                subsets={k: len(v) for k, v in subsets.items()},
                differences=differences,
                metrics=digest(metrics),
                selection=digest(predicted),
            ),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "samples", "output"):
        p.add_argument(name, type=Path)
    main(**vars(p.parse_args()))
