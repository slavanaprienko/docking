"""Check how much the apparent lead depends on the selected profile and dataset."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from benchmarks.box.report import outcomes, registration
from benchmarks.pareto.study import read, require
from benchmarks.trim.ledger import load_controls
from .compare import CONTROLS
from .report import HERE, studies


def matrices(cases, baseline, methods):
    """Within each benchmark, accumulate paired differences by receptor group."""
    require(bool(methods) and bool(cases), "Missing cases or methods")
    for votes in [baseline, *methods.values()]:
        require(votes.keys() == cases.keys(), "Different case keys")
    groups = defaultdict(lambda: defaultdict(list))
    for key, row in sorted(cases.items()):
        groups[row.family][row.group].append(key)
    result = {}
    for family, clusters in sorted(groups.items()):
        require(len(clusters) > 1, "Need multiple receptor groups per benchmark")
        result[family] = np.array(
            [
                [len(keys)]
                + [
                    sum(int(v[k].hit) - int(baseline[k].hit) for k in keys)
                    for v in methods.values()
                ]
                for keys in clusters.values()
            ],
            dtype=np.float64,
        )
    return result


def resample(design, repeats, seed=17):
    """Draw whole groups with replacement. Keep benchmark case weights fixed."""
    if repeats < 2:
        raise ValueError("Need at least two draws")
    total = sum(d[:, 0].sum() for d in design.values())
    rng = np.random.default_rng(seed)
    m = next(iter(design.values())).shape[1] - 1
    out = np.zeros((repeats, m))
    for data in design.values():
        g = len(data)
        weight = data[:, 0].sum() / total
        for offset in range(0, repeats, 1024):
            batch = out[offset : offset + 1024]
            indices = rng.integers(g, size=(len(batch), g))
            indices += np.arange(len(batch))[:, None] * g
            counts = np.bincount(indices.ravel(), minlength=len(batch) * g)
            summed = counts.reshape(-1, g) @ data
            batch += weight * summed[:, 1:] / summed[:, :1]
    return out * 100.0


def evaluate(cases, baseline, methods, *, repeats=200000, seed=17):
    design = matrices(cases, baseline, methods)
    totals = np.stack([d.sum(0) for d in design.values()])
    observed = totals.sum(0)
    require(observed[0] == len(cases), "Invalid denominator")
    point = 100 * observed[1:] / observed[0]
    sample = resample(design, repeats, seed)
    marginal = np.quantile(sample, [0.025, 0.975], axis=0)
    se = sample.std(axis=0, ddof=1)
    # The same draws are used for every profile, preserving their correlations.
    # The max statistic accounts only for the listed head-to-head comparisons.
    scaled = np.abs(sample - point) / np.where(se > 1e-10, se, np.inf)
    radius = np.quantile(scaled.max(1), 0.95) * se
    result = {}
    for j, name in enumerate(methods):
        result[name] = dict(
            hits=int(sum(v.hit for v in methods[name].values())),
            delta_pp=round(float(point[j]), 4),
            marginal=marginal[:, j].round(4).tolist(),
            simultaneous=np.round(
                [point[j] - radius[j], point[j] + radius[j]], 4
            ).tolist(),
            omit={
                family: dict(n=int(left[0]), gain=int(left[j + 1]))
                for family, left in zip(design, observed - totals, strict=True)
            },
        )
    return result


def run(against, *, repeats, seed, suites=None):
    cases = registration()
    controls = load_controls(read(CONTROLS), cases)
    paths = studies(HERE / "evidence")
    if suites is not None:
        paths = [p for p in paths if p.name in suites]
        require(len(paths) == len(suites) > 0, "Unknown or repeated study")
    files = [p.with_suffix(".csv.gz") for p in paths]
    scores = outcomes(files, cases)
    require(against in controls, "Use a frozen CPU control")
    report = evaluate(cases, controls[against], scores, repeats=repeats, seed=seed)
    return dict(
        control=against,
        studies=[p.name for p in paths],
        seed=seed,
        draws=repeats,
        comparisons=len(report),
        results=report,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--against", default="GNINA default")
    p.add_argument("--repeats", type=int, default=200000)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path)
    p.add_argument("--studies", nargs="+")
    args = p.parse_args()
    values = run(
        args.against, repeats=args.repeats, seed=args.seed, suites=args.studies
    )
    print(values["control"], values["comparisons"], values["draws"])
    for name, data in sorted(values["results"].items(), key=lambda p: -p[1]["hits"]):
        print(
            name, data["hits"], data["delta_pp"], data["marginal"], data["simultaneous"]
        )
    if args.out:
        args.out.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")
