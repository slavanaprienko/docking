"""Validate joins and enforce the Headwaters fit/check boundary for all rankers."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from docking.tributary import observables
from .kit import digest, load
from .sample import read_case, read_jobs, validate_store, search_sources


def checked_table(path, data, pool, cases):
    meta = load(path / "manifest.json")
    rows = read_jobs(path)
    if (
        meta["data"] != data.provenance()
        or meta["pool"] != digest(pool)
        or meta["jobs_sha256"] != digest(rows)
        or len(rows) != len(cases)
    ):
        raise ValueError(
            "Expected targets and measurements of the registered training pool"
        )
    for row, c in zip(rows, cases):
        if (row["id"], row["pool_sha256"]) != (c["id"], c["sha256"]):
            raise ValueError("Case or pose order mismatch")
    return meta, rows


@dataclass(frozen=True)
class Case:
    key: str
    weight: float
    group: str
    task: str
    x: np.ndarray
    d: np.ndarray
    y: np.ndarray
    atoms: int
    torsions: int


class Dataset:
    def __init__(self, data, root):
        self.train = data
        self.root = Path(root)
        pool, rows = validate_store(self.root, data)
        yp, xp = (
            self.root.with_name(self.root.name + "-labels"),
            self.root.with_name(self.root.name + "-x"),
        )
        labels, truth = checked_table(yp, data, pool, rows)
        feat, features = checked_table(xp, data, pool, rows)
        if (
            feat["features"] != observables.names()
            or feat["machine"]["source"] != search_sources()
        ):
            raise ValueError("Changed feature schema or sources")
        self.provenance = dict(
            data=data.provenance(),
            pool=digest(pool),
            labels=digest(labels),
            features=digest(feat),
            settings=pool["settings"],
            poses=sum(r["poses"] for r in rows),
        )
        self.cases = {}
        for row, t, f in zip(rows, truth, features):
            name = row["id"]
            meta = data.data.rows[name]
            a = read_case(xp, f)
            n = row["poses"]
            y = np.array(t["rmsd"], dtype=np.float64)
            if (
                n < 1
                or a["x"].shape != (n, len(feat["features"]))
                or a["distance"].shape != (n, n)
                or y.shape != (n,)
                or not np.isfinite(y).all()
                or y.min() < 0
                or not np.isfinite(a["x"]).all()
                or not np.isfinite(a["distance"]).all()
                or np.any(np.diff(a["x"][:, 0]) < 0)
            ):
                raise ValueError(f"Invalid training example {name}")
            self.cases[name] = Case(
                name,
                meta["weight"],
                meta["group"],
                meta["task"],
                a["x"],
                a["distance"],
                y,
                row["atoms"],
                row["bonds"],
            )
        if list(self.cases) != data.ids:
            raise ValueError("Missing, repeated or misordered training data")

    def split(self, number):
        if not 1 <= number <= 5:
            raise ValueError("Choose a Headwaters fold from 1 to 5")
        fit, check = self.train.folds[number - 1]
        if set(fit) & set(check):
            raise ValueError("A training label cannot evaluate its own prediction")
        return [self.cases[i] for i in fit], [self.cases[i] for i in check]


def case_weights(cases, power):
    """Temper extreme group weights. Derive all normalization on the fitting side."""
    w = np.array([c.weight for c in cases]) ** power
    return w / w.mean()


def target(r):
    """Near-native preference including an explicit bonus at the geometric threshold."""
    return 0.6 * np.exp(-0.5 * (r / 1.5) ** 2) + 0.4 * (r <= 2.0)


def vote_options(scores, distances, strengths):
    for strength in strengths:
        yield f"vote_{strength:g}", observables.vote(scores, distances, strength)


def record(predictions, case, methods):
    for name, scores in methods:
        if scores.shape != case.y.shape or not np.isfinite(scores).all():
            raise ValueError(f"Invalid {name} scores")
        rows = predictions.setdefault(name, {})
        if case.key in rows:
            raise ValueError(f"Repeated OOF prediction of {case.key}")
        rows[case.key] = int(scores.argmax())


def aggregate(dataset, predictions):
    from .labels import summary

    metrics = {}
    for name, rows in predictions.items():
        if set(rows) != dataset.cases.keys():
            raise ValueError("Missing out-of-fold predictions")
        y = [case.y[rows[i]] for i, case in dataset.cases.items()]
        metrics[name] = summary(dataset.train, dataset.train.ids, y)
    return metrics


def display(metrics):
    print(
        "method                             cross/macro  hits  redock/macro  hits    cross@1"
    )
    for name, r in metrics.items():
        c, t = r["cross"], r["redock"]
        print(
            f"{name:35s} {c['2']['group']:.4f}    {c['2']['hits']:4d}    {t['2']['group']:.4f}    "
            f"{t['2']['hits']:4d}     {c['1']['group']:.4f}",
            flush=True,
        )
