"""Recount the historical panels from paired counts in registered group order."""

from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np

from research.tributary.kit import sha, load
from research.tributary.verify import check
from research.keystone.audit import timeline
from research.keystone.external.stats import (
    BOOTSTRAP,
    compare_control,
    rounded,
    LABELS as BASE_LABELS,
    METHODS as BASE_METHODS,
)

METHODS = ("saros", *BASE_METHODS)
LABELS = ("Saros", *BASE_LABELS)
FIELDS = [
    "valid_2A",
    "valid_1A",
    "geometric_2A",
    "failed_command_or_score",
    "also_recovered_by_saros",
]


def tabulate(outcomes, groups):
    if set(outcomes) != set(METHODS) or any(
        set(r) != set(groups) for r in outcomes.values()
    ):
        raise ValueError("Different panels or missing methods")
    by_group = defaultdict(list)
    for k, g in groups.items():
        if not g:
            raise ValueError("Missing group")
        by_group[g].append(k)
    result = []
    for _, keys in sorted(by_group.items()):
        counts = []
        for method in METHODS:
            values = [outcomes[method][k] for k in keys]
            if any(r.valid and (not r.near or r.failure is not None) for r in values):
                raise ValueError("Inconsistent validity flags")
            counts.append(
                [
                    sum(x.valid for x in values),
                    sum(x.valid and x.rmsd <= 1 for x in values),
                    sum(x.near for x in values),
                    sum(x.failure is not None for x in values),
                    sum(
                        x.valid and outcomes[METHODS[0]][k].valid
                        for x, k in zip(values, keys, strict=True)
                    ),
                ]
            )
        result.append([len(keys), counts])
    return result


def inspect(counts, *, draws=BOOTSTRAP["draws"]):
    """Use the historical benchmark's order statistics and resample each group intact."""
    n = np.array([v for v, _ in counts])
    data = np.array([m for _, m in counts])
    g = len(n)
    if (
        draws < 2
        or g < 2
        or n.dtype.kind != "i"
        or n.shape != (g,)
        or n.min() < 1
        or data.shape != (g, len(METHODS), len(FIELDS))
        or data.dtype.kind != "i"
        or data.min() < 0
    ):
        raise ValueError("Malformed external group table")
    hits, strict, geometry, failures, shared = data.transpose(2, 0, 1)
    if (
        np.any(strict > hits)
        or np.any(hits > geometry)
        or np.any(geometry + failures > n[:, None])
        or np.any(shared > hits)
        or np.any(shared > hits[:, :1])
        or np.any(hits + hits[:, :1] - shared > n[:, None])
        or np.any(shared[:, 0] != hits[:, 0])
    ):
        raise ValueError("Impossible group outcomes")
    result = dict(cases=int(n.sum()), groups=g, counts=counts)
    for label, values in (
        ("hits", hits),
        ("within_1", strict),
        ("geometry", geometry),
        ("failures", failures),
        ("gained", hits[:, :1] - shared),
        ("lost", hits - shared),
    ):
        result[label] = values.sum(axis=0).tolist()
    rng = random.Random(BOOTSTRAP["seed"])
    indices = range(g)
    weights = np.asarray(
        [np.bincount(rng.choices(indices, k=g), minlength=g) for _ in range(draws)],
        dtype=float,
    )
    positions = [int(p * (draws - 1)) for p in (0.025, 0.975)]

    def limits(sample):
        return [rounded(pair) for pair in np.sort(sample, axis=0)[positions].T]

    for key, ci, delta, estimate, sample in (
        (
            "rate",
            "interval",
            "delta",
            hits.sum(axis=0) / n.sum(),
            (weights @ hits) / (weights @ n)[:, None],
        ),
        (
            "macro",
            "macro_interval",
            "delta_macro",
            (hits / n[:, None]).mean(axis=0),
            weights @ (hits / n[:, None]) / g,
        ),
    ):
        result[key] = rounded(estimate)
        result[ci] = limits(sample)
        result[delta] = rounded(estimate[0] - estimate)
        result[delta + "_interval"] = limits(sample[:, :1] - sample)
    return result


def scripts():
    root = Path(__file__).resolve().parents[2]
    return {
        f"{part}/{file}": sha(root / part / "external" / file)
        for part, files in (
            ("rapids", ("infer.py", "pack.py", "submission.py", "report.py")),
            ("keystone", ("report.py", "stats.py")),
            ("armillary", ("judge.sh", "report.py", "stats.py")),
        )
        for file in files
    }


def verify(folder, frozen, measured):
    """Check the roster and retained controls, then recount the eight-method study."""
    report = load(folder / "external.json")
    previous = folder.parents[1] / "keystone/evidence/external.json"
    truss = load(previous)
    receipt = report["submission"]
    check(
        report["archive"] == frozen["archive_sha256"]
        and report["freeze"] == sha(folder / "freeze.json")
        and report["reference"] == sha(previous)
        and set(report["panels"]) == set(truss["panels"])
        and report["methods"] == list(METHODS)
        and report["labels"] == list(LABELS)
        and report["bootstrap"] == BOOTSTRAP
        and report["group_fields"] == FIELDS
        and report["benchmark"] == truss["benchmark"]
        and report["scripts"] == scripts()
        and all(
            receipt[k] == truss["submission"][k]
            for k in (
                "packet",
                "order",
                "cases",
                "runner",
                "command",
                "workers",
                "timeout",
            )
        ),
        "historical benchmark identity",
    )
    timeline(measured, receipt["sealed"])
    total = Counter()
    for panel, table in report["panels"].items():
        base = truss["panels"][panel]
        data = inspect(table["counts"])
        compare_control(data, base)
        check(all(table[k] == v for k, v in data.items()), "benchmark recount")
        timing = table["timing_common"]
        overall = table["saros_all"]
        check(
            table["site_counts"] == base["site_counts"]
            and timing[1:] == base["timing_common"]
            and timing[0]["n"] == timing[1]["n"]
            and 0
            < timing[0]["n"]
            <= overall["n"]
            == sum(table["calls"].values())
            == table["cases"]
            and all(t["mean"] > 0 and t["median"] > 0 for t in (timing[0], overall))
            and table["calls"].get("ok", 0) >= table["cases"] - table["failures"][0]
            and table["truss_sha256"] == base["score_sha256"]
            and table["jade_sha256"] == base["jade_sha256"]
            and table["baseline_sha256"] == base["baseline_sha256"],
            "historical controls, site definitions and timing samples",
        )
        total.update(table["calls"])
    check(dict(total) == receipt["status"] and total.total() == 2934, "all attempts")
    print(
        "Verified 2,934 attempts, seven historical panels and their paired intervals."
    )
