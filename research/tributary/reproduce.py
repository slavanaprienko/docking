"""Compare two from-scratch CPU builds, excluding worker count and timing noise."""

import argparse
from pathlib import Path

import numpy as np

from .audit import Audit, require
from .kit import Training, digest, load, sha, write
from .sample import read_jobs


def per_case(left, right, kind):
    a, b = read_jobs(left), read_jobs(right)
    require([r["id"] for r in a] == [r["id"] for r in b], "replication roster")
    if kind == "distances":
        agreement = sum(x["rmsd"] == y["rmsd"] for x, y in zip(a, b))
        changed = sum(
            (min(x["rmsd"]) <= 2.0) != (min(y["rmsd"]) <= 2.0) for x, y in zip(a, b)
        )
        return dict(cases=len(a), identical=agreement, changed_pool_2A=changed)
    hashes = [[r["sha256"] for r in rows] for rows in (a, b)]
    return dict(
        cases=len(a),
        identical=sum(x == y for x, y in zip(*hashes)),
        fingerprints=[digest(h) for h in hashes],
    )


def package(root):
    training = load(root / "training.json")
    model = root / "models"
    spec = load(model / "recipe.json")
    key = spec.pop("candidate")
    require(digest(spec) == training["candidate"] == key, "replication package")
    required = {"flint.json", "eddy.json", "canopy.json"}
    require(spec["sha256"] == {k: sha(model / k) for k in required}, "repeated models")
    return training, spec


def compare_fit(a, b):
    left, x = package(a)
    right, y = package(b)
    for k in (
        "recipe",
        "code",
        "versions",
        "feature_names",
        "role",
        "displacement_cases",
    ):
        require(left[k] == right[k], f"repeated training run {k}")
    for k in ("search", "profiles", "provenance", "study", "format"):
        require(x[k] == y[k], f"repeated inference settings {k}")
    result = dict(
        candidates=[r["candidate"] for r in (left, right)],
        match={k: x["sha256"][k] == y["sha256"][k] for k in x["sha256"]},
        repeated_build=right["environment"],
        code=digest(left["code"]),
    )
    delta = {}
    for f in ("flint.json", "eddy.json"):
        first, second = [load(src / "models" / f) for src in (a, b)]
        require(first.keys() == second.keys(), f)
        delta[f] = max(abs(first[k] - second[k]) for k in first)
    first, second = [load(src / "models/canopy.json") for src in (a, b)]
    same = all(first[k] == second[k] for k in ("roots", "feature", "left", "right"))
    if same:
        delta["canopy.json"] = float(
            np.max(np.abs(np.array(first["value"]) - second["value"]))
        )
    result.update(same_nodes=same, max_absolute_delta=delta)
    return result


def main(kit, original, repeat, output):
    with Training(kit) as data:
        record = {
            "role": "train",
            "software": compare_fit(original / "refit", repeat / "refit"),
        }
        for name in ("first", "adapt"):
            data_runs = [Audit(data, p, name) for p in (original, repeat)]
            require(
                data_runs[0].meta["settings"] == data_runs[1].meta["settings"], name
            )
            require(
                data_runs[0].meta["search_identity"]
                == data_runs[1].meta["search_identity"],
                name,
            )
            record[name] = {
                k: per_case(original / (name + s), repeat / (name + s), k)
                for k, s in (
                    ("pools", ""),
                    ("distances", "-labels"),
                    ("features", "-x"),
                )
            }
        write(output, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("kit", "original", "repeat", "output"):
        p.add_argument(arg, type=Path)
    main(**vars(p.parse_args()))
