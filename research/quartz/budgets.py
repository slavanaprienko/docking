"""How many searches does the same 679-coefficient score need?"""

import argparse
from pathlib import Path
import numpy as np

from docking.rapids import jade, ford, sluice, wick
from docking.tributary import eddy
from research.rapids import course
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_case, read_jobs, run_jobs
from . import pools


SEARCH = {
    "first": dict(seed=17, breadth=128, rounds=4, limit=96, spacing=0.58),
    "reach": dict(seed=71, breadth=256, rounds=8, limit=192, spacing=0.45),
    "shoal": dict(seed=37, breadth=64, rounds=2, limit=48, spacing=0.68),
    "inlet": dict(seed=71, breadth=128, rounds=4, limit=96, spacing=0.49),
}
CONFIG = {
    "shoal": ("shoal",),
    "first": ("first",),
    "duet": ("first", "inlet"),
    "reach": ("reach",),
    "jade": ("first", "reach"),
}
PROFILES = (*CONFIG, "tide", "relay")


def confident(modes):
    """Is the best supported disjoint alternative less than a third as strong?"""
    u = modes.expected(1.05, 2.5)
    j = int(u.argmax())
    other = u[modes.d2[j] >= 2.25**2]
    return bool(not len(other) or 3.0 * np.max(other) < u[j])


class Run:
    """One case. Sharing across study arms is disabled for latency measurements."""

    def __init__(self, system, get, rank, force):
        self.system, self.get = system, get
        self.rank, self.force = rank, force
        self.guard = sluice.Clearance(system)
        self.field = eddy.Field(system)
        self.regions = {}
        self.poses = {}

    def modes(self, name):
        if name not in self.regions:
            pieces = [self.get(n) for n in CONFIG[name]]
            points = np.concatenate([p for p, _ in pieces])
            scores = np.concatenate([x for _, x in pieces]) @ self.rank
            self.regions[name] = ford.Modes.select(self.system, points, scores)
        return self.regions[name]

    def resolve(self, profile):
        if profile in CONFIG:
            return profile
        if profile in ("tide", "relay"):
            if confident(self.modes("first")):
                return "first"
            return "jade" if profile == "tide" else "duet"
        raise ValueError("Unknown budget")

    def predict(self, profile):
        name = self.resolve(profile)
        if name not in self.poses:
            _, _, mean = jade.choose(self.system, self.modes(name), "local")
            step = self.field.step(mean, self.force, 1.0)
            self.poses[name] = wick.ease(
                self.system, self.guard.retract(step, 0.80), self.guard
            )
        return self.poses[name]


def predict(item):
    case, out, control = item
    system, xyz, x = pools.inputs(case)
    inputs = {}
    start = 0
    for name, r, _ in case.heads:
        end = start + r["poses"]
        inputs[name] = (xyz[start:end], x[start:end])
        start = end
    if start != len(xyz) or set(inputs) != set(SEARCH):
        raise ValueError("Wrong pool counts")
    run = Run(system, inputs.__getitem__, case.rank, case.force)
    pts = np.stack([run.predict(n) for n in PROFILES])
    prior = read_case(case.root / "paired-ring", control)["xyz"][0]
    if case.key != control["id"] or not np.array_equal(prior, run.predict("jade")):
        raise ValueError("Jade mismatch")
    return course.save(
        run.guard,
        out,
        case.key,
        case.fold,
        pts,
        stop=run.resolve("tide") == "first",
    )


def verified(t, root):
    requests, meta = pools.roster(t, root, tuple(SEARCH))
    for key, settings in SEARCH.items():
        if load(root / key / "manifest.json")["settings"] != settings:
            raise ValueError("Different search budget")
    return requests, meta


def run(kit, root, out, workers):
    with Training(kit) as t:
        requests, meta = verified(t, root)
        previous = read_jobs(root / "paired-ring")
        out.mkdir(exist_ok=False)
        rows = run_jobs(
            [(r, out, c) for r, c in zip(requests, previous, strict=True)],
            predict,
            out,
            workers,
        )
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Missing training rows")
        write(
            out / "manifest.json",
            dict(
                **meta,
                settings=SEARCH,
                source=sha(__file__),
                names=PROFILES,
                jobs_sha256=digest(rows),
                coefficients=679,
            ),
        )
        for task in ("cross", "redock"):
            flags = [r["stop"] for r in rows if t.data.rows[r["id"]]["task"] == task]
            print(task, "early exit", sum(flags), "of", len(flags))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=8)
    run(**vars(p.parse_args()))
