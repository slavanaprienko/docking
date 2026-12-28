"""Chorus. Use independent searches to tell recurring orientations from outliers.

Stack is the larger-search control. Chorus normalizes evidence separately
within each search. Trio uses the same rule with fewer repetitions. Accord
emphasizes consistent support and Soloists lets just one pose per run vote.
"""

from functools import cached_property
from pathlib import Path
import argparse
import numpy as np

from docking.rapids import ford, jade, sluice, wick
from docking.tributary import eddy
from .budgets import SEARCH as SPEC

SEEDS = (157, 313, 479, 659, 839)
SEARCH = {
    "first": SPEC["first"],
    "reach": SPEC["reach"],
    **{f"voice{s}": dict(SPEC["reach"], seed=s) for s in SEEDS},
}
METHODS = ("jade", "trio", "stack", "chorus", "accord", "soloists")


class Chorus:
    """Group the modes from independent searches by symmetry-aware proximity."""

    def __init__(self, system, parts):
        self.system = system
        self.groups = [
            ford.Modes.select(system, positions, scores) for positions, scores in parts
        ]
        if len(self.groups) < 2:
            raise ValueError("Chorus requires multiple searches")
        self.starts = np.cumsum([0] + [len(g.indices) for g in self.groups[:-1]])
        positions = np.concatenate([g.points for g in self.groups])
        self.d2 = ford.pair_distances(positions, system.symmetry)
        # The weights used in coordinate averaging have a slightly different
        # temperature from the weights used in choosing an orientation.
        log_weights = np.concatenate(
            [np.log(g.weights(2.0)) / 2.0 for g in self.groups]
        )
        self.modes = ford.Modes(
            positions, np.arange(len(positions)), log_weights, self.d2
        )

    @cached_property
    def support(self):
        # One column for each search, independently normalized to unit mass.
        p = np.concatenate([g.weights(2.5) for g in self.groups])
        evidence = p[None, :] * np.exp(-0.5 * self.d2 / 1.05**2)
        return np.add.reduceat(evidence, self.starts, axis=1)

    @cached_property
    def delegates(self):
        return self.starts + np.asarray(
            [g.expected(1.05, 2.5).argmax() for g in self.groups]
        )

    def choose(self, method):
        if method in ("chorus", "trio"):
            values = self.support.mean(axis=1)
        elif method == "accord":
            values = np.mean(np.log(0.03 + self.support), axis=1)
        elif method == "soloists":
            dist = self.d2[:, self.delegates]
            values = np.exp(-0.5 * dist / 1.05**2).mean(axis=1)
        else:
            raise ValueError("Unknown consensus")
        return int(values.argmax())

    def mean(self, method):
        return self.modes.mean(self.system, self.choose(method), 1.25, 2.0)


class Panel:
    def __init__(self, system, parts, force):
        self.system = system
        self.parts = parts
        self.guard = sluice.Clearance(system)
        self.field = eddy.Field(system)
        self.force = force

    @cached_property
    def chorus(self):
        return Chorus(self.system, self.parts)

    def predict(self, method):
        if method == "jade" or method == "stack":
            p = self.parts[:2] if method == "jade" else self.parts
            modes = ford.Modes.select(
                self.system,
                np.concatenate([v[0] for v in p]),
                np.concatenate([v[1] for v in p]),
            )
            avg = jade.choose(self.system, modes, "local")[2]
        elif method == "trio":
            if len(self.parts) < 3:
                raise ValueError("Missing Trio search")
            avg = Chorus(self.system, self.parts[:3]).mean(method)
        else:
            avg = self.chorus.mean(method)
        proposed = self.field.step(avg, self.force, 1.0)
        return wick.ease(self.system, self.guard.retract(proposed, 0.80), self.guard)


def partition(parts, rank):
    """Keep Jade's exact matrix multiply for the first two searches."""
    if len(parts) < 2:
        raise ValueError("Expected both baseline searches")
    (a, x), (b, y) = parts[:2]
    control = np.concatenate((x, y)) @ rank
    out = [(a, control[: len(a)]), (b, control[len(a) :])]
    return out + [(z, w @ rank) for z, w in parts[2:]]


def process(job):
    from research.rapids import course
    from research.tributary.sample import read_case
    from . import pools

    request, previous, out = job
    system, xyz, x = pools.inputs(request)
    spans = np.cumsum([0] + [v["poses"] for _, v, _ in request.heads])
    if spans[-1] != len(xyz) or [s for s, _, _ in request.heads] != list(SEARCH):
        raise ValueError("Missing searches")
    parts = [(xyz[a:b], x[a:b]) for a, b in zip(spans[:-1], spans[1:], strict=True)]
    panel = Panel(system, partition(parts, request.rank), request.force)
    points = np.stack([panel.predict(n) for n in METHODS])
    if previous["id"] != request.key or not np.array_equal(
        points[0], read_case(request.root / "paired-ring", previous)["xyz"][0]
    ):
        raise ValueError("Jade mismatch")
    c = panel.chorus
    where = c.choose("chorus")
    return course.save(
        panel.guard,
        out,
        request.key,
        request.fold,
        points,
        votes=int((c.d2[where, c.delegates] <= 2.0**2).sum()),
        confidence=float(c.support[where].mean()),
    )


def verified(t, root):
    from research.tributary.kit import load
    from . import pools

    requests, evidence = pools.roster(t, root, tuple(SEARCH))
    for name, spec in SEARCH.items():
        if load(root / name / "manifest.json")["settings"] != spec:
            raise ValueError("Changed search specification")
    if len({p["coordinates"] for p in evidence["pools"].values()}) != len(SEARCH):
        raise ValueError("Duplicate samples")
    return requests, evidence


def run(kit, root, out, workers):
    from research.tributary.kit import Training, digest, sha, write
    from research.tributary.sample import read_jobs, run_jobs

    with Training(kit) as t:
        requests, meta = verified(t, root)
        control = read_jobs(root / "paired-ring")
        out.mkdir(exist_ok=False)
        jobs = [(r, c, out) for r, c in zip(requests, control, strict=True)]
        rows = run_jobs(jobs, process, out, workers)
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete predictions")
        write(
            out / "manifest.json",
            dict(
                **meta,
                source=sha(__file__),
                settings=SEARCH,
                names=METHODS,
                coefficients=679,
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=10)
    run(**vars(p.parse_args()))
