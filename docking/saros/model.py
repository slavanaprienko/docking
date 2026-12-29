"""Run a frozen search, compare the credible orientations and return a first pose."""

from dataclasses import dataclass
import numpy as np
from scipy.special import softmax

from docking.keystone import (
    truss,
    studio,
    trellis,
    dovetail,
    filament,
    resonance,
    skin,
    sites,
)
from docking.rapids import ford, sluice, cairn
from docking.tributary import chemistry, eddy, output
from . import assembly, support, starts, require, libration, rings, response


KEEP = [*resonance.ACTIVE, *range(373, 693)]


def vector(record, n):
    z = np.asarray(record, float)
    require(
        z.shape == (n,) and np.isfinite(z).all(), "Invalid fitted coefficient vector"
    )
    return z


WIDTHS = {"smooth": 358, "balance": 330, "kepler": 358}


def weights(model):
    require(set(model) == {"base", "motion", *WIDTHS}, "Unexpected Saros coefficients")
    base = model["base"]
    require(
        set(base) == {"energy", "force", "selector"} and len(base["selector"]) == 84,
        "Unexpected base model",
    )
    vector(list(base["selector"].values()), 84)
    return {key: vector(model[key], size) for key, size in WIDTHS.items()}


@dataclass
class Block:
    points: np.ndarray
    x: np.ndarray
    roles: np.ndarray
    rank: np.ndarray
    scores: np.ndarray
    columns: list


def search(system, model):
    for chosen, config in starts.batches(system):
        xyz, terms, names, pools = studio.candidates(system, chosen, config)
        extra, y = trellis.measure(system, xyz)
        x = np.column_stack((terms, y))
        columns = truss.schema(names + extra)
        weight = model["base"]["energy"]
        require(set(weight) == set(columns), "Unexpected energy terms")
        rank = truss.expand([weight[k] for k in columns])
        scores = x @ rank
        roles = np.repeat(np.arange(6), [len(q["xyz"]) for q in pools.values()])
        yield Block(xyz, x, roles, rank, scores, columns)


def pool(parts):
    first = parts[0]
    require(
        all(
            p.columns == first.columns and np.array_equal(p.rank, first.rank)
            for p in parts
        ),
        "Inconsistent search configuration",
    )
    return Block(
        np.concatenate([p.points for p in parts]),
        np.concatenate([p.x for p in parts]),
        np.concatenate([p.roles for p in parts]),
        first.rank,
        np.concatenate([p.scores for p in parts]),
        first.columns,
    )


class Comparison:
    def __init__(self, system, model):
        self.s = system
        self.model = model
        self.field = eddy.Field(system)
        self.guard = sluice.Clearance(system)
        self.potential = libration.Potential(system)
        self.pocket = system.native()
        self.force = vector(model["base"]["force"], 306)
        self.beta = vector(model["motion"], libration.WIDTH)
        self.weights = weights(model)

    def measure(self, points):
        primary, _ = self.pocket.measurements(
            points,
            np.zeros((len(points), 2)),
            np.zeros((len(points), len(self.s.hinges))),
        )
        x = np.column_stack(
            (
                cairn.reduce_pairs(primary.astype("f")),
                sites.measure(self.s, points)[1],
                skin.measure(self.s, points)[1],
                trellis.measure(self.s, points)[1],
            )
        )
        return x.astype("f", copy=False)

    def describe(self, block):
        """Describe well separated orientations from the combined search."""
        x, z, roles = block.x, block.scores, block.roles
        modes = ford.Modes.select(self.s, block.points, z)
        take = dovetail.regions(modes, 9)
        ids = modes.indices[take]
        _, moved, safe, fixed = dovetail.placements(
            self.s, self.field, self.guard, modes, take, self.force
        )
        current = self.measure(fixed)
        corrected = z[ids] + (current - x[ids])[:, KEEP] @ block.rank[KEEP]
        delta = np.stack([self.field.step(p, self.force, 1.0) for p in fixed])
        data = np.column_stack(
            (
                support.diagnostics(modes, take, x, ids, z),
                corrected,
                np.linalg.norm(safe - moved, axis=2).max(1),
                [self.guard.gap(p) for p in fixed],
                dovetail.rms(delta - fixed),
                dovetail.rms(fixed - modes.points[take]),
                current[:, 373:609],
            )
        ).astype("f")
        prior = self.model["base"]["selector"]
        labels = list(dovetail.SIMPLE) + block.columns[357:593]
        old = filament.pick(data, labels, prior, 5)
        cols = [i for i, c in enumerate(labels) if c in prior]
        require(len(cols) == 83, "Missing first-stage features")
        groups = response.masks(self.s)
        ring = rings.measure(self.s, fixed)[0][:, rings.KEEP]
        test = [
            response.measure(self.potential, p, self.beta, self.guard, groups)
            for p in fixed
        ]
        table = np.column_stack((data[:, cols], ring, test)).astype("f")
        votes = support.observe(
            modes,
            x,
            block.rank,
            roles,
            self.potential.batch(modes.points, False)[0],
            self.beta,
        )
        anchor, q, v = support.factors(
            votes[None].astype("f").astype(float),
            modes.d2[None, take].astype("f").astype(float),
            take[None],
        )
        features = np.column_stack((table, anchor[0], (q @ v)[0]))
        design = np.column_stack((np.arange(len(fixed)) != 0, features))
        return design, old, q, v, fixed

    def correct(self, fixed):
        return np.stack(
            [self.potential.adjust(p, self.beta, self.guard) for p in fixed]
        )

    def predict(self, block):
        design, old, q, v, fixed = self.describe(block)
        pick, p = choose(design - design[:1], old, q, v, self.weights)
        points = self.correct(fixed[: len(p)])
        return assembly.movement(self.s, self.guard, points, pick, p)


def choose(matrix, old, q, v, weights):
    z = matrix[:5, :330] @ weights["balance"]
    b = assembly.decide(z, old, 1.25)
    smooth = matrix @ weights["smooth"]
    s = assembly.decide(smooth[:5], old, 0.5)
    beta = weights["kepler"]
    a = support.perturb(v, q[:, :5], beta[331:])[0]
    raw = matrix[:5, :331] @ beta[:331] + (a - a[0])
    k = assembly.decide(raw, old, 1.25)
    pick = b if b in (s, k) else (s if k == s else old)
    return pick, (softmax(z) + softmax(raw) + softmax(smooth[:5])) / 3


def position(s, model):
    return Comparison(s, model).predict(pool(list(search(s, model))))


def predict(protein, query, box, model):
    s = chemistry.prepare(protein, query, box)
    xyz = position(s, model)
    require(
        xyz.shape == (len(s.ligand), 3) and np.isfinite(xyz).all(), "Invalid output"
    )
    return output.as_sdf(s.mol, xyz, engine="saros")
