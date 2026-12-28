"""Jade. A small energy score, local pose agreement and a projected force step."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np

from docking.tributary import chemistry, eddy, observables, output, sampling
from . import cairn, ford, sluice, sounding, wick


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def vector(source, names):
    if set(source) != set(names) or len(source) != len(names):
        raise ValueError("Different energy or force vocabulary")
    values = np.asarray([source[name] for name in names], dtype=np.float64)
    if values.shape != (len(names),) or not np.isfinite(values).all():
        raise ValueError("Expected finite scalar coefficients")
    return values


def choose(system, modes, policy):
    """Identify the winning region before any force calculation."""
    if policy == "local":
        utility = modes.expected(1.05, 2.5)
        j = int(utility.argmax())
        return j, utility, modes.mean(system, j, 1.25, 2.0)
    if policy == "strong":
        utility = modes.expected(1.65, 3.5)
        j = int(utility.argmax())
        return j, utility, modes.points[j]
    raise ValueError("Unknown neighborhood policy")


@dataclass(frozen=True)
class Prediction:
    sdf: str
    decision: dict


def decide(system, xyz, raw, coefficients, force, policy, *, hydrogens=False):
    design = cairn.reduce_pairs(raw)
    scores = design @ coefficients
    modes = ford.Modes.select(system, xyz, scores)
    j, utility, x = choose(system, modes, policy)
    idx = int(modes.indices[j])
    suggested = eddy.Field(system).step(x, force, 1.0)
    guard = sluice.Clearance(system)
    safe = guard.retract(suggested, 0.80)
    final = wick.ease(system, safe, guard) if hydrogens else safe
    if not np.isfinite(final).all():
        raise ValueError("Invalid pose")
    terms = {
        name: float(v)
        for name, v in zip(sounding.names(), design[idx] * coefficients, strict=True)
        if v
    }

    def movement(a, b):
        return float(np.linalg.norm(b - a) / np.sqrt(len(a)))

    detail = dict(
        seed_pose=idx + 1,
        highest_score_pose=int(modes.indices[0]) + 1,
        candidate_score_rank=j + 1,
        candidates=len(xyz),
        neighbors=len(modes.indices),
        estimated_support=float(utility[j]),
        movement_angstrom=dict(
            neighborhood=movement(xyz[idx], x),
            force=movement(x, suggested),
            clearance=movement(suggested, safe),
            hydrogen_contacts=movement(safe, final),
            total=movement(xyz[idx], final),
        ),
        search_energy=float(raw[idx, 0]),
        linear_score=float(scores[idx]),
        linear_terms=terms,
    )
    return final, detail


class Engine:
    """Accept three molecular inputs. Do not read other examples at inference."""

    def __init__(self, model=None):
        path = (
            Path(model) if model is not None else Path(__file__).with_name("jade.json")
        )
        record = json.loads(path.read_bytes())
        self.candidate = record.pop("candidate")
        if fingerprint(record) != self.candidate:
            raise ValueError("Model digest mismatch")
        if (
            record["format"] != "jade/1"
            or record["provenance"].get("role") != "train"
            or record["provenance"].get("scope") != "complete"
            or record["provenance"]["cases"] != 4469
        ):
            raise ValueError("Expected a complete Headwaters training fit")
        self.score = vector(record["score"], sounding.names())
        self.force = vector(record["force"], eddy.names())
        if len(self.score) + len(self.force) != 679:
            raise ValueError("Unexpected coefficient count")
        self.search = [sampling.budget(s, 0) for s in record["search"]]
        if (
            not self.search
            or len(self.search) > 4
            or len(set(s["seed"] for s in self.search)) != len(self.search)
            or self.search != record["search"]
        ):
            raise ValueError("Expected distinct searches with constant budgets")
        self.hydrogens = record["hydrogens"]
        if type(self.hydrogens) is not bool:
            raise ValueError("Expected a hydrogen correction setting")
        self.policy = record["policy"]
        if self.policy not in ("local", "strong"):
            raise ValueError("Unknown neighborhood policy")

    def predict(self, protein, query, box):
        system = chemistry.prepare(protein, query, box)
        pocket = system.native()
        pools = [pocket.search(**spec) for spec in self.search]
        raw = np.concatenate([observables.measure(pocket, pool)[0] for pool in pools])
        xyz = np.concatenate([pool["xyz"] for pool in pools])
        final, detail = decide(
            system,
            xyz,
            raw,
            self.score,
            self.force,
            self.policy,
            hydrogens=self.hydrogens,
        )
        detail.update(
            engine="jade",
            candidate=self.candidate,
            policy=self.policy,
            hydrogens=self.hydrogens,
            atoms=len(system.ligand),
            torsions=len(system.hinges),
            attempts=sum(int(p["attempts"]) for p in pools),
            searches=[
                dict(**s, retained=len(p["xyz"]))
                for s, p in zip(self.search, pools, strict=True)
            ],
        )
        return Prediction(output.as_sdf(system.mol, final, engine="jade"), detail)
