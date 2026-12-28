"""Independent CPU pose prediction. Read only a fixed artifact and this query's inputs."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from . import chemistry, eddy, forest, observables, output, sampling


def _artifact(root, name, expected):
    path = root / name
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Model digest mismatch in {name}")
    return json.loads(raw)


def _coefficients(source, names):
    if set(source) != {n for n in names if not n.startswith("residue.")}:
        raise ValueError("Unrecognized scoring vocabulary")
    out = np.asarray([source.get(k, 0.0) for k in names], dtype=np.float64)
    if out.shape != (len(names),) or not np.isfinite(out).all():
        raise ValueError("Expected finite scalar coefficients")
    return out


def order(scores, distance, count):
    """Keep the winning pose and greedily cover distinct modes."""
    ranking = np.argsort(-scores, kind="stable")
    selected = []
    for idx in ranking:
        if not selected or np.min(distance[idx, selected]) >= 1.25:
            selected.append(int(idx))
            if len(selected) == count:
                break
    return selected


@dataclass(frozen=True)
class Prediction:
    sdf: str
    decision: dict


class Engine:
    """Load once. Every call constructs a new ligand, force field and random stream."""

    def __init__(self, name, models=None):
        if name not in ("rill", "flint", "canopy"):
            raise ValueError("Choose rill, flint or canopy")
        self.name = name
        self.linear = self.trees = self.correction = None
        root = (
            Path(models) if models is not None else Path(__file__).with_name("models")
        )
        cfg = json.loads((root / "recipe.json").read_bytes())
        if cfg["format"] != "tributary/1" or cfg["study"] != "headwaters/1.0.0":
            raise ValueError("Incompatible engine recipe")
        self.candidate = cfg.pop("candidate")
        serialized = json.dumps(
            cfg, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        if hashlib.sha256(serialized).hexdigest() != self.candidate:
            raise ValueError("The recipe does not match its candidate digest")
        if cfg["provenance"].get("role") != "train":
            raise ValueError("Expected a model fitted on Headwaters training data")
        self.settings = cfg["search"]
        self.config = cfg["profiles"][name]
        files = cfg["sha256"]
        if (
            self.config.get("updates", 0) not in (0, 1)
            or not 0 <= self.config.get("scale", 0) <= 1
            or not 0 <= self.config.get("fraction", 0) <= 1
        ):
            raise ValueError("Invalid correction or score settings")
        if name == "rill":
            return
        self.linear = _coefficients(
            _artifact(root, "flint.json", files["flint.json"]), observables.names()
        )
        if name == "canopy":
            self.trees = forest.Forest(
                _artifact(root, "canopy.json", files["canopy.json"]),
                2 * len(observables.names()) + 11,
            )
        if self.config.get("updates", 0):
            self.correction = _coefficients(
                _artifact(root, "eddy.json", files["eddy.json"]), eddy.names()
            )

    def rank(self, pocket, pool, count):
        if self.name == "rill" and count == 1:
            return [0], -pool["energy"][:, 0], None
        x, d = observables.measure(pocket, pool)
        if self.name == "rill":
            scores = -pool["energy"][:, 0]
        else:
            scores = x @ self.linear
            if self.name == "canopy":
                raw = self.trees.predict(observables.tree_features(x, d))
                scores = forest.blend(scores, raw, self.config["fraction"])
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite scores")
        return order(scores, d, count), scores, x

    def adjust(self, system, pos):
        if self.correction is None:
            return pos
        field = eddy.Field(system)
        for _ in range(self.config["updates"]):
            pos = field.step(pos, self.correction, self.config["scale"])
        return pos

    def predict(self, protein, query, box, *, count=1):
        if not 1 <= count <= 32:
            raise ValueError("Request 1 to 32 poses")
        s = chemistry.prepare(protein, query, box)
        pocket = s.native()
        settings = sampling.budget(self.settings, len(s.hinges))
        pool = pocket.search(**settings)
        selected, scores, x = self.rank(pocket, pool, count)
        details = []
        records = []
        for rank, i in enumerate(selected, 1):
            pos = self.adjust(s, pool["xyz"][i])
            if not np.isfinite(pos).all():
                raise ValueError("Non-finite output coordinates")
            records.append(
                output.as_sdf(s.mol, pos, rank=rank, score=scores[i], engine=self.name)
            )
            details.append(
                dict(
                    rank=rank,
                    search_rank=i + 1,
                    score=float(scores[i]),
                    energy=float(pool["energy"][i, 0]),
                    strain=float(pool["energy"][i, 1]),
                    displacement=float(
                        np.linalg.norm(pos - pool["xyz"][i]) / np.sqrt(len(pos))
                    ),
                )
            )
        decision = dict(
            engine=self.name,
            candidate=self.candidate,
            search=settings,
            atoms=len(s.ligand),
            torsions=len(s.hinges),
            attempts=pool["attempts"],
            candidates=len(scores),
            poses=details,
        )
        if self.linear is not None:
            i = selected[0]
            decision["linear_score"] = float(x[i] @ self.linear)
            decision["linear_terms"] = {
                n: float(a)
                for n, a in zip(observables.names(), x[i] * self.linear)
                if a
            }
        return Prediction("".join(records), decision)
