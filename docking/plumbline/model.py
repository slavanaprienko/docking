"""Read and score one named global coefficient vector. No model registry."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from .basis import VERSION, Terms
from .laws import project, FAMILIES

CAP = 999


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate score term")
    return result


@dataclass(frozen=True)
class Score:
    family: str
    use_box: bool
    weights: dict[str, float]

    def __post_init__(self):
        if self.family not in FAMILIES or type(self.use_box) is not bool:
            raise ValueError("Invalid scoring family or box policy")
        if not 1 <= len(self.weights) <= CAP:
            raise ValueError("Outside the fitted parameter budget")
        if any(
            not isinstance(key, str)
            or type(w) not in (float, int)
            or not math.isfinite(w)
            or abs(w) > 1.0e6
            for key, w in self.weights.items()
        ):
            raise ValueError("Invalid Plumbline coefficient")

    def __call__(self, terms: Terms):
        terms = project(terms, self.family, self.use_box)
        if set(self.weights) != set(terms.names) or len(self.weights) != len(terms.names):
            raise ValueError("Incompatible Plumbline basis")
        result = np.einsum(
            "ij,j->i", terms.matrix, np.array([self.weights[n] for n in terms.names], np.float64)
        )
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite Plumbline score")
        return result

    def save(self, path):
        spec = dict(version=VERSION, family=self.family, use_box=self.use_box, weights=self.weights)
        Path(path).write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as stream:
            raw = stream.read(131073)
        if len(raw) > 131072:
            raise ValueError("Oversized Plumbline score")
        spec = json.loads(raw, object_pairs_hook=_unique)
        if (
            not isinstance(spec, dict)
            or set(spec) != {"version", "family", "use_box", "weights"}
            or spec["version"] != VERSION
            or not isinstance(spec["weights"], dict)
        ):
            raise ValueError("Invalid Plumbline score file")
        return cls(spec["family"], spec["use_box"], spec["weights"])
