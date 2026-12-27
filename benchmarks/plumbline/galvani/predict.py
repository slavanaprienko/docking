"""Vote on exactly the original Meridian nominations, then move the chosen pose."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from benchmarks.pareto.stage import sha
from benchmarks.plumbline.generate import ROSTER
from benchmarks.plumbline.waterline import SEARCH
from docking.plumbline.basins import Basins
from docking.plumbline.engine import BINARY
from docking.plumbline.rank import rule
from docking.plumbline.spindrift import move

from .fields import names
from .fit import FITS, MARGIN, RIDGE
from .native import models
from .sample import LIMIT, PARTS, select


# No optimization in these substitutions. A single fitted coefficient vector
# measures the contribution of changing just the receptor features.
SUBSTITUTIONS = {
    "fixed_charges": ("amber", "flipped"),
    "no_flips": ("titrate", "oriented"),
    "initial_h": ("titrate", "built"),
    "initial_both": ("amber", "built"),
}
METHODS = ("meridian", *FITS, *SUBSTITUTIONS)


@dataclass(frozen=True)
class Equation:
    needs: tuple
    columns: tuple
    residual: np.ndarray
    contact: np.ndarray | None

    def score(self, arrays):
        control = arrays["score"]
        if not all(arrays["supplied"][k] for k in self.needs):
            return control, True
        out = control.astype(float, copy=True)
        if self.contact is not None:
            out += np.einsum("ij,j->i", arrays["base"], self.contact)
        if self.columns:
            out += np.einsum("ij,j->i", arrays["field"][:, self.columns], self.residual)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite analytical prediction")
        return out, False


def compile_equations(data, contact):
    if tuple(data) != tuple(FITS):
        raise ValueError("Changed comparison arms")
    field = names(PARTS)
    equations = {}
    for method in METHODS[1:]:
        source = "combined" if method in SUBSTITUTIONS else method
        refit, groups = FITS[source]
        model = data[source]
        use = SUBSTITUTIONS.get(method, groups)
        keys = names(groups)
        values = model["deltas"]
        expected = (*contact, *keys) if refit else keys
        if (
            refit != model["refit"]
            or tuple(model["groups"]) != groups
            or tuple(values) != expected
            or model["parameters"] != 498 + len(keys)
            or not np.isfinite(list(values.values())).all()
            or [k.split(".", 1)[1] for k in names(use)]
            != [k.split(".", 1)[1] for k in keys]
        ):
            raise ValueError("Unexpected terms for " + method)
        equations[method] = Equation(
            tuple(PARTS.index(p) for p in PARTS if p in (*groups, *use)),
            tuple(field.index(k) for k in names(use)),
            np.array([values[k] for k in keys], float),
            np.array([values[k] for k in contact], float) if refit else None,
        )
    return equations


def load(root, weights, limit=None):
    """Check the sealed training membership, search and analytical basis."""
    path, membership = root / "models.json", root / "membership.txt"
    expected = [sha(p) + "  " + p.name for p in (path, membership)]
    if (root / "seal.sha").read_text().splitlines() != expected:
        raise ValueError("Changed calibration")
    data = json.loads(path.read_bytes())
    record = data["spec"]
    members = membership.read_text().splitlines()
    train = select("train", limit)
    picked = set(members)
    listed = [r for r in train if r["pair"] in picked]
    if (
        record["roster"] != ROSTER
        or record["selection"] != sha(membership)
        or record["count"] != len(members)
        or not members
        or len(members) + sum(record["skipped"].values()) != len(train)
        or members != [r["pair"] for r in listed]
        or len(picked) != len(members)
        or len({r["family"] for r in listed}) != record["families"]
        or record["provider"] != sha(Path(__file__).with_name("fit.py"))
        or data["ridge"] != RIDGE
        or data["margin"] != MARGIN
    ):
        raise ValueError("Not the registered training population")
    src = record["source"]
    weights_map = models(weights)
    contact = tuple(weights_map["lugsail"].weights)
    required = dict(
        roster=ROSTER,
        panel="train",
        n=len(train),
        limit=LIMIT,
        contact=list(contact),
        analytical=list(names(PARTS)),
        search=sha(BINARY),
        width=rule("mode").width,
        weights={k: sha(weights / (k + ".json")) for k in weights_map},
        code={
            k: sha(Path(__file__).with_name(k + ".py"))
            for k in ("sample", "fields", "reservoir")
        },
        **SEARCH,
    )
    if any(src.get(k) != v for k, v in required.items()):
        raise ValueError("Training and prediction designs differ")
    return src, weights_map, compile_equations(data["models"], contact)


def vote(graph, arrays, equations, *, methods=METHODS):
    """Use the original contact score for nomination, including the cofactor wall.

    Put the nominated poses back into search order before stable sorting. This
    preserves the release tie break, including ties in the neighborhood vote.
    """
    ids = arrays["ids"]
    n = len(ids)
    if n < 1 or n > LIMIT or len(set(ids)) != n or rule("mode").limit != LIMIT:
        raise ValueError("Invalid nomination set")
    first = np.argsort(ids)
    xyz, corrected = arrays["xyz"][first], arrays["corrected"][first]
    policy = rule("mode")
    distance = None
    output = {}
    for key in methods:
        if key == "meridian":
            score, missing = arrays["score"], False
        else:
            score, missing = equations[key].score(arrays)
        if missing:
            output[key] = (*output["meridian"][:2], True)
            continue
        scores = score[first]
        bank = Basins(xyz, scores, graph=graph, limit=LIMIT)
        members = bank.ids
        # Symmetry-aware distances are the same up to a permutation. Only
        # the soft vote and the order of the score-weighted motion change.
        if distance is None:
            order = np.argsort(members)
            distance = bank.distance2[np.ix_(order, order)]
        else:
            bank.distance2 = distance[np.ix_(members, members)]
        chosen = int(np.argmax(bank.free_energy(policy)))
        position = int(np.flatnonzero(members == chosen)[0])
        point = move(graph, corrected[members], scores[members], position)
        output[key] = int(ids[first[chosen]]), point, False
    return output
