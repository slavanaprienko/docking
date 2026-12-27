"""Explain the first pose in units of the fitted ranking equation."""

from math import fsum, isclose

import numpy as np

from .basis import Terms
from .laws import project


def explain(model, terms, kept, ids, values, scores, *, policy=None, fraction=None):
    """Compare the decision with the strongest rival before neighborhood voting.

    Explain the exact measurements used to rank each pose, including any
    blending or pooling. The reported gap is independent of additive shifts
    in the voted scores. Later geometry changes do not affect this decision.
    """
    selected = rivals(ids, values, scores)
    x = project(Terms(terms.names, terms.matrix[selected]), model.family, model.use_box)
    if set(x.names) != set(model.weights):
        raise ValueError("Decision measurements differ from model inputs")
    weights = np.array([model.weights[k] for k in x.names], dtype=float)
    linear = model(Terms(terms.names, terms.matrix[selected]))
    return report(x, weights, linear, selected, kept, values, scores, policy, fraction)


def rivals(ids, values, scores):
    order = np.argsort(-values, kind="stable")
    first = int(ids[0])
    if first != int(np.argmax(scores)):
        raise ValueError("First pose does not maximize the decision score")
    return [first, *(int(j) for j in order[:2] if j != first)][:2]


def report(x, weights, linear, selected, kept, values, scores, policy, fraction=None):
    """Check the term totals and separate contact, cofactor and vote effects."""
    order = np.argsort(-values, kind="stable")
    products = x.matrix * weights
    poses = []
    for j, i in enumerate(selected):
        total = float(linear[j])
        if not isclose(total, fsum(products[j]), rel_tol=1e-10, abs_tol=1e-9):
            raise ValueError("Contributions disagree with the linear score")
        poses.append(
            dict(
                pool_index=int(kept[i]),
                rank_before_vote=int(np.flatnonzero(order == i)[0]) + 1,
                linear_score=total,
                cofactor_penalty=total - float(values[i]),
                before_vote=float(values[i]),
                decision_score=float(scores[i]),
            )
        )
    gap = None
    if len(poses) == 2:

        def difference(key):
            return poses[0][key] - poses[1][key]

        gap = dict(
            linear=difference("linear_score"),
            cofactor=-difference("cofactor_penalty"),
            vote=difference("decision_score") - difference("before_vote"),
            total=difference("decision_score"),
        )
        if not isclose(fsum(list(gap.values())[:3]), gap["total"], abs_tol=1e-9):
            raise ValueError("Decision gap is inconsistent")
    contributions = []
    for j, key in enumerate(x.names):
        c = products[:, j].tolist()
        contributions.append(
            dict(
                name=key,
                weight=float(weights[j]),
                measurements=x.matrix[:, j].tolist(),
                contributions=c,
                difference=c[0] - c[1] if len(c) == 2 else None,
            )
        )
    contributions.sort(key=lambda v: -abs(v["difference"] or 0.0))
    return dict(
        version=1,
        candidates=len(values),
        winner=poses[0],
        strongest_other_before_vote=poses[1] if len(poses) == 2 else None,
        voting=vars(policy) if policy else None,
        corrected_fraction=fraction,
        gap=gap,
        terms=contributions,
    )
