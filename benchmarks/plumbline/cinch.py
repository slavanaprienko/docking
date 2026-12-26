"""Refit Lanyard with mechanical terms and a small polar contact budget.

Use the same training candidates as the independent Stays and Grapnel fits.
Cove nominated those candidates before labels were computed. At inference
each equation nominates its own candidates and needs no other pose scorer.
"""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path

import numpy as np

from docking.plumbline import capstan, clasp
from docking.plumbline.basis import Terms
from docking.plumbline.catenary import strain
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import RULES, parameter_count
from . import backstay
from .generate import roster
from .regatta import optimize


def extend(case, xyz, mechanical, *, polar):
    """Insert the 34 internal terms before the motion descriptors."""
    n = len(capstan.TAFFRAIL)
    if mechanical.names[-n:] != capstan.TAFFRAIL or len(xyz) != len(mechanical.matrix):
        raise ValueError("Expected matched starting poses and contact moments")
    internal = strain(case.graph, xyz)
    terms = Terms(
        mechanical.names[:-n] + internal.names + capstan.TAFFRAIL,
        np.column_stack(
            [mechanical.matrix[:, :-n], internal.matrix, mechanical.matrix[:, -n:]]
        ),
    )
    if polar:
        terms = clasp.attach(terms, clasp.measure(case, xyz), cinch=True)
    return terms


def sample(row, *, root, corpus, spec, rule, polar, names):
    if row["split"] != "train":
        raise ValueError("Only training pairs may enter the fit")
    data = backstay.sample(
        row, root=root, spec=spec, rule=rule, fraction=0.0, mechanics=True, no_wake=True
    )
    if data is None:
        return None
    _, matrix, errors, kernel, counts = data
    contacts, extra = capstan.layout(spec["names"], no_wake=True)
    with np.load(root / "candidates" / (row["pair"] + ".npz")) as z:
        if "xyz" not in z:
            raise ValueError("Cinch needs training coordinates from --retain-xyz")
        xyz = z["xyz"]
    case, _ = backstay.request(row, corpus, root)
    terms = extend(case, xyz, Terms(contacts + extra, matrix), polar=polar)
    if terms.names != names or not np.isfinite(terms.matrix).all():
        raise ValueError("Mismatch between training and inference terms")
    return row, terms.matrix, errors, kernel, counts


def fit(args):
    prior = Score.load(args.model)
    force = Leeway.load(args.force)
    settings = json.loads((args.root / "setup.json").read_bytes())
    if settings != backstay.settings(
        args.nominations, args.force, articulated="vang" in settings
    ):
        raise ValueError("Training cache uses a different search, score or field")
    spec = json.loads((args.root / "terms.json").read_bytes())
    names = tuple(spec["names"])
    retained, moments = capstan.layout(names, no_wake=True)
    if (
        Terms(names, np.empty(0)).signature != spec["signature"]
        or set(names) != set(Score.load(args.nominations).weights)
        or len(retained) != 847
        or tuple(prior.weights)[: len(retained)] != retained
        or len(prior.weights) != 881
        or moments != capstan.TAFFRAIL
    ):
        raise ValueError("Expected Cove nominations and the Lanyard strain equation")
    start = capstan.prior(prior, no_wake=True, cinch=args.polar)
    rule = RULES["mode"]
    total = parameter_count(
        start,
        force=force,
        basin="mode",
        drift=True,
        fraction=0,
        current="unbiased",
        cofactors=True,
        strain_guard=True,
    )
    rows = [r for r in roster()[: args.limit] if r["split"] == "train"]
    absent = sum(
        not (args.root / "candidates" / (r["pair"] + ".npz")).is_file() for r in rows
    )
    if not rows or absent > len(rows) * 0.05:
        raise ValueError("Incomplete training cache")
    args.add = ["caravel", "nacre", "cove", "strain", "capstan"]
    if args.polar:
        args.add.append("cinch")
    args.pennant = True
    columns = tuple(start.weights)
    job = partial(
        sample,
        root=args.root,
        corpus=args.corpus,
        spec=spec,
        rule=rule,
        polar=args.polar,
        names=columns,
    )
    optimize(
        args,
        start,
        total,
        rule,
        rows,
        job,
        columns,
        fraction=0.0,
        sampling=backstay.SEARCH,
        nominations=settings["model"],
        missing=absent,
        mechanics=True,
        drift=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in ("root", "corpus", "force", "nominations", "model", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument(
        "--polar", action="store_true", help="Add twelve shared polar terms"
    )
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--ridge", type=float, default=0.15)
    parser.add_argument("--marginal", type=float, default=0.90)
    fit(parser.parse_args())
