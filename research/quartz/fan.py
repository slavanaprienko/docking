"""Fan returns up to nine refined orientations of one query in a known box.

The first orientation uses Jade's local decision. Later orientations must
start at least 2.25 Å away from all earlier choices, accounting for symmetry.
The distances can change during refinement. No structure database is used.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

from docking.rapids import cairn, ford, sluice, wick
from docking.tributary import chemistry, eddy, observables, output, sampling

REACH = dict(seed=71, breadth=256, rounds=8, limit=192, spacing=0.45)
POLICIES = ("distinct", "score", "support")


def choices(modes, policy="distinct", limit=9):
    if type(limit) is not int or not 1 <= limit <= 9:
        raise ValueError("Choose a limit between one and nine")
    if policy not in POLICIES:
        raise ValueError("Unknown orientation policy")
    if policy == "score":
        return list(range(min(len(modes.indices), limit)))
    order = np.argsort(-modes.expected(1.05, 2.5), kind="stable")
    if policy == "support":
        return order[:limit].tolist()
    keep = []
    for j in order:
        if all(modes.d2[j, i] >= 2.25**2 for i in keep):
            keep.append(int(j))
            if len(keep) == limit:
                break
    return keep


def refine(system, modes, ids, force):
    field = eddy.Field(system)
    guard = sluice.Clearance(system)
    positions = []
    for j in ids:
        mean = modes.mean(system, j, 1.25, 2.0)
        trial = field.step(mean, force, 1.0)
        final = wick.ease(system, guard.retract(trial, 0.80), guard)
        if not np.isfinite(final).all():
            raise ValueError("Invalid refined pose")
        positions.append(final)
    return np.stack(positions)


def records(mol, positions):
    return "".join(
        output.as_sdf(mol, pt, rank=j, engine="fan")
        for j, pt in enumerate(positions, 1)
    )


@dataclass(frozen=True)
class Fan:
    score: np.ndarray
    force: np.ndarray

    def __post_init__(self):
        for x, n in ((self.score, 373), (self.force, 306)):
            if x.shape != (n,) or not np.isfinite(x).all():
                raise ValueError("Expected the two Jade coefficient vectors")

    def place(self, system, positions, terms, *, limit=9, policy="distinct"):
        modes = ford.Modes.select(system, positions, terms @ self.score)
        return refine(system, modes, choices(modes, policy, limit), self.force)

    def predict(self, protein, query, box, *, limit=9, policy="distinct"):
        system = chemistry.prepare(protein, query, box)
        pocket = system.native()
        pools = [pocket.search(**s) for s in (sampling.STANDARD, REACH)]
        y = np.concatenate([p["xyz"] for p in pools])
        x = np.concatenate([observables.measure(pocket, p)[0] for p in pools])
        pts = self.place(system, y, cairn.reduce_pairs(x), limit=limit, policy=policy)
        return records(system.mol, pts)


def weights(path):
    values = json.loads(path.read_bytes())
    if set(values) != {"score", "force"}:
        raise ValueError("Expected a single fold's score and force arrays")
    return Fan(np.array(values["score"], float), np.array(values["force"], float))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, required=True, help="One preassigned fold fit"
    )
    parser.add_argument("--protein", type=Path, required=True, help="Receptor PDB")
    parser.add_argument(
        "--query", type=Path, required=True, help="One input conformer in SDF"
    )
    parser.add_argument(
        "--box",
        type=Path,
        required=True,
        help="JSON array of center and full side lengths",
    )
    parser.add_argument("--out", type=Path, required=True, help="New SDF path")
    parser.add_argument("--limit", type=int, default=9, choices=range(1, 10))
    parser.add_argument("--policy", choices=POLICIES, default="distinct")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a new output file")
    model = weights(args.weights)
    sdf = model.predict(
        args.protein.read_bytes(),
        args.query.read_bytes(),
        args.box.read_bytes(),
        policy=args.policy,
        limit=args.limit,
    )
    with args.out.open("x") as handle:
        handle.write(sdf)


if __name__ == "__main__":
    main()
