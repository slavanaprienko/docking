"""Audit the six searches from retained raw candidates to physical first poses.

This is a training-only failure census, never a training feature or prediction.
There is no assumption that the motion field preserves the RMSD verdict.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, digest, sha, load, write
from research.keystone import sheet
from . import apogee, capsule, eclipse, equinox, observatory, polaris
from .samples import require


def initial(t, base, deep):
    _, _, labels, _, proof = equinox.verified(t, base, base / "equinox.json")
    p = load(base / "eclipse-pred.json")
    moved, _ = apogee.data(base, check=True)
    require(
        p["data"] == t.provenance()
        and p["sealed"] == digest(p["choices"])
        and p["weights"] == proof
        and p["source"] == sha(eclipse.__file__),
        "Unknown raw predictions",
    )
    rows = []
    for r, item, j, adjusted in zip(
        labels, p["choices"], deep.check, moved, strict=True
    ):
        d = capsule.get(base / "quadrant", r)["d"]
        take = item["picks"]
        ranks = take["top48.reach"]
        pos = np.asarray(take["orientations.reach.9"])
        indices = deep.grid[j, :9]
        indices = indices[indices >= 0]
        require(
            np.array_equal(deep.raw[indices], pos)
            and len(d) == sum(item["counts"])
            and np.isfinite(d).all()
            and set(pos) <= set(ranks)
            and take["vote.reach"] == [pos[0]],
            "Mismatch in physical candidate ancestry",
        )
        before = d[pos]
        after = np.asarray(adjusted["poses"][: len(pos)])
        s = deep.choice[j]
        rows.append(
            [
                d.min(),
                d[ranks].min(),
                before.min(),
                before[:5].min(),
                after.min(),
                after[:5].min(),
                before[0],
                after[0],
                before[s],
                after[s],
            ]
        )
    return np.asarray(rows).T


def census(d, v, y, chosen, rows, cutoff):
    pool, top, modes, five, adjusted, after5, vote, moved, source, final = d <= cutoff
    idx = np.arange(len(y))
    best = v[idx, chosen]
    first = v[:, 0]
    valid = v[:, :9].any(axis=1)
    legal = v[:, :5].any(axis=1)
    total = v.any(axis=1)
    require(
        np.array_equal(best, y)
        and not np.any(
            (valid & ~adjusted)
            | (legal & ~after5)
            | (modes & ~top)
            | (top & ~pool)
            | (best & ~legal)
            | (five & ~modes)
            | (first & ~moved)
            | (best & ~final)
        ),
        "Inconsistent first poses",
    )

    def count(mask):
        return int(mask[rows].sum())

    def exchange(a, b):
        return dict(
            before=count(a), after=count(b), gained=count(~a & b), lost=count(a & ~b)
        )

    # First matching reason wins. These are disjoint, unlike the exchanges.
    reasons = {}
    remain = ~y
    for k, mask in (
        ("other_top5", legal),
        ("other_top9", valid),
        ("only_shorter_search", total),
        ("moved_near_but_invalid", adjusted),
        ("near_mode_before_motion", modes),
        ("near_in_48", top),
        ("only_in_pool", pool),
        ("no_near_placement", ~pool),
    ):
        reasons[k] = count(remain & mask)
        remain = remain & ~mask
    require(not remain.any() and sum(reasons.values()) == count(~y), "Unaccounted miss")
    return dict(
        cases=len(rows),
        hits=count(y),
        misses=reasons,
        transitions=dict(
            initial_filter=exchange(pool, top),
            distinct_modes=exchange(top, modes),
            motion_of_nine=exchange(modes, adjusted),
            checks_of_nine=exchange(adjusted, valid),
            motion_of_five=exchange(five, after5),
            checks_of_five=exchange(after5, legal),
            motion_of_leader=exchange(vote, moved),
            checks_of_leader=exchange(moved, first),
            switch=exchange(first, y),
            selected_motion=exchange(source, final),
            checks_of_selection=exchange(final, best),
            other_lists=exchange(valid, total),
        ),
    )


def inspect(kit, base, train, jade, dest):
    with Training(kit) as t:
        s, _, deep, old = polaris.study(t, base, features=False)
        hit, strict, control, _ = observatory.combine(
            t, base, jade, train, s, deep, old
        )
        d = initial(t, base, deep)
        idx = s.choice[s.check]
        require((idx < 5).all(), "Selector capacity changed")
        totals = {}
        for label, (rows, _, _) in sheet.masks(t).items():
            totals[label] = dict(
                joint=census(d, hit, control, idx, rows, 2.0),
                strict=census(
                    d, strict, strict[np.arange(len(idx)), idx], idx, rows, 1.0
                ),
            )
            print(label, totals[label]["joint"])
        write(
            dest,
            dict(training=digest(t.provenance()), code=sha(__file__), results=totals),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "train", "jade", "dest"):
        p.add_argument(key, type=Path)
    inspect(**vars(p.parse_args()))
