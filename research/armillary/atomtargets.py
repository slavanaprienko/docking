"""Assign atom errors on the training side after Parhelion seals the features.

Use a single permutation for the whole query. The graph maps for this
auxiliary target preserve chirality. The primary measure continues to use
the pinned benchmark's RMSD, including its treatment of terminal groups.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from research.tributary.kit import Training, digest, load, sha, write
from docking.tributary import chemistry
from . import parhelion
from .samples import require


def errors(positions, target, maps):
    require(
        positions.ndim == 3
        and positions.shape[1:] == target.shape
        and target.shape[1] == 3
        and len(maps) > 0
        and np.isfinite(positions).all()
        and np.isfinite(target).all(),
        "Invalid placements",
    )
    n, m, _ = positions.shape
    best = np.full(n, np.inf)
    d = np.full((n, m), np.nan)
    for perm in maps:
        require(np.array_equal(np.sort(perm), np.arange(m)), "Invalid correspondence")
        distance = np.square(positions - target[perm]).sum(axis=2)
        rms = distance.mean(1)
        change = rms < best
        d[change] = distance[change]
        best[change] = rms[change]
    return np.sqrt(d)


def source(stamp):
    return dict(study=stamp, code=sha(__file__))


def run(kit, base, out):
    with Training(kit) as t:
        s, g, nq, off, buf, key = parhelion.read(t, base)
        out.mkdir(exist_ok=False)
        typed = np.full(off[-1], np.nan, np.float32)
        discrepancies = []
        for i, name in enumerate(t.ids):
            blocks = np.flatnonzero((s.case == i) & (~s.held))
            if not len(blocks):
                continue
            query = t.inputs(name)[1]
            graph, indices = t.targets.molecule(query)
            ids, xyz = t.targets.map_coordinates(query, t.data.read(name, "truth.sdf"))
            require(
                indices == ids and len(xyz) == nq[blocks[0]],
                "Misordered training graph",
            )
            target = np.array(xyz)
            maps = np.array(chemistry.identities(graph), int)
            for j in blocks:
                a = slice(off[j], off[j + 1])
                data = buf["xyz"][a].reshape(-1, len(xyz), 3)
                wanted = g[j, g[j] >= 0]
                require(
                    len(data) == len(wanted) and np.isfinite(s.d[wanted]).all(),
                    "Held atom supervision",
                )
                values = errors(data, target, maps)
                typed[a] = values.ravel()
                diff = np.sqrt(np.mean(np.square(values), 1)) - s.d[wanted]
                discrepancies.append(diff)
            if (i + 1) % 1000 == 0:
                print(i + 1, flush=True)
        differences = np.concatenate(discrepancies)
        check(s, typed, off)
        dest = out / "errors.npy"
        np.save(dest, typed, allow_pickle=False)
        stats = dict(
            atoms=int(np.isfinite(typed).sum()),
            poses=len(differences),
            alternate=int(np.sum(np.abs(differences) > 1.0e-3)),
            largest=float(np.max(np.abs(differences))),
        )
        print(stats, flush=True)
        write(
            out / "manifest.json",
            dict(source=source(key), counts=stats, archive=sha(dest)),
        )


def check(s, d, off):
    allowed = np.repeat(~s.held, np.diff(off))
    require(
        d.shape == (off[-1],)
        and np.array_equal(~np.isnan(d), allowed)
        and np.isfinite(d[allowed]).all()
        and d[allowed].min() >= 0,
        "Unpermitted auxiliary atom labels",
    )


def read(root, s, off, key):
    meta = load(root / "manifest.json")
    p = root / "errors.npy"
    require(
        meta["source"] == source(key) and meta["archive"] == sha(p),
        "Changed auxiliary labels",
    )
    labels = np.load(p, mmap_mode="r", allow_pickle=False)
    check(s, labels, off)
    return labels, digest(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
