"""Pack the unfitted training searches and their pose neighborhoods for learning.

Only fixed per-query measurements go here. Do not store scores from a fitted
model, even for selecting near neighbors. Each fit requests its own subset.
"""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.sparse import csr_matrix

from docking.rapids import sounding, ford
from research.quartz import pools
from research.tributary.kit import Training, sha, load, write, digest
from . import library


def create(kit, root, out, families, neighbors):
    with Training(kit) as t:
        start = monotonic()
        jobs, meta = pools.roster(t, root)
        sources = {}
        records = []
        names = []
        for stage in pools.POOLS:
            n, terms, sources[stage] = library.extra(t, root, stage, families)
            if records and names != n:
                raise ValueError("Different vocabularies")
            names = n
            records.append(terms)
        labels, proofs = pools.targets(t, root)
        lengths = np.array([[r["poses"] for _, r, _ in job.heads] for job in jobs])
        columns = sounding.names() + names
        out.mkdir(exist_ok=False)
        shape = (int(lengths.sum()), len(columns))

        def target(name, shape, dtype):
            return np.lib.format.open_memmap(
                out / (name + ".npy"), mode="w+", dtype=dtype, shape=shape
            )

        all_x = target("x", shape, "f")
        all_y = target("y", (shape[0],), "d")
        indices = target("indices", (shape[0], neighbors), "i")
        squared = target("squared", (shape[0], neighbors), "f")
        pos = 0
        for j, (job, addition) in enumerate(
            zip(jobs, zip(*records, strict=True), strict=True), 1
        ):
            system, xyz, x = pools.inputs(job)
            extra = np.concatenate(
                [library.read(job.key, entries) for entries in addition]
            )
            full = np.column_stack((x, extra))
            y = labels[job.key]
            if not (
                len(y) == len(x) == lengths[j - 1].sum()
                and np.isfinite(full).all()
                and np.isfinite(y).all()
            ):
                raise ValueError("Bad training records")
            group = slice(pos, pos + len(y))
            all_x[group] = full
            all_y[group] = y
            d = ford.pair_distances(xyz, system.symmetry)
            # Enforce self membership even at a tie. Indices are local to one ligand.
            take = min(len(d), neighbors)
            np.fill_diagonal(d, -1)
            ix = np.argpartition(d, take - 1, axis=1)[:, :take]
            best = np.maximum(0.0, np.take_along_axis(d, ix, axis=1))
            indices[group, :take] = ix
            squared[group, :take] = best
            indices[group, take:] = 0
            squared[group, take:] = 1.0e6
            pos += len(y)
            if j % 500 == 0:
                print(j, pos, round(monotonic() - start, 1), flush=True)
        for a in (all_x, all_y, indices, squared):
            a.flush()
        if pos != shape[0]:
            raise ValueError("Incomplete set")
        write(
            out / "manifest.json",
            dict(
                training=t.provenance(),
                names=columns,
                identity=digest(t.ids),
                pools=meta["pools"],
                families=families,
                lengths=lengths.tolist(),
                extra=sources,
                labels=proofs,
                source=sha(__file__),
                distance=sha(ford.__file__),
                neighbors=neighbors,
                artifacts={a.name: sha(a) for a in sorted(out.glob("*.npy"))},
            ),
        )
        print(pos, shape[1], "columns", round(monotonic() - start, 2), flush=True)


class Matrix:
    def __init__(self, t, root):
        self.path = root
        self.meta = load(root / "manifest.json")
        m = self.meta
        if (
            m["training"] != t.provenance()
            # The first packer assigned names at the end of the first
            # iteration. Its table has the same source and feature contract.
            or m["source"]
            not in (
                sha(__file__),
                "0f9bba55dc9e96056ef5ce4da7230118c670cb17b7423ebd7f0d5da436588960",
            )
            or m["identity"] != digest(t.ids)
            or m["distance"] != sha(ford.__file__)
            or set(m["artifacts"]) != {"x.npy", "y.npy", "indices.npy", "squared.npy"}
            or any(sha(root / n) != s for n, s in m["artifacts"].items())
        ):
            raise ValueError("Training matrix differs from its record")
        self.names = m["names"]
        self.rows = {k: i for i, k in enumerate(t.ids)}
        self.size = np.array(m["lengths"], int).sum(1)
        self.start = np.cumsum(np.r_[0, self.size[:-1]])
        self.weight = np.array([t.data.rows[k]["weight"] for k in t.ids])
        self.x, self.y, self.ix, self.d2 = (
            np.load(root / (s + ".npy"), mmap_mode="r", allow_pickle=False)
            for s in ("x", "y", "indices", "squared")
        )
        if (
            self.x.shape != (self.size.sum(), len(self.names))
            or self.ix.shape != self.d2.shape
        ):
            raise ValueError("Corrupt matrix")

    def ranges(self, keys):
        if not len(keys) or len(set(keys)) != len(keys):
            raise ValueError("Incomplete membership")
        cases = np.array([self.rows[k] for k in keys])
        sizes = self.size[cases]
        start = np.cumsum(np.r_[0, sizes[:-1]])
        owner = np.repeat(np.arange(len(keys)), sizes)
        ids = np.arange(len(owner)) + (self.start[cases] - start)[owner]
        return cases, sizes, start, owner, ids

    def kernel(self, ids, sizes, start, owner, width=1.05):
        ind = self.ix[ids]
        if np.any(ind < 0) or np.any(ind >= sizes[owner, None]):
            raise ValueError("Edges between cases")
        ind = ind + start[owner, None].astype(np.int32)
        weight = np.exp((-0.5 / (width * width)) * self.d2[ids])
        weight[weight < 0.0001] = 0
        K = csr_matrix(
            (
                weight.ravel(),
                ind.ravel(),
                np.arange(len(ids) + 1, dtype="i") * ind.shape[1],
            ),
            shape=(len(ids), len(ids)),
        )
        K.eliminate_zeros()
        if not np.all(K.diagonal() == 1):
            raise ValueError("Missing self-edges")
        return K


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--families", nargs="+", default=["polar"])
    p.add_argument("--neighbors", type=int, default=48)
    create(**vars(p.parse_args()))
