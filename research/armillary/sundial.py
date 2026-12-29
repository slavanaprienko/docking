"""Attach only permitted, nested fitting outcomes to the aligned candidate table.

A model chooses among up to nine original orientations and four proposals
from each new potential. The outcome reader for the five held blocks is
called only by the independent recount after prediction freeze.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, digest, load, sha, write
from . import azimuth, capsule, umbra
from .samples import require


@dataclass
class Study:
    case: np.ndarray
    fold: np.ndarray
    held: np.ndarray
    grid: np.ndarray
    choice: np.ndarray
    weight: np.ndarray
    x: np.ndarray
    d: np.ndarray
    y: np.ndarray
    raw: np.ndarray
    header: dict

    @property
    def check(self):
        return np.flatnonzero(self.held)

    def split(self, k):
        require(1 <= k <= 5, "Wrong fold")
        return tuple(
            np.flatnonzero((self.fold == k) & (self.held == flag))
            for flag in [False, True]
        )

    def verify(self, t):
        require(
            self.header["data"] == t.provenance()
            and np.array_equal(self.case[self.check], np.arange(len(t.ids))),
            "Incomplete cases",
        )
        require(
            (self.grid[:, [0, 9, 13]] >= 0).all()
            and self.grid.shape == (len(self.case), 17)
            and self.x.shape == (len(self.d), azimuth.WIDTH)
            and np.array_equal(self.grid[self.grid >= 0], np.arange(len(self.x))),
            "Missing poses",
        )
        require(
            np.isfinite(self.x).all()
            and np.isfinite(self.weight).all()
            and np.all(self.weight > 0),
            "Invalid data",
        )
        for k, (train, check) in enumerate(t.folds, 1):
            a, b = self.split(k)
            for actual, needed in [(a, train), (b, check)]:
                ids = [t.ids[j] for j in self.case[actual]]
                require(
                    set(ids) == set(needed) and len(ids) == len(needed),
                    "Purged fold mismatch",
                )
            require(
                (self.choice[a] == -1).all()
                and (self.choice[b] >= 0).all()
                and np.all(self.grid[b, self.choice[b]] >= 0),
                "Control mixed into fitting cases",
            )
            active = self.grid[a]
            active = active[active >= 0]
            hidden = self.grid[b]
            hidden = hidden[hidden >= 0]
            require(
                np.isfinite(self.d[active]).all()
                and np.isnan(self.d[hidden]).all()
                and np.isin(self.y[active], [0, 1]).all()
                and np.all(self.y[hidden] == -1),
                "Wrong outcome mask",
            )


def decode(pairs):
    dist = np.array([p[0] for p in pairs], float)
    hit = np.array([x[0] <= 2.0 and x[1] == 0 for x in pairs], bool)
    require(
        np.isfinite(dist).all()
        and not (dist < 0).any()
        and all(
            (r > 2.001 and fail is None)
            or (type(fail) is int and 0 <= fail < (1 << 20))
            for r, fail in pairs
        ),
        "Incomplete physical checks",
    )
    return dist, hit


def align(origin):
    offsets = (0, 9, 13)
    parts = [np.flatnonzero(origin == k) for k in range(3)]
    require(
        all(1 <= len(p) <= n for p, n in zip(parts, azimuth.LIMITS, strict=True))
        and np.array_equal(np.concatenate(parts), np.arange(len(origin))),
        "Misordered experts",
    )
    return np.concatenate(
        [np.arange(len(p)) + start for p, start in zip(parts, offsets, strict=True)]
    )


def build(kit, base, out, proxy=False):
    with Training(kit) as t:
        root = base / "azimuth"
        ctrl, assignment, rows, _, proof = azimuth.verified(
            t, base, base / "equinox.json", root
        )
        if proxy:
            from . import apogee

            outcomes, stamp = apogee.data(base)
        else:
            outcomes, stamp = umbra.read(base / "umbra", root, rows)
        n = sum(r["blocks"] for r in rows)
        m = sum(r["poses"] for r in rows)
        case = np.empty(n, int)
        fold = np.empty(n, np.int8)
        held = np.zeros(n, bool)
        grid = np.full((n, 17), -1, np.int32)
        choice = np.full(n, -1, np.int8)
        weight = np.empty(n)
        d = np.full(m, np.nan)
        y = np.full(m, -1, np.int8)
        raw = np.empty(m, np.int32)
        out.mkdir(exist_ok=False)
        x = np.lib.format.open_memmap(
            out / "x.npy", mode="w+", dtype="f", shape=(m, azimuth.WIDTH)
        )
        h, u = 0, 0
        for i, (row, record) in enumerate(zip(rows, outcomes, strict=True)):
            val = capsule.get(root, row)
            record = record["poses"]
            j = 0
            for k, pair in assignment[i]:
                active = val["fold"] == k
                slots = align(val["origin"][active])
                v = u + len(slots)
                x[u:v] = val["features"][active]
                raw[u:v] = val["raw"][active]
                grid[h, slots] = np.arange(u, v)
                case[h], fold[h] = i, k
                weight[h] = t.data.rows[t.ids[i]]["weight"]
                held[h] = k == ctrl["member"][i]
                if held[h]:
                    require(pair == (k,), "Wrong control prediction")
                    choice[h] = row["choice"]
                else:
                    require(len(pair) == 2, "Single exclusion in second stage")
                    if proxy:
                        d[u:v] = record[j : j + len(slots)]
                        y[u:v] = (d[u:v] <= 2.0) & (x[u:v, 10] >= 0.75)
                    else:
                        d[u:v], y[u:v] = decode(record[j : j + len(slots)])
                    j += len(slots)
                u = v
                h += 1
            require(j == len(record), "Unassigned targets")
        require(h == n and u == m, "Incorrect table size")
        header = dict(
            source=sha(__file__),
            criterion="RMSD and clearance" if proxy else "joint",
            data=t.provenance(),
            input=proof,
            targets=stamp,
            features=azimuth.source(),
            labels=sha(umbra.__file__),
        )
        obj = Study(case, fold, held, grid, choice, weight, x, d, y, raw, header)
        obj.verify(t)
        x.flush()
        arrays = {}
        for field in obj.__dataclass_fields__:
            if field == "header":
                continue
            name = out / (field + ".npy")
            if field != "x":
                np.save(name, getattr(obj, field), allow_pickle=False)
            arrays[field] = sha(name)
        write(out / "index.json", dict(**header, arrays=arrays))
        print("Aligned", m, "proposals in", n, "purged lists", flush=True)


def read(t, root):
    record = load(root / "index.json")
    require(
        record["source"] == sha(__file__)
        and record["features"] == azimuth.source()
        and record["labels"] == sha(umbra.__file__),
        "Reader lineage changed",
    )
    items = {}
    for k in Study.__dataclass_fields__:
        if k == "header":
            continue
        path = root / (k + ".npy")
        require(sha(path) == record["arrays"][k], "Changed data file")
        items[k] = np.load(path, allow_pickle=False, mmap_mode="r")
    study = Study(**items, header=record)
    study.verify(t)
    return study


def frozen(s, picks):
    for n, row in picks.items():
        values = np.asarray(row)
        require(
            len(n) > 0
            and values.shape == s.check.shape
            and values.dtype.kind in "iu"
            and values.min() >= 0
            and values.max() < s.grid.shape[1]
            and (s.grid[s.check, values] >= 0).all(),
            "Invalid proposed choice",
        )


def save(out, s, code, models, picks):
    frozen(s, picks)
    encoded = {k: np.asarray(v).tolist() for k, v in picks.items()}
    write(
        out,
        dict(
            study=digest(s.header),
            code=sha(code),
            models=models,
            choices=encoded,
            predictions=digest(encoded),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--proxy", action="store_true")
    build(**vars(p.parse_args()))
