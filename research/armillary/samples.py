"""Align nested, purged training alternatives by case and outer fold.

Columns 0..8 hold the three-search alternatives (the first is the surface
score incumbent), 9..17 the two-search alternatives (first is Jade), and
18 the archived six-search Truss first pose. Truss has no fitting rows.
Save no check distances or physical outcomes in this feature store.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_case
from research.tributary.training import checked_table
from research.rapids import delta, channel
from research.quartz import selector
from research.keystone import braid, choose, vault

TRUSS = 18
JADE = 9
OPTIC = 0
STUDY = Path(__file__).parents[1] / "keystone/evidence"
COMMON = choose.SIMPLE


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Store:
    row: np.ndarray
    case: np.ndarray
    fold: np.ndarray
    outer: np.ndarray
    width: np.ndarray
    weight: np.ndarray
    distance: np.ndarray
    common: np.ndarray
    positions: np.ndarray
    offset: np.ndarray
    optic: np.ndarray
    certificate: dict

    def split(self, k):
        require(1 <= k <= 5, "Unknown training fold")
        return tuple(
            np.flatnonzero((self.fold == k) & (self.outer == y)) for y in (False, True)
        )

    @property
    def check(self):
        return np.flatnonzero(self.outer)

    def coords(self, block):
        idx = self.row[block]
        idx = idx[idx >= 0]
        a, b = self.offset[idx[0]], self.offset[idx[-1] + 1]
        return self.positions[a:b].reshape(len(idx), -1, 3)

    def inputs(self, study, names):
        idx = self.row[:, study : study + 9].ravel()
        return idx[idx >= 0], [
            self.certificate["names"][str(study)].index(s) for s in names
        ]


FIELDS = tuple(k for k in Store.__annotations__ if k != "certificate")


def validate(t, s):
    n = len(t.ids)
    require(s.certificate["training"] == t.provenance(), "Wrong training inputs")
    require(s.certificate["roster"] == digest(t.ids), "Different ordering")
    require(s.row.shape == (len(s.case), 19) and len(s.check) == n, "Incomplete panel")
    require(np.array_equal(s.case[s.outer], np.arange(n)), "Non-unique check cases")
    require(
        np.all(np.diff(s.case) >= 0) and np.all(s.row[:, [0, 9]] >= 0),
        "Incorrect row layout",
    )
    require(np.array_equal(s.row[:, TRUSS] >= 0, s.outer), "Truss must be check-only")
    require(
        np.array_equal(s.row[s.row >= 0], np.arange(len(s.distance))),
        "Repeated or missing pose",
    )
    require(np.array_equal(s.width, (s.row >= 0).sum(1)), "Bad block lengths")
    held = np.repeat(s.outer, s.width)
    require(
        np.isnan(s.distance[held]).all() and np.isfinite(s.distance[~held]).all(),
        "Training label isolation",
    )
    require(
        s.offset[-1] == len(s.positions) and (np.diff(s.offset) >= 3).all(),
        "Bad coordinates",
    )
    require(
        np.all((s.optic >= 0) & (s.optic < 5)) and np.all(s.row[s.check, s.optic] >= 0),
        "Optic reference",
    )
    for k, (fit, check) in enumerate(t.folds, 1):
        u, v = s.split(k)
        for actual, required in ((u, fit), (v, check)):
            ids = [t.ids[j] for j in s.case[actual]]
            require(
                len(ids) == len(required) and set(ids) == set(required),
                "Wrong purged fold",
            )


def read(t, path, full=True):
    proof = load(path / "samples.json")
    require(
        proof["source"] == sha(__file__) and proof["schema"] == list(COMMON),
        "Changed sample reader",
    )

    def get(name):
        f = path / (name + ".npy")
        if full:
            require(sha(f) == proof["arrays"][name], "Changed cached " + name)
        return np.load(f, mmap_mode="r", allow_pickle=False)

    store = Store(*(get(k) for k in FIELDS), proof)
    validate(t, store)
    return store


def truss_control(t, root):
    decision = load(STUDY / "decision.json")
    receipt = load(root / "truss-pb/manifest.json")
    meta, rows = delta.records(t, root / "truss")
    require(
        digest(receipt) == decision["scores"]["truss"]["score"]
        and receipt["input"] == digest(meta)
        and meta["data"] == t.provenance()
        and meta["names"] == ["truss"],
        "Wrong Truss predictions",
    )
    return meta, rows


def build(t, jade, root, out):
    t.data.verify()
    require(not out.exists(), "Choose a new sample directory")
    a, ma, ra, members, ha, ya = braid.read(t, root)
    b = jade / "jasper"
    mb, rb, js = vault.roster(t, jade)
    hb, yb = checked_table(b / "channel", t, mb, rb)
    require(
        hb["source"] == sha(channel.__file__)
        and hb["key"] == "xyz"
        and hb["jobs_sha256"] == vault.DISTANCES,
        "Wrong two-search labels",
    )
    mt, rt = truss_control(t, root)
    prior = load(root / "optic/outer.private.json")
    stamp = load(root / "optic/manifest.json")
    require(
        stamp["predictions"] == digest(prior)
        and stamp["data"] == t.provenance()
        and prior["models"] == digest(load(root / "optic/fits.json")),
        "Changed Optic controls",
    )
    original = np.asarray(prior["predictions"]["mixed-duel-5"]["choice"], np.int32)
    require(js == members, "Different case rosters for the two searches")
    names = {str(OPTIC): ma["names"], str(JADE): mb["names"]}
    common = {int(k): [v.index(n) for n in COMMON] for k, v in names.items()}
    case, fold, outer, weights, rows, labels, features, coords, lengths = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    wide = {0: [], 9: []}
    last = 0
    for j, key in enumerate(t.ids):
        home = ra[j]["fold"]
        require(
            home == rb[j]["fold"] == rt[j]["fold"]
            and ra[j]["id"] == rb[j]["id"] == rt[j]["id"] == key,
            "Case mismatch",
        )
        parts = {}
        for src, r, s, y in ((OPTIC, ra[j], a, ya[j]), (JADE, rb[j], b, yb[j])):
            data = read_case(s, r)
            require(
                y["pool_sha256"] == r["sha256"]
                and y["id"] == key
                and r["columns"] == digest(names[str(src)]),
                "Row mismatch",
            )
            cuts = selector.slices(
                {**r, "rmsd": y["rmsd"]}, data, members[key], names[str(src)]
            )
            parts[src] = (data, cuts, np.asarray(y["rmsd"]))
        truss = read_case(root / "truss", rt[j])["xyz"]
        require(
            len(truss) == 1 and np.isfinite(truss).all(), "Wrong six-search prediction"
        )
        atoms = truss.shape[1]
        for k in sorted([home, *members[key]]):
            check = k == home
            idx = np.full(19, -1, np.int32)
            case.append(j)
            fold.append(k)
            outer.append(check)
            weights.append(t.data.rows[key]["weight"])
            for src, (data, cuts, d) in parts.items():
                p = cuts[k]
                require(data["xyz"].shape[1:] == (atoms, 3), "Different ligand lengths")
                idx[src : src + len(p)] = np.arange(last, last + len(p))
                last += len(p)
                labels.extend([np.nan] * len(p) if check else d[p])
                wide[src].append(data["x"][p])
                features.append(data["x"][np.ix_(p, common[src])])
                coords.append(data["xyz"][p].reshape(-1, 3))
            if check:
                idx[18] = last
                last += 1
                labels.append(np.nan)
                features.append(np.zeros((1, len(COMMON)), np.float32))
                coords.append(truss[0])
            lengths.extend([atoms] * int((idx >= 0).sum()))
            rows.append(idx)
    grid = np.stack(rows)
    arrays = dict(
        row=grid,
        case=np.array(case),
        fold=np.array(fold),
        outer=np.array(outer),
        width=(grid >= 0).sum(1),
        weight=np.array(weights),
        distance=np.array(labels),
        common=np.concatenate(features),
        positions=np.concatenate(coords),
        offset=np.cumsum([0] + lengths),
        optic=original,
    )
    proof = dict(
        source=sha(__file__),
        training=t.provenance(),
        roster=digest(t.ids),
        names=names,
        schema=list(COMMON),
        optic=digest(stamp),
        controls=[digest(m) for m in (ma, mb, mt)],
        labels=[digest(h) for h in (ha, hb)],
        arrays={},
    )
    validate(t, Store(**arrays, certificate=proof))
    out.mkdir()
    for k, v in list(arrays.items()) + [
        (f"wide{i}", np.concatenate(wide[i])) for i in (0, 9)
    ]:
        np.save(out / (k + ".npy"), v, allow_pickle=False)
        proof["arrays"][k] = sha(out / (k + ".npy"))
    write(out / "samples.json", proof)
    print(
        len(rows), "blocks,", last, "coordinates sets,", sum(outer), "single-use checks"
    )
    print("Positions per expert", [(grid[:, s : s + 9] >= 0).sum() for s in (0, 9, 18)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "jade", "root", "out"):
        parser.add_argument(field, type=Path)
    opts = parser.parse_args()
    with Training(opts.kit) as train:
        build(train, opts.jade, opts.root, opts.out)
