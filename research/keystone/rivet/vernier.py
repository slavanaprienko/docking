"""Measure physical contrasts on existing outer-fold pairs without refitting."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from research.tributary.kit import Training, digest, load, sha
from ..verify import HERE, read
from . import recount

PLAN = Path(__file__).with_name("VERNIER.md")
# Numbers in the vote ledger use 60 units per case. There are at most six
# relevant pairs (2 x 3). This lets every case contribute equally and exactly.
UNITS = 60
ORIGINAL = {
    "search support": "vote.log_weight.2.5.1.05",
    "candidate score": "vote.score",
    # Exploratory controls added after observing the support contrast.
    "unweighted": "vote.log_weight.0.1.05",
    "per search": "witness.support1.4.mean",
    "weakest search": "witness.support1.4.weakest",
    "per search unweighted": "witness.count.mean",
    "rescored": "move.rescored_total",
    "radial": "polar.radial",
    "directional": "polar.directed",
    "surface": "skin.facing.all",
    "apolar surface": "skin.facing.oil",
    "apolar packing": "polar.nonpolar",
    "ligand deficit": "-polar.ligand_unhappy",
    "protein deficit": "-polar.protein_unhappy",
    "polar surface": "skin.patch.satisfied",
}
WATER = {
    "replacement": "overlap_polar",
    "bridge": "bridge",
    "direct": "direct",
    "displacement cost": "-excluded_unsatisfied",
}
TERMS = [*ORIGINAL, "reuse", "unique", *WATER]
PAIRED = [
    ("directional", "radial"),
    ("apolar surface", "surface"),
    ("unique", "reuse"),
    ("replacement", "bridge"),
    ("search support", "candidate score"),
    ("search support", "unweighted"),
    ("per search", "per search unweighted"),
    ("per search", "search support"),
    ("per search", "weakest search"),
    ("search support", "rescored"),
]
PARTS = ["all", "small", "positive", "truss_miss", "lost"]
BANDS = ["separated", "orientation"]


def aligned_distance(a, b):
    """Best proper rigid alignment in the original atom order, in angstroms."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.ndim != 2 or not len(a) or a.shape[1] != 3 or b.shape != a.shape:
        raise ValueError("Two matched heavy-atom frames required")
    p = a - a.mean(axis=0)
    q = b - b.mean(axis=0)
    u, _, vt = np.linalg.svd(p.T @ q)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return float(np.sqrt(np.mean(np.sum((p @ u @ vt - q) ** 2, axis=1))))


def orientation(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return (
        np.linalg.norm(d.mean(axis=0)) <= 1
        and np.mean(np.sum(d**2, axis=1)) >= 4
        and aligned_distance(a, b) <= 1
    )


def votes(x, xyz, valid, distances):
    """One row per case and band. Keep ties separate from wins."""
    n = min(5, len(x))
    if n < 1 or len({len(x), len(xyz), len(valid), len(distances)}) != 1:
        raise ValueError("Not one measurement per candidate")
    d = np.asarray(distances, float)[:n]
    truth = np.asarray(valid, bool)[:n]
    if (
        not np.isfinite(x).all()
        or not np.isfinite(xyz).all()
        or not np.isfinite(d).all()
        or np.any(d < 0)
        or np.any(truth & (d > 2))
    ):
        raise ValueError("Invalid candidate data")
    good = np.flatnonzero(truth)
    bad = np.flatnonzero(d > 3)
    a = [(i, j) for i in good for j in bad]
    b = [(i, j) for i, j in a if orientation(xyz[i], xyz[j])]
    result = np.zeros((2, 2 + 2 * x.shape[1]), dtype=np.int64)
    for row, pairs in zip(result, (a, b), strict=True):
        if pairs:
            delta = np.stack([x[i] - x[j] for i, j in pairs])
            if len(pairs) > 6 or UNITS % len(pairs):
                raise ValueError("Unexpected number of candidate pairs")
            unit = UNITS // len(pairs)
            row[:2] = 1, len(pairs)
            row[2::2] = unit * np.sum(delta > 1e-6, axis=0)
            row[3::2] = unit * np.sum(np.abs(delta) <= 1e-6, axis=0)
    return result


def measurements(root, b, studies):
    def select(x, ns, term):
        return (-1 if term.startswith("-") else 1) * x[
            :, ns.index(term.lstrip("-"))
        ].astype(float)

    columns = [select(b.x, b.names, q) for q in ORIGINAL.values()]
    for study, key in zip(studies, ("rivet", "dewpoint"), strict=True):
        meta = study["features"]
        file = root / key / "chemistry.npy"
        if (
            meta["study"] != key
            or meta["matrix"] != sha(file)
            or meta["upstream"] != b.reference["poses"]
        ):
            raise ValueError("Different measurement matrix")
        a = np.load(file, allow_pickle=False)
        if list(a.shape) != meta["shape"] or len(a) != len(b.x):
            raise ValueError("Changed rows")
        ns = meta["columns"]
        if key == "rivet":
            if any(not x.startswith("matched.") for x in ns[:4]):
                raise ValueError("Unexpected role order")
            columns.extend([a[:, k : k + 4].sum(axis=1, dtype=float) for k in (0, 16)])
        else:
            columns.extend(select(a[:, 16:], ns, q) for q in WATER.values())
    return np.column_stack(columns)


def extract(t, folder, cache, studies):
    from research.rapids import compare
    from .. import braid, sheet, sight

    b, coords = braid.assemble(t, folder)
    x = measurements(cache, b, studies)
    data, model, cert = sight.read(t, folder)
    n = b.size[b.held]
    start = np.cumsum(np.r_[0, n[:-1]])
    ds = np.array(data["rmsd"])
    idx = np.concatenate(
        [np.arange(b.start[k], b.start[k] + b.size[k]) for k in b.held]
    )
    if (
        n.tolist() != data["size"]
        or not np.array_equal(ds, b.labels[idx])
        or model["poses"] != b.reference["poses"]
        or model["distances"] != b.reference["distances"]
    ):
        raise ValueError("Different outer folds")
    good, _, checks = sight.truth(t, folder, model, start, n, ds)
    decision = load(HERE / "decision.json")
    stats = load(folder / "faultline.json")
    desc = load(folder / "faultline.private.json")
    for p in studies:
        c = p["commitments"]
        if (
            c["assessment"] != digest(checks)
            or c["upstream"] != cert["models"]
            or c["truss"] != digest(decision)
            or c["strata"] != digest(stats)
            or stats["rows"] != digest(desc)
            or [r["id"] for r in desc] != t.ids
        ):
            raise ValueError("Changed labels or attributes")

    def successes(source, key, fingerprint):
        records, _ = compare.checked(t, folder / source, None, expected=fingerprint)
        if [r["id"] for r in records] != t.ids:
            raise ValueError("Different ordering")
        return np.array([r["evaluations"][key]["hit"] for r in records], bool)

    truss = successes("truss-pb", "truss", decision["scores"]["truss"]["score"])
    jade = successes("paired-pb", "wick", decision["control"])
    masks = np.stack(
        [
            np.ones(len(n), bool),
            np.array([r["inputs"]["heavy"] == 0 for r in desc]),
            np.array([r["inputs"]["charge"] > 0 for r in desc]),
            ~truss,
            jade & ~truss,
        ]
    )
    q = []
    for k, pos, z, m in zip(b.held, coords, start, n, strict=True):
        sl = slice(z, z + m)
        q.append(votes(x[b.start[k] : b.start[k] + m], pos, good[sl], ds[sl]))
    table = np.stack(q)
    out = {}
    for task, (ids, g, folds) in sheet.masks(t).items():
        total = np.zeros((len(folds), len(PARTS), 2, table.shape[-1]), int)
        np.add.at(total, g, table[ids, None] * masks[:, ids].T[:, :, None, None])
        out[task] = total.tolist()
    return out


def produce(kit, folder, cache, out):
    studies = recount.checked()
    with Training(kit) as t:
        counts = extract(t, folder, cache, studies)
    payload = dict(
        role="train",
        program=sha(__file__),
        plan=sha(PLAN),
        origins=list(map(digest, studies)),
        units=UNITS,
        terms=TERMS,
        parts=PARTS,
        bands=BANDS,
        groups=counts,
    )
    unpack(payload, studies)
    with out.open("xb") as file:
        file.write(
            gzip.compress(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(),
                mtime=0,
            )
        )


def unpack(record, studies):
    if (
        record["role"] != "train"
        or record["program"] != sha(__file__)
        or record["plan"] != sha(PLAN)
        or record["origins"] != list(map(digest, studies))
        or record["terms"] != TERMS
        or record["parts"] != PARTS
        or record["bands"] != BANDS
        or record["units"] != UNITS
        or set(record["groups"]) != {"cross", "redock"}
    ):
        raise ValueError("Different audit or source")
    result = {}
    for task, raw in record["groups"].items():
        r = studies[0]["tasks"][task]
        a = np.asarray(raw)
        n = np.asarray(r["counts"])[:, 1]
        if (
            a.shape != (len(n), len(PARTS), 2, 2 + 2 * len(TERMS))
            or a.dtype.kind not in "iu"
            or (a < 0).any()
            or np.any(a > 6 * UNITS * int(n.max()))
        ):
            raise ValueError("Invalid counts")
        cases, pairs = a[..., 0], a[..., 1]
        if (
            np.any(cases[:, 0, 0] > n)
            or np.any(cases[:, :, 1] > cases[:, :, 0])
            or np.any(pairs[:, :, 1] > pairs[:, :, 0])
            or np.any((pairs < cases) | (pairs > 6 * cases))
            or np.any(a[:, 1:] > a[:, :1])
            or np.any(a[:, 4] > a[:, 3])
            or np.any(a[..., 2::2] + a[..., 3::2] > UNITS * cases[..., None])
            or cases[:, 3, 0].sum() > r["parts"]["all"]["coverage"]["five"]
        ):
            raise ValueError("Mismatched group votes")
        result[task] = a
    return result


def summary(rows):
    rows = rows[rows[:, 0] > 0]
    if not len(rows):
        return dict(groups=0, cases=0, pairs=0, values={})
    n = rows[:, 0, None] * UNITS
    tie = rows[:, 3::2] / n
    score = rows[:, 2::2] / n + tie / 2
    differences = [
        score[:, TERMS.index(q)] - score[:, TERMS.index(r)] for q, r in PAIRED
    ]
    x = np.column_stack([score, *differences])
    keys = TERMS + [q + " minus " + r for q, r in PAIRED]
    groups = len(rows)
    draws = np.random.default_rng(17).choice(groups, size=(10000, groups))
    w = np.zeros((10000, groups), float)
    np.add.at(w, (np.arange(len(w))[:, None], draws), 1)
    ci = np.quantile((w @ x) / groups, [0.025, 0.975], axis=0)
    values = {}
    for j, name in enumerate(keys):
        values[name] = dict(
            mean=float(x[:, j].mean()),
            interval=ci[:, j].tolist(),
            tie=float(tie[:, j].mean()) if j < len(TERMS) else None,
        )
    return dict(
        groups=groups,
        cases=int(rows[:, 0].sum()),
        pairs=int(rows[:, 1].sum()),
        values=values,
    )


def inspect(folder=HERE):
    groups = unpack(read(folder, "vernier"), recount.checked())
    return {
        task: {
            band: {name: summary(t[:, j, k]) for j, name in enumerate(PARTS)}
            for k, band in enumerate(BANDS)
        }
        for task, t in groups.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    make = commands.add_parser("aggregate")
    for k in ("kit", "folder", "cache", "out"):
        make.add_argument(k, type=Path)
    commands.add_parser("recount")
    opts = vars(p.parse_args())
    if opts.pop("command") == "aggregate":
        produce(**opts)
    else:
        print(json.dumps(inspect(), indent=2, allow_nan=False))
