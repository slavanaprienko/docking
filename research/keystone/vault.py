"""Read the frozen nested Quartz positions. Labels never enter measurement code."""

from dataclasses import dataclass
import numpy as np

from research.tributary.kit import digest, load, sha
from research.tributary.sample import read_case, read_jobs
from research.rapids import channel, physical
from research.quartz import jasper, nested, options, prospect, selector

POSES = "619a8c06ac8415f6958ef704396087a6ca75f2dc533dedd14f3e9f6bdb8c989a"
DISTANCES = "e41c0ffdf7f2887d1540cd662c72ea99a30459d56e8de253d88dab53c023f81f"
CHECKS = "6457a3364c4b3a09e8fa592b38598fda15a45f30edf1738210ccf806370a3296"


def roster(t, root):
    folder = root / "jasper"
    info = load(folder / "manifest.json")
    rows = read_jobs(folder)
    members = options.blocks(t)
    if not (
        info["data"] == t.provenance()
        and info["source"] == sha(options.__file__)
        and info["method"] == sha(jasper.__file__)
        and info["jobs_sha256"] == digest(rows) == POSES
        and info["membership"] == digest(members)
        and info["nested"] == nested.verified(t, info, root / "intersections.json")[1]
        and [r["id"] for r in rows] == t.ids
    ):
        raise ValueError("Keystone requires unchanged Quartz candidates")
    assignment = {i: k for k, (_, ids) in enumerate(t.folds, 1) for i in ids}
    stamp = digest(info["names"])
    if any(r["fold"] != assignment[r["id"]] or r["columns"] != stamp for r in rows):
        raise ValueError("Inconsistent pose assignments")
    return info, rows, members


def outcomes(t, root, info):
    folder = root / "jasper/channel"
    header = load(folder / "manifest.json")
    targets = read_jobs(folder)
    witness = load(root / "prospect.json")
    observations = load(root / "prospect.private.json")
    if not (
        header["jobs_sha256"] == digest(targets) == DISTANCES
        and header["pool"] == digest(info) == witness["input"]
        and header["data"] == t.provenance() == witness["data"]
        and header["key"] == "xyz"
        and header["source"] == sha(channel.__file__)
        and digest(header) == witness["channel"]
        and witness["judge"] == sha(physical.__file__)
        and witness["source"] == sha(prospect.__file__)
        and witness["role"] == "training_label_oracle"
        and witness["scores"] == digest(observations) == CHECKS
        and [r["id"] for r in targets] == t.ids
        and set(observations) == set(t.ids)
    ):
        raise ValueError("Unregistered Quartz scoring")
    return targets, observations


@dataclass
class Tables:
    names: list
    x: np.ndarray
    labels: np.ndarray
    fold: np.ndarray
    case: np.ndarray
    start: np.ndarray
    size: np.ndarray
    inspect: np.ndarray
    held: np.ndarray
    # The joint and strict labels below apply only to the outer check rows.
    joint: np.ndarray
    strict: np.ndarray
    weight: np.ndarray
    task: np.ndarray
    group: np.ndarray
    reference: dict

    def columns(self, names):
        return np.array([self.names.index(n) for n in names], dtype=int)

    def fitting(self, t, k):
        if not 1 <= k <= 5:
            raise ValueError("Unexpected fold")
        fit, check = t.folds[k - 1]
        fitrows = np.flatnonzero((self.fold == k) & ~self.inspect)
        checkrows = np.flatnonzero((self.fold == k) & self.inspect)

        def exact(rows, expected):
            ids = [t.ids[i] for i in self.case[rows]]
            return len(ids) == len(expected) and set(ids) == set(expected)

        if not (
            exact(fitrows, fit)
            and exact(checkrows, check)
            and not set(check) & set(fit)
        ):
            raise ValueError("Fold assignment violates the purged training split")
        return fitrows, checkrows


def assemble(t, root, extra=()):
    info, rows, members = roster(t, root)
    targets, assess = outcomes(t, root, info)
    names = info["names"].copy()
    metadata = dict(
        train=t.provenance(), poses=POSES, distances=DISTANCES, checks=CHECKS
    )
    xs = []
    ds = []
    labels = []
    which = []
    cases = []
    sizes = []
    inspect = []
    slot = []
    dsel = []
    for j, (r, key, y) in enumerate(zip(rows, t.ids, targets, strict=True)):
        pack = read_case(root / "jasper", r)
        parts = selector.slices(
            {**r, "rmsd": y["rmsd"]}, pack, members[key], info["names"]
        )
        if y["pool_sha256"] != r["sha256"] or r["poses"] != len(pack["x"]):
            raise ValueError("Incorrect labels")
        # Keep the ordered columns independent from labels and from the check pose count.
        offsets = []
        for k, ids in sorted(parts.items(), key=lambda item: item[1][0]):
            check = k == r["fold"]
            if check:
                marks = assess[key]
                targets2 = np.asarray(y["rmsd"])[ids]
                if not (
                    len(ids) == len(marks["hits"])
                    and np.array_equal(targets2 <= 2.0, marks["geometry"])
                    and not np.any(np.asarray(marks["hits"]) & (targets2 > 2.0))
                ):
                    raise ValueError(
                        "Physical verdicts do not correspond to the selected poses"
                    )
                slot.append(len(which))
                labels.append(marks["hits"])
                dsel.append(targets2)
            offsets.extend(ids)
            which.append(k)
            cases.append(j)
            sizes.append(len(ids))
            inspect.append(check)
        if offsets != list(range(len(pack["x"]))):
            raise ValueError("A nested list is fragmented")
        xs.append(pack["x"])
        ds.extend(y["rmsd"])
    whole = np.concatenate(xs)
    del xs
    matrices = [whole]
    for folder in extra:
        out = load(folder / "manifest.json")
        if not (
            out["data"] == t.provenance()
            and out["poses"] == POSES
            and sha(folder / "values.npy") == out["sha256"]
        ):
            raise ValueError("Different inputs in the physical terms")
        x = np.load(folder / "values.npy", mmap_mode="r", allow_pickle=False)
        if x.shape != (len(whole), len(out["names"])) or not np.isfinite(x).all():
            raise ValueError("Incorrect measurement matrix")
        names.extend(out["names"])
        matrices.append(x)
        metadata[folder.name] = digest(out)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate physical measurement")
    table = Tables(
        names,
        np.concatenate(matrices, axis=1) if extra else whole,
        np.array(ds),
        np.array(which),
        np.array(cases),
        np.cumsum([0] + sizes[:-1]),
        np.array(sizes),
        np.array(inspect),
        np.array(slot),
        np.concatenate(labels),
        np.concatenate(labels) & (np.concatenate(dsel) <= 1.0),
        np.array([t.data.rows[i]["weight"] for i in t.ids]),
        np.array([t.data.rows[i]["task"] for i in t.ids]),
        np.array([t.data.rows[i]["group"] for i in t.ids]),
        metadata,
    )
    if not (
        np.array_equal(np.flatnonzero(table.inspect), table.held)
        and np.array_equal(table.case[table.held], np.arange(len(t.ids)))
        and len(table.joint) == table.size[table.held].sum()
        and len(table.x) == table.size.sum()
        and len(table.labels) == len(table.x)
        and min(sizes) >= 1
        and max(sizes) <= 9
        and np.isfinite(table.x).all()
        and np.isfinite(table.labels).all()
    ):
        raise ValueError("Unaligned table")
    for k in range(1, 6):
        table.fitting(t, k)
    return table
