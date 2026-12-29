"""Asterism. Independent evidence about whole poses and rigid ligand fragments."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist

from docking.keystone import truss
from research.tributary.kit import sha
from . import _asterism
from .samples import require

PARTS = ("whole", "atom", "body", "largest", "ring", "side", "polar", "weak")
FIELDS = ("mean", "weakest", "second")
NAMES = [
    f"{part}.{pool}.{mode}.{stat}"
    for mode in ("close", "loose", "close_energy", "loose_energy")
    for pool in ("run", "shape")
    for part in PARTS
    for stat in FIELDS
]


def source():
    return dict(kernel=sha(Path(__file__).with_suffix(".cpp")), code=sha(__file__))


def bodies(edges, hinges):
    """Label each rigid piece after cutting acyclic torsional degrees of freedom."""
    ignored = {tuple(sorted(turn[:2])) for turn in hinges}
    out = np.full(len(edges), -1, np.int32)
    label = 0
    for k in range(len(edges)):
        if out[k] >= 0:
            continue
        out[k] = label
        queue = [k]
        while queue:
            u = queue.pop()
            for v in edges[u]:
                if out[v] < 0 and tuple(sorted((u, v))) not in ignored:
                    out[v] = label
                    queue.append(v)
        label += 1
    return out


def fixed_pairs(n, hinges):
    """Pair distances that cannot change under any of the searched torsions."""
    left, right = np.triu_indices(n, 1)
    same = np.ones(len(left), bool)
    for u, v, _, _, _, *moving in hinges:
        side = np.zeros(n, bool)
        side[moving] = True
        separated = side[left] != side[right]
        endpoints = (left == u) | (left == v) | (right == u) | (right == v)
        same &= ~separated | endpoints
    return same


def families(forms, keep=slice(None)):
    """Combine identical rigid shapes even when a conformer fallback fired."""
    fingerprints = []
    labels = []
    for x in forms:
        d = pdist(np.asarray(x, dtype=float))[keep]
        require(np.isfinite(d).all(), "Nonfinite query geometry")
        for j, f in enumerate(fingerprints):
            if np.allclose(d, f, atol=1.0e-5, rtol=0.0):
                labels.append(j)
                break
        else:
            labels.append(len(fingerprints))
            fingerprints.append(d)
    return np.array(labels, np.int32)


def witnesses(xyz, score, counts, limit=16):
    """One best match per source and fragment, with no bonus for repeated copies."""
    require(
        limit >= 1
        and len(counts) == 6
        and min(counts) > 0
        and len(xyz) == sum(counts)
        and np.shape(score) == (len(xyz),)
        and np.isfinite(score).all(),
        "Bad source lists",
    )
    labels = []
    relative = []
    selected = []
    base = 0
    for j, count in enumerate(counts):
        order = np.argsort(-score[base : base + count], kind="stable") + base
        best = score[order[0]]
        seen = set()
        for i in order:
            key = xyz[i].tobytes()
            if key in seen:
                continue
            seen.add(key)
            labels.append(j)
            relative.append(score[i] - best)
            selected.append(i)
            if len(seen) == limit:
                break
        base += count
    return np.asarray(selected), np.asarray(labels, np.int32), np.asarray(relative)


@dataclass
class Query:
    maps: np.ndarray
    rigid: np.ndarray
    ring: np.ndarray
    polar: np.ndarray
    groups: np.ndarray

    @classmethod
    def from_system(cls, s, starts):
        forms = families(starts, fixed_pairs(len(s.edges), s.hinges))
        origin = [name for name, _ in truss.CONFIG.values()]
        require(
            len(forms) == len(origin)
            and all(
                origin[i] != origin[j] or forms[i] == forms[j]
                for i in range(len(origin))
                for j in range(i)
            ),
            "Duplicate search starts have different rigid geometry",
        )
        rigid = bodies(s.edges, s.hinges)
        ring = np.array([atom.IsInRing() for atom in s.mol.GetAtoms()], np.int32)
        polar = np.array(
            [atom.GetAtomicNum() in (7, 8, 16) for atom in s.mol.GetAtoms()], np.int32
        )
        chemical = s.ligand[:, 3]
        maps = np.asarray(s.symmetry, np.int32)
        keep = maps[np.all(chemical[maps] == chemical, axis=1)]
        if not len(keep):
            keep = np.arange(len(chemical), dtype=np.int32)[None, :]
        return cls(keep, rigid, ring, polar, forms)

    def evidence(self, points, xyz, score, counts):
        ids, origins, relative = witnesses(xyz, score, counts)
        m = _asterism.evidence(
            points,
            xyz[ids],
            origins,
            relative,
            self.maps,
            self.rigid,
            self.ring,
            self.polar,
            self.groups,
        )
        require(
            m.size == len(points) * len(NAMES)
            and np.isfinite(m).all()
            and np.min(m) >= 0.0
            and np.max(m) <= 1.00001,
            "Bad agreement",
        )
        return m.reshape(len(points), -1)
