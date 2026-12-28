"""Cairn contact scores. All pooling is within one ligand and its own search."""

from functools import lru_cache
import numpy as np

from . import brim

# Nonpolar, aromatic, polar carbon, donor, anion/acceptor, and special.
# Preserve charge-sensitive contacts separately in the aggregate channels.
LIG_GROUP = np.array([0, 1, 2, 3, 3, 4, 3, 4, 3, 4, 5, 5, 5, 5, 5, 3, 5])
PRO_GROUP = np.array([0, 1, 2, 3, 3, 3, 4, 3, 4, 5, 5])
LIG_PAIR = np.array([0, 1, 2, 3, 4, 3, 4, 3, 4, 5, 5])
BRIEF = (
    0,
    2,
    4,
    5,
    7,
    8,
    11,
    13,
    17,
    18,
    24,
    25,
    27,
    28,
    30,
    31,
    34,
    36,
    37,
    41,
    43,
    46,
    51,
    55,
    57,
    58,
)


@lru_cache(maxsize=1)
def core():
    from docking.tributary.observables import names

    nonpair = []
    pairs = []
    for i, name in enumerate(names()):
        if name.startswith("pair."):
            pairs.append(i)
        elif not name.startswith("residue."):
            nonpair.append(i)
    if len(nonpair) != 265 or len(pairs) != 363:
        raise ValueError("Different interaction vocabulary")
    grid = (LIG_PAIR[:, None] * 6 + PRO_GROUP[None, :]).ravel()
    mapping = np.eye(36, dtype="f")[grid]
    return tuple(nonpair), tuple(pairs), mapping


def reduce_pairs(x):
    nonpair, pairs, mapping = core()
    n = len(x)
    a = x[:, pairs].reshape(n, -1, 3)
    return np.column_stack((x[:, nonpair], (mapping.T @ a).reshape(n, -1)))


def aggregate(a, types):
    """Pool spatially resolved local energies without a second fitted model."""
    z = a[:, :, :60]
    spread = np.sqrt(0.04 + z.var(axis=0))
    centered = (z - z.mean(axis=0)) / spread
    # Interaction availability is the fraction of the candidate-averaged
    # hydrophobic, hydrogen-bond and ionic contacts made by each ligand atom.
    potential = z[:, :, 17] * 0.18 + z[:, :, 18] + z[:, :, 27] + z[:, :, 33]
    importance = potential.mean(axis=0) + 0.1
    importance /= importance.mean()
    shell = (centered * importance[None, :, None]).mean(axis=1)
    specificity = np.zeros((len(z), 6, len(BRIEF)), dtype="f")
    group = LIG_GROUP[types]
    for k in range(6):
        if np.any(group == k):
            specificity[:, k] = z[:, group == k, :].sum(axis=1)[:, BRIEF]
    # A rarity-weighted sum of contacts made at ligand atom positions.
    # Frequent contact with many alternatives reduces chemical specificity.
    pair = a[:, :, 60:]
    support = (pair / np.sqrt(0.15 + pair.mean(axis=0))).sum(axis=1)
    return np.column_stack(
        (
            z.sum(axis=1),
            centered.sum(axis=1),
            z.max(axis=1),
            z.std(axis=1),
            support,
            shell,
            specificity.reshape(len(z), -1),
        )
    )


def transform(x, agg, mode):
    if agg.shape[1] != 344 + len(BRIEF) * 6:
        raise ValueError("Changed local feature width")
    if mode == "control":
        return x[:, brim.columns()]
    if mode == "reduced":
        return reduce_pairs(x)
    if mode == "peaks":
        return np.column_stack([x[:, brim.columns()], agg[:, 120:180]])
    if mode == "fields":
        return np.column_stack([x[:, brim.columns()], agg[:, :60]])
    if mode == "preferences":
        return np.column_stack([x[:, brim.columns()], agg[:, 60:120]])
    if mode == "profile":
        return np.column_stack([reduce_pairs(x), agg[:, :284]])
    if mode == "types":
        return np.column_stack([reduce_pairs(x), agg[:, 60:180], agg[:, 300:]])
    if mode == "cluster":
        return np.column_stack(
            [reduce_pairs(x), agg[:, :120], agg[:, 240:284], agg[:, 344:]]
        )
    if mode == "anchors":
        return np.column_stack([reduce_pairs(x), agg[:, 180:]])
    raise ValueError(mode)
