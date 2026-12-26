"""Fathom adds short-range chemical specificity to otherwise shared distance curves.

The base radial terms pool all neutral donor and acceptor atoms and both ion
signs. Here only selected chemically distinct contacts receive a correction.
The six kernels and cutoff are exactly those in the native contact integral.
"""

from functools import lru_cache
import numpy as np

from docking.refine import physics
from .basis import Terms


def contact(left, right):
    """Return a disjoint correction class for a ligand and protein atom pair."""
    pair = {left, right}
    if left == "donor" and right in {"acceptor", "dual"}:
        return "ligand_donor"
    if left == "acceptor" and right in {"donor", "dual"}:
        return "ligand_acceptor"
    if left == "dual" and right in {"acceptor", "donor", "dual"}:
        return "amphoteric"
    if left == right and left in {"donor", "acceptor"}:
        return "like_" + left
    if pair == {"plus", "minus"}:
        return "opposite_charge"
    if left == right and left in {"plus", "minus"}:
        return "same_charge"
    if "plus" in pair and pair.intersection({"acceptor", "dual"}):
        return "cation_acceptor"
    if "minus" in pair and pair.intersection({"donor", "dual"}):
        return "anion_donor"
    if pair == {"aromatic", "plus"}:
        return "cation_pi"
    if left == "halogen" and right in {"acceptor", "minus", "dual"}:
        return "halogen_acceptor"
    if left == "halogen" and right in {"aliphatic", "aromatic"}:
        return "halogen_nonpolar"
    return None


@lru_cache(maxsize=1)
def groups():
    buckets = {}
    for i, name in enumerate(physics.NAMES):
        if name.startswith("radial."):
            _, left, right, knot = name.split(".")
            group = contact(left, right)
            if group is not None:
                buckets.setdefault(f"fathom.{group}.{knot}", []).append(i)
    return tuple(buckets), tuple(buckets.values())


def chemistry(raw, atoms):
    names, indices = groups()
    values = np.column_stack([raw[:, cols].sum(1) / atoms for cols in indices]).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite contact corrections")
    return Terms(names, values)
