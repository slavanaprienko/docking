"""Cove measures how closely the two van der Waals surfaces fit together.

Each sample on a patch of exposed surface is assigned to one nearest
opposing atom. Contact area, compression, alignment of surface normals and
complementarity are measured on both partners. The contact weight tapers
smoothly to zero as the gap reaches the cutoff.
"""

from dataclasses import dataclass

import numpy as np
from .basis import Terms
from .nacre import GROUPS, surface


@dataclass(frozen=True)
class Contour:
    cutoff: float = 1.60


COLUMNS = ("near", "penetration", "compression", "facing", "matched", "gap")
NAMES = tuple(
    f"cove.{partner}.{atom}.{measure}"
    for partner in ("ligand", "receptor")
    for atom in GROUPS
    for measure in COLUMNS
)
MENISCUS = tuple(
    f"meniscus.{ligand}.{receptor}" for ligand in GROUPS for receptor in GROUPS
)


def retained(name, solvent):
    shell = ".4.90" if solvent else ".6.30"
    return not (name.startswith("caravel.") and name.endswith(shell))


def areas(encoded, *, native=None, rule=Contour(), paired=False):
    return surface(
        encoded,
        native=native,
        radius=0.0,
        margin=rule.cutoff,
        direct=True,
        paired=paired,
    )


def measure(encoded, *, native=None, paired=False):
    """Meniscus splits facing area by the two chemical types in contact.

    The grid and distance taper are those of the usual surface score.
    Measuring both partners in the same pass keeps the approach practical
    for the whole candidate set, before any selection.
    """
    areas0 = areas(encoded, native=native, paired=paired)
    return Terms(
        NAMES + MENISCUS if paired else NAMES,
        (areas0 / (20.0 * np.sqrt(encoded.ligand.shape[1]))).astype(np.float32),
    )


def attach(terms, extra, *, solvent):
    keep = [j for j, k in enumerate(terms.names) if retained(k, solvent)]
    if len(keep) != len(terms.names) - 108 or extra.names not in (
        NAMES,
        NAMES + MENISCUS,
    ):
        raise ValueError("Cove requires the corresponding Caravel shell")
    return Terms(
        tuple(terms.names[j] for j in keep) + extra.names,
        np.column_stack([terms.matrix[:, keep], extra.matrix]),
    )
