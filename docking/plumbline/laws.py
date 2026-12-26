"""Analytical score families. Sharing a coefficient sums the corresponding terms."""

from functools import lru_cache
import numpy as np

from .basis import Terms

# Restrict the small score to contact curves, site capacity, burial and strain.
# The individual knot locations belong to the native contact kernel.
BASE_FAMILIES = ("lean", "core", "full", "skiff", "dory")
SURFACE_FAMILIES = ("scull", "lugsail", "coracle", "davit")
FAMILIES = BASE_FAMILIES + SURFACE_FAMILIES

# All directions were fixed by the physical constraints in the original fit.
# Give a single term each to attractive and unfavorable contacts of each kind.
DORY = (
    "native.energy",
    "box.centroid",
    "peak.max_vdw_overlap_A",
    "local.soft_overlap_A2",
    "local.metal_coordination_max",
    "local.available_buried_receptor_polar_max",
    "local.uncompensated_polar_occlusion_mass",
    "local.salt_contact_max",
    "local.same_charge_contact_mass",
    "local.aromatic_ring_face_max",
    "site.unique_hbond",
    "site.buried_hbond",
    "site.buried_unsatisfied",
    "site.buried_charge",
    "site.hydrophobic_enclosure",
    "site.internal_overlap",
)

# Five distance knots per role pair, ten role pairs, one shared overlap
# penalty. Keep the ligand and receptor roles ordered.
_SKIFF = frozenset(
    """
    native.energy native.log_gap native.relative
    box.centroid box.central box.mean_radius box.edge box.outside
    local.nearest_intramolecular_nonbonded_A local.intramolecular_nonbonded_mass
    local.hydrophobic_contact_compatibility local.shell_enclosure local.closest_backbone_A
    local.metal_coordination_max peak.max_vdw_overlap_A local.soft_overlap_A2
    local.ligand_donor_to_backbone_directional_mass local.ligand_acceptor_from_backbone_directional_mass
    local.ligand_donor_to_sidechain_directional_mass local.ligand_acceptor_from_sidechain_directional_mass
    local.salt_contact_max local.same_charge_contact_mass local.aromatic_ring_face_max
    local.aromatic_ring_edge_max local.pre_satisfied_receptor_polar_max
    local.uncompensated_polar_occlusion_mass
    site.unique_hbond site.buried_hbond site.buried_charge site.buried_unsatisfied
    site.hydrophobic_enclosure site.aromatic_enclosure site.polar_local_field
    site.screened_pairs site.internal_overlap
    polar.all.donor_aligned polar.all.acceptor_aligned
    polar.all.donor_conflict polar.all.acceptor_conflict
    burial.all.density burial.all.polar_density
    angular.all.packing_cross_residue_opposition angular.all.packing_quadrupole
""".split()
)


def _skiff(group, types, term, name):
    if group == "pair":
        if term == "soft_overlap":
            return "pair.all.soft_overlap"
        left, right = types
        if right == "metal":
            return f"pair.metal.{term}"

        def role(k):
            if k in ("alkyl", "aryl"):
                return "nonpolar"
            if k in ("polar", "ion"):
                return "polar"
            return "other"

        return f"pair.{role(left)}.{role(right)}.{term}"
    if group in ("angular", "polar", "burial"):
        name = f"{group}.all.{term}"
    return name if name in _SKIFF else None


def _joint_key(name, kind):
    group, *types, term = name.split(".")
    if kind == "full":
        return name
    if kind == "dory":
        return name if name in DORY else None
    if kind == "skiff":
        return _skiff(group, types, term, name)
    if kind in ("coracle", "davit"):
        if group in ("nacre", "cove"):
            partner, atom = types
            if atom in ("alkyl", "aryl"):
                chemistry = "carbon"
            elif kind == "coracle" and atom in ("cation", "anion"):
                chemistry = "ion"
            else:
                chemistry = "other"
            return f"{group}.{partner}.{chemistry}.{term}"
        if kind == "davit" and group == "caravel" and name.endswith(".3.75"):
            chemistry = "carbon" if types[0] in ("alkyl", "aryl") else "other"
            return f"caravel.{chemistry}.{types[1]}.3.75"
        return name if name in DORY else None
    if kind in SURFACE_FAMILIES:
        # Keep both directions of the solvent and direct surface measurements.
        # For each occupied site share one coefficient across nonpolar carbons,
        # another across all remaining atoms. Lugsail restores the central
        # contact band, retaining ligand and receptor chemical types there.
        if group in ("nacre", "cove"):
            return name
        if group == "caravel":
            if len(types) == 1:
                role = "nonpolar" if types[0] in ("alkyl", "aryl") else "other"
                return f"caravel.{role}.{term}"
            if kind == "lugsail" and name.endswith(".3.75"):
                return name
            return None
        return _skiff(group, types, term, name)
    if group in ("self", "torsion"):
        return name if kind == "core" else None
    if group == "pair":
        left, right = types
        if kind == "lean":
            if term == "soft_overlap":
                return "pair.all.overlap"
            if term in ("gaussian_m0_75", "gaussian_p2_00"):
                return None
            if right == "metal":
                return None
            if left in ("alkyl", "aryl") and right in ("alkyl", "aryl"):
                return f"pair.nonpolar.{term}"
            return f"pair.general.{term}"
        return "pair.all." + term
    if group in ("angular", "polar", "burial"):
        return f"{group}.all.{term}" if kind == "core" else None
    if group in ("native", "site", "shape"):
        return name
    if name in (
        "box.centroid",
        "box.edge",
        "peak.max_vdw_overlap_A",
        "local.soft_overlap_A2",
        "local.metal_coordination_max",
        "local.salt_contact_max",
        "local.aromatic_ring_face_max",
        "local.aromatic_ring_edge_max",
        "local.same_charge_contact_mass",
        "local.pre_satisfied_receptor_polar_max",
        "local.uncompensated_polar_occlusion_mass",
        "local.available_buried_receptor_polar_max",
    ):
        return name
    if kind == "core" and (
        group == "box"
        or name
        in (
            "local.hydrophobic_contact_compatibility",
            "local.shell_enclosure",
            "local.nearest_intramolecular_nonbonded_A",
            "local.intramolecular_nonbonded_mass",
            "local.shell_second_moment",
            "local.closest_backbone_A",
            "local.severe_overlap_count",
            "local.ligand_donor_to_backbone_directional_mass",
            "local.ligand_acceptor_from_backbone_directional_mass",
            "local.ligand_donor_to_sidechain_directional_mass",
            "local.ligand_acceptor_from_sidechain_directional_mass",
        )
    ):
        return name
    return None


@lru_cache(maxsize=32)
def _columns(names, kind, use_box):
    if kind not in FAMILIES:
        raise ValueError(f"Unknown scoring family {kind}")
    groups = {}
    for j, name in enumerate(names):
        key = _joint_key(name, kind)
        if key is not None and (use_box or not key.startswith("box.")):
            groups.setdefault(key, []).append(j)
    if kind in SURFACE_FAMILIES:
        size, box = {
            "coracle": (88, 1),
            "davit": (88, 1),
            "lugsail": (410, 5),
            "scull": (302, 5),
        }[kind]
        expected = size if use_box else size - box
        if len(groups) != expected:
            raise ValueError("Incomplete contact or surface measurements")
    return tuple(groups), tuple(groups.values())


def project(terms, kind, use_box=True):
    if kind == "full" and use_box:
        return terms
    names, groups = _columns(terms.names, kind, use_box)
    x = terms.matrix
    matrix = np.column_stack(
        [x[:, j[0]] if len(j) == 1 else x[:, j].sum(1) for j in groups]
    )
    return Terms(names, matrix)
