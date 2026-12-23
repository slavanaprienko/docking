"""Extract local, receptor-facing features for supplied heavy-atom ligand poses."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .._prepared import prepared
from ._site_geometry import (
    bell, bond_axes, dot, enclosure, hbond_range, max_at, min_at, oriented_factors, ramp,
    ring_geometry, sum_at, unit,
)
from ._site_inputs import CHEMISTRY_NAMES, RECEPTOR_CLASSES, RESIDUES, Ligand, Receptor

LIGAND_CONTEXT_NAMES = (
    "bond_axis_confidence", "pose_bond_length_mean_A", "pose_bond_length_sd_A",
    "nearest_intramolecular_nonbonded_A", "intramolecular_nonbonded_mass",
    "intramolecular_enclosure", "intramolecular_polar_complement",
    "internal_polar_shadow", "aromatic_plane_available", "explicit_h_direction_available",
)
RADIAL_KNOTS = (2.85, 3.75, 4.90, 6.30)
RADIAL_WIDTH = (.40, .54, .73, .79)
RADIAL_NAMES = tuple(f"rec_{kind}_mass_{radius:.2f}A"
                     for kind in RECEPTOR_CLASSES for radius in RADIAL_KNOTS)
RESIDUE_NAMES = tuple(f"rec_{name.lower()}_mass" for name in RESIDUES)
PACKING_NAMES = (
    "nearest_receptor_A", "nearest_polar_receptor_A", "near_contact_mass",
    "shell_mass", "shell_anisotropy", "shell_enclosure", "shell_second_moment",
    "axis_forward_packing", "axis_backward_packing", "axis_lateral_packing",
    "hydrophobic_packing", "hydrophobic_contact_compatibility",
    "max_vdw_overlap_A", "soft_overlap_A2", "severe_overlap_count", "metal_coordination_max",
    "buried_ligand_polar_unsatisfied", "closest_backbone_A",
)
DIRECTION_NAMES = tuple(
    f"{role}_{stat}" for role in ("ligand_donor_to_backbone", "ligand_donor_to_sidechain",
                                 "ligand_acceptor_from_backbone", "ligand_acceptor_from_sidechain")
    for stat in ("distance_mass", "directional_mass", "directional_max")
)
COMPETITION_NAMES = (
    "available_buried_receptor_polar_max", "available_buried_receptor_polar_mass",
    "pre_satisfied_receptor_polar_max", "pre_satisfied_receptor_polar_mass",
    "uncompensated_polar_occlusion_max", "uncompensated_polar_occlusion_mass",
    "available_receptor_donor_mass", "available_receptor_acceptor_mass",
    "occluded_available_receptor_donor_mass", "occluded_available_receptor_acceptor_mass",
)
ELECTROSTATIC_NAMES = (
    "positive_contact_mass", "negative_contact_mass", "screened_potential",
    "axis_projected_screened_potential", "salt_contact_max", "salt_contact_mass",
    "same_charge_contact_mass", "like_role_polar_contact_mass",
)
AROMATIC_NAMES = (
    "aromatic_ring_face_max", "aromatic_ring_edge_max", "aromatic_ring_face_mass",
    "aromatic_ring_edge_mass", "above_receptor_ring_face", "along_receptor_ring_edge",
    "ligand_cation_receptor_pi", "ligand_pi_receptor_cation",
)
FEATURE_NAMES = (
    CHEMISTRY_NAMES + LIGAND_CONTEXT_NAMES + RADIAL_NAMES + RESIDUE_NAMES + PACKING_NAMES
    + DIRECTION_NAMES + COMPETITION_NAMES + ELECTROSTATIC_NAMES + AROMATIC_NAMES
)
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
CHEMISTRY_INDICES = tuple(FEATURE_INDEX[name] for name in CHEMISTRY_NAMES)
COMPETITION_INDICES = tuple(FEATURE_INDEX[name] for name in COMPETITION_NAMES)
METADATA_VERSION = "site-choice/environment/v1"


def internal_context(ligand, xyz, confidence, normal, hydrogen):
    n, atoms, _ = xyz.shape
    delta = xyz[:, None] - xyz[:, :, None]
    d = np.linalg.norm(delta, axis=-1)
    bonded = ligand.exclude_local & ~np.eye(atoms, dtype=bool)
    degree = bonded.sum(axis=1)
    bond_mean = (d * bonded).sum(axis=-1) / np.maximum(degree, 1)
    bond_var = (np.square(d - bond_mean[..., None]) * bonded).sum(axis=-1) / np.maximum(degree, 1)
    free = ~ligand.exclude_local
    nearest = np.min(np.where(free, np.minimum(d, 7.5), 7.5), axis=-1)
    weight = ramp(d, 5., 3.) * free
    mass = weight.sum(axis=-1)
    vectors = (unit(delta) * weight[..., None]).sum(axis=-2)
    env = 1. - np.linalg.norm(vectors, axis=-1) / np.maximum(mass, 1.e-8)
    internal_enclosure = ramp(mass, 1., 6.) * ramp(env, .12, .70)
    opposite = (ligand.donor[:, None] & ligand.acceptor[None, :]) | (
        ligand.acceptor[:, None] & ligand.donor[None, :]
    )
    complement = (bell(d, 2.92, .43) * free * opposite).max(axis=-1)
    polar = (ligand.donor | ligand.acceptor)[None, None]
    shadow = (ramp(d, 5., 2.7) * polar * free).sum(axis=-1)
    return np.stack((confidence, bond_mean, np.sqrt(bond_var), nearest, mass, internal_enclosure,
                     complement, shadow, np.linalg.norm(normal, axis=-1) > .5,
                     (np.square(hydrogen).sum(axis=-1) > .25).any(axis=-1)), axis=-1).reshape(n, atoms, -1)


def aromatic_environment(ligand, receptor, xyz, center, normal, *, include_atoms=True):
    n, atoms, _ = xyz.shape
    out = np.zeros((n, atoms, len(AROMATIC_NAMES)), np.float32)
    if include_atoms and len(receptor.ring_center):
        delta = xyz[:, :, None] - receptor.ring_center[None, None]
        r = np.linalg.norm(delta, axis=-1)
        vertical = abs(np.einsum("parj,rj->par", delta, receptor.ring_normal))
        lateral = np.sqrt(np.maximum(0., r * r - vertical * vertical))
        face = bell(vertical, 3.65, .69) * ramp(lateral, 2.55, .80) * ramp(r, 6.1, 4.2)
        edge = bell(lateral, 4.7, .85) * ramp(vertical, 2.7, .60) * ramp(r, 6.8, 5.2)
        out[..., 4] = face.max(axis=-1)
        out[..., 5] = edge.max(axis=-1)
        positive = ligand.description[:, FEATURE_INDEX["formal_charge"]] > 0
        out[..., 6] = face.max(axis=-1) * positive

    if not len(ligand.rings):
        return out
    if len(receptor.ring_center):
        toward = receptor.ring_center[None, None] - center[:, :, None]
        r = np.linalg.norm(toward, axis=-1)
        direction = unit(toward)
        alignment = abs(normal @ receptor.ring_normal.T)
        h1 = abs(np.einsum("pqrj,pqj->pqr", direction, normal))
        h2 = abs(np.einsum("pqrj,rj->pqr", direction, receptor.ring_normal))
        face = (bell(r, 3.85, .77) * ramp(alignment, .62, .95) * ramp(np.minimum(h1, h2), .4, .80))
        edge = (bell(r, 5.05, .87) * ramp(alignment, .63, .18)
                * ramp(np.maximum(h1, h2), .58, .91) * ramp(np.minimum(h1, h2), .65, .25))
        for j, ring in enumerate(ligand.rings):
            ring_values = np.column_stack((face[:, j].max(axis=-1), edge[:, j].max(axis=-1),
                                           face[:, j].sum(axis=-1), edge[:, j].sum(axis=-1)))
            out[:, ring, :4] = np.maximum(out[:, ring, :4], ring_values[:, None])
    cations = np.flatnonzero(receptor.charge > 0)
    if len(cations):
        dx = receptor.xyz[cations][None, None] - center[:, :, None]
        r = np.linalg.norm(dx, axis=-1)
        offset = abs(np.einsum("pqrj,pqj->pqr", dx, normal))
        lateral = np.sqrt(np.maximum(0., r * r - offset * offset))
        contact = (bell(offset, 3.85, .78) * ramp(lateral, 2.65, .65)
                   * ramp(r, 6.25, 4.40) * receptor.charge[cations])
        for j, ring in enumerate(ligand.rings):
            out[:, ring, 7] = np.maximum(out[:, ring, 7], contact[:, j].max(axis=1)[:, None])
    return out


def polar_environment(ligand, rec, n, n_atoms, li, ri, distance, direction, ligand_axis,
                      ligand_degree, ligand_normal, ligand_hydrogen):
    polar = rec.donor[ri] | rec.acceptor[ri]
    keep = polar & (distance < 4.55)
    i, j, r, u = li[keep], ri[keep], distance[keep], direction[keep]
    a = i % n_atoms
    rec_donor, rec_acceptor = rec.donor[j], rec.acceptor[j]
    ligand_donor, ligand_acceptor = ligand.donor[a], ligand.acceptor[a]
    l_d, l_a = oriented_factors(
        u, ligand_axis[i], ligand_degree[a], ligand.lone_pair[a], ligand_normal[i], ligand_hydrogen[i],
    )
    r_d, r_a = oriented_factors(
        -u, rec.axes[j], rec.degree[j], rec.lone_pair[j], rec.normal[j], rec.hydrogen[j],
    )
    gd = ligand_donor & rec_acceptor
    ga = ligand_acceptor & rec_donor
    envelope = hbond_range(r)
    donor = gd * envelope * l_d * r_a
    acceptor = ga * envelope * l_a * r_d
    g = np.maximum(donor, acceptor)
    backbone = rec.backbone[j]
    directional = []
    for matched, oriented in ((gd, donor), (ga, acceptor)):
        for mask in (backbone, ~backbone):
            directional.extend((sum_at(envelope * matched * mask, i, n),
                                sum_at(oriented * mask, i, n),
                                max_at(oriented * mask, i, n)))

    # Existing bonds and availability are role-specific for donor/acceptor atoms.
    availability_d = (1. - rec.h_donor[j]) * rec.burial[j]
    availability_a = (1. - rec.h_acceptor[j]) * rec.burial[j]
    acceptor_open, donor_open = donor * availability_a, acceptor * availability_d
    available = np.maximum(acceptor_open, donor_open)
    competition = np.maximum(donor * rec.h_acceptor[j], acceptor * rec.h_donor[j])

    # Another ligand atom that satisfies this receptor role can compensate for
    # the approach blocked by this atom. Keep compensation within each pose.
    rec_modes = (i // n_atoms) * len(rec.xyz) + j
    rec_size = (n // n_atoms) * len(rec.xyz)
    best_to_rec_acc = max_at(donor, rec_modes, rec_size)[rec_modes]
    best_to_rec_don = max_at(acceptor, rec_modes, rec_size)[rec_modes]
    cover = ramp(r, 4.50, 2.85)
    blocked_d = cover * r_d * rec_donor * availability_d * (1. - best_to_rec_don)
    blocked_a = cover * r_a * rec_acceptor * availability_a * (1. - best_to_rec_acc)
    blocked = np.maximum(blocked_d, blocked_a)
    novelty = [
        max_at(available, i, n), sum_at(available, i, n),
        max_at(competition, i, n), sum_at(competition, i, n),
        max_at(blocked, i, n), sum_at(blocked, i, n),
        sum_at(donor_open, i, n), sum_at(acceptor_open, i, n),
        sum_at(blocked_d, i, n), sum_at(blocked_a, i, n),
    ]
    clashes = sum_at(envelope * ((ligand_donor & rec_donor) | (ligand_acceptor & rec_acceptor))
                     * ~(gd | ga), i, n)
    return directional, novelty, max_at(g, i, n), clashes


class AtomEnvironment:
    """A prepared receptor/ligand pair that accepts poses in heavy CCD order."""

    def __init__(self, receptor, ligand):
        self.receptor = receptor
        self.ligand = ligand
        self.atom_names = ligand.atom_names
        self.hydrogen_names = ligand.hydrogen_names
        self.atom_classes = ligand.classes
        self.feature_names = FEATURE_NAMES

    @classmethod
    def from_files(cls, receptor_cif, ligand_cif, chain=None):
        """Load one receptor mmCIF and one graph-only ligand CCD mmCIF."""
        return cls(prepared(Receptor.from_cif, Path(receptor_cif), chain),
                   Ligand.from_ccd(Path(ligand_cif)))

    def transform(self, xyz_A, *, hydrogen_xyz_A=None, atom_names=None, batch_size=16):
        """Return C-contiguous float32 with axes pose, heavy CCD atom, and feature."""
        xyz = np.asarray(xyz_A)
        if (xyz.ndim != 3 or xyz.shape[1:] != (len(self.atom_names), 3)
                or not np.issubdtype(xyz.dtype, np.floating) or not np.isfinite(xyz).all()):
            raise ValueError("Expected finite floating coordinates with shape (pose, heavy CCD atom, 3)")
        if atom_names is not None and tuple(atom_names) != self.atom_names:
            raise ValueError("Input atom names must equal heavy CCD atom order")
        if not isinstance(batch_size, int) or not 1 <= batch_size <= 64:
            raise ValueError("batch_size must be an integer from 1 to 64")
        hydrogen = None if hydrogen_xyz_A is None else np.asarray(hydrogen_xyz_A)
        if hydrogen is not None and (hydrogen.shape != (len(xyz), len(self.hydrogen_names), 3)
                                     or not np.isfinite(hydrogen).all()):
            raise ValueError("Expected finite hydrogen coordinates in CCD hydrogen order")
        out = np.empty((*xyz.shape[:2], len(FEATURE_NAMES)), dtype=np.float32)
        for start in range(0, len(xyz), batch_size):
            stop = min(start + batch_size, len(xyz))
            positions = np.asarray(xyz[start:stop], dtype=float)
            hp = None if hydrogen is None else np.asarray(hydrogen[start:stop], dtype=float)
            self._batch(positions, hp, out[start:stop])
        return out

    def _batch(self, xyz, hydrogen_xyz, out):
        rec, ligand = self.receptor, self.ligand
        n_poses, n_atoms, _ = xyz.shape
        n = n_poses * n_atoms
        center, normal, by_atom = ring_geometry(xyz, ligand.rings)
        axis, degree, confidence = bond_axes(xyz, ligand.edges)
        hydrogen = ligand.h_axes(xyz, hydrogen_xyz)
        internal = internal_context(ligand, xyz, confidence, by_atom, hydrogen)
        flat = xyz.reshape(n, 3)
        pair = cKDTree(flat).sparse_distance_matrix(rec.tree, 7.15, output_type="ndarray")
        li, ri, r = pair["i"], pair["j"], pair["v"]
        local = li % n_atoms
        direction = (rec.xyz[ri] - flat[li]) / np.maximum(r[:, None], 1.e-8)
        taper = ramp(r, 7.15, 6.15)
        shell = ramp(r, 6.10, 3.45)
        mass, anisotropy, burial = enclosure(direction, shell, li, n)
        axial = dot(axis.reshape(n, 3)[li], direction)
        alignment = [sum_at(shell * ramp(q, .10, .87), li, n) for q in (axial, -axial)]
        alignment.append(sum_at(shell * ramp(abs(axial), .85, .15), li, n))
        second = np.column_stack([
            sum_at(shell * direction[:, i] * direction[:, j], li, n)
            for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
        ]) / np.maximum(mass[:, None], 1.e-8)
        order = np.square(second[:, :3]).sum(axis=1) + 2 * np.square(second[:, 3:]).sum(axis=1)

        gaussian = bell(r[:, None], np.asarray(RADIAL_KNOTS), np.asarray(RADIAL_WIDTH)) * taper[:, None]
        radial = []
        for select in rec.types[ri].T:
            radial.extend(sum_at(values[select], li[select], n) for values in gaussian.T)
        identity_mass = shell * ramp(r, 2.15, 3.0)
        identity_key = li * len(RESIDUES) + rec.residue[ri]
        identities = sum_at(identity_mass, identity_key, n * len(RESIDUES)).reshape(n, -1)

        directional, competition, bound_hbond, like_roles = polar_environment(
            ligand, rec, n, n_atoms, li, ri, r, direction, axis.reshape(n, 3), degree,
            by_atom.reshape(n, 3), hydrogen.reshape(n, 3, 3),
        )
        radii = ligand.description[:, FEATURE_INDEX["vdw_radius_A"]]
        overlap = np.maximum(0., radii[local] + rec.radius[ri] - r)
        # Soften expected metal coordination distances while retaining hard collisions.
        attenuated = np.maximum(0., overlap - np.where(rec.metal[ri], .96, .48))
        rec_polar = rec.donor[ri] | rec.acceptor[ri]
        hydrophobe = rec.hydrophobic[ri] * bell(r, 4.05, .75)
        ligand_polar = np.tile(ligand.acceptor | ligand.donor, n_poses)
        metal = max_at(rec.metal[ri] * ligand.acceptor[local] * bell(r, 2.24, .43), li, n)
        packing = [
            min_at(r, li, n, 7.15), min_at(r[rec_polar], li[rec_polar], n, 7.15),
            sum_at(ramp(r, 4.45, 3.35), li, n), mass, anisotropy, burial, order, *alignment,
            sum_at(hydrophobe, li, n), sum_at(hydrophobe * ligand.hydrophobic[local], li, n),
            max_at(overlap, li, n), sum_at(np.square(attenuated), li, n),
            sum_at(attenuated > .50, li, n), metal,
            ligand_polar * burial * (1. - np.maximum(bound_hbond, metal)),
            min_at(r[rec.backbone[ri]], li[rec.backbone[ri]], n, 7.15),
        ]

        q = rec.charge[ri]
        ligand_q = ligand.description[local, FEATURE_INDEX["formal_charge"]]
        q_product = q * ligand_q
        ionic = bell(r, 3.35, .95) * taper
        potential = q * np.exp(-r / 3.8) / np.maximum(r, 2.)
        opposite = ionic * (q_product < 0) * abs(q)
        electrostatic = [
            sum_at(ionic * (q > 0) * q, li, n), sum_at(ionic * (q < 0) * -q, li, n),
            sum_at(potential, li, n), sum_at(potential * axial, li, n), max_at(opposite, li, n),
            sum_at(opposite, li, n), sum_at(ionic * (q_product > 0) * abs(q), li, n), like_roles,
        ]

        aromatic = aromatic_environment(ligand, rec, xyz, center, normal)
        chemistry = np.broadcast_to(ligand.description[None], (n_poses, n_atoms, len(CHEMISTRY_NAMES)))
        blocks = (
            chemistry, internal, np.column_stack(radial).reshape(n_poses, n_atoms, -1),
            identities.reshape(n_poses, n_atoms, -1),
            np.column_stack((*packing, *directional, *competition, *electrostatic)).reshape(n_poses, n_atoms, -1),
            aromatic,
        )
        column = 0
        for array in blocks:
            end = column + array.shape[-1]
            out[..., column:end] = array
            column = end
        if column != len(FEATURE_NAMES):
            raise RuntimeError("Feature names and output columns disagree")
