"""Compact interaction-network descriptors for frozen heavy-atom poses."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from .choice._environment import AtomEnvironment
from .choice._site_geometry import (bell, bond_axes, enclosure, hbond_range, max_at, oriented_factors,
                                    ramp, ring_geometry)
from .choice._site_inputs import CHEMISTRY_NAMES, PERIODIC


FEATURE_NAMES = (
    "hbond_raw_per_polar", "hbond_matched_per_polar", "hbond_capacity_fraction",
    "hbond_donor_matched", "hbond_acceptor_matched", "hbond_ligand_coverage",
    "hbond_receptor_roles", "hbond_residue_coverage", "hbond_available_buried",
    "hbond_presatisfied_competition", "hbond_occluded_available", "hbond_ligand_buried_unsatisfied",
    "hbond_local_cooperation", "hbond_linker_cooperation", "hbond_distinct_residue_pairs",
    "hbond_cooperative_max", "hbond_same_residue_pairs", "hbond_mean_graph_separation",
    "polar_hydrophobic_cooperation", "polar_hydrophobic_cooperative_max", "hydrophobic_linked_residue_bridges",
    "contact_residue_count", "contact_multipoint_residues", "contact_ligand_coverage",
    "contact_multiresidue_atoms", "contact_residue_effective_count", "contact_residue_dominance",
    "contact_residue_entropy", "contact_bonded_distinct_residues", "contact_bonded_same_residue",
    "contact_bridge_quality", "contact_multipoint_quality", "salt_raw_per_charge",
    "salt_matched_per_charge", "salt_capacity_fraction", "salt_distinct_residues",
    "salt_same_sign_repulsion", "metal_coordination_coverage",
    "receptor_clash_squared_per_atom", "receptor_clash_max", "receptor_clash_atoms",
    "receptor_clash_residues", "internal_nonbonded_clash_squared", "internal_nonbonded_clash_max",
    "internal_nonbonded_clash_pairs", "internal_onefour_clash_squared",
    "bond_length_deviation_mean", "bond_length_deviation_max", "bond_angle_deviation_mean",
    "bond_angle_deviation_max", "aromatic_planarity_max", "aromatic_planarity_mean",
)
CHEMISTRY = {name: i for i, name in enumerate(CHEMISTRY_NAMES)}


def peak(values):
    return float(np.max(values, initial=0.))


def matches(left, right, weights):
    """Maximum-weight one-to-one contacts, using only participating endpoints."""
    eligible = weights > 0
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return ids
    _, a = np.unique(left[ids], return_inverse=True)
    _, b = np.unique(right[ids], return_inverse=True)
    width = int(b.max()) + 1
    matrix = np.zeros((int(a.max()) + 1, width))
    np.maximum.at(matrix, (a, b), weights[ids])
    i, j = linear_sum_assignment(matrix, maximize=True)
    keys = a * width + b
    selected = []
    for key in (i * width + j)[matrix[i, j] > 0]:
        candidates = ids[keys == key]
        selected.append(candidates[np.argmax(weights[candidates])])
    return np.asarray(selected, dtype=np.intp)


def ratio(numerator, denominator):
    return float(numerator / max(float(denominator), 1.e-8))


class Network:
    """Reuse receptor preparation and ligand topology for all candidate poses."""

    def __init__(self, environment):
        self.environment = environment
        ligand = environment.ligand
        self.count = len(ligand.atom_names)
        u, v = ligand.edges.T
        adjacency = csr_matrix((np.ones(2 * len(u)), (np.r_[u, v], np.r_[v, u])),
                               shape=(self.count, self.count))
        self.graph_distance = shortest_path(adjacency, directed=False, unweighted=True)
        first, second = np.triu_indices(self.count, 1)
        distance = self.graph_distance[first, second]
        self.nonbonded = (first[distance >= 4], second[distance >= 4])
        self.onefour = (first[distance == 3], second[distance == 3])
        self.radii = ligand.description[:, CHEMISTRY["vdw_radius_A"]]
        self.charge = ligand.description[:, CHEMISTRY["formal_charge"]]
        number = ligand.description[:, CHEMISTRY["atomic_number"]].astype(int)
        covalent = np.array([PERIODIC.GetRcovalent(int(z)) for z in number])
        self.bond_length = covalent[u] + covalent[v]
        self.polar = ligand.donor | ligand.acceptor
        self.polar_count = max(1, int(self.polar.sum()))
        descriptions = ligand.description
        angles, expected = [], []
        for center in range(self.count):
            ring = descriptions[center, CHEMISTRY["smallest_ring_size"]]
            if 0 < ring < 5:
                continue
            target = (-1. if descriptions[center, CHEMISTRY["hybrid_sp"]] else
                      -.5 if descriptions[center, CHEMISTRY["hybrid_sp2"]] else
                      -1. / 3 if descriptions[center, CHEMISTRY["hybrid_sp3"]] else None)
            if target is None:
                continue
            neighbors = adjacency.indices[adjacency.indptr[center]:adjacency.indptr[center + 1]]
            for i, a in enumerate(neighbors):
                for b in neighbors[i + 1:]:
                    angles.append((a, center, b))
                    expected.append(target)
        self.angles = np.asarray(angles, dtype=np.intp).reshape(-1, 3)
        self.angle_cosine = np.asarray(expected)

    @classmethod
    def from_files(cls, receptor, ligand, chain=None):
        return cls(AtomEnvironment.from_files(receptor, ligand, chain))

    def transform(self, xyz, *, names=None, batch_size=18):
        xyz = np.asarray(xyz, dtype=float)
        if (xyz.ndim != 3 or xyz.shape[1:] != (self.count, 3) or not len(xyz)
                or not np.isfinite(xyz).all() or not isinstance(batch_size, int) or batch_size < 1):
            raise ValueError("Invalid Knot pose coordinates")
        if names is not None and tuple(names) != self.environment.atom_names:
            raise ValueError("Knot input atom order differs from the query CCD")
        return np.ascontiguousarray(np.concatenate([self._batch(xyz[i:i + batch_size])
                                                     for i in range(0, len(xyz), batch_size)]), dtype=np.float32)

    def _batch(self, xyz):
        rec, ligand = self.environment.receptor, self.environment.ligand
        n = self.count
        centers, normals, by_atom = ring_geometry(xyz, ligand.rings)
        axes, degree, _ = bond_axes(xyz, ligand.edges)
        flat = xyz.reshape(-1, 3)
        pair = cKDTree(flat).sparse_distance_matrix(rec.tree, 5.6, output_type="ndarray")
        order = np.argsort(pair["i"] // n, kind="stable")
        li, ri, r = (pair[key][order] for key in ("i", "j", "v"))
        local = li % n
        toward = (rec.xyz[ri] - flat[li]) / np.maximum(r[:, None], 1.e-8)
        _, _, burial = enclosure(toward, ramp(r, 5.6, 3.45), li, len(flat))
        polar = (rec.donor[ri] | rec.acceptor[ri]) & (r < 4.55)
        ld = np.zeros(len(li))
        la = np.zeros(len(li))
        rd = np.zeros(len(li))
        ra = np.zeros(len(li))
        a, b = local[polar], ri[polar]
        ld[polar], la[polar] = oriented_factors(
            toward[polar], axes.reshape(-1, 3)[li[polar]], degree[a], ligand.lone_pair[a],
            by_atom.reshape(-1, 3)[li[polar]], np.zeros((len(a), 3, 3)))
        rd[polar], ra[polar] = oriented_factors(
            -toward[polar], rec.axes[b], rec.degree[b], rec.lone_pair[b], rec.normal[b], rec.hydrogen[b])
        donor = hbond_range(r) * ld * ra * ligand.donor[local] * rec.acceptor[ri]
        acceptor = hbond_range(r) * la * rd * ligand.acceptor[local] * rec.donor[ri]
        # An amphoteric atom pair can supply one bond direction. Keep the
        # stronger direction before assigning the two role capacities.
        donor_preferred = donor >= acceptor
        donor *= donor_preferred
        acceptor *= ~donor_preferred
        offsets = np.r_[0, np.cumsum(np.bincount(li // n, minlength=len(xyz)))]
        rows = []
        for i in range(len(xyz)):
            s = slice(offsets[i], offsets[i + 1])
            values = self._contacts(local[s], ri[s], r[s], donor[s], acceptor[s], rd[s], ra[s],
                                    burial[i * n:(i + 1) * n])
            values.extend(self._internal(xyz[i], centers[i], normals[i]))
            rows.append(values)
        values = np.asarray(rows, dtype=np.float32)
        if values.shape != (len(xyz), len(FEATURE_NAMES)) or not np.isfinite(values).all():
            raise ValueError("Invalid Knot descriptor values")
        return values

    def _contacts(self, a, b, r, donor, acceptor, rec_donor, rec_acceptor, ligand_burial):
        rec, ligand = self.environment.receptor, self.environment.ligand
        n, p = self.count, self.polar_count
        residues, residue = np.unique(rec.residue_index[b], return_inverse=True)
        # Unique matching is separate for each chemical role, so an amphoteric
        # atom can use one donor and one acceptor slot. No atom role is reused.
        di, ai = matches(a, b, donor), matches(a, b, acceptor)
        selected = np.r_[di, ai]
        weights = np.r_[donor[di], acceptor[ai]]
        availability = np.r_[1. - rec.h_acceptor[b[di]], 1. - rec.h_donor[b[ai]]]
        presatisfied = 1. - availability
        la, rb, rr = a[selected], b[selected], residue[selected]
        total, raw = weights.sum(), donor.sum() + acceptor.sum()
        significant = weights > .12
        metal_quality = bell(r, 2.24, .43) * rec.metal[b] * ligand.acceptor[a]
        covered = np.maximum(max_at(weights, la, n), max_at(metal_quality, a, n))
        # Occlusion is counted once per receptor role. A close approach
        # without a selected complementary bond consumes available burial.
        rec_atoms, atom_index = np.unique(b, return_inverse=True)
        cover = ramp(r, 4.50, 2.85)
        d_covered = max_at(cover * rec_donor * rec.donor[b], atom_index, len(rec_atoms))
        a_covered = max_at(cover * rec_acceptor * rec.acceptor[b], atom_index, len(rec_atoms))
        d_satisfied = max_at(acceptor[ai], atom_index[ai], len(rec_atoms))
        a_satisfied = max_at(donor[di], atom_index[di], len(rec_atoms))
        blocked = (np.maximum(d_covered - d_satisfied, 0.) * (1. - rec.h_donor[rec_atoms])
                   + np.maximum(a_covered - a_satisfied, 0.) * (1. - rec.h_acceptor[rec_atoms]))
        rows = [
            raw / p, total / p, ratio(total, raw), donor[di].sum() / p, acceptor[ai].sum() / p,
            len(np.unique(la[significant])) / p,
            significant.sum() / p, len(np.unique(rr[significant])) / p,
            (weights * availability * rec.burial[rb]).sum() / p, (weights * presatisfied).sum() / p,
            (blocked * rec.burial[rec_atoms]).sum() / p,
            (self.polar * ligand_burial * (1. - covered)).sum() / p,
        ]
        # Cooperative polar contacts spanning neighboring query atoms and
        # distinct receptor residues; one edge alone cannot create a motif.
        i, j = np.triu_indices(len(selected), 1)
        distance = self.graph_distance[la[i], la[j]]
        strength = weights[i] * weights[j]
        distinct = (rr[i] != rr[j]) & (distance > 0)
        same = (rr[i] == rr[j]) & (distance > 0)
        cooperative = distinct & (distance <= 6)
        rows.extend((
            strength[distinct & (distance <= 3)].sum() / p,
            strength[distinct & (distance > 3) & (distance <= 6)].sum() / p,
            len(np.unique(np.column_stack((np.minimum(rr[i], rr[j]), np.maximum(rr[i], rr[j])))[
                cooperative & (strength > .015)], axis=0)) / p,
            peak(strength[cooperative]), strength[same & (distance <= 6)].sum() / p,
            ratio((np.minimum(distance[distinct], 12.) * strength[distinct]).sum(), strength[distinct].sum()),
        ))

        hydrophobic = bell(r, 4.05, .65) * ligand.hydrophobic[a] * rec.hydrophobic[b]
        hydro_matrix = np.zeros((n, len(residues)))
        np.maximum.at(hydro_matrix, (a, residue), hydrophobic)
        if len(residues):
            hydro_residue = hydro_matrix.argmax(1)
            hydro_quality = hydro_matrix.max(1)
            polar_atoms, hydro_atoms = np.nonzero((self.graph_distance[la] > 0) &
                                                 (self.graph_distance[la] <= 3) &
                                                 (rr[:, None] != hydro_residue) & (hydro_quality > .1))
            mixed = weights[polar_atoms] * hydro_quality[hydro_atoms]
            u, v = ligand.edges.T
            hydro_bridge = (hydro_residue[u] != hydro_residue[v]) & (hydro_quality[u] > .1) & (hydro_quality[v] > .1)
            rows.extend((mixed.sum() / p, peak(mixed),
                         (hydro_quality[u] * hydro_quality[v])[hydro_bridge].sum() / max(len(u), 1)))
        else:
            rows.extend((0., 0., 0.))

        # Count at most one contact per ligand-atom/receptor-residue pair.
        # Diversity and multipoint motifs are insensitive to the number of
        # chemically redundant atoms in a residue.
        contact = ramp(r, 4.6, 3.4) * ramp(r, 2.15, 2.8)
        matrix = np.zeros((n, len(residues)))
        np.maximum.at(matrix, (a, residue), contact)
        strong = matrix > .25
        residue_mass = matrix.sum(0)
        residue_fraction = residue_mass / max(residue_mass.sum(), 1.e-8)
        entropy = -np.sum(residue_fraction * np.log(np.maximum(residue_fraction, 1.e-8)))
        atom_count = strong.sum(1)
        residue_count = strong.sum(0)
        present = residue_count > 0
        effective = 1. / max(float(np.square(residue_fraction).sum()), 1.e-8) if residue_mass.sum() else 0.
        u, v = ligand.edges.T
        if len(residues):
            best = matrix.argmax(1)
            quality = matrix[np.arange(n), best]
            bridge = (best[u] != best[v]) & (quality[u] > .25) & (quality[v] > .25)
            shared = np.max(np.minimum(matrix[u], matrix[v]), axis=1)
        else:
            quality, bridge, shared = np.zeros(n), np.zeros(len(u), bool), np.zeros(len(u))
        rows.extend((
            present.sum() / n, (residue_count > 1).sum() / n, (atom_count > 0).mean(), (atom_count > 1).mean(),
            effective / n, peak(residue_fraction), entropy / max(np.log(max(len(residues), 2)), 1.),
            bridge.sum() / max(len(u), 1), (shared > .25).sum() / max(len(u), 1),
            (quality[u] * quality[v])[bridge].sum() / max(len(u), 1), shared.sum() / max(len(u), 1),
        ))

        charge = self.charge[a] * rec.charge[b]
        ionic = bell(r, 3.35, .95) * np.abs(charge)
        opposite = ionic * (charge < 0)
        # Salt groups such as Asp/Glu distribute charge over residue atoms.
        # Aggregate once per ligand ion and receptor residue before matching.
        salt = np.zeros((n, len(residues)))
        np.add.at(salt, (a, residue), opposite)
        salt = np.minimum(salt, 1.)
        sa, sr = np.nonzero(salt)
        salt_weight = salt[sa, sr]
        chosen = matches(sa, sr, salt_weight)
        charges = max(1, np.count_nonzero(self.charge))
        rows.extend((opposite.sum() / charges, salt_weight[chosen].sum() / charges,
                     ratio(salt_weight[chosen].sum(), opposite.sum()),
                     (salt_weight[chosen] > .1).sum() / charges, (ionic * (charge > 0)).sum() / charges,
                     (max_at(metal_quality, a, n) > .25).sum() / p))
        clash = np.maximum(0., self.radii[a] + rec.radius[b] - r - np.where(rec.metal[b], .96, .48))
        severe = clash > .5
        rows.extend((np.square(clash).sum() / n, peak(clash), len(np.unique(a[severe])) / n,
                     len(np.unique(residue[severe])) / n))
        return rows

    def _internal(self, xyz, centers, normals):
        ligand, n = self.environment.ligand, self.count
        first, second = self.nonbonded
        distance = np.linalg.norm(xyz[first] - xyz[second], axis=1)
        clash = np.maximum(0., .82 * (self.radii[first] + self.radii[second]) - distance)
        i, j = self.onefour
        distance = np.linalg.norm(xyz[i] - xyz[j], axis=1)
        onefour = np.maximum(0., .76 * (self.radii[i] + self.radii[j]) - distance)
        u, v = ligand.edges.T
        length = np.linalg.norm(xyz[u] - xyz[v], axis=1)
        bond = np.maximum(0., np.abs(length - self.bond_length) - .13)
        a, b, c = self.angles.T
        left, right = xyz[a] - xyz[b], xyz[c] - xyz[b]
        cosine = np.einsum("ij,ij->i", left, right) / np.maximum(
            np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), 1.e-8)
        angle = np.maximum(0., np.abs(cosine - self.angle_cosine) - .15)
        plane = np.array([np.sqrt(np.square((xyz[ring] - center) @ normal).mean())
                          for ring, center, normal in zip(ligand.rings, centers, normals, strict=True)])
        return [np.square(clash).sum() / n, peak(clash), (clash > .2).sum() / n,
                np.square(onefour).sum() / n, ratio(bond.sum(), max(len(bond), 1)), peak(bond),
                ratio(angle.sum(), max(len(angle), 1)), peak(angle), peak(plane), ratio(plane.sum(), max(len(plane), 1))]


def augmented_pool(pool, values):
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (len(pool.xyz), len(FEATURE_NAMES)) or not np.isfinite(values).all():
        raise ValueError("Invalid Knot union feature matrix")
    return replace(pool, values=np.ascontiguousarray(np.column_stack(
        (pool.values, values, values - values[pool.incumbent])), dtype=np.float32))


def paired_pool(data, receptor, ligand):
    from . import weft_rank

    pool = weft_rank.pair_features(data["arms"], data["diagnostics"], data["rotors"], data["budget"])
    values = Network.from_files(receptor, ligand).transform(pool.xyz, names=data["names"])
    return augmented_pool(pool, values)


def paired_feature_names():
    from . import weft_rank

    return (weft_rank.FEATURE_NAMES + tuple("knot_" + name for name in FEATURE_NAMES)
            + tuple("knot_incumbent_delta_" + name for name in FEATURE_NAMES))


@lru_cache(maxsize=2)
def load(path):
    import lightgbm

    model = lightgbm.Booster(model_file=str(path))
    if tuple(model.feature_name()) != paired_feature_names():
        raise ValueError("Incompatible Knot paired ranker feature schema")
    return model


def select(model, pool, receipt):
    from . import flotilla, weft_rank

    scores = load(str(Path(model).resolve())).predict(pool.values, num_threads=1)
    candidate = flotilla.choose(pool.values, scores, pool.xyz)
    rule = receipt["rule"]
    margins = flotilla.gate_margins(scores, pool.incumbent, candidate)
    value = margins[rule["metric"]]
    replaced = weft_rank.accept(rule, value, margins["absolute"], candidate, pool.incumbent)
    return dict(candidate=candidate, incumbent=pool.incumbent, weft=pool.weft_incumbent,
                gated=candidate if replaced else pool.incumbent, replaced=replaced, value=value,
                **margins)
