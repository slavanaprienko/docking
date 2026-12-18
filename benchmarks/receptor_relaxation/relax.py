"""Optional CPU-only, protein-only OpenMM preparation and restraint."""

from collections import Counter, defaultdict
from io import StringIO
import random
import time
from unittest.mock import patch

import numpy as np
import openmm as mm
from openmm import app, unit
from pdbfixer import PDBFixer

from structure import BACKBONE, Site, write_cif


SEED = 1729
# kJ mol^-1 nm^-2 for observed heavy atoms only.
BACKBONE_OR_DISTAL_K = 5000
POCKET_SIDECHAIN_K = 1000
POCKET_RADIUS_A = 8.0
CLASH_A = 1.6
H_CONTACT_A = .75
H_RESEED_CLEARANCE_A = 1.20
H_BOND_DEVIATION_A = .25
H_BOND_A = {"C": 1.09, "N": 1.01, "O": .96, "S": 1.34}
FORCE_GATE = 25.0
MINIMIZER_TOLERANCE = 10.0
MAX_ITERATIONS = 300


class PreparationError(RuntimeError):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


def cpu_platform():
    platform = mm.Platform.getPlatformByName("CPU")
    platform.setPropertyDefaultValue("Threads", "1")
    platform.setPropertyDefaultValue("DeterministicForces", "true")
    return platform


def coordinates(positions):
    return np.asarray(positions.value_in_unit(unit.angstrom), dtype=float)


def atoms_with_positions(topology, xyz):
    return {(int(atom.residue.id), atom.name): Site(atom.element.symbol.upper(), xyz[atom.index])
            for atom in topology.atoms()}


def _observed_cystines(topology, xyz):
    sulfurs = [atom for atom in topology.atoms() if atom.residue.name == "CYS" and atom.name == "SG"]
    pairs = []
    for i, high in enumerate(sulfurs):
        for low in sulfurs[:i]:
            distance = float(np.linalg.norm(xyz[high.index] - xyz[low.index]))
            if 1.8 <= distance <= 2.25:
                pairs.append((int(low.residue.id), int(high.residue.id), distance))
    participation = Counter(seq for low, high, _ in pairs for seq in (low, high))
    if any(count > 1 for count in participation.values()):
        raise PreparationError("Ambiguous cystine partners at observed sulfur positions", pairs=pairs)
    return pairs


def _preserve_cystines(topology, pairs):
    sulfur = {int(atom.residue.id): atom for atom in topology.atoms()
              if atom.residue.name == "CYS" and atom.name == "SG"}
    existing = {frozenset((a.index, b.index)) for a, b in topology.bonds()}
    for i, j, _ in pairs:
        if i in sulfur and j in sulfur and frozenset((sulfur[i].index, sulfur[j].index)) not in existing:
            topology.addBond(sulfur[i], sulfur[j])


def _check_topology(topology, selection, cystines):
    expected = {(i, j) for fragment in selection.fragments for i, j in zip(fragment, fragment[1:])}
    allowed_cystines = {frozenset((i, j)) for i, j, _ in cystines}
    expected_chains = selection.fragment_ids
    actual_chains = {int(r.id): r.chain.id for r in topology.residues()}
    if expected_chains != actual_chains or topology.getNumResidues() != len(expected_chains):
        raise PreparationError("OpenMM topology changed the residue-to-fragment mapping")
    peptides, disulfides = set(), set()
    for a, b in topology.bonds():
        i, j = int(a.residue.id), int(b.residue.id)
        if i == j:
            continue
        if a.residue.name == b.residue.name == "CYS" and a.name == b.name == "SG":
            disulfides.add(frozenset((i, j)))
        elif a.name == "C" and b.name == "N":
            peptides.add((i, j))
        elif a.name == "N" and b.name == "C":
            peptides.add((j, i))
        else:
            raise PreparationError("Unsupported cross-residue covalent topology")
    if peptides != expected or disulfides != allowed_cystines:
        raise PreparationError("Unregistered peptide or cystine bond after preparation")


def _neighbors(topology):
    bonds = defaultdict(set)
    for a, b in topology.bonds():
        bonds[a.index].add(b.index)
        bonds[b.index].add(a.index)
    return bonds


def _heavy_clashes(topology, xyz, selection):
    atoms = list(topology.atoms())
    heavy = np.asarray([atom.index for atom in atoms if atom.element != app.element.hydrogen])
    topology_bonds = _neighbors(topology)
    count = 0
    smallest = np.inf
    samples = []
    for start in range(0, len(heavy), 128):
        block = heavy[start:start + 128]
        distance_sq = np.square(xyz[block, None] - xyz[None, heavy]).sum(axis=2)
        distance_sq[block[:, None] >= heavy] = np.inf
        for row, atom in enumerate(block):
            direct = topology_bonds[atom]
            excluded = direct | {k for neighbor in direct for k in topology_bonds[neighbor]}
            matches = np.isin(heavy, list(excluded))
            distance_sq[row, matches] = np.inf
        smallest = min(smallest, float(distance_sq.min()))
        close = np.argwhere(distance_sq < CLASH_A ** 2)
        count += len(close)
        samples.extend((float(distance_sq[i, j]), int(block[i]), int(heavy[j])) for i, j in close)
        if len(samples) > 20:
            samples = sorted(samples)[:20]
    reported = []
    for square, i, j in sorted(samples):
        left, right = (f"{selection.residues[int(atoms[k].residue.id)].identity}/{atoms[k].name}" for k in (i, j))
        reported.append({"atoms": [left, right], "distance_A": square ** .5})
    return {"severe_heavy_overlap_count": count, "severe_heavy_overlap_examples": reported,
            "min_nonbonded_heavy_A": smallest ** .5 if np.isfinite(smallest) else None}


def _hydrogens(topology):
    atoms = list(topology.atoms())
    bonds = _neighbors(topology)
    environment = {}
    for atom in atoms:
        if atom.element != app.element.hydrogen:
            continue
        if len(bonds[atom.index]) != 1:
            raise PreparationError("Hydrogen lacks exactly one covalent parent", atom=atom.name)
        parent, = bonds[atom.index]
        symbol = atoms[parent].element.symbol.upper()
        if symbol not in H_BOND_A:
            raise PreparationError("Unsupported element bonded to hydrogen", element=symbol, atom=atom.name)
        excluded = bonds[parent] | {atom.index, parent}
        others = np.asarray([j for j in range(len(atoms)) if j not in excluded], dtype=int)
        environment[atom.index] = (parent, symbol, others)
    return environment


def _hydrogen_issues(xyz, environment):
    issues = set()
    closest = np.inf
    longest_error = 0.0
    for i, (parent, symbol, others) in environment.items():
        distance = float(np.sqrt(np.square(xyz[others] - xyz[i]).sum(axis=1).min(initial=np.inf)))
        error = abs(float(np.linalg.norm(xyz[i] - xyz[parent])) - H_BOND_A[symbol])
        closest = min(closest, distance)
        longest_error = max(longest_error, error)
        if distance < H_CONTACT_A or error > H_BOND_DEVIATION_A:
            issues.add(i)
    return issues, {"count": len(issues), "minimum_nonbonded_A": closest if np.isfinite(closest) else None,
                    "maximum_bond_deviation_A": longest_error}


def _directions(count=192):
    i = np.arange(count)
    z = 1 - 2 * (i + .5) / count
    angle = np.pi * (3 - np.sqrt(5)) * i
    radius = np.sqrt(1 - z * z)
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))


def _reseed(xyz, environment, extra=()):
    trial = xyz.copy()
    bad, _ = _hydrogen_issues(trial, environment)
    moved = set()
    extra = set(extra)
    sphere = _directions()
    for i in sorted(bad | extra):
        parent, symbol, others = environment[i]
        origin = trial[parent]
        old_direction = trial[i] - origin
        norm = np.linalg.norm(old_direction)
        old_direction = old_direction / norm if norm > 1e-8 else np.zeros(3)
        directions = np.vstack((old_direction, sphere)) if norm > 1e-8 else sphere
        points = origin + H_BOND_A[symbol] * directions
        distances_sq = np.square(points[:, None] - trial[None, others]).sum(axis=2)
        clearance = np.sqrt(distances_sq.min(axis=1, initial=np.inf))
        cosine = directions @ old_direction
        allowed = clearance >= H_RESEED_CLEARANCE_A
        if symbol == "C":
            allowed &= cosine >= np.cos(np.deg2rad(35))
        if i in extra:
            allowed &= np.linalg.norm(points - xyz[i], axis=1) >= .25
        if allowed.any():
            rank = np.where(allowed, cosine + .001 * np.minimum(clearance, 3.0), -np.inf)
            trial[i] = points[np.argmax(rank)]
            moved.add(i)
    return trial, moved


def _quality(topology, xyz, selection, environment):
    if not np.isfinite(xyz).all():
        raise PreparationError("Nonfinite OpenMM geometry")
    atoms = atoms_with_positions(topology, xyz)
    observed = selection.heavy_atoms
    if any(key not in atoms or atoms[key].element != site.element for key, site in observed.items()):
        raise PreparationError("Observed heavy atom identities changed during preparation")
    original = np.array([site.xyz for site in observed.values()])
    current = np.array([atoms[key].xyz for key in observed])
    shifts = current - original
    distances = np.linalg.norm(shifts, axis=1)
    backbone = np.array([key[1] in BACKBONE for key in observed])
    pocket = np.linalg.norm(original - selection.center, axis=1) <= POCKET_RADIUS_A
    backbone_distance = [float(np.linalg.norm(atoms[i, "C"].xyz - atoms[j, "N"].xyz))
                         for fragment in selection.fragments for i, j in zip(fragment, fragment[1:])]
    heavy_coords = np.array([site.xyz for site in atoms.values() if site.element != "H"])
    spectators = []
    for residue in selection.spectators:
        position = next(iter(residue.heavy.values())).xyz
        spectators.append({"ion": residue.identity,
                           "closest_heavy_protein_A": float(np.linalg.norm(heavy_coords - position, axis=1).min())})
    problems, hydrogen_report = _hydrogen_issues(xyz, environment)
    report = {"observed_heavy_rmsd_A": float(np.sqrt(np.square(distances).mean())),
              "maximum_observed_heavy_shift_A": float(distances.max()),
              "observed_heavy_centroid_shift_A": float(np.linalg.norm(shifts.mean(axis=0))),
              "observed_backbone_rmsd_A": float(np.sqrt(np.square(distances[backbone]).mean())),
              "observed_pocket_heavy_rmsd_A": float(np.sqrt(np.square(distances[pocket]).mean())),
              "peptides_outside_1_0_to_1_75_A": sum(not 1.0 <= n <= 1.75 for n in backbone_distance),
              "hydrogen_geometry": hydrogen_report, "spectator_contacts": spectators,
              **_heavy_clashes(topology, xyz, selection)}
    return report, problems


def _repair(selection, platform, report):
    started = time.perf_counter()
    stream = StringIO()
    write_cif(stream, selection, selection.heavy_atoms, for_openmm=True)
    stream.seek(0)
    fixer = PDBFixer(pdbxfile=stream, platform=platform)
    original = coordinates(fixer.positions)
    original_atoms = atoms_with_positions(fixer.topology, original)
    if original_atoms.keys() != selection.heavy_atoms.keys():
        raise PreparationError("Observed heavy atom identities changed on OpenMM import")
    cystines = _observed_cystines(fixer.topology, original)
    _preserve_cystines(fixer.topology, cystines)
    _check_topology(fixer.topology, selection, cystines)
    report["observed_cystines"] = cystines
    report["original_quality"] = _quality(fixer.topology, original, selection, {})[0]
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    report["missing_sidechain_atoms"] = {selection.residues[int(res.id)].identity: [atom.name for atom in atoms]
                                         for res, atoms in fixer.missingAtoms.items()}
    report["missing_terminal_atoms"] = {selection.residues[int(res.id)].identity: list(atoms)
                                        for res, atoms in fixer.missingTerminals.items()}
    expected_added = sum(len(atoms) for atoms in fixer.missingAtoms.values()) + sum(map(len, fixer.missingTerminals.values()))

    def copy_verified_cystines(topology, _positions):
        _preserve_cystines(topology, cystines)

    with patch.object(app.Topology, "createDisulfideBonds", copy_verified_cystines):
        fixer.addMissingAtoms(seed=SEED)
    _check_topology(fixer.topology, selection, cystines)
    report["seconds"]["repair_heavy_atoms"] = time.perf_counter() - started
    started = time.perf_counter()
    modeller = app.Modeller(fixer.topology, fixer.positions)
    field = app.ForceField("amber14/protein.ff14SB.xml")
    random.seed(SEED)
    variants = modeller.addHydrogens(forcefield=field, pH=7.0, platform=platform)
    topology = modeller.topology
    _check_topology(topology, selection, cystines)
    matched = field.getMatchingTemplates(topology)
    selected = list(topology.residues())
    histidines = {int(res.id): variant for res, variant in zip(selected, variants, strict=True)
                  if res.name == "HIS" and variant in {"HID", "HIE", "HIP"}}
    if len(histidines) != sum(res.name == "HIS" for res in selected):
        raise PreparationError("A histidine protonation variant could not be assigned")
    templates = {int(res.id): template.name for res, template in zip(selected, matched, strict=True)}
    terminals = [(fragment[0], fragment[-1]) for fragment in selection.fragments]
    report["termini"] = [{"n_terminal_label": i, "n_template": templates[i],
                           "c_terminal_label": j, "c_template": templates[j]} for i, j in terminals]
    if any(not (templates[i].startswith("N") and templates[j].startswith("C")) for i, j in terminals):
        raise PreparationError("AMBER did not assign independent fragment termini")
    xyz = coordinates(modeller.positions)
    environment = _hydrogens(topology)
    first_issues, first_quality = _hydrogen_issues(xyz, environment)
    moved = set()
    for _ in range(2):
        if not _hydrogen_issues(xyz, environment)[0]:
            break
        xyz, changed = _reseed(xyz, environment)
        moved.update(changed)
    quality, issues = _quality(topology, xyz, selection, environment)
    if issues or any(contact["closest_heavy_protein_A"] <= 4 for contact in quality["spectator_contacts"]):
        raise PreparationError("Repaired geometry failed hydrogen or spectator-ion checks", repaired_quality=quality)
    if quality["maximum_observed_heavy_shift_A"] > 1e-5:
        raise PreparationError("Repair moved an observed heavy atom", repaired_quality=quality)
    repaired = atoms_with_positions(topology, xyz)
    if sum(site.element != "H" for site in repaired.values()) != len(selection.heavy_atoms) + expected_added:
        raise PreparationError("Unexpected heavy atom count after repair")
    report["repaired_quality"] = quality
    report["hydrogens_before_reseeding"] = first_quality
    report["hydrogen_count_requiring_reseeding"] = len(first_issues)
    report["hydrogen_count_reseeded"] = len(moved)
    report["histidines"] = histidines
    report["seconds"]["protonation_and_geometry_checks"] = time.perf_counter() - started
    return topology, xyz, environment, histidines


def _minimize(selection, topology, repaired, environment, platform, report):
    started = time.perf_counter()
    field = app.ForceField("amber14/protein.ff14SB.xml", "implicit/obc2.xml")
    system = field.createSystem(topology, nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.2 * unit.nanometer, implicitSolventKappa=1.27 / unit.nanometer,
        constraints=None, rigidWater=False)
    restraint = mm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for parameter in ("x0", "y0", "z0", "k"):
        restraint.addPerParticleParameter(parameter)
    observed = selection.heavy_atoms
    for atom in topology.atoms():
        site = observed.get((int(atom.residue.id), atom.name))
        if site is None:
            continue
        strong = atom.name in BACKBONE or np.linalg.norm(site.xyz - selection.center) > POCKET_RADIUS_A
        k = BACKBONE_OR_DISTAL_K if strong else POCKET_SIDECHAIN_K
        restraint.addParticle(atom.index, [*(site.xyz / 10), k])
    system.addForce(restraint)
    integrator = mm.VerletIntegrator(.001 * unit.picoseconds)
    context = mm.Context(system, integrator, platform)
    context.setPositions(repaired * unit.angstrom)
    report["seconds"]["minimization_setup"] = time.perf_counter() - started
    force_units = unit.kilojoule_per_mole / unit.nanometer
    e_unit = unit.kilojoule_per_mole
    first = context.getState(getEnergy=True, getForces=True)
    first_energy = first.getPotentialEnergy().value_in_unit(e_unit)
    first_force = float(np.sqrt(np.square(first.getForces(asNumpy=True).value_in_unit(force_units)).mean()))
    if not np.isfinite(first_energy) or not np.isfinite(first_force):
        raise PreparationError("Nonfinite initial minimization objective or gradient")
    report["initial_energy_kJ_mol"] = first_energy
    report["initial_force_rms_kJ_mol_nm"] = first_force
    attempts = report["minimization_attempts"] = []
    started = time.perf_counter()
    for attempt in range(1, 3):
        failed = []
        h_issues = set()
        details = {"attempt": attempt, "failed_gates": failed}
        attempts.append(details)
        try:
            mm.LocalEnergyMinimizer.minimize(context, MINIMIZER_TOLERANCE * force_units, MAX_ITERATIONS)
            state = context.getState(getPositions=True, getEnergy=True, getForces=True)
            xyz = coordinates(state.getPositions(asNumpy=True))
            energy = state.getPotentialEnergy().value_in_unit(e_unit)
            force = float(np.sqrt(np.square(state.getForces(asNumpy=True).value_in_unit(force_units)).mean()))
            if not np.isfinite(energy) or not np.isfinite(force) or not np.isfinite(xyz).all():
                failed.append("nonfinite objective, gradient or coordinates")
            else:
                quality, h_issues = _quality(topology, xyz, selection, environment)
                details.update({"energy_kJ_mol": energy, "force_rms_kJ_mol_nm": force, "quality": quality})
                if energy > first_energy + 1e-3:
                    failed.append("restrained objective increased")
                if force > FORCE_GATE:
                    failed.append("force RMS above acceptance threshold")
                if quality["peptides_outside_1_0_to_1_75_A"] or quality["observed_heavy_centroid_shift_A"] > .5:
                    failed.append("peptide geometry or frame shift")
                if quality["severe_heavy_overlap_count"]:
                    failed.append("severe nonbonded heavy atom overlap")
                if h_issues:
                    failed.append("severe hydrogen geometry")
                if any(ion["closest_heavy_protein_A"] <= 4 for ion in quality["spectator_contacts"]):
                    failed.append("spectator ion approached the relaxed protein")
        except (mm.OpenMMException, PreparationError) as error:
            failed.append(str(error))
        if not failed:
            report["seconds"]["minimize"] = time.perf_counter() - started
            report["minimized_quality"] = quality
            return atoms_with_positions(topology, xyz)
        if attempt == 1 and failed != ["force RMS above acceptance threshold"]:
            retry, _ = _reseed(repaired, environment, extra=h_issues)
            if _hydrogen_issues(retry, environment)[0]:
                retry = repaired
            context.setPositions(retry * unit.angstrom)
    report["seconds"]["minimize"] = time.perf_counter() - started
    raise PreparationError("No restrained minimum passed the acceptance gates")


def prepare(selection, output, report, no_minimization):
    platform = cpu_platform()
    topology, xyz, environment, histidines = _repair(selection, platform, report)
    with (output / "repaired.cif").open("x") as stream:
        write_cif(stream, selection, atoms_with_positions(topology, xyz), histidines)
    report["outputs"]["repaired"] = "repaired.cif"
    if no_minimization:
        if report["repaired_quality"]["severe_heavy_overlap_count"]:
            raise PreparationError("Repair-only output has severe heavy atom overlaps")
        report["minimization_status"] = "not_requested"
        return
    report["minimization_status"] = "running"
    minimized = _minimize(selection, topology, xyz, environment, platform, report)
    with (output / "minimized.cif").open("x") as stream:
        write_cif(stream, selection, minimized, histidines)
    report["outputs"]["minimized"] = "minimized.cif"
    report["minimization_status"] = "accepted"
    return topology, minimized, environment, histidines
