"""Opt-in restrained protein snapshots in explicit solvent."""

from collections import Counter
from numbers import Integral
from pathlib import Path
import random
import time

import numpy as np
import openmm as mm
from openmm import app, unit

from relax import PreparationError, _check_topology, _quality, atoms_with_positions, coordinates
from structure import BACKBONE, PROTEIN_ELEMENTS, STANDARD, write_cif


PROPERTIES = {"CPU": {"Threads": "1", "DeterministicForces": "true"},
              "OpenCL": {"Precision": "single", "UseCpuPme": "false"}}
METHOD = {
    "force_fields": ("amber14/protein.ff14SB.xml", "amber14/tip3p.xml"),
    "ensemble": "restrained NVT", "water_model": "tip3p", "box_shape": "dodecahedron", "padding_nm": 1.0,
    "positive_ion": "Na+", "negative_ion": "Cl-", "ionic_strength_M": .15, "neutralize": True,
    "electrostatics": "PME", "nonbonded_cutoff_nm": 1.0, "ewald_error_tolerance": .0005,
    "constraints": "HBonds", "rigid_water": True,
    "restraint": "0.5*k*periodicdistance(x,y,z,x0,y0,z0)^2",
    "backbone_k_kJ_mol_nm2": 1500., "other_heavy_k_kJ_mol_nm2": 150.,
    "restraint_reference": "accepted implicit-solvent minimum",
    "integrator": "LangevinMiddle", "temperature_K": 300., "friction_per_ps": 1., "time_step_fs": 2.,
    "solvent_seed": 837, "integrator_seed": 202707, "velocity_seed": 109,
    "minimizer_tolerance_kJ_mol_nm": 10., "minimizer_max_iterations": 150,
    "centroid_shift_limit_A": .5,
}


def _atom_identity(atom):
    residue = atom.residue
    return (atom.index, atom.id, atom.name, atom.element, getattr(atom, "formalCharge", None),
            residue.index, residue.id, residue.name, residue.insertionCode, residue.chain.index, residue.chain.id)


def _protein_bonds(topology, count):
    bonds = [(min(b[0].index, b[1].index), max(b[0].index, b[1].index), b.type, b.order)
             for b in topology.bonds() if min(b[0].index, b[1].index) < count]
    return sorted(bonds, key=lambda bond: bond[:2])


def _protein_positions(selection, topology, minimized, histidines, report):
    if selection.spectators:
        raise PreparationError("Explicit-solvent sampling does not support spectator ions")
    residues = list(topology.residues())
    if (not residues or any(res.name not in STANDARD or int(res.id) not in selection.residues
                            or selection.residues[int(res.id)].name != res.name for res in residues)):
        raise PreparationError("Explicit-solvent sampling requires selected standard protein chains")
    _check_topology(topology, selection, report.get("observed_cystines", ()))
    expected_his = {int(res.id) for res in residues if res.name == "HIS"}
    if set(histidines) != expected_his or set(histidines.values()) - {"HID", "HIE", "HIP"}:
        raise PreparationError("Missing or invalid accepted histidine states")
    atoms = list(topology.atoms())
    keys = [(int(atom.residue.id), atom.name) for atom in atoms]
    if not keys or len(set(keys)) != len(keys) or minimized.keys() != set(keys):
        raise PreparationError("Accepted minimum does not match the protein atom identities")
    for i, (atom, key) in enumerate(zip(atoms, keys)):
        symbol = atom.element.symbol.upper() if atom.element is not None else None
        if atom.index != i or symbol not in PROTEIN_ELEMENTS or minimized[key].element != symbol:
            raise PreparationError("Accepted minimum does not match the protein atom order or elements")
    xyz = np.asarray([minimized[key].xyz for key in keys], dtype=float)
    if xyz.shape != (len(atoms), 3) or not np.isfinite(xyz).all():
        raise PreparationError("Accepted protein coordinates are invalid")
    return atoms, xyz


def _solvate(topology, atoms, xyz):
    method = METHOD
    field = app.ForceField(*method["force_fields"])
    model = app.Modeller(topology, [mm.Vec3(*point) for point in xyz] * unit.angstrom)
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        random.seed(method["solvent_seed"])
        np.random.seed(method["solvent_seed"])
        model.addSolvent(field, model=method["water_model"], padding=method["padding_nm"] * unit.nanometer,
                         boxShape=method["box_shape"], positiveIon=method["positive_ion"],
                         negativeIon=method["negative_ion"], ionicStrength=method["ionic_strength_M"] * unit.molar,
                         neutralize=method["neutralize"])
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)

    count = len(atoms)
    solvated = list(model.topology.atoms())
    if ([_atom_identity(atom) for atom in solvated[:count]] != [_atom_identity(atom) for atom in atoms]
            or _protein_bonds(model.topology, count) != _protein_bonds(topology, count)):
        raise PreparationError("Solvation changed the protein topology or atom order")
    solvated_xyz = coordinates(model.positions)
    if (solvated_xyz.shape != (len(solvated), 3) or not np.isfinite(solvated_xyz).all()
            or not np.allclose(solvated_xyz[:count], xyz, atol=1.e-9, rtol=0.)):
        raise PreparationError("Solvation changed the protein frame or produced invalid coordinates")
    return model, field


def _system(model, field, protein_atoms, xyz):
    method = METHOD
    system = field.createSystem(model.topology, nonbondedMethod=app.PME,
                                nonbondedCutoff=method["nonbonded_cutoff_nm"] * unit.nanometer,
                                constraints=app.HBonds, rigidWater=method["rigid_water"],
                                ewaldErrorTolerance=method["ewald_error_tolerance"])
    if system.getNumParticles() != model.topology.getNumAtoms():
        raise PreparationError("The explicit-solvent system does not match its atom topology")
    restraint = mm.CustomExternalForce(method["restraint"])
    for parameter in ("k", "x0", "y0", "z0"):
        restraint.addPerParticleParameter(parameter)
    for atom in protein_atoms:
        if atom.element.atomic_number != 1:
            k = method["backbone_k_kJ_mol_nm2"] if atom.name in BACKBONE else method["other_heavy_k_kJ_mol_nm2"]
            restraint.addParticle(atom.index, [k, *(xyz[atom.index] / 10)])
    system.addForce(restraint)
    return system


def _state(context, n_atoms):
    state = context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
    energy_unit = unit.kilojoules_per_mole
    potential = float(state.getPotentialEnergy().value_in_unit(energy_unit))
    kinetic = float(state.getKineticEnergy().value_in_unit(energy_unit))
    xyz = coordinates(state.getPositions(asNumpy=True))
    if not np.isfinite([potential, kinetic]).all() or xyz.shape != (n_atoms, 3) or not np.isfinite(xyz).all():
        raise PreparationError("Nonfinite energy or invalid explicit-solvent coordinates",
                               finite_potential=bool(np.isfinite(potential)), finite_kinetic=bool(np.isfinite(kinetic)),
                               coordinate_shape=list(xyz.shape), finite_coordinates=bool(np.isfinite(xyz).all()))
    return xyz, {"potential_energy_kJ_mol": potential, "kinetic_energy_kJ_mol": kinetic}


def _validate_geometry(topology, xyz, selection, environment, record):
    quality, h_issues = _quality(topology, xyz, selection, environment)
    gates = []
    if quality["peptides_outside_1_0_to_1_75_A"]:
        gates.append("peptide geometry")
    if quality["observed_heavy_centroid_shift_A"] > METHOD["centroid_shift_limit_A"]:
        gates.append("protein centroid shift")
    if quality["severe_heavy_overlap_count"]:
        gates.append("severe nonbonded heavy atom overlap")
    if h_issues:
        gates.append("severe hydrogen geometry")
    record.update(quality=quality, failed_gates=gates)
    if gates:
        raise PreparationError("Explicit-solvent protein failed geometry checks", failed_gates=gates)


def _write_frame(path, selection, protein, histidines):
    stream = path.open("x", encoding="utf-8")
    try:
        with stream:
            write_cif(stream, selection, protein, histidines)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def sample_frames(selection, topology, minimized, environment, histidines, output, report, times_ps, platform_name):
    """Write accepted protein-only snapshots at strictly increasing integer ps.

    Start at the accepted implicit-solvent protein minimum. Time zero is the
    subsequent explicit-solvent minimum before any dynamics. Earlier accepted
    snapshots and their report entries are retained if a later frame fails.
    """
    started = time.perf_counter()
    sampling = report["sampling"] = {
        "status": "running", "platform": platform_name, "method": dict(METHOD), "frames": [], "seconds": {},
        "limitation": "Thermodynamic equilibration remains unverified for these short restrained trajectories.",
    }
    seconds = sampling["seconds"]
    stage, frame = "input validation", None
    try:
        times = tuple(times_ps)
        if (not times or any(isinstance(t, (bool, np.bool_)) or not isinstance(t, Integral) or t < 0 for t in times)
                or any(left >= right for left, right in zip(times, times[1:]))):
            raise PreparationError("Snapshot times must be strictly increasing nonnegative integers in ps")
        times = [int(t) for t in times]
        sampling["requested_times_ps"] = times
        if platform_name not in PROPERTIES:
            raise PreparationError("Snapshot platform must be CPU or OpenCL")
        atoms, xyz = _protein_positions(selection, topology, minimized, histidines, report)

        stage = "solvation"
        begin = time.perf_counter()
        model, field = _solvate(topology, atoms, xyz)
        total = model.topology.getNumAtoms()
        vectors = model.topology.getPeriodicBoxVectors()
        if vectors is None:
            raise PreparationError("Solvation did not produce a periodic box")
        box = np.asarray(vectors.value_in_unit(unit.nanometer))
        if box.shape != (3, 3) or not np.isfinite(box).all() or np.linalg.det(box) <= 0:
            raise PreparationError("Solvation did not produce a valid periodic box")
        extra = Counter(r.name for r in model.topology.residues() if r.index >= topology.getNumResidues())
        sampling.update(protein_atoms=len(atoms), total_atoms=total, box_vectors_nm=box.tolist(),
                        added_residues=dict(sorted(extra.items())))
        seconds["solvation"] = time.perf_counter() - begin

        stage = "context setup"
        begin = time.perf_counter()
        system = _system(model, field, atoms, xyz)
        platform = mm.Platform.getPlatformByName(platform_name)
        properties = PROPERTIES[platform_name].copy()
        temperature = METHOD["temperature_K"] * unit.kelvin
        integrator = mm.LangevinMiddleIntegrator(temperature, METHOD["friction_per_ps"] / unit.picosecond,
                                                 METHOD["time_step_fs"] * unit.femtosecond)
        integrator.setRandomNumberSeed(METHOD["integrator_seed"])
        context = mm.Context(system, integrator, platform, properties)
        sampling["platform_properties"] = properties
        context.setPositions(model.positions)
        sampling["initial_solvated_energy"] = _state(context, total)[1]
        seconds["context_setup"] = time.perf_counter() - begin

        stage = "solvent minimization"
        begin = time.perf_counter()
        force_unit = unit.kilojoules_per_mole / unit.nanometer
        mm.LocalEnergyMinimizer.minimize(context, METHOD["minimizer_tolerance_kJ_mol_nm"] * force_unit,
                                         METHOD["minimizer_max_iterations"])
        coords, minimum = _state(context, total)
        seconds["minimize"] = time.perf_counter() - begin
        sampling["solvent_minimum"] = minimum
        _validate_geometry(topology, coords[:len(atoms)], selection, environment, minimum)
        context.setVelocitiesToTemperature(temperature, METHOD["velocity_seed"])

        last_ps = 0
        steps_per_ps = round(1000 / METHOD["time_step_fs"])
        for time_ps in times:
            stage = f"frame {time_ps} ps"
            begin = time.perf_counter()
            frame = {"time_ps": time_ps, "steps": time_ps * steps_per_ps, "status": "running"}
            sampling["frames"].append(frame)
            if time_ps > last_ps:
                integrator.step((time_ps - last_ps) * steps_per_ps)
            last_ps = time_ps
            coords, energy = _state(context, total)
            frame.update(energy)
            protein = coords[:len(atoms)]
            _validate_geometry(topology, protein, selection, environment, frame)
            name = f"frame-{time_ps}ps.cif"
            _write_frame(Path(output) / name, selection, atoms_with_positions(topology, protein), histidines)
            report.setdefault("outputs", {})[f"frame_{time_ps}ps"] = name
            frame.update(status="accepted", file=name, seconds=time.perf_counter() - begin)
    except (mm.OpenMMException, OSError, RuntimeError, TypeError, ValueError, KeyError) as error:
        details = {"stage": stage, "type": type(error).__name__, "message": str(error),
                   **getattr(error, "details", {})}
        sampling.update(status="failed", error=details)
        if frame is not None and frame["status"] == "running":
            frame.update(status="rejected", error=details, seconds=time.perf_counter() - begin)
        if isinstance(error, PreparationError):
            raise
        raise PreparationError(f"Snapshot sampling failed during {stage}: {error}") from error
    else:
        sampling["status"] = "accepted"
    finally:
        seconds["wall"] = time.perf_counter() - started
