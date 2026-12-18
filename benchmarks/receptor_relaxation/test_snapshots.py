"""Test snapshot geometry and integration contracts without running dynamics."""

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import gemmi
import numpy as np
import openmm as mm
from openmm import app, unit

import snapshots
from relax import PreparationError, _hydrogens, atoms_with_positions
from structure import Residue, Selection, Site


def protein(*, solvent=False, reordered=False):
    topology = app.Topology()
    chain = topology.addChain("P1")
    residues, xyz = {}, []
    prior = None
    for seq, resname in ((1, "HIS"), (2, "GLY")):
        residue = topology.addResidue(resname, chain, id=str(seq))
        data = [("N", app.element.nitrogen, (0., 0., 0.)), ("CA", app.element.carbon, (1.45, 0., 0.)),
                ("C", app.element.carbon, (2.47, 0., 0.)), ("O", app.element.oxygen, (2.47, 1.23, 0.))]
        if seq == 1:
            data.extend((("CB", app.element.carbon, (1.45, -1.42, 0.)),
                         ("H1", app.element.hydrogen, (-1.01, 0., 0.))))
            if reordered:
                data[:2] = reversed(data[:2])
        atoms, sites = {}, {}
        for name, element, point in data:
            atoms[name] = topology.addAtom(name, element, residue)
            xyz.append(np.asarray(point) + [50. + (seq - 1) * 3.8, 0., 0.])
            if name != "H1":
                sites[name] = Site(element.symbol.upper(), xyz[-1])
        for left, right in (("N", "CA"), ("CA", "C"), ("C", "O")):
            topology.addBond(atoms[left], atoms[right])
        if seq == 1:
            topology.addBond(atoms["CA"], atoms["CB"])
            topology.addBond(atoms["N"], atoms["H1"])
        if prior is not None:
            topology.addBond(prior, atoms["N"])
        prior = atoms["C"]
        residues[seq] = Residue("B", 16 + seq, "", "P1", seq, resname, sites, "")
    if solvent:
        water = topology.addResidue("HOH", topology.addChain("W"))
        topology.addAtom("O", app.element.oxygen, water)
        topology.addAtom("H1", app.element.hydrogen, water)
        topology.addAtom("H2", app.element.hydrogen, water)
        xyz.extend(([52., 8., 0.], [53., 8., 0.], [52., 9., 0.]))
        topology.setPeriodicBoxVectors((mm.Vec3(3., 0., 0.), mm.Vec3(0., 3., 0.),
                                         mm.Vec3(1.5, 1.5, 2.12)) * unit.nanometer)
    selection = Selection(residues, {1: "P1", 2: "P1"}, [(1, 2)], [], np.array([52., 0., 0.]), {})
    return selection, topology, np.asarray(xyz)


def state(xyz, kinetic=2.):
    record = Mock()
    record.getPositions.return_value = xyz * unit.angstrom
    record.getPotentialEnergy.return_value = -40. * unit.kilojoules_per_mole
    record.getKineticEnergy.return_value = kinetic * unit.kilojoules_per_mole
    return record


@contextmanager
def mocked_openmm(states, *, reorder=False, solvent_failure=False):
    _, topology, xyz = protein(solvent=True, reordered=reorder)
    model, context, integrator, field = Mock(), Mock(), Mock(), Mock()
    context.getState.side_effect = states

    def add_solvent(*args, **kwargs):
        model.draws = (random.random(), np.random.rand())
        if solvent_failure:
            raise ValueError("synthetic solvent failure")
        model.topology, model.positions = topology, xyz * unit.angstrom

    def create_system(*args, **kwargs):
        system = mm.System()
        for _ in topology.atoms():
            system.addParticle(1.)
        return system

    model.addSolvent.side_effect = add_solvent
    field.createSystem.side_effect = create_system
    with ExitStack() as stack:
        stack.enter_context(patch.object(snapshots.app, "Modeller", return_value=model))
        forcefield = stack.enter_context(patch.object(snapshots.app, "ForceField", return_value=field))
        context_constructor = stack.enter_context(patch.object(snapshots.mm, "Context", return_value=context))
        integrator_constructor = stack.enter_context(patch.object(snapshots.mm, "LangevinMiddleIntegrator",
                                                                   return_value=integrator))
        minimize = stack.enter_context(patch.object(snapshots.mm.LocalEnergyMinimizer, "minimize"))
        stack.enter_context(patch.object(snapshots.mm.Platform, "getPlatformByName", return_value=Mock()))
        yield model, field, context, integrator, context_constructor, integrator_constructor, forcefield, minimize


class SnapshotTests(unittest.TestCase):
    def invoke(self, out, report, times=(0, 2, 4), platform="CPU", spectator=False):
        selection, topology, xyz = protein()
        if spectator:
            selection.spectators.append(object())
        snapshots.sample_frames(selection, topology, atoms_with_positions(topology, xyz), _hydrogens(topology),
                                {1: "HIE"}, out, report, times, platform)

    def test_success_parameter_and_export_contract(self):
        _, _, solvated = protein(solvent=True)
        moved = solvated + [.15, 0., 0.]
        rng_before = random.getstate(), np.random.get_state()
        report = {"outputs": {"repaired": "repaired.cif"}}
        states = [state(solvated), state(solvated), state(solvated), state(moved), state(moved)]
        with TemporaryDirectory() as temporary, mocked_openmm(states) as mocks:
            output = Path(temporary)
            self.invoke(output, report)
            model, field, context, integrator, construct, make_integrator, forcefield, minimize = mocks
            self.assertEqual(model.draws, (random.Random(837).random(), np.random.RandomState(837).rand()))
            solvent = model.addSolvent.call_args.kwargs
            self.assertEqual(solvent["model"], "tip3p")
            self.assertEqual(solvent["boxShape"], "dodecahedron")
            self.assertEqual(solvent["padding"], 1.0 * unit.nanometer)
            self.assertEqual(solvent["ionicStrength"], .15 * unit.molar)
            self.assertEqual((solvent["positiveIon"], solvent["negativeIon"], solvent["neutralize"]),
                             ("Na+", "Cl-", True))
            forcefield.assert_called_once_with("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
            force = field.createSystem.call_args.kwargs
            self.assertEqual((force["nonbondedMethod"], force["constraints"], force["rigidWater"]),
                             (app.PME, app.HBonds, True))
            system, _, _, properties = construct.call_args.args
            self.assertEqual(properties, {"Threads": "1", "DeterministicForces": "true"})
            restraint = system.getForce(0)
            self.assertIn("periodicdistance", restraint.getEnergyFunction())
            strengths = {i: list(values) for i, values in
                         (restraint.getParticleParameters(j) for j in range(restraint.getNumParticles()))}
            self.assertEqual(strengths[0], [1500., 5., 0., 0.])
            self.assertEqual(strengths[4][0], 150.)
            self.assertNotIn(5, strengths)
            self.assertEqual(max(strengths), 9)
            make_integrator.assert_called_once_with(300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
            integrator.setRandomNumberSeed.assert_called_once_with(202707)
            self.assertEqual([call.args for call in integrator.step.call_args_list], [(1000,), (1000,)])
            minimize.assert_called_once_with(context, 10 * unit.kilojoules_per_mole / unit.nanometer, 150)
            context.setVelocitiesToTemperature.assert_called_once_with(300 * unit.kelvin, 109)
            self.assertTrue(all(call.kwargs["enforcePeriodicBox"] is False for call in context.getState.call_args_list))

            self.assertEqual(sorted(p.name for p in output.iterdir()), ["frame-0ps.cif", "frame-2ps.cif", "frame-4ps.cif"])
            block = gemmi.cif.read_file(str(output / "frame-2ps.cif")).sole_block()
            sites = block.get_mmcif_category("_atom_site.")
            self.assertEqual(len(sites["id"]), 10)
            self.assertEqual(set(sites["label_comp_id"]), {"HIS", "GLY"})
            self.assertEqual(set(sites["auth_asym_id"]), {"B"})
            self.assertEqual(set(sites["auth_seq_id"]), {"17", "18"})
            self.assertEqual(float(sites["Cartn_x"][0]), 50.15)
            self.assertEqual(block.get_mmcif_category("_fixed_dock_histidine.")["state"], ["HIE"])
        self.assertEqual(report["sampling"]["status"], "accepted")
        self.assertEqual(report["outputs"]["frame_2ps"], "frame-2ps.cif")
        self.assertEqual(report["sampling"]["added_residues"], {"HOH": 1})
        self.assertEqual(random.getstate(), rng_before[0])
        np.testing.assert_equal(np.random.get_state(), rng_before[1])
        json.dumps(report, allow_nan=False)

    def test_rejected_later_frame_retains_earlier_output(self):
        _, _, solvated = protein(solvent=True)
        moved = solvated + [.75, 0., 0.]
        states = [state(solvated) for _ in range(3)] + [state(moved)]
        report = {"outputs": {}}
        with TemporaryDirectory() as temporary, mocked_openmm(states) as mocks:
            output = Path(temporary)
            with self.assertRaisesRegex(PreparationError, "failed geometry checks"):
                self.invoke(output, report, platform="OpenCL")
            self.assertEqual(mocks[4].call_args.args[3], {"Precision": "single", "UseCpuPme": "false"})
            self.assertEqual(sorted(p.name for p in output.iterdir()), ["frame-0ps.cif"])
        self.assertEqual(report["sampling"]["status"], "failed")
        self.assertEqual(report["outputs"], {"frame_0ps": "frame-0ps.cif"})
        records = report["sampling"]["frames"]
        self.assertEqual([row["status"] for row in records], ["accepted", "rejected"])
        self.assertEqual(records[-1]["failed_gates"], ["protein centroid shift"])
        json.dumps(report, allow_nan=False)

    def test_nonfinite_kinetic_fails_without_writing(self):
        _, _, solvated = protein(solvent=True)
        states = [state(solvated), state(solvated), state(solvated, kinetic=np.inf)]
        report = {"outputs": {}}
        with TemporaryDirectory() as temporary, mocked_openmm(states):
            output = Path(temporary)
            with self.assertRaisesRegex(PreparationError, "Nonfinite energy"):
                self.invoke(output, report, times=(1,))
            self.assertEqual(list(output.iterdir()), [])
        self.assertFalse(report["sampling"]["error"]["finite_kinetic"])
        json.dumps(report, allow_nan=False)

    def test_input_topology_and_rng_failure(self):
        for times in ((), (-1,), (3, 2), (1, 1), (0.5,), (True,)):
            with self.subTest(times=times), self.assertRaisesRegex(PreparationError, "Snapshot times"):
                self.invoke(Path("unused"), {}, times=times)
        with self.assertRaisesRegex(PreparationError, "spectator ions"):
            self.invoke(Path("unused"), {}, spectator=True)
        with self.assertRaisesRegex(PreparationError, "platform"):
            self.invoke(Path("unused"), {}, platform="Unknown")
        with mocked_openmm([], reorder=True), self.assertRaisesRegex(PreparationError, "atom order"):
            self.invoke(Path("unused"), {})
        rng_before = random.getstate(), np.random.get_state()
        with mocked_openmm([], solvent_failure=True), self.assertRaisesRegex(PreparationError, "solvent failure"):
            self.invoke(Path("unused"), {})
        self.assertEqual(random.getstate(), rng_before[0])
        np.testing.assert_equal(np.random.get_state(), rng_before[1])


if __name__ == "__main__":
    unittest.main()
