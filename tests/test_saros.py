"""Contract tests for the CPU search, geometric terms and installed command."""

from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMPILED = all(
    find_spec("docking." + name)
    for name in (
        "tributary._rill",
        "keystone._key",
        "keystone._skin",
        "keystone._trellis",
        "saros._libration",
        "saros._sundog",
    )
)


class Command(unittest.TestCase):
    def test_command_help_without_loading_scientific_packages(self):
        for command in (["saros"], ["docking", "saros"]):
            run = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-S",
                    ROOT / "bin" / command[0],
                    *command[1:],
                    "--help",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("protein query box output", run.stdout)
            self.assertNotIn("reference ligand", run.stdout)

    def test_never_replace_user_output(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "existing.sdf"
            out.write_text("retained")
            run = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-S",
                    ROOT / "bin/saros",
                    "absent.pdb",
                    "absent.sdf",
                    "absent.json",
                    out,
                ],
                capture_output=True,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b"already exists", run.stderr)
            self.assertEqual(out.read_text(), "retained")

    @unittest.skipUnless(
        COMPILED and find_spec("research.armillary._libration"),
        "Build the research and standalone contact modules",
    )
    def test_contact_types_can_coexist_in_both_import_orders(self):
        a = "research.armillary._libration"
        b = "docking.saros._libration"
        for first, second in ((a, b), (b, a)):
            command = f"import {first} as a, {second} as b; assert a.width == b.width == 1944; assert a.Contact is not b.Contact"
            subprocess.run([sys.executable, "-B", "-c", command], cwd=ROOT, check=True)

    def test_native_sources_match_studied_terms(self):
        for name in ("libration.cpp", "sundog.cpp"):
            study = (ROOT / "research/armillary" / name).read_text()
            runtime = (ROOT / "docking/saros" / name).read_text()
            self.assertEqual(
                runtime.replace(", py::module_local()", ""),
                study.replace(
                    "../../docking/tributary/native/", "../tributary/native/"
                ),
            )


@unittest.skipUnless(COMPILED, "Build the CPU extensions for Saros")
class Geometry(unittest.TestCase):
    def test_three_score_vote_and_original_tie_break(self):
        from docking.saros import model

        support = np.full((1, 5, 48), 1 / 48)
        voters = np.zeros((1, 48, 27))
        data = np.zeros((5, 358))
        data[1:5, :4] = np.eye(4)

        def choice(a, b, c, previous=0):
            weights = {k: np.zeros(m) for k, m in model.WIDTHS.items()}
            for k, index in (("balance", a), ("smooth", b), ("kepler", c)):
                weights[k][index - 1] = 4.0
            pick, mass = model.choose(data, previous, support, voters, weights)
            self.assertAlmostEqual(mass.sum(), 1.0)
            self.assertGreater(mass.min(), 0)
            return pick

        self.assertEqual(choice(1, 2, 1), 1)
        self.assertEqual(choice(1, 2, 2), 2)
        self.assertEqual(choice(3, 3, 1), 3)
        self.assertEqual(choice(1, 2, 3, previous=4), 4)

    def test_margin_requires_a_strict_improvement(self):
        from docking.saros.assembly import decide

        self.assertEqual(decide(np.array([0.5, 1.75]), 0, 1.25), 0)
        self.assertEqual(decide(np.array([0.5, 1.76]), 0, 1.25), 1)
        with self.assertRaises(ValueError):
            decide(np.array([np.nan, 1]), 0, 0.5)

    def test_old_shapes_and_seeds_are_not_counted_twice(self):
        from docking.saros import starts
        from docking.keystone import truss

        original = {key: np.zeros((5, 3)) for key, _ in truss.CONFIG.values()}
        with (
            patch.object(starts.origami, "choose", return_value=(original, None)),
            patch.object(starts.folio, "embed", return_value=([], "empty")),
        ):
            batches = list(starts.batches(object()))
        self.assertEqual(len(batches), 2)
        self.assertIs(batches[0][1], truss.CONFIG)
        self.assertIs(batches[1][1], starts.REPEAT)
        self.assertEqual(
            len({options["seed"] for _, options in starts.REPEAT.values()}), 6
        )

    def test_repetition_in_one_search_role_is_not_an_independent_vote(self):
        from docking.saros import support

        distances = np.zeros((3, 3))
        a = support.support(distances, np.array([0, 0, 0]))
        b = support.support(distances, np.array([0, 1, 2]))
        np.testing.assert_allclose(a[:, 0], b[:, 0])
        np.testing.assert_allclose(a[:, 2], 1)
        np.testing.assert_allclose(b[:, 2], 3)
        with self.assertRaises(ValueError):
            support.support(distances, np.array([0, 1, 6]))

    def test_symmetry_has_zero_motion_for_equivalent_labels(self):
        from docking.saros import assembly

        initial = np.array([[-1.0, 0, 0], [0.0, 1, 0], [1.0, 0, 0]])
        xyz = np.stack((initial, initial[::-1]))
        maps = [np.arange(3), np.arange(3)[::-1]]
        p = np.full(2, 0.5)
        np.testing.assert_array_equal(assembly.offset(xyz, maps, 0, p), np.zeros(9))
        xyz[1, :, 2] += 2
        v = assembly.offset(xyz, maps, 0, p).reshape(3, 3)
        np.testing.assert_allclose(v, np.tile([0, 0, 1], (3, 1)))
        with self.assertRaises(ValueError):
            assembly.offset(xyz, maps, 0, p * 2)

    def test_cartesian_response_and_rigid_frame(self):
        from docking.saros import libration
        from docking.tributary import eddy

        x = np.array([[-1.0, 0, 0], [0.0, 0.5, 0], [0.8, 1.2, 0.5]])
        p = np.zeros((3, 8))
        p[:, :3] = [[0.5, 3.9, 0.6], [0.0, 4.4, 1.3], [1.0, 2.3, 3.0]]
        p[:, 3] = [7, 1, 2]
        system = SimpleNamespace(
            protein=p, ligand=np.column_stack((x, [1, 3, 8])), edges=[[1], [0, 2], [1]]
        )
        potential = libration.Potential(system)
        values, g = potential.batch(x[None], True)
        self.assertEqual(values.shape, (1, 1944))
        self.assertGreater(np.count_nonzero(g), 0)
        h = 1.0e-5
        delta = h * np.eye(9).reshape(9, 3, 3)
        ref = (
            potential.batch(x + delta, False)[0] - potential.batch(x - delta, False)[0]
        ) / (2 * h)
        np.testing.assert_allclose(g[0], ref, atol=3.0e-8, rtol=5.0e-7)
        angle = eddy.rotation(np.array([0.2, 0.7, 0.5]))
        shift = np.array([1.0, 4.0, 2.0])
        system.protein[:, :3] = p[:, :3] @ angle + shift
        moved = x @ angle + shift
        system.ligand[:, :3] = moved
        changed, _ = libration.Potential(system).batch(moved[None], False)
        np.testing.assert_allclose(values, changed, atol=1e-12)

    def test_role_shapes_and_score_vectors_must_match(self):
        from docking.saros import model

        one = model.Block(
            np.zeros((3, 4, 3)),
            np.zeros((3, 2)),
            np.arange(3),
            np.array([1.0, 0.0]),
            np.zeros(3),
            ["a", "b"],
        )
        result = model.pool([one, one])
        self.assertEqual(result.points.shape, (6, 4, 3))
        self.assertEqual(result.roles.tolist(), [0, 1, 2, 0, 1, 2])
        from dataclasses import replace

        with self.assertRaises(ValueError):
            model.pool([one, replace(one, columns=["b", "a"])])
        with self.assertRaises(ValueError):
            model.pool([one, replace(one, rank=np.array([0.0, 1.0]))])
        with self.assertRaises(ValueError):
            model.vector([1.0, float("inf")], 2)
        with self.assertRaises(ValueError):
            model.vector([[1.0, 0.0]], 2)
