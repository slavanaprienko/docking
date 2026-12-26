"""Invariants for the numerical-box analytical score and optional pose updates."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rdkit import Chem
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from benchmarks.run import read_ccd
from docking.inputs import heavy_graph
from docking.receptor import pocket_center
from docking.refine import physics
from docking.refine.rigid import _native, _twist

from .basins import Basins, Rule
from .basis import Terms, describe, shape
from .catenary import strain
from .engine import combine_pools, diverse, Input
from .fathom import chemistry
from .laws import project
from .leeway import Leeway, NAMES, field, rigid_features
from .model import Score
from .rank import parameter_count, expanded, fairway, adjust
from .sounding import contrast
from .spindrift import move, reorder
from .telltale import observe, rank
from .wake import agreement

ROOT = Path(__file__).resolve().parents[2]
RECEPTOR = ROOT / "benchmarks/structures/3PTB.cif"
LIGAND = ROOT / "benchmarks/components/BEN.cif"


class Contract(unittest.TestCase):
    def test_surface_response_matches_explicit_area_changes(self):
        from . import nacre, cove, seiche

        order = nacre.NAMES + cove.NAMES
        x = np.random.default_rng(52).uniform(0, 1, (9, len(order)))
        y = np.roll(x, 1, axis=0)
        k = np.exp(-np.subtract.outer(np.arange(9), np.arange(9)) ** 2 / 2.0)
        before = seiche.measure("seiche", order, x, y, k)
        after = seiche.measure("ripple", order, x, y, k)
        response = seiche.measure("surge", order, x, y, None)
        np.testing.assert_allclose(
            response, -seiche.measure("surge", order, y, x, None)
        )
        for raw, measured in ((x, before), (y, after)):
            direct = np.square(raw[None, :] - raw[:, None])
            expected = (direct * k[:, :, None]).sum(1) / k.sum(1, keepdims=True)
            expected = expected.reshape(9, 2, 2, 8, 6)
            actual = measured.reshape(9, 2, 2, 2, 6)
            for j, s in enumerate((slice(2), slice(2, 8))):
                np.testing.assert_allclose(
                    actual[:, :, :, j], np.sqrt(expected[:, :, :, s].sum(3)),
                    rtol=1e-6, atol=1e-7,
                )
            perm = np.arange(8, -1, -1)
            shuffled = seiche.measure(
                "seiche", order, raw[perm], raw[perm], k[perm][:, perm]
            )
            np.testing.assert_allclose(measured[perm], shuffled, atol=1e-7)
        np.testing.assert_array_equal(
            seiche.measure("seiche", order, x[:1], y[:1], k[:1, :1]), 0.0
        )
        with self.assertRaises(ValueError):
            seiche.measure("ripple", order, x, y, k[1:])
        with self.assertRaises(ValueError):
            seiche.measure("seiche", order[1:], x[:, 1:], y[:, 1:], k)

    def test_vang_matches_explicit_contact_jacobian(self):
        from . import vang
        from docking.refine import shearwater

        rng = np.random.default_rng(617)
        graph = Chem.MolFromSmiles("CCCCCC")
        xyz = rng.standard_normal((4, 6, 3))
        q = vang.frame(xyz, graph)
        self.assertEqual(q.shape, (4, 18, 3))
        rigid = shearwater.frame(xyz, shearwater.joints(graph))[:, :, :6]
        np.testing.assert_allclose(rigid.transpose(0, 2, 1) @ q, 0.0, atol=1e-11)
        atoms = rng.integers(0, 24, 108)
        w = rng.random(len(atoms))
        u = rng.standard_normal((len(atoms), 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        measured = vang.response(q, atoms, u, w)
        self.assertEqual(measured.shape, (4, 7))
        for i in range(4):
            mask = atoms // 6 == i
            normal = u[mask]
            d = q[i].reshape(6, 3, 3)[atoms[mask] % 6]
            direct = np.einsum("ij,ijk->ik", normal, d)
            gram = direct.T @ (w[mask, None] * direct)
            g = direct.T @ w[mask]
            expected = [
                np.trace(gram) / 3,
                np.linalg.slogdet(np.eye(3) + gram)[1] / 3,
                np.linalg.eigvalsh(gram)[0],
                np.linalg.eigvalsh(gram)[-1],
                np.mean(np.diag(gram) / (1 + np.diag(gram))),
                g @ g / 3,
                g @ np.linalg.solve(gram + np.eye(3), g) / 3,
            ]
            np.testing.assert_allclose(measured[i], expected, atol=1e-6)
        rot = Rotation.from_rotvec([2.0, -0.4, 1.0]).as_matrix()
        other = vang.frame(xyz @ rot + 3.0, graph)
        np.testing.assert_allclose(
            measured, vang.response(other, atoms, u @ rot, w), atol=1e-6
        )
        # Reversing the chain swaps the two halves at its central rotor.
        backwards = vang.frame(xyz[:, ::-1], graph)
        flipped = atoms // 6 * 6 + 5 - atoms % 6
        np.testing.assert_allclose(
            measured, vang.response(backwards, flipped, u, w), atol=1e-6
        )
        ring = vang.frame(xyz, Chem.MolFromSmiles("c1ccccc1"))
        self.assertEqual(ring.shape[-1], 0)
        np.testing.assert_array_equal(vang.response(ring, atoms, u, w), 0.0)
        np.testing.assert_array_equal(vang.response(q, atoms, u, 0 * w), 0.0)
        with self.assertRaises(ValueError):
            vang.response(q, atoms, u, -w)

    def test_reuse_only_compatible_geometry(self):
        from .engine import feature_groups

        w = ROOT / "benchmarks/plumbline/weights"

        def key(name):
            return feature_groups(Score.load(w / (name + ".json")))

        self.assertEqual(key("dory"), key("wake"))
        self.assertEqual(key("tack"), key("caravel"))
        self.assertNotEqual(key("caravel"), key("nacre"))
        self.assertEqual(key("nacre"), {"caravel", "nacre"})

    def test_logbook_explains_a_vote_reversal_and_a_single_pose(self):
        from .logbook import explain

        m = Score("full", True, {"native.energy": -1.0, "site.buried_hbond": 2.5})
        t = Terms(("site.buried_hbond", "native.energy"), np.array([[2, -5], [1, -6]]))
        kept = np.array([41, 5])
        values = m(t) - [1.0, 0.25]
        report = explain(m, t, kept, [1], values, np.array([7.0, 8.0]), policy=Rule())
        self.assertEqual(report["winner"]["pool_index"], 5)
        self.assertEqual(report["winner"]["rank_before_vote"], 2)
        self.assertEqual(report["strongest_other_before_vote"]["pool_index"], 41)
        self.assertEqual(
            report["gap"], dict(linear=-1.5, cofactor=0.75, vote=1.75, total=1.0)
        )
        self.assertEqual(sum(row["difference"] for row in report["terms"]), -1.5)
        self.assertEqual(report["terms"][0]["contributions"], [2.5, 5.0])
        with self.assertRaises(ValueError):
            explain(m, t, kept, [1], values, values)
        one = Terms(t.names, t.matrix[:1])
        report = explain(m, one, kept[:1], [0], values[:1], values[:1])
        self.assertIsNone(report["gap"])
        self.assertIsNone(report["strongest_other_before_vote"])
        self.assertTrue(all(t["difference"] is None for t in report["terms"]))
        json.dumps(report, allow_nan=False)

    def test_residual_box_ligand_is_excluded_using_only_the_center(self):
        from .bollard import Obstacles, defines_box

        x = np.array([[0, 0, 0], [1, 2, 3], [7, 0, 0]], dtype=float)
        self.assertTrue(defines_box(x, [3.5003, .9999, 1.5001]))
        self.assertTrue(defines_box(x, x.mean(0)))
        self.assertFalse(defines_box(x, [3.5, 1, 2]))
        self.assertFalse(defines_box(x[:1], [0, 0, 0]))
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "receptor.pdb"
            file.write_text(
                "HETATM    1  C1  FAD A 201       0.000   0.000   0.000  1.00 10.00           C  \n"
                "HETATM    2  O1  FAD A 201       2.000   4.000   6.000  1.00 10.00           O  \n"
                "HETATM    3 ZN    ZN A 202       1.000   2.000   3.000  1.00 10.00          ZN  \n"
            )
            self.assertEqual(len(Obstacles.read(file, center=[5, 2, 3]).xyz), 3)
            env = Obstacles.read(file, center=[1, 2, 3])
            np.testing.assert_array_equal(env.xyz, [[1., 2., 3.]])

    def test_bollard_preserves_the_box_only_contract(self):
        from .bollard import Obstacles

        # The example contains a calcium ion, a bound organic ligand and waters.
        # Only the calcium ion can occupy excluded volume in this optional term.
        env = Obstacles.read(RECEPTOR, "A")
        self.assertEqual(env.xyz.shape, (1, 3))
        self.assertFalse(len(Obstacles.read(RECEPTOR, "Z").xyz))
        ligand = Chem.MolFromSmiles("CO")
        relative = np.array([[[0, 0, 0], [1.4, 0, 0]], [[9, 0, 0], [10.4, 0, 0]]])
        xyz = env.xyz + relative
        penalty = env.penalty(ligand, xyz)
        self.assertGreater(penalty[0], 0.0)
        self.assertEqual(penalty[1], 0.0)
        moved = Obstacles(env.xyz + 50, env.radius)
        np.testing.assert_allclose(moved.penalty(ligand, xyz + 50), penalty)
        score = Score("full", True, {str(i): 0.0 for i in range(998)})
        with self.assertRaises(ValueError):
            parameter_count(score, cofactors=True)

    def test_shroud_repairs_only_severe_strain(self):
        from types import SimpleNamespace

        from rdkit.Chem import AllChem
        from scipy.spatial import cKDTree

        from benchmarks.run import place
        from docking.refine.fender import uff_energy
        from .shroud import protect

        starting = Chem.AddHs(Chem.MolFromSmiles("CCCCCCO"))
        self.assertEqual(AllChem.EmbedMolecule(starting, randomSeed=18), 0)
        AllChem.UFFOptimizeMolecule(starting)
        starting = Chem.RemoveHs(starting)
        sites = np.empty((0, 3))
        empty = SimpleNamespace(
            xyz=sites, tree=cKDTree(sites), metal=np.empty(0, bool), radius=np.empty(0)
        )
        xyz = starting.GetConformer().GetPositions()
        original = xyz.copy()
        self.assertEqual(protect(starting, starting, empty), (starting, False))
        xyz[1, 1] += 0.65
        distorted = place(starting, xyz)
        repaired, changed = protect(distorted, starting, empty)
        self.assertTrue(changed)
        self.assertLess(uff_energy(repaired), uff_energy(distorted))
        self.assertEqual(Chem.MolToSmiles(repaired), Chem.MolToSmiles(starting))
        np.testing.assert_array_equal(original, starting.GetConformer().GetPositions())
        np.testing.assert_array_equal(xyz, distorted.GetConformer().GetPositions())
        full = Score("full", True, {str(i): 0.0 for i in range(999)})
        with self.assertRaises(ValueError):
            parameter_count(full, strain_guard=True)

    def test_undertow_reuses_the_radial_field(self):
        from .leeway import RADII
        from .undertow import write

        force = Leeway({name: float(i) for i, name in enumerate(NAMES)})
        with TemporaryDirectory() as d:
            path = Path(d) / "field"
            write(path, force)
            self.assertEqual(path.read_text().splitlines()[0], "UNDERTOW1")
            table = np.loadtxt(path, skiprows=1)
            np.testing.assert_allclose(table[:, :2], RADII)
            np.testing.assert_array_equal(
                table[:, 2:].T.ravel(), np.arange(len(NAMES) - 2)
            )
            with self.assertRaises(FileExistsError):
                write(path, force)

    def test_multistart_and_displacement(self):
        poses = np.array(
            [[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], [[1.5, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        )
        first = dict(
            ccd_names=("C1", "C2"), native_energy=np.array([1.0, 2.0]), poses_A=poses
        )
        second = dict(first, poses_A=np.array([poses[0], poses[1] + [0.0, 0.1, 0.0]]))
        pooled = combine_pools(first, second)
        np.testing.assert_array_equal(pooled["poses_A"][:2], poses)
        np.testing.assert_array_equal(pooled["native_energy"], [1.0, 2.0, 2.0])
        with self.assertRaises(ValueError):
            combine_pools(first, dict(second, ccd_names=("C2", "C1")))
        graph = Chem.MolFromSmiles("CC")
        sites, d2 = reorder(graph, pooled["poses_A"], 0)
        np.testing.assert_allclose(d2, [0.0, 0.0, 0.01], atol=1.0e-9)
        np.testing.assert_allclose(sites[1], sites[0])
        result = move(graph, pooled["poses_A"], np.zeros(3), 0)
        self.assertTrue(np.all(result[:, 1] > 0) and np.all(result[:, 1] < 0.1))
        np.testing.assert_allclose(pdist(result), pdist(poses[0]))
        np.testing.assert_allclose(move(graph, poses, np.ones(2), 0), poses[0])

    def test_coefficient_cap_and_keys(self):
        score = Score("full", True, {"a": 2.0, "b": -1.0})
        self.assertEqual(score(Terms(("b", "a"), np.array([[2.0, 3.0]])))[0], 4.0)
        with self.assertRaises(ValueError):
            score(Terms(("a", "a"), np.array([[1.0, 2.0]])))
        with self.assertRaises(ValueError):
            Score("full", True, {"a": np.inf})
        with self.assertRaises(ValueError):
            Score("full", True, {"a": True})
        with self.assertRaises(ValueError):
            Score("full", True, {str(i): 0.0 for i in range(1000)})
        with self.assertRaises(ValueError):
            parameter_count(
                Score("full", True, {str(i): 0.0 for i in range(994)}), basin=True
            )
        with self.assertRaises(ValueError):
            parameter_count(
                Score("full", True, {str(i): 0.0 for i in range(940)}),
                force=Leeway(dict.fromkeys(NAMES, 0.0)),
            )
        with TemporaryDirectory() as d:
            p = Path(d) / "weights.json"
            score.save(p)
            self.assertEqual(Score.load(p), score)
            p.write_text(p.read_text().replace('"a": 2.0', '"a": 1.0, "a": 2.0'))
            with self.assertRaises(ValueError):
                Score.load(p)
            score.save(p)
            p.write_text(json.dumps(dict(**json.loads(p.read_bytes()), intercept=1.0)))
            with self.assertRaises(ValueError):
                Score.load(p)

    def test_finite_box_and_translation(self):
        x = np.array([[[1.0, 2.0, 3.0], [3.0, 1.0, -0.2]]])
        center = np.ones(3)
        first = shape(x, center, [20] * 3)
        shifted = shape(x + 10.0, center + 10.0, [20] * 3)
        for k in first:
            np.testing.assert_allclose(first[k], shifted[k], atol=1.0e-12)
        for size in ([0.0, 1.0, 1.0], [np.inf, 2.0, 2.0], [1.0, 2.0]):
            with self.assertRaises(ValueError):
                shape(x, center, size)

    def test_mode_selection_and_symmetry(self):
        graph = Chem.MolFromSmiles("CC")
        x = np.array(
            [
                [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
                [[1.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[2.0, 0.0, 0.0], [3.5, 0.0, 0.0]],
            ]
        )
        energy = np.array([3.0, 3.0, 1.0])
        modes = Basins(x, energy, limit=3, graph=graph)
        self.assertAlmostEqual(modes.distance2[0, 1], 0.0)
        self.assertAlmostEqual(modes.distance2[0, 2], 4.0)
        np.testing.assert_array_equal(modes.free_energy(Rule(fraction=0.0)), energy)
        self.assertEqual(diverse(x, energy, 1), [0])
        self.assertEqual(diverse(np.repeat(x[:1], 3, axis=0), energy, 9), [0])
        with self.assertRaises(ValueError):
            diverse(x, [1.0, np.nan, 0.0], 1)
        with self.assertRaises(ValueError):
            Rule(width=0.0)

    def test_wake_and_populations(self):
        g = Chem.MolFromSmiles("CCO")
        rng = np.random.default_rng(1)
        x = rng.normal(size=(9, 3, 3))
        e = rng.normal(size=len(x))
        only = agreement(g, x[:1], e[:1])
        np.testing.assert_array_equal(only.matrix, 0.0)
        rot = Rotation.from_rotvec([0.5, -0.2, 0.1]).as_matrix()
        order = rng.permutation(len(x))
        a = agreement(g, x, e)
        b = agreement(g, x[order] @ rot + 7.0, e[order])
        np.testing.assert_allclose(a.matrix[order], b.matrix, atol=1.0e-6)
        ids, t = observe(g, x, -e)
        self.assertEqual(len(t.names), 60)
        _, u = observe(g, x[order] @ rot + 2.0, -e[order])
        np.testing.assert_allclose(t.matrix, u.matrix, atol=1.0e-6)
        restored = Score(
            "full", True, {k: float(k == "population.energy") for k in t.names}
        )
        np.testing.assert_array_equal(np.argsort(-rank(g, x, -e, restored)), ids)

    def test_rejects_inappropriate_inputs(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                Input.prepare(RECEPTOR, LIGAND, [np.nan] * 3, [12.0] * 3, Path(d))


class AnalyticalTerms(unittest.TestCase):
    def test_bridging_requires_space_for_a_water(self):
        from types import SimpleNamespace
        from .littoral import Bridge, bridges

        # With no assigned directions and the ideal angle at the oxygen, every
        # point on the intersection circle should have weight one.
        rec = np.zeros((1, 11))
        rec[:, 6] = 1.5
        rec[:, 8] = 1
        x = np.repeat(rec[None], 2, axis=0)
        x[:, :, 8:10] = [0, 1]
        x[:, 0, 2] = [np.sqrt(8.0 / 3.0) * Bridge().radius, 8.0]
        env = SimpleNamespace(protein=rec, ligand=x)
        y = bridges(env).reshape(2, 2, 4, 6)
        expected = [1.0, 1.0, 0.5, 0.0, 0.0, 0.0]
        np.testing.assert_allclose(y[0, 0, 1], expected)
        np.testing.assert_allclose(y[0, 1, 0], expected)
        self.assertFalse(y[1].any())
        blocker = rec.copy()
        blocker[0, 8] = 0
        blocker[0, 2] = 0.5 * x[0, 0, 2]
        env.protein = np.concatenate([rec, blocker])
        z = bridges(env).reshape(y.shape)
        np.testing.assert_allclose(z[0, 0, 1], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.assertEqual(z[0, 1, 0, 4], 1.0)
        with self.assertRaises(ValueError):
            bridges(env, rule=Bridge(radius=-1.0))

    def test_bridge_transform_and_combined_score(self):
        from .littoral import bridges, NAMES as WATER
        from .leeway import Leeway

        e = self.encoded
        rot = Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()

        def transform(a):
            t = a.copy()
            t[..., :3] = a[..., :3] @ rot + [1.0, 20.0, -7.0]
            t[..., 3:6] = a[..., 3:6] @ rot
            return t

        z = replace(e, protein=transform(e.protein), ligand=transform(e.ligand))
        first = bridges(e)
        np.testing.assert_allclose(first, bridges(z), atol=1.0e-10)
        np.testing.assert_allclose(first[1:2], bridges(e.with_poses(self.x[1:2])))
        weights = ROOT / "benchmarks/plumbline/weights"
        ref = Score.load(weights / "jetty.json")
        force = Leeway.load(weights / "force.json")
        model = Score("full", True, ref.weights | dict.fromkeys(WATER, 0.0))
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        a = case.features(self.pool, ref)
        b = case.features(self.pool, model)
        self.assertEqual(b.matrix.shape, (3, 907))
        np.testing.assert_allclose(ref(a), model(b))
        self.assertEqual(
            parameter_count(
                model,
                basin="mode",
                force=force,
                drift=True,
                current="unbiased",
                cofactors=True,
                strain_guard=True,
            ),
            999,
        )

    def test_cove_matches_direct_spherical_quadrature(self):
        from types import SimpleNamespace
        from .cove import areas, Contour

        # Unit-radius nonpolar spheres. The receptor fixes the coordinate axes.
        rec = np.zeros((3, 11))
        rec[:, :3] = [[0, 0, 0], [3.0, 0, 0], [0, 1.6, 0]]
        rec[:, 6:8] = 1.0
        lig = np.zeros((3, 2, 11))
        lig[0, :, :3] = [[1.5, 0.6, 0.2], [1.5, 0.5, 1.3]]
        lig[1] = lig[0] + 20
        lig[2, :, :3] = [[1.5, 0.8, 1.3], [1.1, 1.4, 1.8]]
        lig[:, :, 6:8] = 1.0
        env = SimpleNamespace(
            protein=rec,
            ligand=lig,
            p_types=np.array([0, 0, 0]),
            l_types=np.array([0, 0]),
        )
        cutoff = Contour().cutoff
        # All surface belongs to one ordered type pair. Count each facing
        # sample with half weight on each side, independent of its direction.
        paired = areas(env, paired=True)
        np.testing.assert_array_equal(paired[:, :96], areas(env))
        np.testing.assert_allclose(paired[:, 96], 0.5 * paired[:, 3:96:6].sum(1))
        np.testing.assert_array_equal(paired[:, 97:], 0.0)
        env.l_types[:] = 3
        env.p_types[:] = 2
        ordered = areas(env, paired=True)[:, 96:].reshape(-1, 8, 8)
        np.testing.assert_allclose(ordered[:, 3, 2], paired[:, 96])
        np.testing.assert_allclose(ordered.sum((1, 2)), paired[:, 96])
        np.testing.assert_array_equal(ordered[:, 2, 3], 0.0)
        env.l_types[:] = 0
        env.p_types[:] = 0
        z = 1 - (2 * np.arange(64) + 1) / 64
        theta = np.arange(64) * np.pi * (3 - np.sqrt(5))
        r = np.sqrt(1 - z * z)
        directions = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)

        def direct(left, right):
            total = np.zeros(6)
            for i, atom in enumerate(left):
                p = atom + directions
                hidden = (
                    np.linalg.norm(p[:, None] - np.delete(left, i, axis=0), axis=2).min(
                        1
                    )
                    < 1
                )
                diff = right[None] - p[:, None]
                dist = np.linalg.norm(diff, axis=2)
                close = diff[np.arange(64), dist.argmin(1)]
                facing = np.clip(np.sum(directions * close, axis=1) / dist.min(1), 0, 1)
                gap = dist.min(1) - 1.0
                u = np.clip(gap / cutoff, 0, 1)
                w = (1 - u * u) ** 2
                overlap = np.maximum(0, -gap)
                f = np.stack(
                    [w, overlap, overlap**2, w * facing**2, w * facing, w * u], axis=1
                )
                total += f[~hidden].sum(0)
            return total * 4 * np.pi / 64

        measured = areas(env).reshape(3, 2, 8, 6)
        self.assertFalse(measured[:, :, 1:].any())
        self.assertFalse(measured[1].any())
        for i, x in enumerate(lig):
            a, b = x[:, :3], rec[:, :3]
            np.testing.assert_allclose(measured[i, 0, 0], direct(a, b), atol=1.0e-12)
            np.testing.assert_allclose(measured[i, 1, 0], direct(b, a), atol=1.0e-12)
        with self.assertRaises(ValueError):
            areas(env, rule=Contour(0.0))

    def test_nacre_surface_areas_and_shared_water(self):
        from types import SimpleNamespace
        from .nacre import areas

        # For two spheres of radius 3 at separation 3 the buried spherical
        # cap has 1/4 of the full area. The z samples integrate this exactly.
        a = np.zeros((1, 11), dtype=float)
        a[:, 6] = 1.6
        a[:, 8] = 1.0
        b = np.repeat(a[None], 3, axis=0)
        b[:, 0, 2] = [3.0, 6.1, 9.0]
        b[:, 0, 8:10] = [0.0, 1.0]
        env = SimpleNamespace(
            protein=a, ligand=b, p_types=np.array([2]), l_types=np.array([3])
        )
        z = areas(env, native=self.lib).reshape(3, 2, 8, 6)
        for side, group in [(0, 3), (1, 2)]:
            np.testing.assert_allclose(
                z[0, side, group, :4], np.pi * np.array([9, 2.25, 9, 0])
            )
            np.testing.assert_array_equal(z[1, side, group, :4], 0.0)
            self.assertGreater(z[1, side, group, 5], 0)
            self.assertEqual(z[1, side, group, 4], z[1, side, group, 5])
        np.testing.assert_array_equal(z[2], 0.0)

    def test_nacre_rotates_with_the_receptor(self):
        from . import cove
        from .nacre import areas, attach, measure

        env = physics.encode(
            RECEPTOR, LIGAND, self.names, self.x, native=self.lib, chain="A"
        )
        r = Rotation.from_rotvec([0.4, 0.1, -1.2]).as_matrix()

        def rotated(a):
            t = a.copy()
            t[..., :3] = a[..., :3] @ r + [11.0, -3.0, 15.0]
            return t

        other = replace(env, protein=rotated(env.protein), ligand=rotated(env.ligand))
        before = areas(env)
        np.testing.assert_allclose(before, areas(other))
        np.testing.assert_allclose(before[1:2], areas(env.with_poses(self.x[1:2])))
        partial = describe(
            RECEPTOR,
            LIGAND,
            self.pool,
            self.center,
            [20.0] * 3,
            chain="A",
            caravel=True,
        )
        combined = attach(partial, measure(env))
        self.assertEqual(combined.matrix.shape, (3, 859))
        np.testing.assert_allclose(cove.areas(env), cove.areas(other), atol=1.0e-9)
        direct = cove.measure(env)
        joint = cove.attach(combined, direct, solvent=True)
        self.assertEqual(joint.matrix.shape, (3, 847))
        contacts = cove.areas(env, paired=True)
        np.testing.assert_allclose(contacts, cove.areas(other, paired=True), atol=1e-9)
        np.testing.assert_array_equal(contacts[:, :96], cove.areas(env))
        np.testing.assert_allclose(
            contacts[:, 96:].sum(1), 0.5 * contacts[:, 3:96:6].sum(1)
        )
        paired = cove.attach(combined, cove.measure(env, paired=True), solvent=True)
        self.assertEqual(paired.matrix.shape, (3, 911))
        self.assertEqual(paired.names[-64:], cove.MENISCUS)
        model = Score("full", True, dict.fromkeys(paired.names, 0.01))
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        runtime = case.features(self.pool, model)
        np.testing.assert_allclose(model(runtime), model(paired), atol=1e-6)
        self.assertEqual(
            parameter_count(
                model, basin="mode", force=Leeway(dict.fromkeys(NAMES, 0.0)),
                drift=True, current="unbiased", cofactors=True, strain_guard=True
            ), 999
        )
        self.assertEqual(
            cove.attach(partial, direct, solvent=False).matrix.shape, (3, 859)
        )
        score = Score("full", True, dict.fromkeys(joint.names, 1.0))
        self.assertEqual(parameter_count(score), 850)
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        served = case.features(self.pool, score)
        self.assertEqual(served.names, joint.names)
        self.assertEqual(len(set(served.names)), 847)
        np.testing.assert_allclose(served.matrix, joint.matrix)
        self.assertFalse(
            any(
                n.startswith("caravel.") and n.endswith(".6.30") for n in combined.names
            )
        )

    @classmethod
    def setUpClass(cls):
        cls.lib = _native.library()
        cls.graph = heavy_graph(read_ccd(LIGAND)[0])
        cls.names = tuple(a.GetProp("ccd_name") for a in cls.graph.GetAtoms())
        xyz = cls.graph.GetConformer().GetPositions()
        cls.center = np.asarray(pocket_center(RECEPTOR, "A", None, "C", None))
        x = xyz - xyz.mean(0) + cls.center
        cls.x = np.stack([x, x + [0.3, -0.2, 0.1], x - [1.0, 0.0, -0.5]])
        cls.pool = dict(
            poses_A=cls.x, native_energy=np.array([0.1, -0.3, 0.4]), ccd_names=cls.names
        )
        cls.encoded = physics.encode(
            RECEPTOR, LIGAND, cls.names, cls.x, native=cls.lib, chain="A"
        )

    def test_undertow_zero_field_preserves_the_unranked_archive(self):
        from .engine import BINARY
        from .undertow import write
        from benchmarks.pose_ranking.archive import predict

        args = (BINARY, RECEPTOR, LIGAND, self.center, [20.0] * 3)
        opts = dict(seed=17, chain="A", budget="eighth", spacing=0.6)
        base = predict(*args, **opts)
        with TemporaryDirectory() as d:
            path = Path(d) / "zero"
            write(path, Leeway(dict.fromkeys(NAMES, 0.0)))
            same = predict(*args, **opts, undertow=path)
            for key in ("poses_A", "native_energy", "baseline_indices"):
                np.testing.assert_array_equal(same[key], base[key])
            force = Leeway.load(ROOT / "benchmarks/plumbline/weights/force.json")
            field_path = Path(d) / "learned"
            write(field_path, force)
            moved = predict(*args, **opts, undertow=field_path, pair_strength=0.7)
            np.testing.assert_array_equal(moved["ccd_names"], base["ccd_names"])
            self.assertTrue(np.isfinite(moved["native_energy"]).all())
            self.assertFalse(np.array_equal(moved["poses_A"], base["poses_A"]))
            field_path.write_text("UNDERTOW1\n0.1 -1.0\n")
            with self.assertRaisesRegex(RuntimeError, "invalid radial curve"):
                predict(*args, **opts, undertow=field_path)

    def test_feature_families_and_runtime_matching(self):
        base = describe(RECEPTOR, LIGAND, self.pool, self.center, [20.0] * 3, chain="A")
        self.assertEqual(len(base.names), 367)
        self.assertEqual(len(project(base, "core").names), 89)
        self.assertEqual(len(project(base, "lean").names), 45)
        self.assertEqual(len(project(base, "full", False).names), 360)
        self.assertEqual(len(contrast(base).names), 52)
        self.assertEqual(len(strain(self.graph, self.x).names), 34)
        enriched = describe(
            RECEPTOR, LIGAND, self.pool, self.center, [20.0] * 3, chain="A", fathom=True
        )
        correction = chemistry(self.encoded.matrix(), len(self.names))
        self.assertEqual(len(correction.names), 72)
        np.testing.assert_array_equal(enriched.matrix[:, :367], base.matrix)
        np.testing.assert_array_equal(enriched.matrix[:, 367:], correction.matrix)
        extra = agreement(self.graph, self.x, self.pool["native_energy"])
        model = Score("full", True, dict.fromkeys(enriched.names + extra.names, 0.0))
        self.assertEqual(parameter_count(model, basin=True), 491)
        score = model(expanded(enriched, model, self.graph, self.pool))
        np.testing.assert_array_equal(score, 0.0)
        self.assertEqual(
            base.signature, Terms(base.names, base.matrix.copy()).signature
        )
        shells = describe(
            RECEPTOR,
            LIGAND,
            self.pool,
            self.center,
            [20.0] * 3,
            chain="A",
            caravel=True,
        )
        np.testing.assert_array_equal(shells.matrix[:, :367], base.matrix)
        self.assertEqual(len(set(shells.names)), 871)
        large = Score("full", True, dict.fromkeys(shells.names + extra.names, 0.0))
        force = Leeway(dict.fromkeys(NAMES, 0.0))
        self.assertEqual(parameter_count(large, basin="mode", force=force), 991)
        np.testing.assert_array_equal(
            large(expanded(shells, large, self.graph, self.pool)), 0.0
        )

    def test_backstay_keeps_references_to_the_original_population(self):
        from .backstay import path

        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        weights = ROOT / "benchmarks/plumbline/weights"
        energy = Score.load(weights / "caravel.json")
        force = Leeway.load(weights / "force.json")
        snapshot = path(case, self.pool, energy, force, limit=128)
        for j, name in enumerate(snapshot.start.names):
            if name.startswith(("native.", "wake.")):
                np.testing.assert_array_equal(
                    snapshot.start.matrix[:, j], snapshot.finish.matrix[:, j]
                )
        self.assertGreater(
            np.max(abs(snapshot.start.matrix - snapshot.finish.matrix)), 1e-3
        )
        with self.assertRaises(ValueError):
            snapshot.blend(-0.1)
        x, ids, scores, keep = adjust(
            case,
            self.pool,
            energy,
            force,
            modes=1,
            steps=2,
            flexible=True,
            drift=True,
            basin="mode",
        )
        y, chosen, values, order = snapshot.choose(
            case.graph, energy, fraction=0, basin="mode", drift=True
        )
        self.assertEqual(order[chosen[0]], keep[ids[0]])
        np.testing.assert_allclose(y[chosen[0]], x[ids[0]])
        np.testing.assert_allclose(values, scores[order])
        for fraction in (0.5, 1.0):
            logbook = {}
            y, chosen, _, _ = snapshot.choose(
                case.graph,
                energy,
                fraction=fraction,
                basin="mode",
                drift=True,
                logbook=logbook,
            )
            self.assertEqual(
                logbook["winner"]["pool_index"], int(snapshot.ids[chosen[0]])
            )
            self.assertEqual(logbook["corrected_fraction"], fraction)
            z, modes, _, _ = snapshot.choose(
                case.graph, energy, fraction=fraction, basin="mode", drift=True, modes=9
            )
            self.assertEqual(chosen[0], modes[0])
            np.testing.assert_array_equal(y[chosen[0]], z[modes[0]])

    def test_capstan_physics_is_independent_of_the_frame(self):
        from . import capstan
        from .backstay import path

        a = self.encoded
        rot = Rotation.from_rotvec([0.4, -1.5, 0.7]).as_matrix()

        def transform(x):
            out = x.copy()
            out[..., :3] = x[..., :3] @ rot + [9.0, 2.0, -3.0]
            out[..., 3:6] = x[..., 3:6] @ rot
            return out

        b = replace(a, protein=transform(a.protein), ligand=transform(a.ligand))
        terms = capstan.moments(a)
        self.assertEqual(terms.shape, (len(self.x), 96))
        np.testing.assert_allclose(terms, capstan.moments(b), atol=2e-6)
        empty = a.with_poses(self.x + 1000.0)
        np.testing.assert_allclose(capstan.moments(empty), 0.0, atol=1e-7)
        root = ROOT / "benchmarks/plumbline/weights"
        model = capstan.prior(Score.load(root / "caravel.json"))
        force = Leeway.load(root / "force.json")
        self.assertEqual(len(model.weights), 905)
        self.assertEqual(
            parameter_count(model, basin="mode", force=force, drift=True) + 1, 985
        )
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        state = path(case, self.pool, model, force, limit=128)
        self.assertEqual(set(state.start.names), set(model.weights))
        np.testing.assert_allclose(
            state.start.matrix[:, -96:],
            capstan.measure(case, state.corrected),
            atol=1.0e-6,
        )
        self.assertTrue(np.isfinite(model(state.blend(0.5))).all())

    def test_grouped_surface_scores_share_carbon_sites_and_keep_the_central_band(self):
        root = ROOT / "benchmarks/plumbline/weights"
        force = Leeway.load(root / "force.json")
        initial = Score.load(root / "cove.json")
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        base = case.features(self.pool, initial)
        source = dict(zip(base.names, base.matrix.T, strict=True))
        a = source["caravel.alkyl.buried"] + source["caravel.aryl.buried"]
        for small in ("coracle", "davit"):
            grouped = project(base, small)
            self.assertEqual(len(grouped.names), 88)
            self.assertEqual(len(project(base, small, False).names), 87)
            self.assertEqual(
                sum(k.endswith(".3.75") for k in grouped.names), 24 if small == "davit" else 0
            )
            energy = Score(small, True, dict.fromkeys(grouped.names, 0.1))
            score = energy(case.features(self.pool, energy))
            np.testing.assert_allclose(score, energy(base), atol=1e-6)
            self.assertEqual(parameter_count(
                energy, basin="mode", cofactors=True, strain_guard=True
            ), 100)
            j = grouped.names.index("cove.ligand.carbon.facing")
            np.testing.assert_array_equal(
                grouped.matrix[:, j],
                source["cove.ligand.alkyl.facing"] + source["cove.ligand.aryl.facing"]
            )
        for name, size in (("scull", 302), ("lugsail", 410)):
            with self.assertRaises(ValueError):
                project(case.features(self.pool), name)
            grouped = project(base, name)
            cols = dict(zip(grouped.names, grouped.matrix.T, strict=True))
            self.assertEqual(len(cols), size)
            self.assertEqual(len(project(base, name, False).names), size - 5)
            np.testing.assert_array_equal(cols["caravel.nonpolar.buried"], a)
            self.assertEqual(
                sum(k.endswith(".3.75") for k in cols), 108 if name == "lugsail" else 0
            )
            self.assertFalse(any(k.startswith("wake.") for k in cols))
            model = Score(name, True, dict.fromkeys(cols, 0.1))
            self.assertEqual(
                parameter_count(
                    model, basin="mode", force=force, drift=True, current="unbiased",
                    cofactors=True, strain_guard=True,
                ),
                size + 88,
            )
            recalc = case.features(self.pool, model)
            np.testing.assert_allclose(model(base), model(recalc), atol=1e-6)
            self.assertEqual(
                set(cols), set(project(expanded(base, initial, self.graph, self.pool), name).names)
            )

    def test_surface_mechanics_keeps_both_surfaces_and_uses_one_score(self):
        from . import capstan
        from .backstay import path
        from .rank import expanded

        root = ROOT / "benchmarks/plumbline/weights"
        force = Leeway.load(root / "force.json")
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        for name, size in (("nacre", 893), ("cove", 908)):
            initial = Score.load(root / (name + ".json"))
            model = capstan.prior(initial)
            self.assertEqual(len(model.weights), size)
            raw = expanded(case.features(self.pool, initial), initial, case.graph, self.pool)
            selected = capstan.select(raw, model)
            state = path(case, self.pool, model, force, limit=128)
            self.assertEqual(set(model.weights), set(state.start.names))
            np.testing.assert_allclose(model(state.start), selected[state.ids], atol=1e-6)
            if name == "cove":
                np.testing.assert_allclose(selected, initial(raw), atol=1e-6)
                self.assertEqual(state.start.names[-15:], capstan.TAFFRAIL)
                field = capstan.measure(case, state.corrected)
                indices = [capstan.NAMES.index(k) for k in capstan.TAFFRAIL]
                np.testing.assert_allclose(
                    state.start.matrix[:, -15:], field[:, indices], atol=1e-6
                )
                self.assertEqual(
                    parameter_count(
                        model, basin="mode", force=force, drift=True, fraction=0,
                        current="unbiased", cofactors=True, strain_guard=True,
                    ),
                    997,
                )
        with self.assertRaises(ValueError):
            capstan.prior(model)

    def test_cinch_uses_the_same_strain_geometry_in_training_and_prediction(self):
        from unittest.mock import patch
        from benchmarks.plumbline import cinch
        from . import capstan
        from .backstay import path
        from .rank import rule

        weights = ROOT / "benchmarks/plumbline/weights"
        force = Leeway.load(weights / "force.json")
        cove = Score.load(weights / "cove.json")
        lanyard = Score.load(weights / "lanyard.json")
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        cache = path(case, self.pool, cove, force, limit=128)
        spec = dict(names=cache.start.names, signature=cache.start.signature)
        row = dict(pair="test", split="train")
        n = len(cache.ids)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "candidates").mkdir()
            np.savez(
                root / "candidates/test.npz",
                pair="test",
                signature=spec["signature"],
                xyz=cache.original,
                start=cache.start.matrix,
                finish=cache.finish.matrix,
                distances=Basins(
                    cache.original, -np.arange(n), graph=self.graph, limit=n
                ).distance2,
                constraints=capstan.measure(case, cache.corrected),
                labels=np.tile(np.linspace(0.5, 3.0, n), (2, 1)),
            )
            for polar, budget in ((False, 985), (True, 997)):
                model = capstan.prior(lanyard, no_wake=True, cinch=polar)
                count = parameter_count(
                    model,
                    basin="mode",
                    force=force,
                    drift=True,
                    fraction=0,
                    current="unbiased",
                    cofactors=True,
                    strain_guard=True,
                )
                self.assertEqual(count, budget)
                # Match the training nominations exactly before comparing each column.
                scores = np.empty(n)
                scores[cache.ids] = -np.arange(n)
                state = path(case, self.pool, model, force, limit=128, scores=scores)
                self.assertEqual(tuple(model.weights), state.start.names)
                np.testing.assert_array_equal(state.ids, cache.ids)
                kw = dict(
                    root=root,
                    corpus=root,
                    spec=spec,
                    rule=rule("mode"),
                    polar=polar,
                    names=tuple(model.weights),
                )
                with patch.object(cinch.backstay, "request", return_value=(case, None)):
                    _, design, *_ = cinch.sample(row, **kw)
                np.testing.assert_allclose(
                    design, state.start.matrix, rtol=1e-6, atol=1e-7
                )
                moved = strain(case.graph, state.corrected)
                keys = [state.finish.names.index(k) for k in moved.names]
                np.testing.assert_allclose(state.finish.matrix[:, keys], moved.matrix)
                fresh = path(case, self.pool, model, force, limit=128)
                result, ids, _, _ = fresh.choose(
                    case.graph, model, fraction=0, basin="mode", drift=True
                )
                self.assertTrue(len(ids) == 1 and np.isfinite(result).all())
                with self.assertRaises(ValueError):
                    cinch.sample(dict(row, split="valid"), **kw)

    def test_trajectory_response_matches_the_training_matrix(self):
        from benchmarks.plumbline.backstay import sample
        from . import capstan, seiche
        from .backstay import path
        from .rank import rule

        root = ROOT / "benchmarks/plumbline/weights"
        force = Leeway.load(root / "force.json")
        initial = Score.load(root / "cove.json")
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        policy = rule("mode")
        reference = path(case, self.pool, initial, force, limit=policy.limit)
        n = len(reference.ids)
        distances = Basins(
            reference.original, -np.arange(n), graph=case.graph, limit=n
        ).distance2
        field = capstan.measure(case, reference.corrected)
        spec = dict(names=reference.start.names, signature=reference.start.signature)
        row = {"pair": "example", "split": "train"}
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "candidates"
            d.mkdir()
            np.savez(
                d / "example.npz", pair="example", signature=spec["signature"],
                start=reference.start.matrix, finish=reference.finish.matrix,
                distances=distances.astype(np.float32), constraints=field,
                labels=np.tile(np.linspace(0.5, 3.0, n), (2, 1)),
            )
            for kind in seiche.KINDS:
                initial_control = capstan.prior(initial, no_wake=True, response=kind)
                self.assertEqual(
                    parameter_count(
                        initial_control, basin="mode", force=force, drift=True,
                        fraction=0, current="unbiased", cofactors=True, strain_guard=True,
                    ), 999,
                )
                model = replace(
                    initial_control,
                    weights=initial_control.weights | dict.fromkeys(seiche.names(kind), 0.5),
                )
                state = path(case, self.pool, model, force, limit=policy.limit)
                # Compare both paths on identical coordinates. A model can
                # change the nominated 128 by leaving out the agreement terms.
                shared = replace(
                    state,
                    ids=reference.ids,
                    original=reference.original,
                    corrected=reference.corrected,
                    start=capstan.attach(reference.start, field, no_wake=True),
                    finish=capstan.attach(reference.finish, field, no_wake=True),
                )
                _, design, *_ = sample(
                    row, root=Path(tmp), spec=spec, rule=policy, fraction=0,
                    mechanics=True, no_wake=True, response=kind,
                )
                measured = shared.measurements(case.graph, model, 0, policy)
                np.testing.assert_allclose(design, measured.matrix, rtol=1e-6, atol=1e-7)
                self.assertEqual(set(model.weights), set(measured.names))
                coords, ids, scores, _ = state.choose(
                    case.graph, model, fraction=0, basin="mode", drift=True
                )
                self.assertEqual(len(ids), 1)
                self.assertTrue(np.isfinite(scores).all() and np.isfinite(coords).all())
        with self.assertRaises(ValueError):
            capstan.prior(initial, response="surge")

    def test_vang_scoring_agrees_with_cached_fit_terms(self):
        from . import capstan
        from .backstay import path

        root = ROOT / "benchmarks/plumbline/weights"
        force = Leeway.load(root / "force.json")
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        for name, size in (("cove", 904), ("tack", 901)):
            initial = Score.load(root / (name + ".json"))
            model = capstan.prior(initial, articulated=True)
            self.assertEqual(len(model.weights), size)
            self.assertFalse(any(k.startswith("wake.") for k in model.weights))
            self.assertEqual(len(capstan.VANG), 42)
            raw = expanded(case.features(self.pool, initial), initial, case.graph, self.pool)
            selected = capstan.select(raw, model)
            state = path(case, self.pool, model, force, limit=128)
            self.assertEqual(set(model.weights), set(state.start.names))
            np.testing.assert_allclose(model(state.start), selected[state.ids], atol=1e-6)
            field = capstan.measure(case, state.corrected, articulated=True)
            old = capstan.measure(case, state.corrected)
            np.testing.assert_array_equal(field[:, :len(capstan.NAMES)], old)
            training = capstan.attach(
                Terms(raw.names, raw.matrix[state.ids]), field, articulated=True
            )
            control = capstan.prior(initial, no_wake=True)
            without = capstan.attach(
                Terms(raw.names, raw.matrix[state.ids]), old, no_wake=True
            )
            self.assertEqual(len(control.weights) + 42, size)
            self.assertEqual(training.names[:-42], without.names)
            np.testing.assert_array_equal(without.matrix, training.matrix[:, :-42])
            np.testing.assert_array_equal(capstan.select(raw, control), selected)
            np.testing.assert_allclose(
                control(without), model(training), atol=1e-6
            )
            self.assertEqual(training.names, state.start.names)
            np.testing.assert_allclose(training.matrix, state.start.matrix, atol=1e-6)
            self.assertLess(
                parameter_count(
                    model, basin="mode", force=force, drift=True, fraction=0,
                    current="unbiased", cofactors=True, strain_guard=True,
                ), 1000
            )
            with self.assertRaises(ValueError):
                capstan.attach(raw, old, articulated=True)

    def test_contact_field_rotates_and_preserves_geometry(self):
        e = self.encoded
        forces = field(e, self.center)
        self.assertEqual(forces.shape, (*self.x.shape, 68))
        projected = rigid_features(self.x, forces)
        for i in (0, 11, 49, 66, 67):
            np.testing.assert_allclose(
                projected[:, :, i], _twist.project(self.x, forces[..., i]), atol=1.0e-10
            )
        rot = Rotation.from_rotvec([0.5, -0.3, 0.1]).as_matrix()

        def transform(rows):
            out = rows.copy()
            out[..., :3] = rows[..., :3] @ rot + 1.0
            out[..., 3:6] = rows[..., 3:6] @ rot
            return out

        rotated = replace(e, ligand=transform(e.ligand), protein=transform(e.protein))
        np.testing.assert_allclose(
            field(rotated, self.center @ rot + 1.0),
            np.einsum("ba,pnbk->pnak", rot, forces),
            atol=1.0e-10,
        )
        force = Leeway(dict.fromkeys(NAMES, 1.0))
        y = force.shift(self.encoded, self.center)
        for start, end in zip(self.x, y, strict=True):
            self.assertLessEqual(np.sqrt(((end - start) ** 2).sum(1).mean()), 0.8500001)
            np.testing.assert_allclose(pdist(end), pdist(start), atol=1.0e-9)

    def test_shortlist_reuses_coefficients_without_recomputing_the_population(self):
        case = Input(RECEPTOR, "A", LIGAND, self.graph, self.center, np.full(3, 20.0))
        rng = np.random.default_rng(5)
        xyz = self.x[:1] + rng.normal(scale=0.8, size=(80, 1, 3))
        pool = dict(self.pool, poses_A=xyz, native_energy=rng.normal(size=80))
        base = describe(
            RECEPTOR, LIGAND, pool, self.center, case.size, chain="A", caravel=True
        )
        wake = agreement(self.graph, xyz, pool["native_energy"])
        model = Score(
            "full",
            True,
            dict(
                zip(base.names + wake.names, rng.normal(size=917).tolist(), strict=True)
            ),
        )
        direct = model(expanded(base, model, self.graph, pool))
        kept, values = fairway(case, pool, model, 16)
        self.assertEqual(len(kept), 16)
        np.testing.assert_allclose(values, direct[kept], atol=1.0e-6)
        force = Leeway(dict.fromkeys(NAMES, 0.001))
        self.assertEqual(
            parameter_count(model, basin="mode", force=force, drift=True, shortlist=16),
            997,
        )
        with self.assertRaises(ValueError):
            parameter_count(model, basin=False, force=force, drift=True)
        with self.assertRaises(ValueError):
            parameter_count(model, shortlist=-1)
        results = []
        for m in (1, 9):
            logbook = {} if m == 9 else None
            x, ids, s, keep = adjust(
                case,
                pool,
                model,
                force,
                modes=m,
                basin="medoid",
                steps=2,
                flexible=True,
                drift=True,
                shortlist=16,
                logbook=logbook,
            )
            np.testing.assert_array_equal(keep, kept)
            if logbook is not None:
                self.assertEqual(logbook["candidates"], 16)
                self.assertEqual(logbook["winner"]["pool_index"], int(keep[ids[0]]))
                self.assertEqual(len(logbook["terms"]), 917)
                self.assertEqual(logbook["winner"]["decision_score"], s[ids[0]])
            results.append((x[ids[0]], s[ids[0]], keep[ids[0]]))
        for a, b in zip(*results, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_no_protein_contacts(self):
        e = replace(
            self.encoded,
            protein=self.encoded.protein[:0],
            p_types=self.encoded.p_types[:0],
        )
        np.testing.assert_array_equal(field(e, self.center)[..., :-2], 0.0)


if __name__ == "__main__":
    unittest.main()
