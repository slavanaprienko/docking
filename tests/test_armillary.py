"""Synthetic checks for the development-only ensemble study."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.armillary import capsule


class CacheTest(unittest.TestCase):
    def test_coordinates_and_checksums(self):
        try:
            capsule.zstd()
        except (RuntimeError, OSError):
            self.skipTest("libzstd is required for raw search storage")
        rng = np.random.default_rng(3)
        case = dict(
            x=rng.uniform(size=(693, 64)).astype("f"), xyz=rng.normal(size=(64, 12, 3))
        )
        with TemporaryDirectory() as tmp:
            row = capsule.put(Path(tmp), 12, **case)
            copy = capsule.get(tmp, row)
            for k, v in case.items():
                self.assertEqual(copy[k].dtype, v.dtype)
                np.testing.assert_array_equal(copy[k], v)
            with self.assertRaises(ValueError):
                capsule.get(tmp, dict(row, sha256="bad"))
            with self.assertRaises(FileExistsError):
                capsule.put(tmp, 12, **case)

    def test_block_overflow_and_objects(self):
        with self.assertRaises(ValueError):
            capsule.decode(b"\xff" * 6)
        with self.assertRaises(ValueError):
            capsule.encode(x=[object()])
        with self.assertRaises(ValueError):
            capsule.filename(".", -1)


@unittest.skipUnless(
    find_spec("research.armillary._meridian")
    and find_spec("docking.keystone._trellis"),
    "Compile the optional chemistry extensions",
)
class MeridianTest(unittest.TestCase):
    def test_global_motion_atom_permutation(self):
        from research.armillary import _meridian

        rng = np.random.default_rng(18)
        protein = np.zeros((28, 8))
        protein[:, :3] = 4 * rng.normal(size=(28, 3))
        protein[:, 3] = rng.integers(0, 17, size=28)
        ligand = np.zeros((4, 4))
        ligand[:, 3] = [0, 2, 2, 0]
        coords = rng.normal(size=(4, 4, 3))
        maps = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
        a = _meridian.describe(protein, ligand, coords, maps)
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        protein[:, :3] = protein[:, :3] @ r + [10, 4, -51]
        b = _meridian.describe(
            protein, ligand, coords[:, ::-1] @ r + [10, 4, -51], maps
        )
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(x, y, atol=5.0e-6)
        with self.assertRaises(ValueError):
            _meridian.describe(protein, ligand, coords, [[1, 0, 2, 3]])
        with self.assertRaises(ValueError):
            _meridian.describe(protein, ligand, coords, [[0, 2, 2, 0]])

    def test_an_extra_copy_casts_no_additional_vote(self):
        from research.armillary.compass import support

        rng = np.random.default_rng(133)
        ok = np.zeros((1, 19), bool)
        ok[0, [0, 1, 9, 10, 18]] = True
        common = rng.normal(size=(1, 19, 13))
        pairs = rng.random(size=(1, 19, 19, 5))
        ref = support(ok, common, pairs)
        ok[:, 2] = True
        common[:, 2] = common[:, 1]
        pairs[:, :, 2] = pairs[:, :, 1]
        other = support(ok, common, pairs)
        np.testing.assert_allclose(ref, other)


@unittest.skipUnless(
    find_spec("research.armillary._asterism")
    and find_spec("docking.keystone._trellis"),
    "Build Asterism and Truss",
)
class FragmentTest(unittest.TestCase):
    def test_torsion_does_not_change_start_identity(self):
        from research.armillary.asterism import bodies, families, fixed_pairs

        edge = [[1], [0, 2], [1, 3], [2]]
        turns = [[1, 2, 0, 3, 3, 2, 3]]
        x = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0]], float)
        y = x.copy()
        y[3] = [1.0, 0.0, -1.0]
        z = y.copy()
        z[0, 1] = 1.03
        mask = fixed_pairs(4, turns)
        np.testing.assert_array_equal(bodies(edge, turns), [0, 0, 1, 1])
        np.testing.assert_array_equal(families([x, y, z], mask), [0, 0, 1])
        np.testing.assert_array_equal(families([x, y, z]), [0, 1, 2])

    def test_a_ring_cannot_be_assembled_from_two_votes(self):
        from research.armillary.asterism import Query

        x = np.zeros((1, 4, 3))
        left = x[0].copy()
        left[:2, 1] += 10
        right = x[0].copy()
        right[2:, 1] -= 10
        xyz = np.tile([left, right], (6, 1, 1))
        q = Query(
            np.arange(4)[None],
            np.array([0] * 4),
            np.ones(4),
            np.zeros(4),
            np.array([0, 0, 1, 2, 1, 3]),
        )
        v = q.evidence(x, xyz, np.ones(12), np.full(6, 2)).reshape(4, 2, 8, 3)
        self.assertAlmostEqual(v[0, 1, 1, 0], 1.0)
        self.assertLess(v[0, 1, 4, 0], 1e-5)
        copied = q.evidence(x, np.repeat(xyz, 17, 0), np.ones(204), np.full(6, 34))
        np.testing.assert_allclose(v.ravel(), copied.ravel())

    def test_independent_shapes_and_graph_maps(self):
        from research.armillary.asterism import Query

        x = np.array([[[0.0, 1, 2], [0.0, 0, -3]]])
        q = Query(
            np.array([[0, 1], [1, 0]]),
            np.zeros(2),
            np.ones(2),
            np.zeros(2),
            np.array([0, 0, 1, 2, 1, 3]),
        )
        xyz = np.repeat(x, 6, axis=0)[:, ::-1].copy()
        xyz[2:] += 25
        v = q.evidence(x, xyz, np.zeros(6), np.ones(6, dtype=int)).reshape(4, 2, 8, 3)
        self.assertAlmostEqual(v[0, 0, 0, 0], 2 / 6)
        self.assertAlmostEqual(v[0, 1, 0, 0], 1 / 4)
        self.assertAlmostEqual(v[0, 1, 0, 2], 0.0)
        self.assertAlmostEqual(v[0, 0, 0, 2], 1.0)
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        w = q.evidence(x @ r - 4, xyz @ r - 4, np.zeros(6), np.ones(6, dtype=int))
        np.testing.assert_allclose(w.ravel(), v.ravel())


@unittest.skipUnless(
    find_spec("research.armillary._asterism")
    and find_spec("docking.keystone._chime")
    and find_spec("research.armillary._meridian"),
    "Build research inference extensions",
)
class DoubleExclusionTest(unittest.TestCase):
    def test_every_score_excludes_two_folds_and_both_purges(self):
        from types import SimpleNamespace
        from research.armillary import azimuth, equinox

        names = list("abcdefghij")
        held = {i: j // 2 + 1 for j, i in enumerate(names)}
        folds = []
        for k in range(1, 6):
            check = [i for i in names if held[i] == k]
            train = [i for i in names if i not in check and i != names[2 * k % 10]]
            folds.append((train, check))
        t = SimpleNamespace(ids=names, folds=folds)
        eq = equinox.memberships(t)
        self.assertEqual(sum(map(len, eq.values())), 10)
        links = azimuth.links(t, dict(member=list(held.values())))
        for i, block in zip(names, links, strict=True):
            for k, pair in block:
                fit, check = equinox.split(t, pair)
                self.assertNotIn(i, fit)
                self.assertIn(i, check)
                self.assertFalse(set(fit) & set(folds[k - 1][1]))
                self.assertTrue(set(fit) <= set(folds[held[i] - 1][0]))
                self.assertTrue(set(fit) <= set(folds[k - 1][0]))
                self.assertEqual(set(pair), {k, held[i]})

    def test_held_labels_and_unchecked_hits_cannot_be_used(self):
        from types import SimpleNamespace
        from research.armillary import bezel, sundial

        s = SimpleNamespace(
            grid=np.arange(8).reshape(2, 4),
            y=np.array([0, 1, 0, 0, -1, -1, -1, -1]),
            weight=np.ones(2),
        )
        with self.assertRaises(ValueError):
            bezel.comparisons(s, np.array([1]), [0, 1], "first")
        x = bezel.comparisons(s, np.array([0]), [0, 1, 2, 3], "pair")
        self.assertEqual(len(x[0]), 3)
        self.assertAlmostEqual(x[-1].sum(), 1.0)
        with self.assertRaises(ValueError):
            sundial.decode([[2.0, None]])
        _, v = sundial.decode([[2.0, 0], [1.0, 1], [2.0004, 0], [3.0, None]])
        np.testing.assert_array_equal(v, [True, False, False, False])
        with self.assertRaises(ValueError):
            sundial.align(np.array([0, 2, 1]))
        np.testing.assert_array_equal(
            sundial.align(np.array([0, 0, 1, 2, 2])), [0, 1, 9, 13, 14]
        )


@unittest.skipUnless(
    find_spec("research.armillary._sextant"),
    "Compile the optional receptor probe extension",
)
class SextantTest(unittest.TestCase):
    def test_site_saturation_and_wrong_chemistry(self):
        from research.armillary import _sextant

        sites = np.array([[0, 0, 0, 3, 0.8, 0.7, 1.0, 0.0, 0.0]])
        ligand = np.zeros((3, 4))
        ligand[:, 3] = [4, 4, 0]
        xyz = np.array(
            [[[0, 0, 0], [0.01, 0, 0], [7, 0, 0]], [[7, 0, 0], [8, 0, 0], [0, 0, 0]]]
        )
        x, occ = _sextant.match(sites, ligand, xyz)
        np.testing.assert_allclose(x[:, 30], [0.8, 0.8])
        np.testing.assert_allclose(x[:, 31], [0.8, 0.0], atol=1.0e-7)
        np.testing.assert_allclose(x[:, 34], [0.0, 0.56])
        np.testing.assert_allclose(occ[:, 0], [1.0, 0.0], atol=1.0e-7)
        y, _ = _sextant.match(sites, ligand[::-1], xyz[:, ::-1])
        np.testing.assert_allclose(x, y)
        with self.assertRaises(ValueError):
            _sextant.match(sites, ligand, xyz[:, :1])
        invalid = sites.copy()
        invalid[0, 3] = 8
        with self.assertRaises(ValueError):
            _sextant.match(invalid, ligand, xyz)

    def test_scan_only_receptor_and_box(self):
        from research.armillary import _sextant

        r = np.zeros((5, 8))
        r[:, :3] = [
            [0.0, 0.0, 0.0],
            [-1.25, 0.0, 0.0],
            [3, 4, 0],
            [3, -4, 0],
            [3, 0, -4],
        ]
        r[0, 3] = 7
        box = np.array([[3.0, 0.0, 0.0], [6, 6, 6]])
        sites = _sextant.scan(r, box)
        self.assertIn(3, sites[:, 3])
        self.assertTrue(np.all(np.abs(sites[:, :3] - box[0]) <= 0.5 * box[1]))
        offset = np.array([40, 30, 20])
        r[:, :3] += offset
        box[0] += offset
        moved = _sextant.scan(r, box)
        moved[:, :3] -= offset
        np.testing.assert_allclose(moved, sites, atol=1e-9)
        box[0] += 500
        self.assertEqual(_sextant.scan(r, box).shape, (0, 9))
        r[0, 2] = np.nan
        with self.assertRaises(ValueError):
            _sextant.scan(r, box)

    def test_consensus_counts_each_expert_once(self):
        from research.armillary.sextant import agreement

        sites = np.zeros((2, 9))
        sites[:, 3] = [1, 5]
        sites[:, 4] = 1.0
        c = np.array([[1.0, 1.0], [0.3, 0.4], [0.5, 0.2]])
        a = agreement(sites, c, np.array([0, 1, 2]))
        b = agreement(sites, c[[0, 1, 1, 2]], np.array([0, 1, 1, 2]))
        np.testing.assert_allclose(a, b[[0, 1, 3]])
        np.testing.assert_allclose(a[0, 4:8], [0.4, 0.6, 0.4, 0.3])


@unittest.skipUnless(
    find_spec("research.armillary._sextant")
    and find_spec("research.armillary._asterism")
    and find_spec("research.armillary._meridian"),
    "Compile the optional Armillary extensions",
)
class ConditionalTest(unittest.TestCase):
    def test_set_gradient_and_duplicate_weight(self):
        from research.armillary.parallax import likelihood

        z = np.array([10.0, 11.0, 8.0, 2.0, 3.0])
        g = np.array([0, 0, 0, 1, 1])
        a = np.array([0, 3])
        w = np.array([0.6, 0.4])
        pos = np.array([True, True, False, True, False])
        target = np.array([0.5, 0.5, 0.0, 1.0, 0.0])
        for f in (0.0, 1.0):

            def fn(x):
                return likelihood(x, a, g, w, pos, target, f)

            _, grad = fn(z)
            h = 1.0e-5
            estimate = [
                (fn(z + h * q)[0] - fn(z - h * q)[0]) / (2 * h) for q in np.eye(len(z))
            ]
            np.testing.assert_allclose(estimate, grad, atol=1e-8)
        ld, _ = likelihood(
            np.log([0.5, 0.5, 1.0]),
            np.array([0]),
            np.array([0, 0, 0]),
            np.ones(1),
            pos[:3],
            target[:3],
            1.0,
        )
        self.assertAlmostEqual(ld, np.log(2.0))

    def test_design_protects_missing_slots_and_hidden_labels(self):
        from types import SimpleNamespace
        from research.armillary import parallax

        s = SimpleNamespace(
            x=np.arange(8).reshape(4, 2),
            grid=np.array([[0, 1, -1], [2, 3, -1]]),
            y=np.array([1, 0, -1, -1]),
            raw=np.array([0, 0, 2, 3]),
        )
        cols = np.array([0, 1])
        r = np.array([0, 1])
        x, ids, start, i, j, prior = parallax.design(s, r, 3, cols)
        np.testing.assert_array_equal(x, [[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]] * 2)
        np.testing.assert_array_equal(start, [0, 2])
        np.testing.assert_allclose(np.exp(prior), [0.5, 0.5, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "check record"):
            list(parallax.fit(s, r, 3, cols, 0.04))


@unittest.skipUnless(
    all(
        find_spec("research.armillary._" + k)
        for k in ("meridian", "asterism", "sextant", "gimbal")
    ),
    "Compile the optional tree and feature modules",
)
class GimbalTest(unittest.TestCase):
    def test_export_including_quantile_ties(self):
        from research.armillary import _gimbal, gimbal

        x = np.arange(200).reshape(100, 2) % 13
        y = x[:, 0] > 5
        trees = _gimbal.forest(x, y, np.ones(len(y)), 2, 24, 0.3, 1.0)
        self.assertEqual(trees.shape, (24, 8))
        z = sum(gimbal.apply(x, r, 2) for r in trees)
        np.testing.assert_array_equal(z > 0, y)
        with self.assertRaises(ValueError):
            _gimbal.forest(x, np.full(len(x), -1), np.ones(len(y)), 2, 1, 0.1, 1.0)
        with self.assertRaises(ValueError):
            _gimbal.forest(x, y, np.ones(len(y)), 12, 1, 0.1, 1.0)


@unittest.skipUnless(
    all(
        find_spec("research.armillary._" + k)
        for k in ("meridian", "asterism", "sextant")
    )
    and find_spec("docking.keystone._chime"),
    "Compile the optional chemistry and evidence modules",
)
class PolarisTest(unittest.TestCase):
    def test_reindex_three_nested_lists(self):
        from types import SimpleNamespace
        from research.armillary import polaris

        common = dict(case=np.array([0, 0]), fold=np.array([1, 3]), weight=np.ones(2))
        hidden = np.array([False, True])
        new = np.full((2, 17), -1, int)
        new[:, [0, 1, 9, 13]] = [[0, 1, 2, 3], [4, 5, 6, 7]]
        short = np.full((2, 19), -1, int)
        short[:, [0, 9, 10]] = [[0, 1, 2], [3, 4, 5]]
        short[1, 18] = 6
        s = SimpleNamespace(
            **common,
            grid=new,
            choice=np.array([-1, 1]),
            held=hidden,
            d=np.arange(8),
            check=np.array([1]),
        )
        old = SimpleNamespace(
            **common, row=short, outer=hidden, distance=np.arange(7) + 20
        )
        grid = polaris.align(s, old)
        self.assertEqual(grid.shape, (2, 27))
        labels = polaris.transfer(s, old, grid, s.d, old.distance)
        np.testing.assert_array_equal(labels, [0, 1, 20, 21, 22, 4, 5, 23, 24, 25])
        self.assertNotIn(26, labels)
        old.fold = np.array([3, 1])
        with self.assertRaises(ValueError):
            polaris.align(s, old)

    def test_an_extra_copy_has_no_vote(self):
        from research.armillary.transit import votes

        slots = np.full((1, 27), -1, int)
        slots[0, [0, 9, 18]] = [0, 1, 2]
        c = np.zeros((3, 13))
        q = np.random.default_rng(10).uniform(size=(1, 27, 27, 5))
        a = votes(slots, c, q)
        slots[0, 1] = 0
        q[:, :, 1, :] = q[:, :, 0, :]
        q[:, 1, :, :] = q[:, 0, :, :]
        b = votes(slots, c, q)
        np.testing.assert_allclose(a, b[[0, 2, 3]])

    def test_query_location_never_enters_a_pre_search_gate(self):
        from types import SimpleNamespace
        from research.armillary import mariner
        from rdkit import Chem

        q = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.2, 0.0, 0.0],
                [0.0, 0.2, 1.0, 7.0],
                [2.0, 0.0, 1.0, 4.0],
            ]
        )
        query = SimpleNamespace(
            mol=Chem.MolFromSmiles("CCON"),
            symmetry=[list(range(4))],
            hinges=[],
            ligand=q.copy(),
            box=np.array([[0.0, 0.0, 0.0], [10, 9, 8]]),
            protein=np.zeros((2, 8)),
        )
        sites = np.zeros((0, 9))
        a = mariner.describe(query, sites)
        query.ligand[:, :3] = q[:, [2, 0, 1]] + [99.0, 42.0, -52.0]
        b = mariner.describe(query, sites)
        np.testing.assert_allclose(a, b, atol=1.0e-8)
        self.assertEqual(len(a), 76)

    def test_gain_router_becomes_the_optimal_constant(self):
        from research.armillary import portolan

        a = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
        b = portolan.linear(np.zeros((3, 0)), a, np.ones(3), 1.0)
        np.testing.assert_allclose(b, [[1.0 / 3, 2.0 / 3]])

    def test_no_check_outcome_can_enter_the_pair_fit(self):
        from research.armillary import transit
        from types import SimpleNamespace

        grid = np.full((2, 27), -1)
        grid[:, [0, 1, 9, 18]] = [[0, 1, 2, 3], [4, 5, 6, 7]]
        s = SimpleNamespace(
            grid=grid, weight=np.ones(2), y=np.array([1, 0, 1, 0, -1, -1, -1, -1])
        )
        with self.assertRaisesRegex(ValueError, "Held"):
            transit.contests(s, [0, 1], 5, "first")
        x = transit.contests(s, np.array([0]), 5, "case")
        self.assertAlmostEqual(sum(x[3]), 1.0)


@unittest.skipUnless(
    find_spec("research.armillary._meridian")
    and find_spec("research.armillary._sextant")
    and find_spec("docking.keystone._trellis"),
    "Compile the optional physical feature extensions",
)
class ApsisTest(unittest.TestCase):
    def test_fitting_screen_is_distinct_and_includes_the_best_misses(self):
        from research.armillary import apsis

        counts = np.arange(18, 24)
        d = np.arange(float(counts.sum()))
        z = d.copy()
        k = apsis.screen(z, counts, d)
        self.assertEqual(len(set(k)), apsis.WIDTH)
        self.assertTrue(set(range(8)) <= set(k))
        self.assertTrue(set(range(len(d) - 48, len(d))) <= set(k))
        self.assertTrue(set(np.cumsum(counts) - counts) <= set(k))
        d[0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid fitting"):
            apsis.screen(z, counts, d)

    def test_conditional_loss_with_several_good_placements(self):
        from research.armillary import apsis

        dist = np.array([[0.1, 1.2, 3.1], [2.05, 2.2, 2.4]])
        y, w = apsis.case_targets(dist, np.array([1.0, 3.0]))
        z = np.array([[1.1, 1.3, -0.7], [-1.1, 1.2, 2.5]])
        for t in (0.0, 0.85, 1.0):
            loss, grad = apsis.objective(z, y, w, t)
            shifted, _ = apsis.objective(z + np.array([[-140.0], [32.0]]), y, w, t)
            self.assertAlmostEqual(loss, shifted, places=10)
            for i in range(len(z.ravel())):
                h = np.zeros_like(z)
                h.flat[i] = 1.0e-5
                a = apsis.objective(z + h, y, w, t)[0]
                b = apsis.objective(z - h, y, w, t)[0]
                self.assertAlmostEqual((a - b) / 2.0e-5, grad.flat[i], places=7)

    def test_shape_control_blinds_the_atom_types(self):
        from research.armillary import apsis as a

        r = np.random.default_rng(33)
        data = dict(
            core=r.uniform(size=(4, 609)).astype("f"),
            extra=r.integers(0, 8, size=(4, a.END - 609)).astype("e"),
        )
        idx = np.array([0, 1, 3])
        initial = {b: a.select(data, idx, b) for b in a.BLOCKS}
        for b, x in initial.items():
            self.assertEqual(x.shape, (3, a.dimensions(b)))
        f = data["extra"][:, : a.RADIAL].reshape(4, -1, 9)
        f[...] = f[:, ::-1, :].copy()
        np.testing.assert_array_equal(initial["shape"], a.select(data, idx, "shape"))
        self.assertFalse(
            np.array_equal(initial["radial"], a.select(data, idx, "radial"))
        )
        self.assertLessEqual(a.END + 306 + 84, 4096)

    def test_descriptor_record_checks_only_the_current_case(self):
        from research.armillary import firmament

        data = dict(core=np.zeros((5, 3)), extra=np.ones((5, 2)), runs=np.ones((2, 6)))

        def record():
            return firmament.record(data, 1, slice(2, 5))

        old = record()
        data["core"][1, 0] = 2
        data["runs"][0, 1] = 1
        self.assertEqual(record(), old)
        data["extra"][4, 0] = 0
        self.assertNotEqual(record(), old)

    def test_deployed_linear_potential_matches_every_screen_design(self):
        from research.armillary import apsis, heliograph

        rng = np.random.default_rng(56)
        data = dict(
            core=rng.normal(size=(16, 609)).astype("f"),
            extra=rng.normal(size=(16, 1692)).astype("e"),
        )
        span = np.arange(3, 10)
        x = heliograph.components(data, span)
        for name in apsis.BLOCKS:
            b = rng.standard_normal(apsis.dimensions(name))
            score = apsis.select(data, span, name) @ b
            predicted = x @ heliograph.unpack(name, b)
            np.testing.assert_allclose(predicted, score, atol=1.0e-9)

    def test_two_engine_selector_is_blind_to_third_search(self):
        from research.armillary import telltale, polaris
        from types import SimpleNamespace

        rng = np.random.default_rng(9)
        grid = np.full((2, 27), -1)
        grid[:, [0, 1, 9, 18]] = np.arange(8).reshape(2, 4)
        data = SimpleNamespace(
            grid=grid,
            x=rng.uniform(size=(8, polaris.TOTAL)),
            y=np.arange(8),
            case=np.arange(2),
            weight=np.ones(2),
            held=np.array([False, True]),
            choice=np.array([-1, 1]),
        )
        geom = rng.uniform(size=(2, 27, 27, 5))
        desc = rng.uniform(size=(2, 76))
        x, ix = telltale.inputs(data, geom, desc)
        data.x[[2, 6]] = np.nan
        data.x[:, 26:39] = np.nan
        geom[:, 9:18] = np.nan
        geom[:, :, 9:18] = np.nan
        y, iy = telltale.inputs(data, geom, desc)
        for f in x:
            np.testing.assert_array_equal(x[f], y[f])
        np.testing.assert_array_equal(ix, iy)
        self.assertEqual(ix[6], -1)
        a = telltale.match(
            data, geom, ix, y["score"], desc, np.array([0]), training=True
        )
        self.assertAlmostEqual(a.mass.sum(), 1.0)
        self.assertTrue(np.isfinite(a.context).all())
        b = telltale.match(
            data, geom, ix, y["score"], desc, np.array([1]), training=False
        )
        self.assertTrue((b.left == 5).all())
        self.assertEqual(set(b.slots), {0, 18})
        with self.assertRaisesRegex(ValueError, "Original decision"):
            telltale.match(
                data, geom, ix, y["score"], desc, np.array([1]), training=True
            )

    def test_switch_value_treats_a_tie_as_zero(self):
        from research.armillary import telltale

        p = np.array([0.0, 1.0, 0.6, 0.25])
        q = np.array([1.0, 0.0, 0.5, 0.8])
        np.testing.assert_allclose(telltale.net(p, q), [0.0, -1.0, 0.0, 0.15])

    def test_geometry_check_rejects_bad_indices_and_repetitions(self):
        from research.armillary import heliograph as h
        from types import SimpleNamespace

        s = SimpleNamespace(symmetry=np.arange(6)[None, :])
        rng = np.random.default_rng(761)
        points = rng.normal(size=(100, 6, 3))
        z = rng.normal(size=100)
        v = h.pick(s, points, z)[None, None, :]
        self.assertEqual(v[0, 0, 0], np.argmax(z))
        h.valid(v, [100])
        for i, index in [
            (0, 100),
            (h.LAST, -1),
            (3, v[0, 0, 0]),
            (h.ENERGY, np.argmin(z)),
        ]:
            copy = v.copy()
            copy[0, 0, i] = index
            with self.assertRaises(ValueError):
                h.valid(copy, [100])

    def test_transfer_keeps_group_and_case_leaders_and_compact_control(self):
        from research.armillary.solstice import pick

        candidates = {
            "group": (9, 0.74, 2301),
            "count": (11, 0.67, 2001),
            "small": (10, 0.70, 609),
            "big": (10, 0.70, 2301),
            "tiny": (9, 0.68, 609),
        }

        def decide(names):
            v = {
                "vote." + k: dict(cross=dict(hits=h, group=g))
                for k, (h, g, n) in names.items()
            }
            return pick(v, {k: n for k, (h, g, n) in names.items()})

        self.assertEqual(
            decide(candidates), dict(cases="count", groups="group", compact="small")
        )
        del candidates["count"]
        self.assertEqual(decide(candidates)["cases"], "small")

    def test_a_physical_recount_rejects_a_duplicate_case(self):
        from research.armillary import daybreak

        rows = [dict(sha256="abc", positions=2), dict(sha256="def", positions=2)]
        verdicts = [
            dict(
                index=i,
                source=item["sha256"],
                physical=1,
                answers=[[1.0, 0], [3.0, None]],
            )
            for i, item in enumerate(rows)
        ]
        daybreak.filecheck(dict(physical=2), rows, verdicts)
        with self.assertRaises(ValueError):
            daybreak.filecheck(dict(physical=2), rows, 2 * verdicts[:1])


@unittest.skipUnless(
    find_spec("research.armillary._parhelion")
    and find_spec("research.armillary._meridian")
    and find_spec("research.armillary._sextant")
    and find_spec("docking.keystone._trellis"),
    "Compile local environment measurements",
)
class ParhelionTest(unittest.TestCase):
    def test_serialized_terminal_equivalence_matches_calc_rms(self):
        from rdkit import Chem
        from rdkit.Chem import rdMolAlign
        from research.armillary import ambit

        rng = np.random.default_rng(433)
        mol = Chem.MolFromSmiles("CC(=O)[O-]")
        xyz = rng.standard_normal((4, 3))
        conf = Chem.Conformer(4)
        conf.SetPositions(xyz)
        mol.AddConformer(conf)
        q = Chem.Mol(mol)
        perms = ambit.assignments(mol, q)
        self.assertEqual(len(perms), 2)
        test = np.stack(
            (xyz[[0, 1, 3, 2]], xyz + [1.0, 0.0, 1.0], rng.standard_normal((4, 3)))
        )
        d = ambit.compare(test, xyz, perms)
        for x, y in zip(test, d, strict=True):
            q.GetConformer().SetPositions(x)
            self.assertAlmostEqual(
                np.sqrt(np.mean(y**2)), rdMolAlign.CalcRMS(mol, q), places=8
            )

    def test_local_and_whole_pose_linear_terms_agree(self):
        from research.armillary import glint

        rng = np.random.default_rng(864)
        slots = np.array([0, 1, 3, 9, 10])
        table = rng.uniform(size=(5, 50))
        base = glint.features(table, np.arange(5), slots)
        self.assertEqual(base.shape, (5, glint.P))
        group = np.array([0, 0, 4, 3, 8])
        local = rng.normal(size=(5, len(group), glint.M))
        a = glint.aggregate(base, local, group)
        for n in (glint.P, glint.P + glint.M, glint.ALL):
            beta = rng.normal(size=n)
            b, c = glint.collapse(beta)
            cc = np.broadcast_to(c, (glint.K, glint.M))
            pooled = (local * cc[group]).sum(axis=(1, 2)) / np.sqrt(len(group))
            np.testing.assert_allclose(base @ b + pooled, a[:, :n] @ beta, atol=5.0e-6)

    def test_typed_equations_equal_the_expanded_fit(self):
        from research.armillary import glint

        rng = np.random.default_rng(278)
        x = rng.standard_normal((12, glint.M))
        y = rng.uniform(size=12)
        traits = rng.integers(0, glint.K, 12)
        xx = np.zeros((glint.K, glint.M, glint.M))
        xy = np.zeros((glint.K, glint.M))
        v = rng.standard_normal(glint.ALL)
        for i in np.unique(traits):
            m = x[traits == i]
            xx[i] = m.T @ m
            xy[i] = m.T @ y[traits == i]
        gram, rhs = glint.reduce_atoms(xx, xy)
        predicted = np.sum(x * glint.collapse(v)[1][traits], axis=1)
        self.assertAlmostEqual(v @ gram @ v, predicted @ predicted, places=6)
        self.assertAlmostEqual(v @ rhs, predicted @ y, places=6)
        self.assertLessEqual(glint.ALL + 999 + 679, 4096)

    def test_labels_use_one_graph_map_without_superposition(self):
        from research.armillary.atomtargets import errors

        target = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [3.0, -1.0, 0.0]])
        maps = np.array([[0, 1, 2], [1, 0, 2]])
        points = np.array(
            [target, target[maps[1]], target + [1.0, 0.0, 0.0], target[[0, 0, 2]]]
        )
        d = errors(points, target, maps)
        np.testing.assert_array_equal(d[0], d[1])
        np.testing.assert_array_equal(d[2], [1.0, 1.0, 1.0])
        self.assertEqual(np.sum(d[3]), 2.0)
        with self.assertRaises(ValueError):
            errors(points, target, [[0, 0, 2]])

    def test_held_atom_targets_must_be_missing(self):
        from types import SimpleNamespace
        from research.armillary.atomtargets import check

        s = SimpleNamespace(held=np.array([True, False, True]))
        d = np.array([np.nan, 1.0, 0.0, np.nan])
        off = np.array([0, 1, 3, 4])
        check(s, d, off)
        d[0] = 0.0
        with self.assertRaises(ValueError):
            check(s, d, off)

    def test_equivariance_to_permutations_and_invariance_to_frame(self):
        from research.armillary import _parhelion as local

        rng = np.random.default_rng(890)
        atoms = np.zeros((32, 8))
        atoms[:, :3] = 3.0 * rng.normal(size=(len(atoms), 3))
        atoms[:, 3] = rng.integers(0, 17, len(atoms))
        atoms[:, 5] = rng.integers(0, 2, len(atoms))
        atoms[:, 6] = np.arange(len(atoms)) // 4
        # Keep the first and last ligand atoms interchangeable.
        ligand = np.zeros((4, 4))
        ligand[:, 3] = [4, 1, 1, 4]
        bonds = [[1], [0, 2], [1, 3], [2]]
        coords = rng.normal(size=(4, 4, 3))
        x = local.measure(atoms, ligand, bonds, coords)
        rot = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        atoms[:, :3] = atoms[:, :3] @ rot + [5.0, -2.0, 1.0]
        coords = coords[:, ::-1] @ rot + [5.0, -2.0, 1.0]
        y = local.measure(atoms, ligand, bonds, coords)
        np.testing.assert_allclose(x, y[:, ::-1], atol=1.0e-6)
        with self.assertRaises(ValueError):
            local.measure(atoms, ligand, [[8], *bonds[1:]], coords)
        coords[0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            local.measure(atoms, ligand, bonds, coords)


@unittest.skipUnless(
    find_spec("research.armillary._penumbra")
    and find_spec("research.armillary._meridian")
    and find_spec("research.armillary._sextant")
    and find_spec("docking.keystone._trellis"),
    "Compile reciprocal surface measurements",
)
class PenumbraTest(unittest.TestCase):
    def test_surface_is_rigid_and_query_order_independent(self):
        from research.armillary import _penumbra, penumbra

        rng = np.random.default_rng(831)
        atoms = np.zeros((26, 8))
        atoms[:, :3] = 4.0 * rng.normal(size=(len(atoms), 3))
        atoms[:, 3] = rng.integers(0, 17, len(atoms))
        atoms[:, 5] = rng.integers(0, 2, len(atoms))
        types = np.array([[7, 0, 0, 1, -0.22], [2, 2, 0, 0, 0.07], [4, 1, 1, 0, 0.15]])
        bonds = [[1], [0, 2], [1]]
        points = rng.normal(size=(8, len(types), 3))
        points[-1] += 100
        box = np.array([[0.0, 0.0, 0.0], [15.0, 15.0, 15.0]])
        before = _penumbra.measure(atoms, box, types, bonds, points)
        self.assertEqual(before.shape, (8, penumbra.WIDTH))
        self.assertTrue(np.all(before[-1] == 0))
        self.assertGreater(np.max(before[:, penumbra.SHAPE]), 0)
        r = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        atoms[:, :3] = atoms[:, :3] @ r + [11.0, 2.0, -6.0]
        box[0] = [11.0, 2.0, -6.0]
        after = _penumbra.measure(
            atoms, box, types[::-1], bonds, points[:, ::-1] @ r + box[0]
        )
        np.testing.assert_allclose(before, after, rtol=1.0e-6, atol=1.0e-5)
        with self.assertRaises(ValueError):
            _penumbra.measure(atoms, box, types, [[3], *bonds[1:]], points)
        for cols in penumbra.columns().values():
            self.assertEqual(len(cols), len(set(cols)))
            self.assertTrue(min(cols) >= 0 and max(cols) < before.shape[1])


class CensusTest(unittest.TestCase):
    def test_shape_only_rescue_changes_when_element_identity_is_required(self):
        from research.armillary.silhouette import pair

        xyz = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
        roles = np.array([6, 7, 8])
        centroid, shape, typed, changed = pair(xyz, xyz[[1, 0, 2]], roles)
        self.assertEqual((centroid, shape), (0.0, 0.0))
        self.assertAlmostEqual(typed, np.sqrt(6))
        self.assertAlmostEqual(changed, 2 / 3)
        self.assertEqual(pair(xyz, xyz[[1, 0, 2]], np.array([6, 6, 8]))[2], 0.0)
        with self.assertRaises(ValueError):
            pair(xyz, xyz[[0, 2]], roles)

    def test_motion_can_recover_a_miss_or_remove_a_hit(self):
        from research.armillary.transitions import census

        raw = np.array([1.8, 2.1, 5.0, 6.0, 7.0])
        adjusted = np.array([2.2, 1.9, 6.0, 7.0, 7.0])
        v = np.zeros((5, 27), bool)
        v[1, 0] = v[3, -1] = True
        zero = np.zeros(5, int)
        table = np.array([raw] * 4 + [adjusted] * 2 + [raw, adjusted] * 2)
        stats = census(table, v, v[:, 0], zero, np.arange(5), 2.0)
        self.assertEqual(
            stats["transitions"]["motion_of_leader"],
            dict(before=1, after=1, gained=1, lost=1),
        )
        self.assertEqual(stats["misses"]["no_near_placement"], 2)
        self.assertEqual(stats["misses"]["only_shorter_search"], 1)
        self.assertEqual(stats["misses"]["near_mode_before_motion"], 1)
        v[2, 2] = True
        with self.assertRaises(ValueError):
            census(table, v, v[:, 0], zero, np.arange(5), 2.0)


@unittest.skipUnless(find_spec("research.armillary._oriel"), "Build Oriel first")
class OrielTest(unittest.TestCase):
    def test_two_exclusions_for_field_training(self):
        from types import SimpleNamespace
        from research.armillary.roseglass import allocation

        s = SimpleNamespace(
            check=np.array([0, 3]),
            case=np.array([0, 0, 1, 1]),
            held=np.array([True, False, False, True]),
            fold=np.array([4, 2, 4, 3]),
        )
        self.assertEqual(allocation(s), [(4,), (2, 4), (3, 4), (3,)])
        s.held[2] = True
        with self.assertRaises(ValueError):
            allocation(s)

    def test_chemical_support_is_independent_of_atom_order(self):
        from research.armillary.roseglass import features

        rng = np.random.default_rng(2)
        types = rng.integers(0, 12, size=9)
        order = rng.permutation(len(types))
        pos = rng.normal(size=(5, len(types), 13))
        for k in (12, 13):
            a = pos[:, :, :k]
            b = a + rng.normal(size=(5, len(types), 1)) * 35.0
            expected = features(a, types)
            obs = features(b[:, order], types[order])
            np.testing.assert_allclose(expected, obs, rtol=1e-9, atol=1e-9)
            self.assertTrue(np.isfinite(obs).all())
            self.assertEqual(obs.shape, (5, 30 if k == 12 else 42))
            a = a.copy()
            a[:, np.arange(len(types)), types] += 1.0
            self.assertTrue(np.all(features(a, types)[:, 0] > expected[:, 0]))
            with self.assertRaises(ValueError):
                features(a, types + 12)

    def test_only_receptor_and_untyped_coordinates(self):
        from research.armillary import oriel

        rng = np.random.default_rng(19)
        rec = np.zeros((35, 8))
        rec[:, :3] = rng.normal(size=(35, 3)) * 3
        rec[:, 3] = rng.integers(0, 17, 35)
        rec[:, 5] = rng.integers(0, 2, 35)
        sites = rng.normal(size=(26, 3))
        f = oriel._oriel.measure
        x = f(rec, sites)
        self.assertEqual(x.shape, (26, 160))
        self.assertGreater(x.std(), 0)
        self.assertTrue(np.isfinite(x).all())
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rec[:, :3] = rec[:, :3] @ q + 10.0
        y = f(rec[::-1], sites[::-1] @ q + 10.0)
        np.testing.assert_allclose(x, y[::-1], atol=1e-6)
        with self.assertRaises(ValueError):
            f(rec, np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            f(rec, np.full((5, 3), np.nan))
        rec[0, 3] = 17
        with self.assertRaises(ValueError):
            f(rec, sites)

    def test_masked_atom_likelihood_and_gradient(self):
        from research.armillary import oculus

        rng = np.random.default_rng(104)
        x = rng.normal(size=(200, 17))
        x[:, 0] = 1.0
        a = rng.normal(size=(17, 4))
        direction = rng.normal(size=a.shape)
        y = (x @ a + rng.normal(size=(200, 4))).argmax(axis=1)
        w = rng.uniform(0.2, 2, len(y))
        w /= w.sum()

        def value(v):
            return oculus.evaluate(v, x, y, w, np.eye(17) * 0.001)

        h = 1e-5
        numerical = (value(a + h * direction)[0] - value(a - h * direction)[0]) / (
            2 * h
        )
        self.assertAlmostEqual(numerical, (value(a)[1] * direction).sum(), places=7)
        model, stats = oculus.fit(x[:, 1:], y, w, 4)
        np.testing.assert_allclose(model.sum(1), 0.0, atol=1.0e-9)
        self.assertLess(stats["loss"], np.log(4))
        self.assertGreater(np.mean((x @ model).argmax(1) == y), 0.75)
        with self.assertRaises(ValueError):
            oculus.fit(x, y - 4, w, 4)

    def test_spectral_preconditioner_preserves_every_class_contrast(self):
        from research.armillary import oculus

        rng = np.random.default_rng(407)
        q = rng.normal(size=(800, 19))
        q[:, 5] = q[:, 4] * 0.001
        w = rng.uniform(size=800)
        w /= w.sum()
        _, pen = oculus.normalizer(q, w, oculus.RATE)
        freq = np.array([0.8, 0.16, 0.035, 0.005])
        left, right, scale = oculus.init_transform(pen, freq)
        h = np.diag(freq) - np.outer(freq, freq)
        a = rng.normal(size=scale.shape)
        b = left @ (a * scale) @ right.T
        grad = pen @ b + (np.eye(len(pen)) - pen) @ b @ h
        np.testing.assert_allclose(b.sum(1), 0.0, atol=1e-9)
        np.testing.assert_allclose((left.T @ grad @ right) * scale, a, atol=1e-9)


@unittest.skipUnless(find_spec("research.armillary._sundog"), "Build Sundog first")
class SundogTest(unittest.TestCase):
    def test_face_edge_and_distance_control(self):
        from research.armillary import sundog

        t = np.arange(6) * (np.pi / 3.0)
        ring = 1.4 * np.column_stack((np.cos(t), np.sin(t), np.zeros_like(t)))
        rec = np.zeros((6, 8))
        rec[:, :3] = ring
        rec[:, 3:5] = [1, 13]
        query = rec[:, :4].copy()
        rings = sundog.protein(rec)
        self.assertEqual(len(rings), 1)
        poses = np.array([ring, ring[:, [0, 2, 1]]]) + [0.0, 0.0, 4.4]
        f = sundog._sundog.measure
        x = f(rec, query, rings, rings, poses)
        self.assertEqual(x.shape, (2, sundog.WIDTH))
        np.testing.assert_allclose(x[0, :3], x[1, :3])
        self.assertGreater(x[0, 5], x[1, 5])
        self.assertGreater(x[1, 7], x[0, 7])
        q, _ = np.linalg.qr(np.random.default_rng(99).normal(size=(3, 3)))
        rec[:, :3] = rec[:, :3] @ q + 12
        y = f(rec[::-1], query[::-1], rings, rings, poses[:, ::-1] @ q + 12)
        np.testing.assert_allclose(x, y, atol=1.0e-6)
        for cols in sundog.columns().values():
            self.assertEqual(len(cols), len(set(cols)))
            self.assertGreaterEqual(min(cols), 0)
            self.assertLess(max(cols), x.shape[1])
        with self.assertRaises(ValueError):
            f(rec, query, rings, [[1, 0, 1, 9]], poses)
        with self.assertRaises(ValueError):
            f(rec, query, rings, [[1, 0, 1, 1]], poses)

    def test_carbonyl_planes_ignore_substituent_order(self):
        from research.armillary import sundog
        from rdkit import Chem

        defs = sundog.query(Chem.MolFromSmiles("CC(=O)N"))
        self.assertEqual(len(defs), 1)
        self.assertEqual(defs[0][:3], [2, 1, 2])
        self.assertEqual(sundog.query(Chem.MolFromSmiles("CC(=O)[O-]")), [])
        rev = [[*defs[0][:3], *reversed(defs[0][3:])]]
        receptor = np.zeros((4, 8))
        receptor[:, :3] = [
            [-1.0, -1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, -1.0, 0.05],
        ]
        q = receptor[:, :4].copy()
        x = q[None, :, :3] + [1.0, 2.0, 3.0]
        f = sundog._sundog.measure
        np.testing.assert_allclose(
            f(receptor, q, defs, defs, x), f(receptor, q, rev, rev, x), atol=1.0e-7
        )
        x[:] = 0
        self.assertEqual(f(receptor, q, [], defs, x).sum(), 0)


@unittest.skipUnless(find_spec("research.armillary._sundog"), "Build Sundog first")
class JanusTest(unittest.TestCase):
    def test_alignment_is_a_proper_rigid_rotation_in_atom_order(self):
        from research.armillary import janus

        x = np.random.default_rng(134).normal(size=(16, 3)) * [4.0, 2.0, 0.8]
        shapes, errors = janus.orientations(x + 17)
        self.assertEqual(len(shapes), 1 + 2 * janus.N)
        self.assertTrue((errors[:, 1] <= errors[:, 0] + 1e-8).all())
        self.assertTrue((errors[:, 1] < errors[:, 0] - 0.1).any())
        np.testing.assert_allclose(shapes[0], x + 17)
        for y in shapes:
            np.testing.assert_allclose(y.mean(0), x.mean(0) + 17)
            np.testing.assert_allclose(
                (y - y[0]) @ (y - y[0]).T,
                (x - x[0]) @ (x - x[0]).T,
                atol=1e-9,
            )
            self.assertAlmostEqual(
                np.linalg.det(y[1:4] - y[0]), np.linalg.det(x[1:4] - x[0]), places=9
            )

    def test_retraction_and_perturbations_cover_all_controls(self):
        from research.armillary import janus

        class Guard:
            def __init__(self):
                self.calls = []

            def retract(self, x, value):
                self.calls.append(value)
                return x + np.array([0.0, 1.0, 0.0])

        g = Guard()
        rng = np.random.default_rng(515)
        x = rng.normal(size=(8, 3))
        raw = rng.normal(size=(24, 8, 3))
        a, _ = janus.poses(x, raw, [4] * 6, g, 101)
        self.assertEqual(g.calls, [0.8] * janus.EXAMPLES)
        b = a[: -janus.RAW].reshape(-1, janus.DRAWS, len(x), 3)
        np.testing.assert_allclose((b[:, 1] + b[:, 2]) / 2, b[:, 0])
        np.testing.assert_allclose(np.linalg.norm(b[:, 1] - b[:, 0], axis=-1), 0.56)
        np.testing.assert_allclose(
            a[-janus.RAW :], raw[np.arange(len(raw)) % 4 < 2] + [0.0, 1.0, 0.0]
        )

    def test_equivalent_reverse_is_never_a_negative(self):
        from research.armillary import janus, vesper

        d = np.zeros((3, janus.EXAMPLES))
        for name in vesper.SOURCES:
            a, b = vesper.contrasts(name)
            self.assertEqual(len(vesper.examples(d, np.ones(3), name)[0]), 0)
            dist = d.copy()
            dist[1:, b] = 2.01
            dist[1, b[2]] = 2.0
            dist[2, a] = 2.1
            ids, left, right, weight = vesper.examples(dist, np.array([1, 4, 9]), name)
            self.assertTrue((ids == 1).all())
            self.assertNotIn(b[2], right)
            self.assertTrue((left < janus.DRAWS).all())
            self.assertAlmostEqual(weight.sum(), 2.0)

    def test_no_fit_on_an_unselected_row_and_no_missing_choice(self):
        from research.armillary import janus, vane, vesper

        d = np.full((3, janus.EXAMPLES), 3.0)
        d[:, : janus.DRAWS] = 1.9
        x = np.random.default_rng(2026).normal(size=(3, janus.EXAMPLES, 5)).astype("f")
        eq = vesper.equation(x, [0, 2], d, np.ones(3), "match")
        x[1] = np.nan
        again = vesper.equation(x, [0, 2], d, np.ones(3), "match")
        for expected, actual in zip(eq, again, strict=True):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(
            vane.apply(x[0, :, :2], x[0, :, 2:], np.eye(5)), x[0]
        )
        winners = vane.ranked(
            np.array([[0, 1, -1], [2, -1, -1]]), np.array([-1.0, 0.0, 1.0])
        )
        np.testing.assert_array_equal(winners, [1, 0])


@unittest.skipUnless(find_spec("research.armillary._sundog"), "Build Sundog first")
class HorizonTest(unittest.TestCase):
    def test_only_jointly_better_raw_scores_advance(self):
        from research.armillary.sunline import advance

        def row(n, p):
            return dict(cross=dict(hits=n, group=p))

        report = {
            "vote.reach": row(90, 0.60),
            "vote.count": row(97, 0.59),
            "vote.group": row(90, 0.61),
        }
        sizes = dict(count=100, group=101)
        self.assertEqual(advance(report, sizes), [])
        report.update(
            {"vote.a": row(96, 0.61), "vote.b": row(93, 0.63), "vote.c": row(96, 0.61)}
        )
        sizes.update(a=120, b=113, c=100)
        self.assertEqual(advance(report, sizes), ["b", "c"])
        report["vote.c"] = row(99, 0.63)
        self.assertEqual(advance(report, sizes), ["c"])

    def test_ridge_control_and_early_terms(self):
        from research.armillary import alidade, horizon, lumen
        from research.keystone.truss import fit_score

        specs = alidade.specs(horizon.Rings)
        for k, (cols, reg) in specs.items():
            np.testing.assert_array_equal(cols[:609], np.arange(609))
            self.assertTrue((cols[609:] >= 609).all())
            self.assertAlmostEqual(reg, float(k.split(".", 1)[1]))
        self.assertEqual(len(specs["rings.0.01"][0]), 793)
        gram = np.eye(611)
        rhs = np.arange(611) * 0.007
        x = fit_score(gram[:609, :609], rhs[:609])
        y = lumen.refit(gram, rhs, np.arange(611), 0.05)
        np.testing.assert_allclose(x, y[:609], atol=1e-12)
        np.testing.assert_allclose(y[609:], rhs[609:] / 1.05, atol=1e-12)


@unittest.skipUnless(
    find_spec("research.armillary._libration"), "Build Libration first"
)
class LibrationTest(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace

        self.x = np.array(
            [[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [1.6, 1.1, 0.0], [2.0, 1.4, 1.3]]
        )
        rec = np.zeros((4, 8))
        rec[:, :3] = [
            [0.2, 1.3, 3.8],
            [0.4, 1.2, 5.0],
            [2.3, -1.5, 2.8],
            [-0.3, -1.7, -2.2],
        ]
        rec[:, 3] = [7, 2, 4, 1]
        rec[2, 5] = 1
        self.system = SimpleNamespace(
            protein=rec,
            ligand=np.column_stack((self.x, [1, 2, 3, 8])),
            edges=[[1], [0, 2], [1, 3], [2]],
            hinges=[[1, 2, 3, 0.5, 0.0, 3]],
        )

    @unittest.skipUnless(find_spec("research.armillary._sundog"), "Build Sundog")
    def test_response_in_the_ligand_frame(self):
        from research.armillary import libration, gnomon
        from docking.tributary import eddy

        class IdentityGuard:
            def retract(self, moved, tol):
                return moved

            def gap(self, x):
                return 1.0

        rng = np.random.default_rng(25)
        beta = rng.normal(0, 0.04, libration.WIDTH)
        classes = [np.arange(4) == i for i in range(4)]
        before = gnomon.measure(
            libration.Potential(self.system), self.x, beta, IdentityGuard(), classes
        )
        self.assertEqual(len(before), len(set(gnomon.COLUMNS)))
        self.assertAlmostEqual(before[0], before[9] + before[10])
        self.assertAlmostEqual(before[0], sum(before[2:9]))
        self.assertAlmostEqual(before[9], sum(before[11:14]))
        self.assertAlmostEqual(before[gnomon.COLUMNS.index("basin.retreat")], 0)
        r = eddy.rotation(np.array([0.2, 0.7, 1.1]))
        c = np.array([4.3, -3.7, 6.7])
        rec = self.system.protein
        rec[:, :3] = rec[:, :3] @ r + c
        x = self.x @ r + c
        self.system.ligand[:, :3] = x
        after = gnomon.measure(
            libration.Potential(self.system), x, beta, IdentityGuard(), classes
        )
        np.testing.assert_allclose(before, after, atol=2e-9)

    def test_gradient_includes_force_on_neighbor(self):
        from research.armillary import libration

        f = libration.Potential(self.system)
        value, grad = f.batch(self.x[None], True)
        h = 1e-5
        offsets = np.eye(self.x.size).reshape(-1, *self.x.shape) * h
        plus, _ = f.batch(self.x + offsets, False)
        minus, _ = f.batch(self.x - offsets, False)
        np.testing.assert_allclose(
            grad[0], (plus - minus) / (2 * h), atol=2e-8, rtol=3e-7
        )
        self.assertEqual(value.shape, (1, 1944))
        self.assertEqual(len(libration.RADIAL), 1296)
        far = f.batch(self.x[None] + 40, True)
        self.assertEqual(np.count_nonzero(far[0]) + np.count_nonzero(far[1]), 0)

    def test_covariance_and_same_metric_in_fit_and_movement(self):
        from research.armillary import libration
        from docking.tributary import eddy
        from scipy.linalg import solve_triangular

        f = libration.Potential(self.system)
        rng = np.random.default_rng(907)
        beta = rng.normal(0, 0.002, libration.WIDTH)
        energy, _ = f.batch(self.x[None], False)
        y = f.step(self.x, beta)
        # Below the step limits, the displacement recovered from the full
        # fitting design must give the exact step used at inference.
        a, b = f.example(self.x, self.x)
        _, chol, _ = libration.tangent(self.x, self.system.hinges)
        delta = solve_triangular(chol.T, a @ beta)
        np.testing.assert_allclose(
            y, eddy.move(self.x, self.system.hinges, delta), atol=1e-11
        )
        np.testing.assert_array_equal(b, np.zeros_like(b))
        q = eddy.rotation(np.array([0.5, -1.0, 0.37]))
        p = self.system.protein
        p[:, :3] = p[:, :3] @ q + 11
        g = libration.Potential(self.system)
        z = self.x @ q + 11
        np.testing.assert_allclose(energy, g.batch(z[None], False)[0], atol=1e-11)
        np.testing.assert_allclose(y @ q + 11, g.step(z, beta), atol=1e-11)

    def test_malformed_graph(self):
        from research.armillary import libration

        self.system.edges[0] = [1, 1]
        with self.assertRaises(ValueError):
            libration.Potential(self.system)

    def test_motion_examples_are_paired_and_nearby(self):
        from research.armillary import epicycle, pendulum

        rng = np.random.default_rng(91)
        x = rng.normal(size=(5, 3))
        points = np.asarray(list(pendulum.jitter(x, [], 80)))
        self.assertEqual(points.shape, (13, 5, 3))
        np.testing.assert_array_equal(points[0], x)
        expected = points[0].mean(0)
        for a, b in zip(points[1::2], points[2::2], strict=True):
            np.testing.assert_allclose(((a + b) * 0.5).mean(0), expected, atol=1e-10)
        values = np.array([5.0, 3.2, 4.0, 1.0, 2.0, 4.0] * 3)
        ids = list(pendulum.take([3] * 6, values))
        self.assertTrue((values[ids] < 3.5).all())
        maps = np.array([np.arange(5), np.arange(5)[::-1]])
        y = np.round(x[::-1], 4)
        np.testing.assert_array_equal(epicycle.closest(y, y[::-1], maps, 0.0), y)
        with self.assertRaises(ValueError):
            epicycle.closest(y, y[::-1], maps[:1], 0.0)

    def test_corrected_pose_budget(self):
        from research.armillary import clockwork

        counts = clockwork.budgets({"a": 1296, "b": 1944})
        self.assertEqual(counts["eddy"], 999)
        self.assertEqual(counts["a.1"], 2295)
        self.assertEqual(counts["b.3"], 2943)
        with self.assertRaises(ValueError):
            clockwork.budgets({"c": 3100})


@unittest.skipUnless(find_spec("research.armillary._sundog"), "Build Sundog first")
class CaliperTest(unittest.TestCase):
    def test_frame_and_reindexing(self):
        from research.armillary import caliper

        rng = np.random.default_rng(952)
        x = rng.normal(size=(7, 9, 3)) * 2.5
        box = np.array([[0.7, -2.0, 1.9], [14.0, 12.0, 16.0]])
        f = caliper.measure(x, box)
        self.assertEqual(f.shape, (len(x), 35))
        signs = np.array([1, -1, -1])
        order = np.array([2, 0, 1])
        y = x[:, ::-1, order] * signs + 10
        b = np.stack([box[0, order] * signs + 10, box[1, order]])
        np.testing.assert_allclose(f, caliper.measure(y, b), atol=1.0e-5, rtol=1.0e-6)
        cube = caliper.measure(x, box, "cube")
        np.testing.assert_allclose(f[:, :10], cube[:, :10])
        self.assertGreater(np.abs(f - cube).sum(), 0.0)
        self.assertFalse(np.array_equal(f, caliper.measure(x, box, "shift")))

    def test_distinguishes_mass_center_from_opposite_edges(self):
        from research.armillary import caliper

        x = np.array([[[-3.0, 0, 0], [-2.0, 0, 0], [3.0, 0, 0]]])
        y = x - x.mean(1, keepdims=True)
        f = caliper.measure(
            np.concatenate([x, y]), np.array([[0.0, 0, 0], [20.0, 20, 20.0]])
        )
        self.assertAlmostEqual(f[0, 0], 2 / 3, places=6)
        self.assertAlmostEqual(f[1, 0], 0.0, places=6)
        self.assertAlmostEqual(f[0, 5], 0.0, places=6)
        self.assertAlmostEqual(f[1, 5], 2 / 3, places=6)


@unittest.skipUnless(
    find_spec("research.armillary._frostline"), "Build Frostline first"
)
class FrostlineTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(55)
        rec = np.zeros((64, 8))
        rec[:, :3] = np.round(rng.normal(size=(len(rec), 3)) * 4.0, 3)
        rec[:, 3] = rng.integers(5, 8, size=len(rec))
        rec[:, 5] = rng.integers(0, 2, size=len(rec))
        rec[:, 6] = np.arange(len(rec)) // 4
        self.rec = rec
        self.b = rng.uniform(8, 40, len(rec))

    def test_group_deletion_matches_refit(self):
        from research.armillary import frostline

        x = frostline.design(self.rec, frostline.structure(self.rec)[0])
        y = self.b
        labels = self.rec[:, 6]
        w, r = frostline.ridge(x, y, labels)
        self.assertEqual(len(w), frostline.LOCAL)
        for res in np.unique(labels):
            keep = res != labels
            g = x[keep].T @ x[keep] + max(0.1, len(x) * 0.002) * np.eye(x.shape[1])
            beta = np.linalg.solve(g, x[keep].T @ y[keep])
            np.testing.assert_allclose(y[~keep] - x[~keep] @ beta, r[~keep], atol=1e-10)

    def test_scaling_missing_and_permutation_controls(self):
        from research.armillary import frostline
        from types import SimpleNamespace

        rec = self.rec
        x = rec[:4, :3][None]
        rec[0, 7] = 1.0
        ctx = frostline.structure(rec)
        sys = SimpleNamespace(protein=rec, ligand=rec[:4, :4])

        def signals(b, shuffle=False):
            f = frostline.prepare(rec, b, ctx, shuffle=shuffle)
            self.assertTrue(np.all(f[0][0, 3:] == 0))
            return frostline.measure(sys, x, f)

        base = signals(self.b)
        np.testing.assert_allclose(base, signals(self.b * 5.0), atol=1e-6)
        for y in [signals(self.b, True), signals(self.b * 0), signals(self.b * 0 + 10)]:
            np.testing.assert_array_equal(base[:, :32], y[:, :32])
            self.assertFalse(np.array_equal(base[:, 32:], y[:, 32:]))
        self.assertEqual(np.count_nonzero(signals(self.b * 0)[:, 32:]), 0)
        self.assertEqual(np.count_nonzero(signals(self.b * 0 + 10)[:, 32:]), 0)

    def test_atom_records_only_and_conflicting_positions(self):
        from research.armillary import frostline

        rec = self.rec

        def row(i, value, kind="ATOM  "):
            xyz = "".join(f"{x:8.3f}" for x in rec[i, :3])
            return f"{kind}{'':24}{xyz}  1.00{value:6.2f}"

        pdb = "\n".join(
            [
                row(1, 14),
                row(0, 9),
                row(2, 16, "HETATM"),
                row(3, 0),
                row(0, 11),
                "ENDMDL",
                row(4, 13),
            ]
        )
        result = frostline.parse(pdb.encode(), rec)
        self.assertEqual(result[1], 14.0)
        self.assertEqual(np.isfinite(result).sum(), 1)


class LedgerClassificationTest(unittest.TestCase):
    def test_placeholder_controls_cannot_qualify(self):
        from research.armillary import ledger

        self.assertEqual(
            ledger.category("seamark", "cube.all.9", "prediction"), "sensitivity"
        )
        self.assertEqual(
            ledger.category("hoarfrost", "permuted.joint.9", "prediction"),
            "permutation",
        )
        self.assertEqual(
            ledger.category("seamark", "all.9", "prediction"), "prediction"
        )


@unittest.skipUnless(find_spec("research.armillary._sundog"), "Build Sundog first")
class EstuaryTest(unittest.TestCase):
    def test_absorbing_a_spurious_training_offset(self):
        from research.armillary import estuary

        d = estuary.D
        y = np.zeros((d, 2))
        z = np.zeros_like(y)
        z[3, 1] = 10.0
        for target in (y, z):
            target[15, 1] = 1.0
        eq = {"cross": (np.eye(d), y, 1.0), "redock": (np.eye(d), z, 1.0)}
        fitted = {k: (a, b) for k, a, b in estuary.estimates(eq)}
        pooled = fitted["control"][0]
        pure = fitted["cross"][0]
        shared, extra = fitted["expanded.weak"]
        self.assertEqual(len(shared), 609)
        self.assertEqual(len(extra), 42)
        self.assertLess(abs(shared[3]), 0.05)
        self.assertGreater(extra[0], 9.9)
        self.assertGreater(pooled[3], 4.9)
        self.assertAlmostEqual(pure[3], 0.0)
        self.assertAlmostEqual(shared[15], pooled[15])
        self.assertGreater(fitted["third"][0][3], fitted["tenth"][0][3])
        self.assertEqual(set(fitted) - {"control"}, set(estuary.specs()))

    def test_repeated_label_audit(self):
        from research.armillary.label_audit import describe

        dist = np.array([1.0, 2.0, 2.001, 3.0, np.nan])
        result = describe(dist, np.ones(5, bool), np.array([1, 0, 0, 0, -1]))
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["checked"], 3)
        self.assertEqual(result["proposals"], 4)
        with self.assertRaises(ValueError):
            describe(dist, np.ones(5, bool), np.ones(5, int))


@unittest.skipUnless(
    find_spec("research.armillary._libration")
    and find_spec("docking.keystone._trellis"),
    "Build Libration and Truss first",
)
class SyzygyTest(unittest.TestCase):
    def test_one_extra_energy_is_invariant_to_units(self):
        from research.armillary import syzygy

        rng = np.random.default_rng(5512)
        example = rng.normal(size=(700, syzygy.CORE + 3))
        gram = (example.T @ example) / len(example)
        prior = np.array([1.1, -0.5, 0.3])
        target = example[:, 4] + example[:, -3:] @ prior
        rhs = example.T @ target / len(example)
        direct, slope = syzygy.line(gram, rhs, prior)
        scaled, scale = syzygy.line(gram, rhs, -0.007 * prior)
        self.assertGreater(slope, 0.5)
        self.assertAlmostEqual(slope, -0.007 * scale, places=10)
        np.testing.assert_allclose(scaled, direct, atol=1e-10)
        with self.assertRaises(ValueError):
            syzygy.line(gram, rhs, prior * 0)

    def test_rank_force_constraint_against_augmented_observations(self):
        from research.armillary import syzygy

        rng = np.random.default_rng(225)
        n = syzygy.CORE + 5
        x = rng.normal(size=(701, n)) / 25
        y = rng.normal(size=len(x))
        a = rng.normal(size=(12, 5))
        center = rng.normal(size=5)
        g = x.T @ x
        h = a.T @ a
        scale = center @ h @ center
        gamma = 0.18
        both = syzygy.coupled(g, x.T @ y, h, center, scale, gamma)
        shaped = a * np.sqrt(gamma / scale)
        design = np.vstack(
            (
                x,
                np.sqrt(syzygy.ridge(g, 0.01)),
                np.pad(shaped, ((0, 0), (syzygy.CORE, 0))),
            )
        )
        for col, target in enumerate((center, np.zeros(5))):
            values = np.r_[y, np.zeros(n), shaped @ target]
            check = np.linalg.lstsq(design, values, rcond=None)[0]
            np.testing.assert_allclose(both[:, col], check, atol=1e-9)
        with self.assertRaises(ValueError):
            syzygy.coupled(g, x.T @ y, h, center, 0.0, gamma)


@unittest.skipUnless(find_spec("docking.tributary._rill"), "Build Rill")
class ExactReplayTest(unittest.TestCase):
    def test_unrounded_pose_match_and_protocol(self):
        from research.armillary.reprise import common, identical

        v = np.arange(30, dtype=float).reshape(2, 5, 3)
        a = v[[1, 1, 0]]
        self.assertEqual(identical(v, a), [1, 1, 0])
        a[-1, 0, 0] += 1e-12
        self.assertIsNone(identical(v, a))
        self.assertIsNone(identical(v, v.astype("f")))
        self.assertIsNone(identical(v, v[:, :-1]))
        a[-1, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            identical(v, a)
        baseline = {"predictions": 1, "writer": "original"}
        self.assertTrue(common(baseline, dict(baseline, predictions=4)))
        self.assertFalse(common(baseline, dict(baseline, writer="updated")))
        self.assertFalse(common(baseline, dict(baseline, extra=2)))

    @unittest.skipUnless(
        find_spec("research.armillary._libration")
        and find_spec("research.armillary._sundog"),
        "Build Libration and Sundog",
    )
    def test_conservative_ring_choice(self):
        from research.armillary.escapement import fixed

        x = np.array([[1.25, 0.0, -np.inf], [1.26, 0.0, 1.1], [0.0, -1.0, 0.4]])
        np.testing.assert_array_equal(fixed(x, np.array([1, 1, 0]), 1.25), [1, 0, 0])
        with self.assertRaises(ValueError):
            fixed(x, np.array([2, 1, 0]), 1.25)


@unittest.skipUnless(
    find_spec("research.armillary._libration")
    and find_spec("research.armillary._sundog"),
    "Build both contact extensions",
)
class PerihelionTest(unittest.TestCase):
    def test_normalized_support_and_missing_first(self):
        from research.armillary.perihelion import amounts

        w = amounts([1.7, 2.0, 3.4], [0, 2, 4])
        np.testing.assert_allclose(w.sum(1), 1.0)
        np.testing.assert_allclose(w[0], [1.0, 0.0, 0.0])
        self.assertLess(w[2, 2], w[1, 2])
        q = amounts([0.5], [3])
        self.assertEqual(q[0].sum(), 0)
        self.assertLess(q[2].sum(), 0.1)
        with self.assertRaises(ValueError):
            amounts([np.nan], [3])
        with self.assertRaises(ValueError):
            amounts([1.0, 1.0], [0, 0])

    def test_late_fit_with_prior(self):
        from research.armillary import perihelion

        prior = np.array([1.0, -2.0, 3.0])
        b = np.array([2.0, -1.0, 5.0])
        plain, shifted = perihelion.fit(np.eye(3), b, prior, 0.5).T
        np.testing.assert_allclose(plain, b / 1.5)
        np.testing.assert_allclose(shifted, (b + 0.5 * prior) / 1.5)
        with self.assertRaises(ValueError):
            perihelion.fit(np.eye(3), b, prior, -0.5)

    def test_motion_gate_is_strict_on_both_metrics(self):
        from research.armillary.ecliptic import advance

        def entry(n, p, q):
            return {"cross": dict(hits=n, group=p, within_1=q)}

        r = dict(
            base=entry(8, 0.7, 5),
            flat=entry(23, 0.7, 7),
            loser=entry(7, 0.99, 6),
            first=entry(10, 0.8, 6),
            best=entry(10, 0.8, 7),
            high=entry(9, 0.9, 5),
        )
        self.assertEqual(advance(r, "base", list(r)), ["high", "best"])
        self.assertEqual(advance(r, "base", ["flat", "loser"]), [])


@unittest.skipUnless(
    find_spec("research.armillary._sundog")
    and find_spec("research.armillary._libration"),
    "Build the orientation extensions first",
)
class KeplerTest(unittest.TestCase):
    def test_vote_gradient_and_scale(self):
        from research.armillary.kepler import Loss, factors, perturb

        rng = np.random.default_rng(915)
        voters = rng.normal(size=(4, 7, 5))
        d = rng.uniform(0.0, 20.0, size=(4, 3, 7))
        slot = np.tile([0, 2, 4], (4, 1))
        z, q, v = factors(voters, d, slot, "learned")
        self.assertTrue((z <= 0).all())
        np.testing.assert_allclose(q.sum(2), 1.0, atol=1e-13)
        np.testing.assert_allclose(perturb(v, q, np.zeros(5))[0], 0.0, atol=1e-12)
        shift = rng.normal(size=(4, 1, 5))
        zs, qs, vs = factors(voters + shift, d, slot, "learned")
        for x, y in zip((z, q, v), (zs, qs, vs), strict=True):
            np.testing.assert_allclose(x, y, atol=1e-12)
        fun = Loss(
            rng.normal(size=(6, 3)),
            rng.integers(0, 2, 6),
            np.ones(6) / 6,
            np.full(8, 0.04),
            v,
            q,
            np.array([0, 0, 1, 1, 2, 3]),
            np.array([0, 0, 0, 1, 1, 2]),
            np.array([1, 2, 1, 2, 2, 0]),
        )
        beta = rng.normal(size=8)
        _, deriv = fun(beta)
        eps = 1e-6
        diff = np.array(
            [(fun(beta + t)[0] - fun(beta - t)[0]) / (2 * eps) for t in np.eye(8) * eps]
        )
        np.testing.assert_allclose(deriv, diff, atol=1e-8)

    def test_permuting_all_voters_changes_no_mass(self):
        from research.armillary import kepler

        rng = np.random.default_rng(80)
        voters = rng.normal(size=(2, 6, 3))
        d2 = rng.uniform(0, 18, size=(2, 3, 6))
        slots = np.array([[0, 4, 3], [2, 3, 5]])
        eta = rng.normal(size=3)
        perm = rng.permutation(6)
        for name in kepler.VOTES:
            s, u, w = kepler.factors(voters, d2, slots, name)
            a, b, c = kepler.factors(
                voters[:, perm], d2[:, :, perm], np.argsort(perm)[slots], name
            )
            np.testing.assert_allclose(s, a, atol=1e-12)
            np.testing.assert_allclose(
                kepler.perturb(w, u, eta)[0], kepler.perturb(c, b, eta)[0], atol=1e-12
            )

    def test_score_decomposition(self):
        from research.armillary import constellation, libration

        rng = np.random.default_rng(2160)
        x = rng.normal(size=(15, libration.WIDTH))
        b = rng.normal(size=libration.WIDTH)
        out = constellation.breakdown(x, b)
        np.testing.assert_allclose(out[:, :7].sum(1), x @ b, atol=1e-10)
        np.testing.assert_allclose(out[:, 7:].sum(1), x @ b, atol=1e-10)

    def test_partition_and_missing_mode(self):
        from research.armillary import solaria, equator
        from types import SimpleNamespace

        meta = [dict(index=j, seconds=v) for j, v in enumerate([3, 2, 8, 3])]
        self.assertEqual(solaria.partition(meta, 2), [[2, 0], [3, 1]])
        with self.assertRaises(ValueError):
            solaria.partition(meta, 0)
        s = SimpleNamespace(check=np.array([0, 1]), grid=np.array([[0, -1], [1, 2]]))
        v, q = equator.hits(s, np.array([1.1, 1.0, 0.4]), np.array([1, 0, 1]))
        np.testing.assert_array_equal(v, [[1, 0], [0, 1]])
        np.testing.assert_array_equal(q, [[0, 0], [0, 1]])
        with self.assertRaises(ValueError):
            equator.hits(s, np.array([np.nan, 1.0, 0.4]), np.array([1, 0, 1]))


@unittest.skipUnless(
    find_spec("research.armillary._libration")
    and find_spec("research.armillary._sundog"),
    "Compile the optional motion and ring measurements",
)
class PleiadesTest(unittest.TestCase):
    def test_set_gradient_and_padding(self):
        from research.armillary.pleiades import Conditional, targets

        legal = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], bool)
        y = np.array([[1, 1, 0, -1], [0, 1, -1, -1], [0, 0, 0, 1]])
        d = np.array(
            [[1.0, 0.5, 3.0, np.nan], [1.0, 1.5, np.nan, np.nan], [4.0, 3.0, 2.5, 0.9]]
        )
        r, c = np.nonzero(legal)
        rng = np.random.default_rng(7)
        x = rng.normal(size=(len(r), 5))
        beta = rng.normal(size=5)
        for goal in ("set", "uniform", "tight", "soft"):
            keep, q = targets(d, y, legal, goal)
            self.assertTrue(keep.all())
            self.assertTrue((np.isneginf(q[~legal])).all())
            self.assertTrue(np.isneginf(q[1, 0]))
            objective = Conditional(
                x, r, c, legal, q, np.full(3, 1 / 3), np.full(5, 0.08), goal == "set"
            )
            _, grad = objective(beta)
            eps = 1e-5
            fd = [
                (objective(beta + v)[0] - objective(beta - v)[0]) / (2 * eps)
                for v in np.eye(5) * eps
            ]
            np.testing.assert_allclose(grad, fd, atol=1e-9)
            if goal == "set":
                self.assertAlmostEqual(objective(np.zeros(5))[0], np.log(12) / 3)
            else:
                np.testing.assert_allclose(np.exp(q).sum(1), 1.0)
        with self.assertRaises(ValueError):
            targets(d, y, np.ones_like(legal), "set")

    def test_set_credit_and_shift(self):
        from research.armillary.pleiades import targets, solve

        legal = np.ones((4, 3), bool)
        d = np.array(
            [[0.8, 1.0, 3.0], [3.0, 1.0, 3.0], [0.5, 1.0, 1.0], [5.0, 6.0, 8.0]]
        )
        y = (d <= 2).astype(int)
        keep, q = targets(d, y, legal, "set")
        np.testing.assert_array_equal(keep, [1, 1, 0, 0])
        x = np.array(
            [
                [[0.0, 0.0], [1.0, 1.0], [1.0, -1.0]],
                [[0.0, 0.0], [1.0, 2.0], [1.0, -1.0]],
            ]
        )
        beta, *_ = solve(x, legal[keep], q, np.ones(2), True)
        self.assertTrue(np.isfinite(beta).all())
        self.assertGreater(beta[1], 0)
        self.assertTrue(((x @ beta).argmax(1) == 1).all())


@unittest.skipUnless(
    find_spec("research.armillary._libration")
    and find_spec("research.armillary._sundog"),
    "Compile the motion and ring measurements",
)
class NocturnalTest(unittest.TestCase):
    def test_hold_and_time_pairs(self):
        from research.armillary import horologe, nocturnal

        self.assertEqual(horologe.decide(np.array([0.0, 1.25]), 0, 1.25), 0)
        self.assertEqual(horologe.decide(np.array([0.0, 1.26]), 0, 1.25), 1)
        with self.assertRaises(ValueError):
            horologe.decide(np.array([0.0, np.nan]), 0, 1.25)
        rows = [
            dict(index=i, profile=m, seconds=(k + 1) * i)
            for i in [1, 2]
            for k, m in enumerate(nocturnal.NAMES)
        ]
        sample = {"sample": [1, 2], "single": [2]}
        r = nocturnal.summarize(rows, sample)
        for k, m in enumerate(nocturnal.NAMES):
            self.assertAlmostEqual(r["sample"]["stats"][m]["ratio"], k + 1)
            self.assertAlmostEqual(r["single"]["stats"][m]["mean"], (k + 1) * 2)
        with self.assertRaises(ValueError):
            nocturnal.summarize(rows[:-1], sample)


@unittest.skipUnless(
    find_spec("research.armillary._libration")
    and find_spec("research.armillary._sundog"),
    "Compile the motion and ring measurements",
)
class CassiniTest(unittest.TestCase):
    def test_equal_mass_and_common_support(self):
        from research.armillary import cassini
        from docking.rapids.ford import Modes
        from types import SimpleNamespace

        rng = np.random.default_rng(31)
        x = rng.normal(size=(124, 4, 3))
        s = SimpleNamespace(symmetry=np.arange(4)[None, :])
        z = rng.normal(size=len(x))
        base = Modes.select(s, x, z)
        p = cassini.distribution(z, z.std())
        recovered = cassini.weighted(x, p, s.symmetry)
        np.testing.assert_array_equal(recovered.indices, base.indices)
        np.testing.assert_allclose(recovered.preference, base.preference, atol=1e-13)
        np.testing.assert_allclose(
            cassini.match(s, base.points, recovered),
            np.log(base.expected(1.05, 2.5)),
            atol=1.0e-12,
        )
        q = cassini.distribution(-z, z.std())
        mixed = cassini.two(p, q)
        np.testing.assert_allclose(mixed.reshape(2, -1).sum(1), 0.5, atol=1e-12)
        combined = cassini.weighted(np.concatenate([x, x]), mixed, s.symmetry)
        single = cassini.weighted(x, (p + q) / 2, s.symmetry)
        np.testing.assert_allclose(
            cassini.match(s, x, combined), cassini.match(s, x, single), atol=1e-12
        )
        self.assertEqual(max(cassini.counts().values()), 3883)
        with self.assertRaises(ValueError):
            cassini.distribution(z[:10], 1.0)

    def test_count_changes_and_ambiguous_lists(self):
        from research.armillary import lunation

        g = np.array([0, 0, 1, 2])
        d = np.array(
            [
                [0.4, 1.7, 2.0, 4.0, 5.0, 6.0],
                [4.5, 1.0, 4.0, 4.0, 4.0, 4.0],
                [2.5, 3.0, 3.0, 3.0, 3.0, 1.6],
                [2.1, 2.2, 3.0, 4.0, 5.0, 6.0],
            ]
        )
        y = d <= 2.0
        y[0, 2] = False
        q = lunation.summarize(g, d, y, np.array([1, 0, 0, 0]))
        self.assertEqual(q["multiple_valid_first_five"]["count"], 1)
        self.assertEqual(q["one_valid_first_five"]["count"], 1)
        self.assertEqual(q["none_valid"]["count"], 1)
        self.assertEqual(q["valid_only_later"]["count"], 1)
        self.assertEqual(q["alternative_distance_over_4"]["count"], 1)
        self.assertEqual(q["near_2_to_2_5"]["count"], 2)
        self.assertAlmostEqual(q["hit"]["rate"], 1 / 6)


@unittest.skipUnless(
    find_spec("research.armillary._libration")
    and find_spec("research.armillary._sundog"),
    "Compile the orientation measurements",
)
class TellurionTest(unittest.TestCase):
    def test_raw_input_has_the_same_effect(self):
        from research.armillary import tellurion as t

        rng = np.random.default_rng(91)
        x = rng.normal(size=(12, 9))
        cols = np.array([0, 2, 3, 8])
        for n in (0, 3, 11):
            z = rng.normal(size=(12, n))
            if n:
                z[:7, -1] = 8.0
            mu, sd = t.calibrate(z[:7])
            w = rng.normal(size=1 + 9 + len(cols) * n)
            beta = t.collapse(w, mu, sd, cols, 9)
            self.assertEqual(beta[0], w[0])
            before = t.project(x, (z - mu) / sd, cols) @ w[1:]
            after = t.project(x, z, cols) @ beta[1:]
            np.testing.assert_allclose(before, after, atol=1.0e-9)
        self.assertLessEqual(
            999 + 1944 + t.WIDTH + 1 + len(t.INTERACT) * len(t.BLOCKS["all"]), 4096
        )

    def test_query_properties_do_not_see_a_proposed_pose(self):
        from research.armillary import tellurion as t
        from research.armillary import mariner

        u = np.ones((2, len(mariner.NAMES)))
        u[1, mariner.NAMES.index("atoms")] = 10
        context = t.characterize(u)
        self.assertEqual(context.shape, (2, 12))
        self.assertAlmostEqual(context[1, 4], 0.1)
        self.assertEqual(u[1, mariner.NAMES.index("neutral_polar")], 1.0)
        rng = np.random.default_rng(11)
        x = rng.normal(size=(7, 48, 27))
        np.testing.assert_allclose(
            t.intrinsic(x[:, ::-1]), t.intrinsic(x), atol=1.0e-12
        )


@unittest.skipUnless(
    find_spec("research.armillary._libration")
    and find_spec("research.armillary._sundog"),
    "Compile the orientation measurements",
)
class LatitudeTest(unittest.TestCase):
    def test_input_normalization_can_be_absorbed(self):
        from research.armillary import latitude as lat

        rng = np.random.default_rng(664)
        x = rng.normal(size=(30, lat.CORE))
        z = rng.normal(size=lat.N)
        mu = rng.normal(size=lat.N)
        sd = rng.uniform(0.4, 1.4, size=lat.N)
        m = lat.conditioning(mu, sd)
        np.testing.assert_allclose(
            lat.stretch(x, z) @ m, lat.stretch(x, (z - mu) / sd), atol=1.0e-12
        )
        spread = lat.dispersion(x)
        np.testing.assert_allclose(spread, lat.dispersion(x + 15.0), atol=1.0e-12)
        for name in ("query", "pocket", "both", "dispersion"):
            ix = lat.active(name)
            q = rng.normal(size=len(ix))
            w = (m[:, ix] @ q)[ix]
            zscore = lat.stretch(x, (z - mu) / sd)[:, ix] @ q
            self.assertLessEqual(len(w) + 390 + 1944 + 330, 4096)
            np.testing.assert_allclose(
                x @ lat.effective(z, spread, name, w), zscore, atol=1e-10
            )

    def test_constant_context_is_neutral(self):
        from research.armillary import latitude as lat

        x = np.zeros((4, lat.CORE))
        z = np.zeros(lat.N)
        d = lat.dispersion(x)
        self.assertTrue(np.isfinite(d).all())
        for name in ("query", "pocket", "both"):
            w = np.ones(len(lat.active(name)))
            np.testing.assert_array_equal(lat.effective(z, d, name, w), w[: lat.CORE])


@unittest.skipUnless(
    find_spec("research.armillary._libration"), "Compile the optional contact potential"
)
class AlmagestTest(unittest.TestCase):
    def test_margin_switch_and_agreement(self):
        from research.armillary.almagest import combine

        z = np.array(
            [
                [[0.0, 1.0, -np.inf], [0.0, 2.0, 1.5]],
                [[0.0, 4.0, -np.inf], [0.0, 1.0, 4.0]],
                [[0.0, 1.0, -np.inf], [0.0, 2.0, 1.5]],
            ]
        )
        base = np.array([0, 0])

        def table(scores):
            return {
                k: r.tolist()
                for k, r, _ in combine(scores, base, np.array([1.0, 2.0, 1.0]))
            }

        result = table(z)
        self.assertEqual(result["unanimous"], [0, 0])
        self.assertEqual(result["majority"], [0, 1])
        self.assertEqual(result["switch"], [1, 2])
        self.assertEqual(table(z + np.arange(6).reshape(3, 2, 1)), result)
        self.assertTrue(all(row[0] != 2 for row in result.values()))

    def test_reject_divergent_or_illegal_lists(self):
        from research.armillary.almagest import combine

        z = np.array([[[0.0, 1.0]], [[0.0, -np.inf]]])
        with self.assertRaises(ValueError):
            list(combine(z, np.array([0]), np.ones(2)))
        z[:, 0, 1] = -np.inf
        with self.assertRaises(ValueError):
            list(combine(z, np.array([1]), np.ones(2)))


@unittest.skipUnless(
    find_spec("research.armillary._libration"), "Compile the optional contact potential"
)
class AphelionTest(unittest.TestCase):
    def test_symmetry_and_motion_invariance(self):
        from research.armillary.aphelion import weights

        rng = np.random.default_rng(34)
        x = rng.normal(size=(6, 3))
        order = np.arange(6)
        order[[2, 5]] = order[[5, 2]]
        a = np.stack((x, x[order]))
        p = np.array([0.1, 0.9])
        for _, v in weights(a, [order], 0, p):
            np.testing.assert_array_equal(v, np.zeros(18))
        a[1] += np.array([1.4, 0.0, 0.0])
        rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        before = dict(weights(a, [order], 0, p))
        after = dict(weights(a @ rot + 7, [order], 0, p))
        for name, u in before.items():
            np.testing.assert_allclose(
                u.reshape(-1, 3) @ rot, after[name].reshape(-1, 3), atol=1e-12
            )
        with self.assertRaises(ValueError):
            list(weights(a, [order], 0, np.zeros(2)))

    def test_internal_motion_has_no_rigid_component(self):
        from research.armillary.aphelion import project

        rng = np.random.default_rng(71)
        j = rng.normal(size=(30, 11))
        r = rng.normal(size=30)
        whole, rigid, torsion = project(j, r)
        np.testing.assert_array_equal(rigid[6:], 0)
        self.assertGreater(np.linalg.norm(torsion), 1e-5)
        np.testing.assert_allclose(j[:, :6].T @ (j @ torsion), 0, atol=1e-10)
        j[:, 4] = 0
        self.assertTrue(np.isfinite(project(j, r)).all())
        np.testing.assert_array_equal(project(j[:, :6], r)[2], 0)

    def test_require_improvement_on_exact_start(self):
        from research.armillary.conjunction import select

        a, b = "base", "other"

        def hits(n, g):
            return {"cross": dict(hits=n, group=g, within_1=2)}

        stats = {
            a: hits(10, 0.5),
            b: hits(11, 0.7),
            "base.up": hits(11, 0.6),
            "other.down": hits(12, 0.65),
        }
        self.assertEqual(select(stats, [a, b]), ["base.up"])
        with self.assertRaises(ValueError):
            select(stats, [a])


@unittest.skipUnless(
    find_spec("research.armillary._libration"), "Compile the optional contact potential"
)
class DeferentTest(unittest.TestCase):
    def test_quadratic_matches_displacement_in_atom_space(self):
        from research.armillary.deferent import geometry, log_kernel
        from docking.rapids.sluice import metric

        rng = np.random.default_rng(241)
        xyz = rng.normal(size=(5, 7, 3))
        x = xyz[1]
        target = rng.normal(size=x.shape)
        j = rng.normal(size=(x.size, 8))
        g, b, s, d = geometry(j, x, target, xyz, [])
        w = rng.dirichlet(np.ones(len(xyz)))
        delta = np.linalg.solve(
            metric(j), j.T @ ((xyz - x).reshape(len(xyz), -1).T @ w)
        )
        err = np.linalg.norm((x - target).ravel() + j @ delta) ** 2 / len(x)
        self.assertAlmostEqual(s - 2 * b @ w + w @ g @ w, err, places=11)
        for kernel in ("near", "shell"):
            q = log_kernel(d[None, :], np.array([1]), kernel)
            self.assertEqual(q[0, 1], 0)
            self.assertLessEqual(float(q.max()), 0)
            with self.assertRaises(ValueError):
                log_kernel(d[None, :], np.array([2]), kernel)


@unittest.skipUnless(
    find_spec("research.armillary._libration"), "Compile the optional contact potential"
)
class CopernicusTest(unittest.TestCase):
    def test_risk_derivatives_match_finite_difference(self):
        from research.armillary.copernicus import TangentRisk
        from research.armillary.pleiades import Conditional

        rng = np.random.default_rng(7)
        legal = np.array([[True, True, False], [True, True, True]])
        idx, pos = np.nonzero(legal)
        x = rng.normal(size=(5, 7))
        beta = rng.normal(size=7)
        q = np.log(np.where(legal, 1 / legal.sum(1, keepdims=True), 1))
        q[~legal] = -np.inf
        a = Conditional(x, idx, pos, legal, q, np.array([0.3, 0.7]), np.zeros(7), False)
        starts = np.array([0, 1, 1])
        proj = rng.normal(size=(3, 3, 6)) / 2.0
        target = rng.normal(size=(3, 6)) / 2.0
        gram = proj @ proj.transpose(0, 2, 1)
        dot = np.einsum("ijk,ik->ij", proj, target)
        d2 = (target**2).sum(1)
        for objective, mixture in (("capture", 0.5), ("square", 0.0)):
            law = TangentRisk(
                x,
                idx,
                pos,
                legal.shape,
                starts,
                -rng.random((3, 3)),
                gram,
                dot,
                d2,
                np.array([0.4, 0.25, 0.35]),
                objective,
                a,
                mixture,
                np.full(7, 0.04),
            )
            f, g = law(beta)
            self.assertTrue(np.isfinite(f))
            numeric = [
                (law(beta + h)[0] - law(beta - h)[0]) / (2.0e-6)
                for h in np.eye(7) * 1.0e-6
            ]
            np.testing.assert_allclose(g, numeric, rtol=1.0e-6, atol=1.0e-8)


@unittest.skipUnless(
    find_spec("research.armillary._libration"), "Compile the optional contact potential"
)
class GalileoTest(unittest.TestCase):
    def test_same_anchor_and_motion(self):
        from types import SimpleNamespace
        from research.armillary import aphelion, galileo

        rng = np.random.default_rng(6)
        z = rng.normal(size=(5, 6, 3))
        p = np.array([0.3, 0.1, 0.2, 0.25, 0.15])
        spec = SimpleNamespace(hinges=[], symmetry=[])
        v, k, j = galileo.group(spec, z, 2)
        for name, r in aphelion.weights(z, [], 2, p):
            w = k[name] * p
            np.testing.assert_allclose(
                v @ (w / w.sum()), aphelion.project(j, r)[0], atol=1e-12
            )

    def test_exact_replacement_gate(self):
        from research.armillary.galileo import new_pick

        z = np.array(
            [
                [0.0, 1.0, 0.0, 0.0, 0.0, 3.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        old = np.zeros(3, int)
        second = np.array([1, 2, 1])
        np.testing.assert_array_equal(new_pick("smooth", z, old, second), [5, 1, 0])
        np.testing.assert_array_equal(new_pick("agree", z, old, second), [1, 0, 0])


@unittest.skipUnless(
    find_spec("research.armillary._libration"), "Compile the optional contact potential"
)
class HalleyTest(unittest.TestCase):
    def test_derivative_and_acceptance(self):
        from research.armillary.halley import coverage, improve
        from types import SimpleNamespace
        from unittest.mock import patch

        rng = np.random.default_rng(783)
        d = rng.uniform(0.2, 10.0, 7)
        p = rng.dirichlet(np.ones(7))
        x = rng.normal(size=(10, 3))
        y = x + np.array([1.8, 0.1, 0])
        xyz = np.stack((x, y))
        s = SimpleNamespace(symmetry=[], hinges=[])
        for fine in [False, True]:
            _, w = coverage(d, p, fine)
            v = [
                (coverage(d - h, p, fine)[0] - coverage(d + h, p, fine)[0]) / (2.0e-6)
                for h in 1.0e-6 * np.eye(len(p))
            ]
            np.testing.assert_allclose(v, w, atol=1.0e-8)
            with patch("research.armillary.halley.step", return_value=x + 5):
                self.assertIs(improve(s, None, xyz, np.array([0.2, 0.8]), x, fine), x)
            with patch("research.armillary.halley.step", return_value=y):
                self.assertIs(improve(s, None, xyz, np.array([0.2, 0.8]), x, fine), y)
        with self.assertRaises(ValueError):
            coverage(d, p * 0.5, False)


@unittest.skipUnless(
    find_spec("research.armillary._libration"), "Compile the optional contact potential"
)
class RheaTest(unittest.TestCase):
    def test_sparse_companion_accounting(self):
        from research.armillary import enceladus, rhea

        rng = np.random.default_rng(995)
        x = rng.normal(size=(24, 9, 358))
        x[:, 0] = 0
        prior = rng.normal(size=330)
        teacher = np.r_[prior, np.zeros(28)] * 1.8
        teacher[-1] = 7.0
        reg = enceladus.compress(x, np.ones((24, 9), bool), prior, teacher)
        v = enceladus.expand("residual", reg, prior)
        self.assertLess(np.linalg.norm(v - teacher), 0.001)
        self.assertEqual(2 * len(reg["columns"]) + 1, enceladus.BUDGET["residual"])
        self.assertEqual(max(enceladus.BUDGET.values()) + rhea.COMMON + 330, 4096)
        with self.assertRaises(ValueError):
            enceladus.expand("residual", dict(reg, columns=[0] * 105), prior)

    def test_opposing_choices_keep_the_anchor(self):
        from research.armillary import enceladus, rhea

        x = np.zeros((8, 358))
        x[2, 3] = 2.0
        x[1, 12] = 3.0
        x[7, 12] = 5.0
        prior = np.eye(330)[3]
        teacher = np.eye(358)[12]
        m = (prior, teacher, dict.fromkeys(enceladus.BUDGET, teacher))
        items = {k: (i, len(p), w) for k, i, p, w in rhea.choices(x, 0, m)}
        self.assertEqual(items["smooth5"], (1, 5, 3911))
        self.assertEqual(items["smooth9"], (7, 8, 3911))
        self.assertEqual(items["balance"], (2, 5, 3883))
        self.assertEqual(items["agree.planes"], (0, 5, 4096))


class PairedSearchTest(unittest.TestCase):
    def test_union_reproduces_two_full_lists_with_ties(self):
        from research.armillary import castor

        rng = np.random.default_rng(27)
        parts = []
        indices = []
        for i in range(3):
            scores = rng.integers(0, 25, (2, 120)).astype(float)
            xyz = rng.normal(size=(120, 5, 3))
            x = rng.normal(size=(120, 693)).astype("f")
            block = castor.sparse(xyz, x, np.full(6, 20), scores, castor.lists(scores))
            parts.append(scores)
            ids = block["ids"]
            indices.append(ids + 120 * i)
            np.testing.assert_array_equal(block["xyz"], xyz[ids])
            np.testing.assert_array_equal(block["x"].T, x[ids])
        full = np.concatenate(parts, axis=1)
        keep = np.concatenate(indices)
        np.testing.assert_array_equal(
            keep[castor.lists(full[:, keep])], castor.lists(full)
        )
        with self.assertRaises(ValueError):
            castor.sparse(xyz, x, np.full(6, 20), scores, castor.lists(scores) + 1)

    def test_shape_choice_and_repeat_share_only_seeds(self):
        from types import SimpleNamespace
        from research.armillary import pollux
        from docking.keystone import truss

        s = SimpleNamespace(edges=[[], [], []], symmetry=[np.arange(3)], hinges=[])
        start = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
        original = {k: start for k, _ in truss.CONFIG.values()}
        same, n = pollux.choose(s, original, [])
        self.assertEqual(n, 0)
        for key, (shape, setup) in pollux.REPEAT.items():
            np.testing.assert_array_equal(same[key], original[shape])
            self.assertEqual(setup, pollux.EXTRA[key][1])
            self.assertNotEqual(setup["seed"], truss.CONFIG[key][1]["seed"])
            self.assertEqual({**setup, "seed": 0}, {**truss.CONFIG[key][1], "seed": 0})
        xyz, count = pollux.choose(
            s, original, [(1, 0, start), (1.5, 0, 2 * start), (7, 0, 5 * start)]
        )
        self.assertEqual(count, 2)
        np.testing.assert_allclose(xyz["reach"], 2 * (start - start.mean(0)))
        self.assertLess(max(abs(v).max() for v in xyz.values()), 2)


class GeminiTest(unittest.TestCase):
    def test_pooled_vote_has_unit_mass_and_needs_confirmation(self):
        from research.armillary import gemini

        d = np.array([[0, 16, 18], [16, 0, 0.5], [18, 0.5, 0]])
        blocks = [np.ones(1)] * 3
        win, all_, guard, p = gemini.combine(d, [0, 0, 0], blocks)
        self.assertEqual(win, guard)
        self.assertEqual(win, all_)
        self.assertIn(win, (1, 2))
        np.testing.assert_allclose(p, np.ones(3) / 3)
        win, _, guard, p = gemini.combine(d, [0, 0], [np.array([0.5, 0.5]), np.ones(1)])
        self.assertEqual(win, 1)
        self.assertEqual(guard, 0)
        np.testing.assert_allclose(p, [0.375, 0.125, 0.5])
        self.assertEqual(len(gemini.counts()), 121)
        self.assertLessEqual(max(gemini.counts().values()), 4096)
        with self.assertRaises(ValueError):
            gemini.combine(d, [0, 0], [np.ones(1), np.ones(1)])

    def test_sparse_merge_preserves_roles_normalization_and_ties(self):
        from research.armillary import castor, saros

        blocks = []
        rng = np.random.default_rng(54)
        for _ in range(3):
            blocks.append(
                castor.sparse(
                    rng.normal(size=(192, 7, 3)),
                    rng.normal(size=(192, 693)).astype("f"),
                    np.full(6, 32),
                    rng.integers(-30, 30, (2, 192)),
                )
            )
        _, x, streams, z, take, scale = saros.recover(blocks)
        self.assertEqual(len(x), len(streams))
        np.testing.assert_array_equal(
            streams, np.concatenate([b["ids"] // 32 for b in blocks])
        )
        full = np.concatenate([b["scores"] for b in blocks], axis=1)
        np.testing.assert_allclose(scale, full.std(axis=1))
        self.assertFalse(np.allclose(scale, z.std(axis=1)))
        np.testing.assert_array_equal(
            np.take_along_axis(z, take, axis=1),
            np.take_along_axis(full, castor.lists(full), axis=1),
        )

    def test_numerical_minima_also_advance_nonleaders(self):
        from research.armillary import umbriel

        def stat(n, g, j=995):
            return dict(
                cross=dict(hits=n, group=g, within_1=j), redock=dict(group=0.71)
            )

        rows = {
            "truss": stat(2000, 0.61),
            "a": stat(2180, 0.64),
            "a.g": stat(2260, 0.69),
            "a.n": stat(2299, 0.672),
            "a.possible": stat(2250, 0.68),
            "a.low": stat(2250, 0.68, 971),
        }
        self.assertEqual(umbriel.select(rows, ["a"]), ["a.g", "a.n", "a.possible"])


class EligibilityOrderTest(unittest.TestCase):
    def test_avoid_rounding_group_averages(self):
        from fractions import Fraction
        from research.armillary import pennant

        self.assertEqual(
            pennant.order([[1, 0, 0], [1, 1, 0]], [[1, 2], [10, 4]]), Fraction(11, 20)
        )
        with self.assertRaises(ValueError):
            pennant.order([[1, 0, 0]], [[1, 2], [10, 4]])

    def test_only_complete_release_rows_compete(self):
        from unittest.mock import patch
        from research.armillary import pennant

        rows = []
        counts = []
        for name, eligible, hits, total, strict, w in (
            ("not_eligible", False, 2, 9, 4, 1),
            ("many", True, 1, 9, 4, 8),
            ("less_even", True, 1, 8, 4, 8),
            ("expensive", True, 2, 5, 3, 9),
            ("fewer", True, 2, 5, 2, 1),
            ("small", True, 2, 5, 3, 8),
            ("alternate", True, 2, 5, 3, 8),
        ):
            rows.append(
                dict(
                    gate=eligible,
                    kind="prediction",
                    method=name,
                    study="a",
                    cross_valid=total,
                    cross_within_1=strict,
                    coefficients=w,
                )
            )
            counts.append(dict(paired={"cross": [[hits, 0, 0], [total - hits, 1, 0]]}))
        with patch.object(pennant.ledger, "recap", return_value=iter(rows)):
            result, n = pennant.candidates(
                {"rows": counts, "groups": {"cross": [[2, 1], [10, 2]]}}
            )
        self.assertEqual(n, 7)
        self.assertEqual(
            [a["method"] for a in result],
            ["many", "alternate", "small", "expensive", "fewer", "less_even"],
        )


class TwilightTest(unittest.TestCase):
    def test_fingerprint_overlap_ignores_count_and_empty_matches(self):
        from research.armillary import twilight

        a = twilight.overlap([np.array([1, 1, 3]), np.array([3, 7]), np.array([], int)])
        np.testing.assert_allclose(
            a, [[1.0, 1 / 3, 0.0], [1 / 3, 1.0, 0.0], [0.0, 0.0, 0.0]]
        )

    def test_no_responses_from_omitted_records(self):
        from research.armillary import rayleigh

        rng = np.random.default_rng(28)
        z = rng.normal(size=(4, 18, 358))
        good = np.zeros((4, 18), bool)
        good[:, [0, 1, 2, 9, 10]] = True
        rel = rng.uniform(size=(4, 3, 18, 18))
        x = z.copy()
        x[~good] += 100.0
        for tag in rayleigh.KINDS:
            for n in rayleigh.LIMITS:
                d, ok = rayleigh.features(z, good, rel, tag, n)
                check, mask = rayleigh.features(x, good, rel, tag, n)
                self.assertTrue(np.all(d[:, 0] == 0.0))
                self.assertLessEqual(d.shape[-1] + rayleigh.BASE, 4096)
                np.testing.assert_array_equal(ok, mask)
                np.testing.assert_allclose(d[ok], check[ok])
        a, _ = rayleigh.features(z, good, rel, "first", 5)
        np.testing.assert_array_equal(a, z[:, :5] - z[:, :1])

    def test_smooth_targets_preserve_duplicate_mass(self):
        from research.armillary import rayleigh

        d = np.array(
            [[1.0, 1.0, 1.0, -1.0], [1.0, -1.0, -1.0, -1.0], [5.0, 4.0, 8.0, -1.0]]
        )
        ok = d >= 0
        pair = np.full((3, 4, 4), 160.0)
        pair[:, np.arange(4), np.arange(4)] = 0.0
        pair[0, 0, 1] = pair[0, 1, 0] = 0.0
        selected, y = rayleigh.targets(d, ok, pair, "balanced")
        np.testing.assert_array_equal(selected, [True, False, False])
        np.testing.assert_allclose(np.exp(y[0]), [0.25, 0.25, 0.5, 0.0])
        with self.assertRaises(ValueError):
            rayleigh.targets(d, np.ones_like(ok), pair, "balanced")

    def test_scores_finite_for_mixed_orientation_counts(self):
        from research.armillary import rayleigh

        rng = np.random.default_rng(468)
        z = rng.normal(size=(50, 18, 358))
        mask = rng.random((50, 18)) > 0.40
        mask[:, [0, 9]] = True
        dist = rng.random((50, 18)) * 3
        dist[~mask] = -1.0
        state = rayleigh.Pairs(
            z,
            mask,
            rng.random((50, 3, 18, 18)),
            dist,
            np.ones(50),
            [],
            [],
            list(range(50)),
        )
        for name, n, goal in (("first", 5, "soft"), ("relative", 9, "balanced")):
            rows = np.arange(45)
            result = rayleigh.fit(state, rows, name, n, goal)
            ix = np.arange(45, 50)
            logits = rayleigh.predict(state, ix, result, name, n)
            np.testing.assert_array_equal(
                np.isfinite(logits), mask[ix][:, rayleigh.slots(name, n)]
            )
            np.testing.assert_array_equal(logits[:, 0], np.zeros(5))


class BluehourTest(unittest.TestCase):
    def test_budgets_and_point_mass(self):
        from research.armillary import bluehour, rayleigh

        x = np.zeros((1, 18, 358))
        ok = np.ones((1, 18), bool)
        pair = np.zeros((1, 3, 18, 18))
        model = {}
        for name, n, goal in rayleigh.trials():
            z, _ = rayleigh.features(x, ok, pair, name, n)
            model[f"{name}.{n}.{goal}"] = dict(count=rayleigh.BASE + z.shape[-1])
        sizes = bluehour.counts(model)
        self.assertEqual(len(sizes), 112)
        self.assertEqual(max(sizes.values()), 4096)
        self.assertEqual(sizes["first.first.9.soft.hold"], 3301)
        np.testing.assert_allclose(
            bluehour.mixture(np.zeros((1, 1)), 0, np.zeros(1))[3], 1.0
        )

    def test_consensus_can_select_cluster_of_alternatives(self):
        from research.armillary import bluehour

        d = np.array([[0.0, 25.0, 25.0], [25.0, 0.0, 0.4], [25.0, 0.4, 0.0]])
        best, keep, center, p = bluehour.mixture(d, 0, np.array([0.0, -0.2, -0.3]))
        self.assertEqual(best, 0)
        self.assertEqual(keep, 0)
        self.assertEqual(center, 1)
        self.assertAlmostEqual(p.sum(), 1.0)


class AnonymousResultsTest(unittest.TestCase):
    def test_disagreements_are_joint_successes_in_the_ledger(self):
        import gzip
        import json

        folder = (
            Path(__file__).resolve().parents[1] / "research" / "armillary" / "evidence"
        )
        data = json.loads((folder / "dissent.json").read_text())
        with gzip.open(folder / "groups.json.gz", "rt") as stream:
            report = json.load(stream)
        self.assertTrue(data["diagnostic"])
        index = {
            (r["study"], r["method"]): r["paired"]
            for r in report["rows"]
            if r["kind"] == "prediction"
        }
        for key in ("cross", "redock"):
            v = np.array(data[key]["by_group"])
            size = np.array(report["groups"][key])[:, 0]
            np.testing.assert_array_equal(v.sum(1), size)
            np.testing.assert_array_equal(v.sum(0), data[key]["totals"])
            self.assertTrue(np.all(v >= 0))
            for j, label in enumerate(("first", "second"), 1):
                family, tag = data[label]
                hit = np.array(index["hairspring-" + family, tag][key])[:, 0]
                np.testing.assert_array_equal(hit, v[:, j] + v[:, 3])
            self.assertEqual(data[key]["any_count"], int(v[:, 1:].sum()))
            self.assertAlmostEqual(
                data[key]["any_mean"], np.mean(v[:, 1:].sum(1) / size)
            )
        self.assertEqual(data["cross"]["totals"], [1135, 182, 180, 2024])


class MoonbowTest(unittest.TestCase):
    def test_fixed_counts_and_fallback(self):
        from research.armillary import moonbow, moonpool

        self.assertEqual(len(moonbow.counts()), 73)
        self.assertEqual(max(moonbow.counts().values()), 4096)
        self.assertEqual(moonpool.groups(True), ("o", "r", "or"))
        self.assertEqual(len(moonpool.groups(False)), 7)
        for shared in (True, False):
            for _, name, rule, _ in moonbow.recipe():
                key = moonpool.unique(name, shared)
                composition = moonbow.composition(key, rule)
                self.assertAlmostEqual(sum(w for _, w in composition), 1)
                self.assertEqual(len({k for k, _ in composition}), len(composition))
                self.assertTrue(
                    all(w > 0 and k in moonpool.groups(shared) for k, w in composition)
                )
        self.assertEqual(
            dict(moonbow.composition("orc", "combine")),
            {"orc": 0.5, "or": 1 / 6, "oc": 1 / 6, "rc": 1 / 6},
        )
        with self.assertRaises(ValueError):
            moonpool.unique("oX", False)

    def test_robust_mass_favors_two_independent_blocks(self):
        from research.armillary import moonbow

        # Three different spatial clusters. The leading cluster has support in
        # one subset only. The second has modest support in both subsets.
        x = np.array([0.0, 20.0, 20.0, 40.0])
        d2 = (x[:, None] - x) ** 2
        p = [np.array([0.8, 0.2]), np.array([0.44, 0.56])]
        (a, b), mass = moonbow.merge(d2, p, [0.5, 0.5])
        self.assertEqual(a, 0)
        self.assertIn(b, (1, 2))
        np.testing.assert_allclose(mass, [0.4, 0.1, 0.22, 0.28])
        for v in ([0.5, -0.5], [0.5, 0.4], [0.5], [np.nan, 0.5]):
            with self.assertRaises(ValueError):
                moonbow.merge(d2, p, v)
        with self.assertRaises(ValueError):
            moonbow.merge(d2[:-1], p, [0.5, 0.5])

    def test_joint_masks_short_lists_and_normalizes(self):
        from research.armillary import moonbow

        rng = np.random.default_rng(94)
        for a, b in ((1, 1), (3, 2), (1, 9), (5, 7), (9, 9)):
            xyz = rng.normal(size=(a + b, 4, 3))
            degree = (xyz[:, None] - xyz[None, :]) ** 2
            pair = np.zeros((3, a + b, a + b), "f")
            pair[0] = degree.sum(3).mean(2)
            table = rng.normal(size=(a + b, 358))
            w = np.zeros(415)
            _, j, p = moonbow.learned(xyz, table, (a, 0, 0), pair, w)
            self.assertIn(j, range(a + b))
            np.testing.assert_allclose(p, np.full(a + b, 1 / (a + b)))
            w[358] = np.log(2)
            _, _, p = moonbow.learned(xyz, table, (a, 0, 0), pair, w)
            np.testing.assert_allclose(
                p, np.r_[np.ones(a), np.full(b, 2)] / (a + 2 * b)
            )


class ArmillaryAtlasTest(unittest.TestCase):
    def test_presentation_excludes_retroactive_choices_and_keeps_group_hits(self):
        from research.armillary import atlas

        store = {
            "groups": {t: [[4, 1], [2, 2]] for t in atlas.TASKS},
            "rows": [{"paired": {t: [[3, 2, 1], [1, 1, 0]] for t in atlas.TASKS}}, {}],
        }
        row = dict(
            study="bounds",
            method="truss",
            kind="prediction",
            gate=False,
            coefficients=999,
        )
        for task in atlas.TASKS:
            for field in atlas.FIELDS:
                row[task + "_" + field] = 4 if field == "valid" else 0
        trial = [row, dict(row, kind="coverage", method="perfect")]
        data = atlas.collect(store, trial)
        self.assertEqual(len(data["rows"]), 1)
        self.assertEqual(data["rows"][0]["cross"]["hits"], [3, 1])
        row["redock_valid"] = 3
        with self.assertRaises(ValueError):
            atlas.collect(store, trial)

    def test_embedded_text_cannot_close_the_data_block(self):
        from research.armillary import atlas
        import json

        payload = {"name": "</script><b>mismatched</b>"}
        html = atlas.render(payload)
        self.assertNotIn(payload["name"], html)
        raw = html.split('<script id="data" type="application/json">', 1)[1].split(
            "</script>", 1
        )[0]
        self.assertEqual(json.loads(raw), payload)
        self.assertNotIn("@@ROWS@@", html)


class SamplingAuditTest(unittest.TestCase):
    def test_identical_search_is_counted_once(self):
        from research.armillary.sampling import totals

        base = [dict(index=i, fold=1, poses=17) for i in range(2)]
        extra = [
            dict(
                index=i,
                fold=1,
                shapes=i,
                embedded=i,
                counts=[19, 19 + i],
                shared=1,
                repeat=2,
                embedding=2,
                additional=i,
                seconds=5 + i,
            )
            for i in range(2)
        ]
        result = totals(base, extra)
        self.assertEqual(result["placements"], 34 + 38 + 20)
        self.assertEqual(result["shared"], 19)
        self.assertEqual(result["shapes"], [1, 1, 0, 0, 0, 0, 0])
        self.assertEqual(result["seconds"]["additional"], 0.5)
        extra[0]["counts"][1] += 1
        with self.assertRaises(ValueError):
            totals(base, extra)


class SextileTest(unittest.TestCase):
    def test_repeated_query_and_mixed_streams_are_rejected(self):
        from research.armillary import sextile
        from types import SimpleNamespace

        sample = SimpleNamespace(
            case=np.array([1, 2, 1]), held=np.array([True, False, True])
        )
        for ids in ([], [0, 2], [0, 1]):
            with self.assertRaisesRegex(ValueError, "Repeated query"):
                sextile.coefficients(
                    sample, None, None, None, np.asarray(ids, int), False
                )


class CapellaTest(unittest.TestCase):
    def test_starting_shapes_use_both_sets_and_deduplicate(self):
        from research.armillary import capella, pollux
        from unittest.mock import patch

        s = object()
        start = {name: np.zeros((2, 3)) for name, _ in pollux.REPEAT.values()}
        r = {name: np.zeros((2, 3)) for name in pollux.REPEAT}
        c = {name: np.ones((2, 3)) for name in pollux.REPEAT}
        d = {name: np.full((2, 3), 2.0) for name in pollux.REPEAT}
        for (trial, n), source in [((r, 0), "r"), ((c, 4), "c"), ((d, 6), "")]:
            with (
                patch.object(
                    capella.folio, "embed", return_value=([None] * 6, "ok")
                ) as embed,
                patch.object(pollux, "choose", return_value=(trial, n)) as choose,
            ):
                result = capella.additional(s, start, c)
                embed.assert_called_once_with(s, count=24, seed=46091)
                self.assertEqual(result[-1], source)
                refs = choose.call_args.args[1]
                self.assertEqual(
                    set(refs), set(start) | {"alternative." + k for k in c}
                )
                for key in c:
                    self.assertIs(refs["alternative." + key], c[key])


class AurigaTest(unittest.TestCase):
    def test_collapse_repeated_extra_searches(self):
        from research.armillary import auriga

        self.assertEqual(auriga.unique("orcd", False, ""), "orcd")
        self.assertEqual(auriga.unique("orcd", True, "r"), "or")
        self.assertEqual(auriga.unique("od", False, "c"), "oc")
        self.assertEqual(auriga.unique("ocd", False, "r"), "orc")
        self.assertEqual(auriga.unique("ocd", True, "c"), "or")
        self.assertEqual(auriga.unique("ocd", True, ""), "ord")
        with self.assertRaises(ValueError):
            auriga.unique("cd", False, "")
        names = auriga.counts()
        self.assertEqual(len(names), 21)
        self.assertEqual(max(names.values()), 4094)
        for method, width in auriga.BUDGET.items():
            for key in ("od", "ocd", "orcd"):
                self.assertEqual(names[method + "." + key], width)


class PublicAuditTest(unittest.TestCase):
    def test_repeated_controls_cannot_change_the_paired_counts(self):
        from research.armillary import audit

        key = "hairspring-auriga", "joint"
        pair = audit.control(key)
        self.assertEqual(pair, ("hairspring-moonbow", "joint.orc"))
        self.assertIsNone(audit.control(("hairspring-auriga", "joint.orcd")))
        row = dict(coefficients=3968, paired=dict(cross=[[2, 1, 0]]))
        self.assertEqual(audit.repeated({key: row, pair: row}), 1)
        changed = dict(row, paired=dict(cross=[[2, 0, 0]]))
        with self.assertRaises(ValueError):
            audit.repeated({key: changed, pair: row})

    def test_distance_is_only_an_upper_bound(self):
        from research.armillary import audit

        counts = {"cross": [[2240, 972, 100]], "redock": [[700, 210, 2]]}
        groups = {"cross": [[3200, 1]], "redock": [[1000, 1]]}
        row = dict(coefficients=999, paired=counts)
        self.assertTrue(audit.possible(row, groups, 0.68))
        self.assertFalse(audit.possible(row, groups, 0.71))
        audit.compare(
            row, dict(coefficients=999, paired={**counts, "cross": [[2228, 970, 101]]})
        )
        # A rejected pose within 1 Å must also be rejected within 2 Å.
        for invalid in ([2240, 971, 100], [2241, 972, 100], [2235, 973, 100]):
            with self.assertRaises(ValueError):
                audit.compare(
                    row, dict(coefficients=999, paired={**counts, "cross": [invalid]})
                )
        with self.assertRaises(ValueError):
            audit.compare(row, dict(row, coefficients=1000))

    def test_ranking_recalculates_exact_group_means(self):
        from research.armillary import audit

        groups = {"cross": [[1000000, 1], [1000001, 2]]}
        data = dict(
            groups=groups,
            rows=[
                {"paired": {"cross": [[0, 0, 0], [1, 0, 1]]}},
                {"paired": {"cross": [[1, 0, 1], [0, 0, 0]]}},
                {"paired": {"cross": [[1, 1, 1], [1, 1, 1]]}},
            ],
        )
        a = dict(
            study="demo",
            method="a",
            gate=True,
            kind="prediction",
            cross_valid=1,
            cross_within_1=0,
            coefficients=1,
        )
        b = dict(a, method="b")
        c = dict(a, method="c", gate=False, kind="coverage")
        self.assertEqual(audit.rank(data, [a, b, c]), [b, a])
        with self.assertRaises(ValueError):
            audit.rank(data, [a, b, dict(c, gate=True)])


class DistinctSearchTest(unittest.TestCase):
    def test_shared_fallback_counts_once_in_each_pool(self):
        from research.armillary.odometer import distinct, totals

        first = dict(index=0, fold=2, poses=100)
        extra = dict(index=0, fold=2, shapes=4, counts=[95, 87])
        last = dict(
            index=0, fold=2, previous=4, shapes=5, embedded=7, reuse="", positions=79
        )
        a = distinct(first, extra, last)
        self.assertEqual(a["ocd"], (18, 266))
        self.assertEqual(a["orcd"], (24, 361))
        b = distinct(first, extra, dict(last, reuse="c", positions=0))
        self.assertEqual(b["orcd"], b["orc"])
        self.assertEqual(b["od"], b["ocd"])
        self.assertEqual(b["ocd"], (12, 187))
        self.assertEqual(totals([a, b], [0, 1])["ocd"]["placements"], 453)
        with self.assertRaises(ValueError):
            distinct(first, extra, dict(last, reuse="r"))


class StabilityTest(unittest.TestCase):
    def test_all_methods_use_the_same_draws_even_when_repeated(self):
        from research.armillary import stability

        x = np.array([[0.2, 0.6], [-0.1, 0.3], [0.7, -0.5]])
        w = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
        v = stability.maximum_error(x, w)
        np.testing.assert_allclose(v, [0.6, 0.0, 0.6], atol=1e-14)
        np.testing.assert_allclose(stability.maximum_error(np.tile(x, (50, 1)), w), v)
        self.assertTrue(np.all(stability.maximum_error(x[:2], w) <= v + 1e-14))
        with self.assertRaises(ValueError):
            stability.maximum_error(x, w / 2)

    def test_leave_one_group_out_limits(self):
        from research.armillary import stability

        diff = np.array([-0.2, 0.0, 0.7, 0.3])
        a = stability.interval(diff, stability.draws(4))
        self.assertEqual(a["delta_pp"], 20.0)
        self.assertEqual(a["group_omission_range_pp"], [3.333333, 33.333333])
        self.assertLess(a["paired_95_pp"][0], a["delta_pp"])
        self.assertGreater(a["paired_95_pp"][1], a["delta_pp"])


if __name__ == "__main__":
    unittest.main()
