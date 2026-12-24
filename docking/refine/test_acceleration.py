"""Check accelerated scoring and library search against the original algorithms."""

from dataclasses import replace
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ._prepared import prepared, reuse_receptor
from ._worker import LibrarySearch
from .choice import _native, shift
from .choice._environment import AtomEnvironment, FEATURE_NAMES
from .choice._trees import load_forests
from .rigid._native import library
from .test_refine import ARCHIVE, ROOT

DATA = ROOT / "benchmarks"
WEIGHTS = DATA / "weights/refinement/choice"


class ReuseTests(unittest.TestCase):
    def test_cache_is_scoped_and_identity_checked(self):
        calls = []

        def read(path, chain):
            calls.append(chain)
            return path.read_bytes(), chain

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "receptor"
            p.write_bytes(b"a")
            with reuse_receptor():
                self.assertEqual(prepared(read, p, "A"), (b"a", "A"))
                self.assertEqual(prepared(read, p, "A"), (b"a", "A"))
                self.assertEqual(prepared(read, p, "B"), (b"a", "B"))
                p.write_bytes(b"b")
                self.assertEqual(prepared(read, p, "B"), (b"b", "B"))
                with reuse_receptor():
                    self.assertEqual(prepared(read, p, "B"), (b"b", "B"))
                self.assertEqual(prepared(read, p, "B"), (b"b", "B"))
            self.assertEqual(prepared(read, p, "B"), (b"b", "B"))
        self.assertEqual(calls, ["A", "B", "B", "B", "B"])

    def test_changed_input_cannot_be_cached(self):
        with TemporaryDirectory() as tmp, reuse_receptor():
            path = Path(tmp) / "r"
            path.write_bytes(b"a")
            with self.assertRaisesRegex(ValueError, "changed"):
                prepared(lambda p, _: p.write_bytes(b"b"), path, None)


class AcceleratedScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.lib = library()
        except ValueError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.kernels = _native.kernels(cls.lib)
        if cls.kernels is None:
            raise unittest.SkipTest("Build the optional choice kernels")

    def test_trees_match_at_float_boundaries_and_reject_bad_indices(self):
        rng = np.random.default_rng(3404)
        for model in load_forests(WEIGHTS):
            values = rng.standard_normal((513, len(FEATURE_NAMES)), dtype=np.float32)
            for i, f in enumerate(model.feature[:, 0]):
                t = np.float32(model.threshold[i, 0])
                values[3*i:3*i+3, f] = [np.nextafter(t, np.float32(-np.inf)),
                                          t, np.nextafter(t, np.float32(np.inf))]
            expected = model.predict(values)
            for workers in (1, 4):
                np.testing.assert_array_equal(_native.scores(self.kernels[1], values, model, workers),
                                              expected)
        left = model.left.copy()
        left[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "prediction failed"):
            _native.scores(self.kernels[1], values, replace(model, left=left), 1)
        feature = model.feature.copy()
        feature[0, 0] = 200
        with self.assertRaisesRegex(ValueError, "prediction failed"):
            _native.scores(self.kernels[1], values, replace(model, feature=feature), 1)
        values[-1, -1] = np.nan
        with self.assertRaisesRegex(ValueError, "prediction failed"):
            _native.scores(self.kernels[1], values, model, 1)

    def test_environment_and_choice_corrections(self):
        rng = np.random.default_rng(92)
        for receptor, ccd in (("3MXF", "JQ1"), ("3HS4", "AZM")):
            rec = DATA / "structures" / (receptor + ".cif")
            lig = DATA / "components" / (ccd + ".cif")
            with reuse_receptor():
                env = AtomEnvironment.from_files(rec, lig, chain="A")
                n = len(env.atom_names)
                centers = rng.choice(env.receptor.xyz, size=67)
                xyz = centers[:, None] + rng.normal(size=(67, n, 3)) * 2.5
                xyz[0] += 1000.
                xyz[1, 0] = env.receptor.xyz[0]
                xyz = xyz.astype(np.float32)
                expected = env.transform(xyz, atom_names=env.atom_names)
                pool = dict(poses_A=xyz, native_energy=rng.normal(size=len(xyz)),
                            ccd_names=env.atom_names, baseline_indices=[8, 24, 61])
                ids = [65, 8, 0, 8, 2, 32]
                oracle = shift(rec, lig, pool, ids, WEIGHTS, "A")
                for workers in (1, 4):
                    result = _native.transform(self.kernels, env, xyz, env.atom_names, workers)
                    np.testing.assert_array_equal(expected.astype(np.float16), result.astype(np.float16))
                    corrected = shift(rec, lig, pool, ids, WEIGHTS, "A",
                                      native=self.lib, threads=workers)
                    np.testing.assert_array_equal(corrected, oracle)
                with self.assertRaisesRegex(ValueError, "atom order"):
                    shift(rec, lig, dict(pool, ccd_names=env.atom_names[::-1]),
                          ids, WEIGHTS, "A", native=self.lib)
        for workers in (0, -1, 257, True, 1.5):
            with self.assertRaisesRegex(ValueError, "threads"):
                shift(rec, lig, pool, ids, WEIGHTS, native=self.lib, threads=workers)


@unittest.skipUnless(os.name == "posix", "POSIX streaming archive")
class WorkerTests(unittest.TestCase):
    def worker(self, timeout=10.):
        return LibrarySearch(ARCHIVE, DATA / "structures/3MXF.cif", (28., 16., 2.), (16.,)*3,
                             chain="A", threads=1, ranker=DATA / "weights/pose-pool.fdpose",
                             seed=2**64-1, timeout=timeout)

    def test_broken_or_older_exporter_falls_back_once(self):
        for packet in (b"", struct.pack("<II", 0, 0xffffffff),
                       struct.pack("<II", 0, 10) + b"bad", struct.pack("<II", 0, 4) + b"fail"):
            with self.worker() as worker, patch.object(worker, "_single", return_value=77) as single:
                worker.command = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(%r)" % packet]
                for _ in range(2):
                    self.assertEqual(worker("test.cif"), 77)
                self.assertFalse(worker.enabled)
                self.assertIsNone(worker.process)
                self.assertEqual(single.call_count, 2)

    def test_timeout_is_terminal_and_never_retried(self):
        with self.worker(.1) as worker, patch.object(worker, "_single") as single:
            worker.command = [sys.executable, "-c", "import time; time.sleep(4)"]
            with self.assertRaises(subprocess.TimeoutExpired):
                worker("test.cif")
            single.assert_not_called()
            self.assertIsNone(worker.process)

    @unittest.skipUnless(ARCHIVE.is_file(), "Build the optional archive executable")
    def test_guided_worker_matches_single_requests(self):
        from docking.site import cocrystal_coordinates

        rec = DATA / "structures/3MXF.cif"
        points, elements = cocrystal_coordinates(rec, "B", with_elements=True)
        low, high = points.min(0), points.max(0)
        center, size = (low + high) / 2, np.maximum(20, high - low + 8)
        with TemporaryDirectory() as tmp:
            field = Path(tmp) / "site.txt"
            field.write_text("\n".join(" ".join(map(str, [*xyz, int(z)]))
                                       for xyz, z in zip(points, elements)) + "\n")
            with LibrarySearch(ARCHIVE, rec, center, size, chain="A", threads=1,
                               ranker=DATA / "weights/pose-pool.fdpose", seed=17,
                               timeout=120., budget="quarter", site_field=field,
                               site_extra=True) as worker:
                for name in ("BEN", "AZM", "BEN"):
                    path = DATA / "components" / (name + ".cif")
                    expected = worker._single(path)
                    with patch.object(worker, "_single", side_effect=AssertionError("unwanted fallback")):
                        actual = worker(path)
                    self.assertTrue(actual["site_extra"])
                    self.assertEqual(actual.keys(), expected.keys())
                    for key in actual:
                        np.testing.assert_array_equal(actual[key], expected[key])

    @unittest.skipUnless(ARCHIVE.is_file(), "Build the optional archive executable")
    def test_mixed_requests_and_error_recovery(self):
        with self.worker(120.) as worker:
            for name in ("BEN", "AZM", "BEN"):
                path = DATA / "components" / (name + ".cif")
                expected = worker._single(path)
                with patch.object(worker, "_single", side_effect=AssertionError("unwanted fallback")):
                    actual = worker(path)
                self.assertEqual(actual.keys(), expected.keys())
                for key in actual:
                    np.testing.assert_array_equal(actual[key], expected[key])
                pid = worker.process.pid
                self.assertIsNone(worker._request(b"missing.cif"))
                self.assertEqual(worker.process.pid, pid)
            self.assertIsNone(worker.process.poll())
        self.assertIsNone(worker.process)


if __name__ == "__main__":
    unittest.main()
