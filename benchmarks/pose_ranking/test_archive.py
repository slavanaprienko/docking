"""Regression checks for the native archive reader and its subprocess contract."""

from pathlib import Path
import struct
import subprocess
from unittest import TestCase, main
from unittest.mock import patch
import zlib

import numpy as np

if __package__:
    from . import archive
else:
    import archive


BOX = (-2.0, 0.5, 3.0, 18.0, 22.0, 12.0)
COORDINATES = ((0., 1., 2., 3., 4., 5.), (-1., 1., 2., 3., 4., 5.))
GUIDE_NAMES = ("C1", "C2", "C3", "N1", "O1", "S1")
GUIDE_BASE = (tuple(range(18)), tuple(range(18, 36)))
GUIDE_COORDINATES = tuple(range(36, 54))
MAPPINGS = [(3, [(name, (i, 0.5, -1.25)) for i, name in enumerate(GUIDE_NAMES)])]


def checksummed(body):
    return bytes(body) + struct.pack("<I", zlib.crc32(body))


def wire(
    *, flags=0, seed=7, box=BOX, raw=3, names=("N2", "C1"), origins=(0, 2),
    coords=COORDINATES, native_energies=(-3.2, -3.4),
    baseline=((1, -3.4), (0, -3.2)), ranked=(0, 1),
    scores=((0.5, 0.4), (0.0, 0.25)), features=None,
):
    width = 195 if flags == 2 else 0
    if flags == 2 and features is None:
        features = np.arange(len(coords) * width, dtype="<f4").reshape(len(coords), width)
    body = bytearray(struct.pack(
        "<8sIIIIIIIQffffff", b"FDARCH1\0", flags, raw, len(coords), len(names),
        len(baseline), len(ranked) if flags == 1 else 0, width, seed, *box,
    ))
    for name in names:
        encoded = name.encode("utf-8")
        body.extend(struct.pack("<I", len(encoded)))
        body.extend(encoded)
    for origin, energy, points in zip(origins, native_energies, coords, strict=True):
        body.extend(struct.pack(f"<If{len(points)}f", origin, energy, *points))
    for index, score in baseline:
        body.extend(struct.pack("<If", index, score))
    if flags == 1:
        body.extend(np.asarray(ranked, dtype="<u4").tobytes())
        body.extend(np.asarray(scores, dtype="<f4").tobytes())
    elif flags == 2:
        body.extend(np.asarray(features, dtype="<f4").tobytes())
    return checksummed(body)


def historical_wire(base, arms=(2,), *, starts=1, ccd_count=6, base_count=2, stages=(1,),
                    coords=(GUIDE_COORDINATES,), extra_energies=(-5.,), ranked=(2, 1, 0),
                    evidence=(0.125, 0.25, 0.5), preference=(0.25, 0.0, 0.75)):
    crc, = struct.unpack_from("<I", base, len(base) - 4)
    body = bytearray(struct.pack("<8s5I", b"FDHIST1\0", crc, base_count, ccd_count, starts, len(arms)))
    for arm in arms:
        body.extend(struct.pack("<3I", arm, len(stages), len(ranked)))
        for stage, score, xyz in zip(stages, extra_energies, coords, strict=True):
            body.extend(struct.pack(f"<If{len(xyz)}f", stage, score, *xyz))
        body.extend(np.asarray(ranked, dtype="<u4").tobytes())
        body.extend(np.asarray(evidence, dtype="<f4").tobytes())
        body.extend(np.asarray(preference, dtype="<f4").tobytes())
    return checksummed(body)


class DecodeTests(TestCase):
    def test_native_names_scores_and_search_order(self):
        result = archive.decode(wire(), expected_box=BOX, expected_seed=7, expected_mode=0)
        self.assertEqual(set(result), {"poses_A", "native_energy", "baseline_indices", "ccd_names"})
        self.assertEqual(result["poses_A"].dtype, np.dtype("float32"))
        np.testing.assert_array_equal(result["poses_A"], np.array(COORDINATES).reshape(2, 2, 3))
        np.testing.assert_allclose(result["native_energy"], [-3.2, -3.4])
        self.assertEqual(result["ccd_names"].tolist(), ["N2", "C1"])
        self.assertEqual(result["baseline_indices"].tolist(), [1, 0])

    def test_ranking_traces_have_one_row_per_unique_pose(self):
        result = archive.decode(wire(flags=1))
        self.assertEqual(result["ranked_indices"].tolist(), [0, 1])
        np.testing.assert_allclose(result["evidence"], [0.5, 0.0])
        np.testing.assert_allclose(result["preference"], [0.4, 0.25])
        self.assertNotIn("features", result)

    def test_training_matrix_in_archive_order(self):
        result = archive.decode(wire(flags=2))
        np.testing.assert_array_equal(result["features"], np.arange(390).reshape(2, 195))
        self.assertNotIn("ranked_indices", result)

    def test_valid_empty_search_all_modes(self):
        for flags in (0, 1, 2):
            with self.subTest(flags=flags):
                result = archive.decode(wire(flags=flags, raw=0, origins=(), coords=(), native_energies=(),
                                             baseline=(), ranked=(), scores=()))
                self.assertEqual(result["poses_A"].shape, (0, 2, 3))
                self.assertEqual(result["native_energy"].shape, (0,))
                self.assertEqual(result["baseline_indices"].shape, (0,))
                self.assertEqual(result["ccd_names"].tolist(), ["N2", "C1"])
                if flags == 2:
                    self.assertEqual(result["features"].shape, (0, 195))

    def test_checksum_length_and_version(self):
        payload = wire()
        damaged = bytearray(payload)
        damaged[76] ^= 0x40
        with self.assertRaisesRegex(ValueError, "checksum"):
            archive.decode(damaged)
        with self.assertRaisesRegex(ValueError, "length"):
            archive.decode(checksummed(payload[:-5]))
        with self.assertRaisesRegex(ValueError, "version"):
            archive.decode(checksummed(b"BADMAGIC" + payload[8:-4]))
        with self.assertRaisesRegex(ValueError, "truncated"):
            archive.decode(payload[:20])

    def test_semantic_corruption_with_valid_checksum(self):
        nonce = [0., 1., 2., 3., 4., float("nan")]
        cases = [
            (wire(raw=1153), "counts"),
            (wire(names=("C1", "C1")), "repeated.*names"),
            (wire(origins=(0, 0)), "first-occurrence"),
            (wire(coords=(COORDINATES[0], (-0., *COORDINATES[0][1:]))), "repeated heavy geometry"),
            (wire(coords=(COORDINATES[0], nonce)), "nonfinite"),
            (wire(baseline=((0, -3.4), (3, -3.2))), "baseline mode"),
            (wire(baseline=((0, -3.2), (1, -3.4))), "energy order"),
            (wire(flags=1, ranked=(1, 1)), "ranking indices"),
            (wire(flags=1, scores=((float("inf"), 0), (0, 0))), "ranking indices or scores"),
            (wire(flags=2, features=np.full((2, 195), float("inf"))), "nonfinite features"),
        ]
        for payload, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                archive.decode(payload)


class PredictTests(TestCase):
    @patch.object(archive.subprocess, "run")
    def test_flexible_starts_require_standalone_query(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, wire(seed=7), b"")
        args = ("binary", "receptor", "ligand", BOX[:3], BOX[3:])
        archive.predict(*args, seed=7, proposals=Path("starts"), spacing=0.45)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--proposals") + 1], "starts")
        run.reset_mock()
        for options in ({"training": True}, {"ranker": "file"}, {"budget": "half"},
                        {"undertow": "control"}, {"pair_field": "field"},
                        {"fragment_beam": True}, {"pocket_triplets": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                archive.predict(*args, proposals=Path("starts"), **options)
        run.assert_not_called()

    @patch.object(archive.subprocess, "run")
    def test_spacing_is_opt_in_for_unranked_poses(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, wire(seed=7), b"")
        args = ("binary", "receptor", "ligand", BOX[:3], BOX[3:])
        archive.predict(*args, seed=7)
        self.assertNotIn("--spacing", run.call_args.args[0])
        archive.predict(*args, seed=7, spacing=0.60)
        self.assertEqual(run.call_args.args[0][-2:], ["--spacing", "0.6"])
        run.reset_mock()
        for options in ({"spacing": float("nan")}, {"spacing": 0.1}, {"spacing": 1.1},
                        {"spacing": 0.60, "training": True}, {"spacing": 0.60, "ranker": "file"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                archive.predict(*args, **options)
        run.assert_not_called()

    @patch.object(archive.subprocess, "run")
    def test_calls_native_exporter_with_independent_box_axes_and_settings(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, wire(flags=1, seed=2**64 - 1), b"")
        result = archive.predict("exporter", "a receptor.cif", "ligand.cif", BOX[:3], BOX[3:],
                                 chain="A", seed=2**64 - 1, ranker="model.fdpose", timeout=4)
        command, = run.call_args.args
        self.assertEqual(command, ["exporter", "--receptor", "a receptor.cif", "--ligand", "ligand.cif",
                                   "--center", "-2.0", "0.5", "3.0", "--size", "18.0", "22.0", "12.0",
                                   "--chain", "A", "--seed", str(2**64 - 1), "--pose-ranker", "model.fdpose"])
        self.assertEqual(run.call_args.kwargs["timeout"], 4)
        self.assertEqual(result["ranked_indices"].tolist(), [0, 1])

    @patch.object(archive.subprocess, "run")
    def test_rejects_an_archive_from_the_wrong_request(self, run):
        for payload in (wire(seed=9), wire(box=BOX[:3] + (18., 22., 13.)), wire(flags=1)):
            run.return_value = subprocess.CompletedProcess([], 0, payload, b"")
            with self.assertRaisesRegex(ValueError, "requested box, seed or mode"):
                archive.predict("exporter", "receptor", "ligand", BOX[:3], BOX[3:], seed=7)

    @patch.object(archive.subprocess, "run")
    def test_invalid_request_fails_before_subprocess(self, run):
        common = ("exporter", "receptor", "ligand", BOX[:3], BOX[3:])
        for options in ({"seed": -1}, {"seed": 2**64}, {"seed": 2.3}, {"timeout": 0},
                        {"ranker": "model", "training": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                archive.predict(*common, **options)
        for size in ((1, 2, 0), (1, 2, float("nan")), (1e-28, 18, 16), (1, 2)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                archive.predict(*common[:4], size)
        run.assert_not_called()

    @patch.object(archive.subprocess, "run")
    def test_reports_exporter_error_and_timeout(self, run):
        args = ("exporter", "receptor", "ligand", BOX[:3], BOX[3:])
        run.return_value = subprocess.CompletedProcess([], 1, b"", b"malformed CCD\n")
        with self.assertRaisesRegex(RuntimeError, "malformed CCD"):
            archive.predict(*args)
        run.side_effect = subprocess.TimeoutExpired("exporter", 1)
        with self.assertRaises(subprocess.TimeoutExpired):
            archive.predict(*args, timeout=1)


class PredictGuidedTests(TestCase):
    def setUp(self):
        self.args = ("exporter", "earlier receptor.cif", "ligand.cif", BOX[:3], BOX[3:])
        self.base = wire(flags=1, names=GUIDE_NAMES, coords=GUIDE_BASE)

    def predict(self, *, sidecar, mappings=MAPPINGS, **options):
        def simulate(command, **kwargs):
            self.command = command
            self.timeout = kwargs["timeout"]
            guide = Path(command[command.index("--historical-guide") + 1])
            self.guide = guide.read_text(encoding="utf-8")
            output = Path(command[command.index("--historical-output") + 1])
            self.temp_directory = output.parent
            if sidecar is not None:
                output.write_bytes(sidecar)
            return subprocess.CompletedProcess(command, 0, self.base, b"")

        settings = {"seed": 7, "ranker": "selector.fdpose", **options}
        with patch.object(archive.subprocess, "run", side_effect=simulate):
            return archive.predict_guided(*self.args, mappings=mappings, **settings)

    def test_default_release_request_and_combined_array_order(self):
        base, guided = self.predict(sidecar=historical_wire(self.base), chain="A")
        self.assertEqual(set(guided), {"release"})
        selected = guided["release"]
        self.assertEqual(set(selected), {"ccd_names", "poses_A", "native_energy", "ranked_indices", "evidence",
                                         "preference", "extra_stages", "starts"})
        self.assertEqual(self.command[:16], ["exporter", "--receptor", "earlier receptor.cif", "--ligand", "ligand.cif",
            "--center", "-2.0", "0.5", "3.0", "--size", "18.0", "22.0", "12.0", "--chain", "A", "--seed"])
        self.assertEqual(self.command[-2:], ["--historical-arms", "release"])
        self.assertEqual(self.timeout, 180)
        self.assertEqual(self.guide.splitlines()[:3], ["FDHMAP1", "map 3 6", "C1 0 0.5 -1.25"])
        self.assertFalse(self.temp_directory.exists())
        self.assertEqual(selected["starts"], 1)
        np.testing.assert_array_equal(selected["extra_stages"], [1])
        np.testing.assert_array_equal(selected["ccd_names"], GUIDE_NAMES)
        np.testing.assert_array_equal(selected["poses_A"][:2], base["poses_A"])
        np.testing.assert_array_equal(selected["poses_A"][2].reshape(-1), GUIDE_COORDINATES)
        np.testing.assert_array_equal(selected["native_energy"], np.array([-3.2, -3.4, -5.0], dtype=np.float32))
        np.testing.assert_array_equal(selected["ranked_indices"], [2, 1, 0])
        np.testing.assert_array_equal(selected["evidence"], [.125, .25, .5])
        np.testing.assert_array_equal(selected["preference"], [.25, 0., .75])
        selected["poses_A"][0, 0, 0] = 99
        self.assertEqual(base["poses_A"][0, 0, 0], 0)

    def test_matched_controls_and_valid_no_addition(self):
        _, guided = self.predict(sidecar=historical_wire(self.base, arms=(1, 2)), arms="both", timeout=7)
        self.assertEqual(list(guided), ["free", "release"])
        self.assertEqual(self.timeout, 7)
        guided["free"]["preference"][2] = 2.0
        self.assertEqual(guided["release"]["preference"][2], .75)
        sidecar = historical_wire(self.base, arms=(1,), starts=0, stages=(), coords=(), extra_energies=(),
                                  ranked=(1, 0), evidence=(0.25, 0.5), preference=(.125, .25))
        base, guided = self.predict(sidecar=sidecar, arms="free")
        self.assertEqual(guided["free"]["starts"], 0)
        self.assertEqual(guided["free"]["extra_stages"].shape, (0,))
        np.testing.assert_array_equal(guided["free"]["poses_A"], base["poses_A"])

    @patch.object(archive.subprocess, "run")
    def test_malformed_mappings_and_options_fail_before_launch(self, run):
        targets = MAPPINGS[0][1]
        bad = [[], [(97, targets)], [(0, targets)], [(3.5, targets)], [(True, targets)], [(np.bool_(True), targets)],
               [(3, targets[:5])], [(50, targets), (47, targets)], [(3, targets)] * 9,
               [(3, [*targets[:5], targets[0]])], [(3, [*targets[:5], ("bad name", (0, 0, 0))])],
               [(3, [*targets[:5], ("S1", (0, float("inf"), 0))])],
               [(3, [*targets[:5], ("S1", (0, 10001, 0))])],
               [(3, [*targets[:5], ("S1", (0, 1j, 0))])], [(3, [*targets[:5], ("S1", (0, 0))])]]
        for value in bad:
            with self.subTest(mappings=value), self.assertRaises(ValueError):
                archive.predict_guided(*self.args, mappings=value, ranker="selector.fdpose")
        for options in ({"arms": "unknown"}, {"ranker": None}, {"ranker": ""}, {"timeout": 0}, {"seed": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                archive.predict_guided(*self.args, mappings=MAPPINGS, **{"ranker": "selector.fdpose", **options})
        run.assert_not_called()

    def test_sidecar_rejects_corruption_and_wrong_base(self):
        valid = historical_wire(self.base)
        body = bytearray(valid[:-4])
        body[9] ^= 0x40
        oversized = b"\0" * 100000
        for payload, reason in ((None, "readable historical sidecar"), (bytes(body) + valid[-4:], "checksum mismatch"),
                                (checksummed(body), "base archive checksum"), (valid[:15], "truncated"),
                                (checksummed(b"BADMAGIC" + valid[8:-4]), "version"),
                                (checksummed(valid[:-8]), "length"), (checksummed(valid[:-4] + b"more"), "trailing"),
                                (oversized, "exceeds"), (historical_wire(self.base, arms=(1,)), "arm order"),
                                (historical_wire(self.base, arms=(1, 2)), "sidecar counts"),
                                (historical_wire(self.base, base_count=3), "sidecar counts"),
                                (historical_wire(self.base, ccd_count=7), "sidecar counts"),
                                (historical_wire(self.base, starts=4), "sidecar counts"),
                                (historical_wire(self.base, starts=0), "invalid historical arm counts")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.predict(sidecar=payload)

    def test_semantic_arm_checks_and_name_consistency(self):
        for corrupt, reason in (({"stages": (3,)}, "candidate stages"),
                                ({"stages": (0, 0), "coords": (GUIDE_COORDINATES, tuple(range(54, 72))),
                                  "extra_energies": (-5, -4), "ranked": (0, 1, 2, 3),
                                  "evidence": (0.,) * 4, "preference": (0.,) * 4}, "candidate stages"),
                                ({"extra_energies": (float("inf"),)}, "nonfinite"),
                                ({"coords": ((float("nan"), *GUIDE_COORDINATES[1:]),)}, "nonfinite"),
                                ({"coords": ((-0., *GUIDE_BASE[0][1:]),)}, "repeated heavy geometry"),
                                ({"ranked": (2, 1, 2)}, "ranking indices"),
                                ({"ranked": (3, 1, 0)}, "ranking indices"),
                                ({"preference": (0., float("nan"), 1.)}, "nonfinite")):
            with self.subTest(corrupt=corrupt), self.assertRaisesRegex(ValueError, reason):
                self.predict(sidecar=historical_wire(self.base, **corrupt))
        unknown = [(3, [*MAPPINGS[0][1][:-1], ("O2", (0, 0, 0))])]
        with self.assertRaisesRegex(ValueError, "names absent from the base CCD archive: O2"):
            self.predict(sidecar=historical_wire(self.base), mappings=unknown)


if __name__ == "__main__":
    main()
