"""Release checks for direct, cached, compressed and chain-specific inputs."""

from contextlib import redirect_stderr, redirect_stdout
import gzip
import io
import json
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from rdkit import Chem

from docking.cli import main
from docking.plumbline.leyden import BINARY, reduce_path
from . import leyden
from .test_leyden import CENTER, LIGAND, ROOT, SIZE


def command(*args):
    out = io.StringIO()
    with redirect_stdout(out):
        main(["plumbline", *map(str, args)])
    return json.loads(out.getvalue())


class TestCommand(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.cache = self.home / "receptor"
        self.receptor = ROOT / "benchmarks/structures/3PTB.cif"

    def error(self, expected, *args):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as exc:
            command(*args)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn(expected, err.getvalue())

    def test_missing_reduce(self):
        self.error(
            "Reduce executable",
            "prepare",
            "--receptor",
            self.receptor,
            "--out",
            self.cache,
            "--reduce",
            self.home / "missing",
        )
        self.assertFalse(self.cache.exists())

    def test_direct_cached_and_reference(self):
        if not BINARY.is_file() or not which(str(reduce_path(None))):
            self.skipTest("Install the full CPU download for the docking test")
        compressed = self.home / "source.mmcif.gz"
        compressed.write_bytes(gzip.compress(self.receptor.read_bytes()))
        rec = command(
            "prepare", "--receptor", compressed, "--chain", "A", "--out", self.cache
        )
        self.assertEqual(rec["label_chain"], "A")
        self.assertEqual(rec["schema"], leyden.SCHEMA)
        self.assertGreater(rec["polar_h"], 0)
        query = ("--ligand", LIGAND, "--center", *CENTER, "--size", *SIZE)
        direct = self.home / "A.sdf"
        cached = self.home / "B.sdf"
        report = command(
            "leyden",
            "--receptor",
            self.receptor,
            "--chain",
            "A",
            *query,
            "--explain",
            "--out",
            direct,
        )
        self.assertFalse(report["cached"])
        self.assertEqual(report["receptor"], rec["receptor"])
        self.assertEqual(report["nominees"], 128)
        explanation = report["explanation"]
        self.assertEqual(explanation["winner"]["pool_index"], report["selected"][0])
        self.assertAlmostEqual(
            explanation["winner"]["decision_score"], report["scores"][0]
        )
        self.assertEqual(len(explanation["terms"]), 843)
        self.assertEqual(len(set(t["name"] for t in explanation["terms"])), 843)
        self.assertAlmostEqual(
            sum(t["difference"] for t in explanation["terms"]),
            explanation["gap"]["linear"],
        )
        self.assertEqual(
            [m.GetIntProp("rank") for m in Chem.SDMolSupplier(str(direct))],
            list(range(1, report["poses"] + 1)),
        )
        with mock.patch.object(leyden, "build", side_effect=AssertionError):
            again = command(
                "leyden",
                "--receptor",
                self.cache,
                *query,
                "--modes",
                1,
                "--out",
                cached,
            )
        self.assertTrue(again["cached"])
        self.assertEqual(again["chain"], "A")
        self.assertEqual(again["selected"], report["selected"][:1])
        self.assertEqual(
            cached.read_bytes(), direct.read_bytes().split(b"$$$$\n")[0] + b"$$$$\n"
        )
        baseline = self.home / "baseline"
        leyden.dock(self.cache, LIGAND, CENTER, SIZE, baseline)
        self.assertEqual(cached.read_bytes(), (baseline / "pose.sdf").read_bytes())
        self.error(
            "Already exists",
            "leyden",
            "--receptor",
            self.cache,
            *query,
            "--out",
            cached,
        )
        self.error(
            "chain selection",
            "leyden",
            "--receptor",
            self.cache,
            "--chain",
            "B",
            *query,
            "--out",
            self.home / "wrong.sdf",
        )
        (self.cache / "fields.npz").write_bytes(b"invalid")
        self.error(
            "changed",
            "leyden",
            "--receptor",
            self.cache,
            *query,
            "--out",
            self.home / "bad.sdf",
        )
        self.assertFalse((self.home / "bad.sdf").exists())
