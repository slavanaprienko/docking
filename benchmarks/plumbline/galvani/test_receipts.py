"""Check score provenance and distinguish rank-one records from geometry alone."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmarks.pareto.run import molecule
from benchmarks.pareto.stage import sha
from benchmarks.plumbline.audit import verify_identity
from . import leyden, receipts


class TestReceipts(TestCase):
    def test_score_digest_does_not_cover_ranking_metadata(self):
        raw = b"test\nexample\n\nM  END\n>  <rank>\n1\n\n$$$$\n"
        changed = raw.replace(b"\n1\n", b"\n8\n")
        self.assertEqual(molecule(raw.decode()), molecule(changed.decode()))
        info = dict(
            selected=[0],
            sha256=sha256(raw).hexdigest(),
            first_sha256=sha256(raw).hexdigest(),
            pose=sha256(molecule(raw.decode()).encode()).hexdigest(),
        )
        record = {"methods": {"first": info}}
        with TemporaryDirectory() as home:
            path = Path(home) / "poses.sdf"
            path.write_bytes(raw)
            self.assertEqual(
                receipts.checked_pose(path, record),
                (info["pose"], info["first_sha256"]),
            )
            path.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "output file"):
                receipts.checked_pose(path, record)
            info["sha256"] = sha(path)
            with self.assertRaisesRegex(ValueError, "first pose"):
                receipts.checked_pose(path, record)

    def test_protocol_includes_nomination_and_calibration(self):
        path = leyden.HERE.parent / "evidence/leyden.json"
        protocol = json.loads(path.read_bytes())["protocols"][receipts.METHOD]
        self.assertEqual(verify_identity(protocol, leyden.WEIGHTS), 931)
        with self.assertRaises(ValueError):
            verify_identity(dict(protocol, total_parameters=521), leyden.WEIGHTS)
        with self.assertRaises(ValueError):
            verify_identity(dict(protocol, coefficients=433), leyden.WEIGHTS)
        changed = dict(protocol["identity"], calibration="0" * 64)
        with self.assertRaises(ValueError):
            verify_identity(dict(protocol, identity=changed), leyden.WEIGHTS)
