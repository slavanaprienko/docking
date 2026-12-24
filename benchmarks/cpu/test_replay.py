"""Regression checks for the frozen-input replay harness."""

import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from .prepare_replay import aligndock_sources, pack
    from . import replay
else:
    from prepare_replay import aligndock_sources, pack
    import replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.row = dict(panel="astex", key="a", site=1)
        self.source = self.root / "inputs/astex/a"
        self.source.mkdir(parents=True)
        self.release = self.root / "release"
        (self.release / "bin").mkdir(parents=True)

    def launcher(self, body):
        path = self.release / "bin/docking"
        path.write_text("#!/usr/bin/env python3\n" + body)
        path.chmod(0o755)

    def test_pack_preserves_bytes_and_deduplicates(self):
        protein = self.source / "protein.pdb"
        protein.write_bytes(b"ATOM\n")
        query = self.source / "query.sdf"
        query.write_bytes(b"QUERY\n")
        site = self.source / "site.sdf"
        site.write_bytes(b"SITE\n")
        files = {p.name: p for p in (protein, query, site)}
        archive = self.root / "inputs.tgz"
        receipt = pack([(self.row, files), (dict(panel="astex", key="b", site=1), files)], archive)
        self.assertEqual((receipt["files"], receipt["unique_files"]), (6, 3))
        with tarfile.open(archive) as bundle:
            self.assertTrue(bundle.getmember("inputs/astex/b/protein.pdb").islnk())
            self.assertEqual(bundle.extractfile("inputs/astex/b/protein.pdb").read(), protein.read_bytes())
            self.assertIn(hashlib.sha256(protein.read_bytes()).hexdigest(), bundle.extractfile("inputs.sha256").read().decode())

    def test_protocol_options(self):
        target = self.root / "out"
        cmd = replay.command(self.release, self.source, target, self.row)
        self.assertIn("--rosette", cmd)
        self.assertIn("--site", cmd)
        self.assertNotIn("--wide-rank", cmd)
        (self.source / "box.json").write_text(json.dumps([[1, 2, 3], [20, 21, 22]]))
        pb = dict(panel="posebusters", key="a", site=0)
        candidate = replay.command(self.release, self.source, target, pb)
        baseline = replay.command(self.release, self.source, target, pb, baseline=True)
        self.assertIn("--wide-rank", candidate)
        self.assertNotIn("--wide-rank", baseline)
        self.assertNotIn("--rosette", candidate)
        self.assertEqual(candidate[candidate.index("--center") + 1: candidate.index("--center") + 4], ["1", "2", "3"])

    def test_aligndock_independent_input_allowlist(self):
        row = dict(panel="aligndock", key="1a4g_ZMR_A_466__1b9s", site=1)
        source = self.root / "inputs" / row["panel"] / row["key"]
        source.mkdir(parents=True)
        (self.root / "aligndock-roster.json").write_text(json.dumps([dict(row, failed=False)]))
        for name in ("protein.pdb", "query.sdf", "site.sdf", "box.json", "truth.sdf"):
            (source / name).write_text(name)
        rows = list(aligndock_sources(self.root))
        self.assertEqual(rows[0][0], row)
        self.assertEqual(set(rows[0][1]), {"protein.pdb", "query.sdf", "site.sdf"})
        (self.root / "roster.json").write_text(json.dumps([row]))
        self.assertEqual(replay.manifest(self.root), [row])
        cmd = replay.command(self.release, source, self.root / "out", row)
        self.assertIn("--rosette", cmd)
        self.assertNotIn("--wide-rank", cmd)

    def test_failed_process_is_retained_and_not_restarted(self):
        self.launcher("raise SystemExit(3)\n")
        output = self.root / "result"
        result = replay.run_case(self.row, self.root, output, self.release, "trim", None)
        self.assertEqual(result["status"], 3)
        self.launcher("raise SystemExit(7)\n")
        self.assertEqual(replay.run_case(self.row, self.root, output, self.release, "trim", None), result)

    def test_timeout_receipt(self):
        self.launcher("import time\ntime.sleep(30)\n")
        with patch.object(replay, "TIMEOUT", 0.1):
            result = replay.run_case(self.row, self.root, self.root / "result", self.release, "trim", None)
        self.assertEqual(result["status"], 124)
        self.assertLess(result["seconds"], 5)

    def test_timing_subset_independent_of_roster_order(self):
        rows = [dict(panel="astex", key=str(i), site=i % 2) for i in range(12)]
        selected = replay.timing_subset(rows, 2)
        self.assertEqual(selected, replay.timing_subset(list(reversed(rows)), 2))
        self.assertEqual(sum(row["site"] for row in selected), 2)
        self.assertEqual(len(selected), 4)


if __name__ == "__main__":
    unittest.main()
