"""Test the native archive worker's framing and byte-for-byte parity."""

import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks"
ARCHIVE = Path(os.environ.get("DOCKING_ARCHIVE_BINARY", ROOT / "build/docking-pose-archive"))
STARTUP = (
    "--receptor", DATA / "structures/3MXF.cif", "--chain", "A",
    "--center", "28", "16", "2", "--size", "16", "16", "16",
    "--threads", "1", "--pose-ranker", DATA / "weights/pose-pool.fdpose",
)
LENGTH = struct.Struct("<I")
SEED = struct.Struct("<Q")
RESPONSE = struct.Struct("<II")


def frame(payload):
    return LENGTH.pack(len(payload)) + payload


def request(path, seed):
    return frame(SEED.pack(seed) + os.fsencode(path))


@unittest.skipUnless(os.name == "posix" and ARCHIVE.is_file(),
                     "Build the optional archive executable for POSIX")
class ArchiveWorkerTests(unittest.TestCase):
    def invoke(self, *args, payload=b""):
        return subprocess.run([ARCHIVE, *STARTUP, *args], input=payload,
                              capture_output=True, timeout=120)

    def decode(self, stream):
        packets = []
        offset = 0
        while offset < len(stream):
            self.assertGreaterEqual(len(stream) - offset, RESPONSE.size)
            status, length = RESPONSE.unpack_from(stream, offset)
            offset += RESPONSE.size
            self.assertGreaterEqual(len(stream) - offset, length)
            packets.append((status, stream[offset:offset + length]))
            offset += length
        return packets

    def test_mixed_requests_have_exact_archive_bytes_and_recover(self):
        with TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "invalid.cif"
            invalid.write_text("no CCD data block\n", encoding="ascii")
            missing = Path(tmp) / "missing.cif"
            ben = DATA / "components/BEN.cif"
            azm = DATA / "components/AZM.cif"
            last_seed = 2**64 - 1
            ben_once = self.invoke("--ligand", ben, "--seed", "1")
            azm_once = self.invoke("--ligand", azm, "--seed", str(last_seed))
            for once in (ben_once, azm_once):
                self.assertEqual(once.returncode, 0, once.stderr)
                self.assertTrue(once.stdout.startswith(b"FDARCH1\0"))
            mixed = (
                frame(b"") + request(ben, 1) + request(invalid, 1)
                + request(azm, last_seed) + request(missing, 1)
                + frame(SEED.pack(1) + b"bad\0path") + request(ben, 1)
            )
            result = self.invoke("--worker", payload=mixed)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, b"")
            packets = self.decode(result.stdout)
            self.assertEqual([status for status, _ in packets], [1, 0, 1, 0, 1, 1, 0])
            self.assertEqual([body for status, body in packets if status == 0],
                             [ben_once.stdout, azm_once.stdout, ben_once.stdout])
            for status, body in packets:
                if status:
                    self.assertTrue(body)

    def test_guided_grid_cache_matches_separate_requests(self):
        ben = DATA / "components/BEN.cif"
        azm = DATA / "components/AZM.cif"
        with TemporaryDirectory() as tmp:
            site = Path(tmp) / "site.txt"
            flags = ("--search-budget", "sixteenth", "--site-field", site, "--site-extra")
            worker = subprocess.Popen([ARCHIVE, *STARTUP, "--worker", *flags],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            with worker:
                for query, element in ((ben, 6), (ben, 6), (azm, 6), (ben, 6), (ben, 8)):
                    site.write_text(f"28 16 2 {element}\n27 14 4 7\n")
                    one = self.invoke("--ligand", query, "--seed", "17", *flags)
                    self.assertEqual(one.returncode, 0, one.stderr)
                    worker.stdin.write(request(query, 17))
                    worker.stdin.flush()
                    status, length = RESPONSE.unpack(worker.stdout.read(RESPONSE.size))
                    body = worker.stdout.read(length)
                    self.assertEqual(status, 0, body[:100])
                    self.assertEqual(body, one.stdout)
                worker.stdin.close()
                self.assertEqual(worker.wait(timeout=10), 0)

    def test_unrecoverable_frames_report_a_terminal_error(self):
        for payload in (b"\x03\x00", LENGTH.pack(9) + b"x", LENGTH.pack(2**32 - 1)):
            with self.subTest(payload=payload):
                result = self.invoke("--worker", payload=payload)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stderr, b"")
                packets = self.decode(result.stdout)
                self.assertEqual(len(packets), 1)
                self.assertEqual(packets[0][0], 1)
                self.assertTrue(packets[0][1])

    def test_clean_eof_and_one_off_flags(self):
        result = self.invoke("--worker")
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, b"", b""))
        for args in (("--training",), ("--ligand", "ligand.cif"), ("--seed", "1"),
                     ("--historical-output", "history.bin")):
            with self.subTest(args=args):
                result = self.invoke("--worker", *args)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, b"")
                self.assertTrue(result.stderr)


if __name__ == "__main__":
    unittest.main()
