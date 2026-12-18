"""Check native archive hygiene without invoking the compiler or CPack."""

from io import BytesIO
import importlib.util
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "cmake" / "normalize_archive.py"
spec = importlib.util.spec_from_file_location("normalize_archive", SCRIPT)
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class PackageTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.file = Path(work.name) / "test.tar.gz"

    def make(self, entries):
        with tarfile.open(self.file, "w:gz") as bundle:
            for name, kind in entries:
                t = tarfile.TarInfo(name)
                t.uname, t.gname, t.uid, t.gid = "test-user", "test-group", 500, 20
                t.pax_headers = {"comment": "discard this note"}
                t.type, t.mode, t.mtime = kind, 0o775, 100
                if t.isfile():
                    t.size = 3
                    bundle.addfile(t, BytesIO(b"abc"))
                else:
                    bundle.addfile(t)

    @patch.dict(os.environ, {"SOURCE_DATE_EPOCH": "12"})
    def test_clean_payload_and_stable_metadata(self):
        entries = [("bin", tarfile.DIRTYPE), ("bin/tool", tarfile.REGTYPE),
                   ("bin/._tool", tarfile.REGTYPE), ("__MACOSX/one", tarfile.REGTYPE),
                   (".DS_Store", tarfile.REGTYPE)]
        self.make(entries)
        archive.normalize(self.file)
        original = self.file.read_bytes()
        with tarfile.open(self.file) as result:
            self.assertEqual(result.getnames(), ["bin", "bin/tool"])
            self.assertEqual(result.extractfile("bin/tool").read(), b"abc")
            for t in result:
                self.assertEqual((t.mode, t.mtime), (0o755, 12))
                self.assertFalse(t.uname or t.gname or t.uid or t.gid or t.pax_headers)
        self.make(reversed(entries))
        archive.normalize(self.file)
        self.assertEqual(self.file.read_bytes(), original)

    def test_bad_paths_or_links_preserve_input(self):
        for entry in [("../escape", tarfile.REGTYPE), ("file", tarfile.SYMTYPE),
                      ("/absolute", tarfile.REGTYPE), ("binary", tarfile.REGTYPE)]:
            self.make([("binary", tarfile.REGTYPE), entry])
            before = self.file.read_bytes()
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                archive.normalize(self.file)
            self.assertEqual(self.file.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
