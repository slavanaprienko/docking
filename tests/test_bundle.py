"""Verify the layout and checks of the combined CPU downloads."""
import importlib.util
from io import BytesIO
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "cmake" / "bundle.py"
spec = importlib.util.spec_from_file_location("docking_bundle", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def archive(path, contents):
    with tarfile.open(path, "w:gz") as target:
        for name, value in contents.items():
            item = tarfile.TarInfo(path.name.removesuffix(".tar.gz") + "/" + name)
            item.mode = 0o755 if name.startswith("bin/") else 0o644
            item.uid = 420
            item.mtime = 45
            item.size = len(value)
            target.addfile(item, BytesIO(value))


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "docking-1.2.3-source.tar.gz"
        self.native = self.root / "docking-native-1.2.3-Linux-x86_64.tar.gz"
        self.output = self.root / "out"
        self.src = {"bin/docking": b"cli", "CMakeLists.txt": b"project(docking VERSION 1.2.3 LANGUAGES CXX)"}
        self.built = {k: b"\x7fELF\x02\x01" + bytes(12) + b"\x3e\x00"
                      for k in module.binary_names("Linux-x86_64")}
        for part in ("pose-pool.fdpose", "pb-pairwise.fdweights", "casf-two-range.fdweights"):
            self.src["benchmarks/weights/" + part] = part.encode()
            self.built["share/docking/weights/" + part] = part.encode()
        archive(self.source, self.src)
        archive(self.native, self.built)

    def test_installs_in_matching_locations_without_copying_owners(self):
        packaged = module.bundle(self.source, self.native, self.output)
        with tarfile.open(packaged) as check:
            items = module.files(check, "docking-1.2.3-Linux-x86_64")
            self.assertEqual(set(items), set(self.src) | {
                "build/docking", "build/docking-pose-archive",
                "build/libdocking-rigid.so", "build/libdocking-template-matcher.so"})
            self.assertEqual(items["bin/docking"].mode, 0o755)
            self.assertTrue(all(f.uid == 0 and not f.uname and f.mtime == 45 for f in items.values()))
            self.assertEqual(module.data(check, items["build/docking"]), self.built["bin/docking"])
        with self.assertRaises(FileExistsError):
            module.bundle(self.source, self.native, self.output)
        replica = module.bundle(self.source, self.native, self.root / "repeat")
        self.assertEqual(packaged.read_bytes(), replica.read_bytes())

    def test_leyden_tool_requires_target_platform_and_notices(self):
        reduce = self.root / "reduce"
        reduce.write_bytes(self.built["bin/docking"] + b"reduce")
        with self.assertRaisesRegex(ValueError, "third-party"):
            module.bundle(self.source, self.native, self.output, reduce)
        for name in ("reduce/LICENSE", "reduce/NOTICE", "reduce/libpdb/LICENSE.txt",
                     "reduce/toolclasses/LICENSE.txt", "reduce/reduce_src/LICENSE.txt",
                     "pdb2pqr/AMBER.DAT", "pdb2pqr/COPYING"):
            self.src["third_party/" + name] = b"test"
        archive(self.source, self.src)
        bad = self.root / "foreign"
        bad.write_bytes(bytes.fromhex("cf fa ed fe 0c 00 00 01"))
        with self.assertRaisesRegex(ValueError, "Wrong Reduce executable"):
            module.bundle(self.source, self.native, self.output, bad)
        packaged = module.bundle(self.source, self.native, self.output, reduce)
        with tarfile.open(packaged) as result:
            entries = module.files(result, packaged.name.removesuffix(".tar.gz"))
            item = entries["build/reduce"]
            self.assertEqual(item.mode, 0o755)
            self.assertEqual(item.mtime, 45)
            self.assertEqual(module.data(result, item), reduce.read_bytes())

    def test_mismatched_model_platform_and_extra_payload(self):
        for name in ("share/docking/weights/pose-pool.fdpose", "bin/docking", "../stale-data"):
            archive(self.native, {**self.built, name: b"unexpected"})
            with self.subTest(name=name), self.assertRaises(ValueError):
                module.bundle(self.source, self.native, self.output)
        archive(self.native, self.built)
        for name in ("CMakeLists.txt", "build/old-binary"):
            archive(self.source, {**self.src, name: b"unexpected"})
            with self.subTest(name=name), self.assertRaises(ValueError):
                module.bundle(self.source, self.native, self.output)
        self.assertFalse(list(self.output.iterdir()))
