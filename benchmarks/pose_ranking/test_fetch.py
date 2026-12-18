"""Offline tests for the registered development archive fetcher."""

from contextlib import redirect_stderr, redirect_stdout
import gzip
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

if __package__:
    from . import fetch
else:
    import fetch


class Response(io.BytesIO):
    def __init__(self, data, declared=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if declared is None else declared)}


class FetchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / "data"
        self.ccd = b"data_C01\n_chem_comp.id C01\n"
        rows, payloads = [], {}
        for entry in ("1ABC", "2ABC"):
            structure = f"data_{entry}\n_entry.id {entry}\n".encode()
            rows.append({"directory": f"{entry}_C01", "entry": entry, "component": "C01",
                         "structure_sha256": hashlib.sha256(structure).hexdigest(),
                         "ccd_sha256": hashlib.sha256(self.ccd).hexdigest()})
            payloads[f"{fetch.RCSB}download/{entry}.cif.gz"] = gzip.compress(structure, mtime=1)
        payloads[f"{fetch.RCSB}ligands/download/C01.cif"] = self.ccd
        self.payloads = payloads
        roster = self.root / "development.json"
        roster.write_text(json.dumps({"items": rows}))
        self.enterContext(patch.object(fetch, "ROSTER", roster))
        self.calls = []
        self.enterContext(patch.object(fetch, "build_opener", return_value=self))
        self.sleep = self.enterContext(patch.object(fetch.time, "sleep"))

    def open(self, request, timeout):
        self.assertEqual(timeout, fetch.TIMEOUT)
        self.calls.append(request.full_url)
        return Response(self.payloads[request.full_url])

    def invoke(self, *options):
        output = io.StringIO()
        errors = io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            status = fetch.main([str(self.data), *options])
        return status, output.getvalue(), errors.getvalue()

    def test_deduplicated_download_and_read_only_verification(self):
        status, summary, errors = self.invoke()
        self.assertEqual((status, errors), (0, ""))
        self.assertIn("2 registered cases, 3 distinct files", summary)
        self.assertIn("downloaded 3", summary)
        self.assertCountEqual(self.calls, self.payloads)
        old = self.data / "structures/1ABC.cif.gz"
        # A different gzip header still authenticates the same uncompressed mmCIF.
        old.write_bytes(gzip.compress(gzip.decompress(old.read_bytes()), mtime=42))
        self.calls.clear()
        self.assertIn("Verified 3, downloaded 0", self.invoke("--check-only")[1])
        self.assertEqual(self.calls, [])

    def test_single_case_and_unknown_case(self):
        status, summary, _ = self.invoke("--case", "1ABC_C01")
        self.assertEqual(status, 0)
        self.assertIn("1 registered cases, 2 distinct files", summary)
        self.assertEqual(len(self.calls), 2)
        self.assertFalse((self.data / "structures/2ABC.cif.gz").exists())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.invoke("--case", "../escape")

    def test_check_only_missing_never_creates_the_root(self):
        status, summary, _ = self.invoke("--check-only")
        self.assertEqual(status, 1)
        self.assertIn("missing 3", summary)
        self.assertFalse(self.data.exists())
        self.assertFalse(self.calls)

    def test_existing_corrupt_ccd_and_symlink_are_preserved(self):
        self.assertEqual(self.invoke()[0], 0)
        self.calls.clear()
        ccd = self.data / "components/C01.cif"
        ccd.write_bytes(b"changed")
        status, _, errors = self.invoke()
        self.assertEqual(status, 1)
        self.assertIn("components/C01.cif: SHA-256 differs", errors)
        self.assertEqual(ccd.read_bytes(), b"changed")
        ccd.unlink()
        external = self.root / "external.cif"
        external.write_bytes(self.ccd)
        ccd.symlink_to(external)
        self.assertEqual(self.invoke()[0], 1)
        self.assertTrue(ccd.is_symlink())
        self.assertEqual(external.read_bytes(), self.ccd)
        self.assertFalse(self.calls)

    def test_symlink_directory_is_never_populated(self):
        self.data.mkdir()
        outside = self.root / "outside"
        outside.mkdir()
        (self.data / "structures").symlink_to(outside)
        status, _, errors = self.invoke()
        self.assertEqual(status, 1)
        self.assertIn("structures/", errors)
        self.assertEqual(list(outside.iterdir()), [])

    def test_retry_discards_partial_bytes_and_publishes_only_valid_files(self):
        original = self.open
        fail_url = f"{fetch.RCSB}download/1ABC.cif.gz"
        seen = []

        def flaky(request, timeout):
            if request.full_url == fail_url and not seen:
                seen.append(request.full_url)
                return Response(b"partial", len(self.payloads[fail_url]))
            return original(request, timeout)

        with patch.object(self, "open", side_effect=flaky):
            self.assertEqual(self.invoke("--case", "1ABC_C01")[0], 0)
        self.sleep.assert_called_once_with(1)
        self.assertEqual((self.data / "structures/1ABC.cif.gz").read_bytes(), self.payloads[fail_url])
        self.assertEqual(list(self.data.rglob("*.partial")), [])

    def test_revised_payload_and_permanent_http_error_do_not_retry(self):
        url = f"{fetch.RCSB}ligands/download/C01.cif"
        self.payloads[url] = b"revised"
        status, _, errors = self.invoke("--case", "1ABC_C01")
        self.assertEqual(status, 1)
        self.assertIn("components/C01.cif: SHA-256 differs", errors)
        self.assertFalse((self.data / "components/C01.cif").exists())
        self.assertEqual(self.calls.count(url), 1)
        with patch.object(self, "open", side_effect=HTTPError(url, 404, "Not Found", {}, None)) as opener:
            status, _, errors = self.invoke("--case", "1ABC_C01")
        self.assertEqual(status, 1)
        self.assertIn("404", errors)
        self.assertEqual(opener.call_count, 1)
        self.sleep.assert_not_called()
        self.assertEqual(list(self.data.rglob("*.partial")), [])

    def test_exhausted_retry_leaves_no_archive(self):
        with patch.object(self, "open", side_effect=http.client.RemoteDisconnected()) as opener:
            status, _, _ = self.invoke("--case", "1ABC_C01")
        self.assertEqual(status, 1)
        self.assertEqual(opener.call_count, 2 * fetch.ATTEMPTS)
        self.assertEqual(list(self.data.rglob("*.cif*")), [])
        self.assertEqual(list(self.data.rglob("*.partial")), [])

    def test_destination_created_during_download_is_preserved(self):
        original = os.link

        def racing_link(source, target, **options):
            if target == "C01.cif":
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                             dir_fd=options["dst_dir_fd"])
                with os.fdopen(fd, "wb") as stream:
                    stream.write(b"concurrent content")
            return original(source, target, **options)

        with patch.object(fetch.os, "link", side_effect=racing_link):
            status, _, errors = self.invoke("--case", "1ABC_C01")
        self.assertEqual(status, 1)
        self.assertIn("components/C01.cif: SHA-256 differs", errors)
        self.assertEqual((self.data / "components/C01.cif").read_bytes(), b"concurrent content")
        self.assertEqual(list(self.data.rglob("*.partial")), [])


if __name__ == "__main__":
    unittest.main()
