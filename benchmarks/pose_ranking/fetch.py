"""Fetch or verify the registered human pose-ranking development inputs."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import errno
import gzip
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import time
import zlib
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROSTER = Path(__file__).with_name("development.json")
RCSB = "https://files.rcsb.org/"
CHUNK = 256 * 1024
MAX_DOWNLOAD = 16 * 1024 * 1024
MAX_UNCOMPRESSED = 128 * 1024 * 1024
ATTEMPTS = 3
TIMEOUT = 20
ATTEMPT_SECONDS = 60
RETRY_HTTP = {408, 429, 500, 502, 503, 504}
RETRY_ERRNO = {errno.ECONNRESET, errno.ECONNABORTED, errno.ECONNREFUSED,
               errno.ETIMEDOUT, errno.ENETUNREACH, errno.EHOSTUNREACH}


@dataclass(frozen=True)
class Archive:
    folder: str
    name: str
    url: str
    sha256: str
    compressed: bool


def registered_archives(cases):
    rows = json.loads(ROSTER.read_text(encoding="utf-8"))["items"]
    requested = set(cases or ())
    unknown = requested - {row["directory"] for row in rows}
    if unknown:
        raise ValueError("Unknown development case(s): " + ", ".join(sorted(unknown)))
    selected = [row for row in rows if not requested or row["directory"] in requested]
    archives = {}
    for row in selected:
        entry, component = row["entry"], row["component"]
        if (not re.fullmatch(r"[0-9][A-Z0-9]{3}", entry)
                or not re.fullmatch(r"[A-Z0-9]{1,5}", component)
                or row["directory"] != f"{entry}_{component}"):
            raise ValueError(f"Invalid development identifier in {row['directory']!r}")
        for folder, name, endpoint, digest, compressed in (
            ("structures", f"{entry}.cif.gz", "download/", row["structure_sha256"], True),
            ("components", f"{component}.cif", "ligands/download/", row["ccd_sha256"], False),
        ):
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError(f"Invalid registered digest for {name}")
            archive = Archive(folder, name, RCSB + endpoint + name, digest, compressed)
            if archives.setdefault((folder, name), archive) != archive:
                raise ValueError(f"Conflicting registered digests for {name}")
    return len(selected), tuple(archives.values())


@contextmanager
def directory(path, create=False, parent=None):
    """Pin a real directory so later file access never follows a symlink."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    except FileNotFoundError:
        if not create:
            raise
        try:
            os.mkdir(path, dir_fd=parent)
        except FileExistsError:
            pass
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def data_directory(path, create):
    absolute = Path(os.path.abspath(path))

    with ExitStack() as stack:
        fd = stack.enter_context(directory(absolute.anchor))
        for part in absolute.parts[1:]:
            fd = stack.enter_context(directory(part, create, fd))
        yield fd


def verify(stream, archive):
    size = os.fstat(stream.fileno()).st_size
    if size > MAX_DOWNLOAD:
        raise ValueError(f"Archive exceeds {MAX_DOWNLOAD} bytes")
    digest = hashlib.sha256()
    total = 0
    if archive.compressed:
        decoded = gzip.GzipFile(fileobj=stream, mode="rb")
    else:
        decoded = nullcontext(stream)
    with decoded as contents:
        while chunk := contents.read(CHUNK):
            total += len(chunk)
            if total > MAX_UNCOMPRESSED:
                raise ValueError(f"Decoded archive exceeds {MAX_UNCOMPRESSED} bytes")
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != archive.sha256:
        raise ValueError(f"SHA-256 differs from the registered version "
                         f"(expected {archive.sha256}, got {actual})")


def verify_existing(folder, archive):
    fd = os.open(archive.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("Expected a regular file")
    with os.fdopen(fd, "rb") as stream:
        verify(stream, archive)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def download(url, stream):
    deadline = time.monotonic() + ATTEMPT_SECONDS
    request = Request(url, headers={"User-Agent": "fixed-dock-development-fetch/1",
                                    "Accept-Encoding": "identity"})
    with build_opener(NoRedirect()).open(request, timeout=TIMEOUT) as response:
        declared = response.headers.get("Content-Length")
        if declared is not None:
            declared = int(declared)
            if not 0 <= declared <= MAX_DOWNLOAD:
                raise ValueError(f"Download exceeds {MAX_DOWNLOAD} bytes")
        total = 0
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError("Download time limit exceeded")
            chunk = response.read1(CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_DOWNLOAD:
                raise ValueError(f"Download exceeds {MAX_DOWNLOAD} bytes")
            stream.write(chunk)
        if declared is not None and total != declared:
            raise http.client.IncompleteRead(b"", declared - total)


def transient(error):
    if isinstance(error, HTTPError):
        return error.code in RETRY_HTTP
    if isinstance(error, URLError):
        error = error.reason
    return (isinstance(error, (TimeoutError, http.client.IncompleteRead, http.client.RemoteDisconnected))
            or isinstance(error, OSError) and error.errno in RETRY_ERRNO)


def fetch_archive(folder, archive, check_only):
    try:
        verify_existing(folder, archive)
    except FileNotFoundError:
        if check_only:
            return "missing"
    else:
        return "verified"

    temporary = f".{archive.name}.{secrets.token_hex(8)}.partial"
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600, dir_fd=folder)
    try:
        with os.fdopen(fd, "w+b") as stream:
            for attempt in range(ATTEMPTS):
                try:
                    download(archive.url, stream)
                    break
                except (OSError, http.client.HTTPException) as error:
                    if isinstance(error, HTTPError):
                        error.close()
                    if attempt == ATTEMPTS - 1 or not transient(error):
                        raise
                    stream.seek(0)
                    stream.truncate()
                    time.sleep(2 ** attempt)
            stream.flush()
            stream.seek(0)
            verify(stream, archive)
        # Publish only verified bytes and only when the final path is absent.
        try:
            os.link(temporary, archive.name, src_dir_fd=folder, dst_dir_fd=folder,
                    follow_symlinks=False)
        except FileExistsError:
            verify_existing(folder, archive)
            return "verified"
        return "downloaded"
    finally:
        os.unlink(temporary, dir_fd=folder)


def process(root, archives, check_only):
    counts = Counter()
    for folder in ("structures", "components"):
        requested = [item for item in archives if item.folder == folder]
        if not requested:
            continue
        try:
            with directory(folder, not check_only, root) as fd:
                for item in requested:
                    try:
                        result = fetch_archive(fd, item, check_only)
                    except (OSError, ValueError, EOFError, zlib.error, http.client.HTTPException) as error:
                        result = "failed"
                        print(f"{folder}/{item.name}: {error}", file=sys.stderr)
                    if result == "missing":
                        print(f"{folder}/{item.name}: missing", file=sys.stderr)
                    counts[result] += 1
        except FileNotFoundError:
            counts["missing"] += len(requested)
            print(f"{folder}/: missing ({len(requested)} files)", file=sys.stderr)
        except OSError as error:
            counts["failed"] += len(requested)
            print(f"{folder}/: {error} ({len(requested)} files)", file=sys.stderr)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory for structures/ and components/")
    parser.add_argument("--case", action="append", help="Registered PDB_CCD key, repeatable")
    parser.add_argument("--check-only", action="store_true", help="Verify local files without writing or downloading")
    args = parser.parse_args(argv)
    try:
        cases, archives = registered_archives(args.case)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    try:
        with data_directory(args.data, not args.check_only) as root:
            counts = process(root, archives, args.check_only)
    except OSError as error:
        kind = "missing" if isinstance(error, FileNotFoundError) else "failed"
        counts = Counter({kind: len(archives)})
        print(f"{args.data}: {error}", file=sys.stderr)
    print(f"{cases} registered cases, {len(archives)} distinct files. "
          f"Verified {counts['verified']}, downloaded {counts['downloaded']}, "
          f"missing {counts['missing']}, failed {counts['failed']}.")
    return int(bool(counts["missing"] or counts["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
