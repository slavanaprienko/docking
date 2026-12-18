"""Remove machine-specific ownership and extended metadata from native packages."""

import gzip
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
from tempfile import TemporaryDirectory


def normalize(path):
    """Rebuild the tar headers without extracting any paths on the host."""
    path = Path(path)
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))
    if not 0 <= epoch <= 0xFFFFFFFF:
        raise ValueError("SOURCE_DATE_EPOCH must fit the gzip timestamp")
    entries = {}
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "normalized.tar.gz"
        with tarfile.open(path, "r:gz") as source:
            for item in source:
                name = PurePosixPath(item.name)
                if (name.is_absolute() or not name.parts or ".." in name.parts
                        or "\\" in item.name or name.as_posix() != item.name.rstrip("/")):
                    raise ValueError(f"Invalid archive path {item.name!r}")
                if any(p in ("__MACOSX", ".DS_Store") or p.startswith("._") for p in name.parts):
                    continue
                if name in entries or not (item.isdir() or item.isreg()) or item.issparse():
                    raise ValueError(f"Unexpected or repeated package entry {item.name!r}")
                entries[name] = item
            if not any(t.isreg() for t in entries.values()):
                raise ValueError("No files found in the native archive")
            with staged.open("wb") as stream, \
                    gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=epoch) as gz, \
                    tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as target:
                for name, item in sorted(entries.items()):
                    # Fresh headers clear uid, gid, account names, ACLs, flags and PAX records.
                    entry = tarfile.TarInfo(name.as_posix())
                    entry.mtime = epoch
                    entry.mode = 0o755 if item.isdir() or item.mode & 0o111 else 0o644
                    if item.isdir():
                        entry.type = tarfile.DIRTYPE
                        target.addfile(entry)
                    else:
                        entry.size = item.size
                        with source.extractfile(item) as data:
                            target.addfile(entry, data)
        with tarfile.open(staged, "r:gz") as check:
            items = check.getmembers()
            if len(items) != len(entries) or any(
                    m.uid or m.gid or m.uname or m.gname or m.pax_headers for m in items):
                raise ValueError("Native archive metadata verification failed")
        os.replace(staged, path)


if __name__ == "__main__":
    normalize(sys.argv[1])
