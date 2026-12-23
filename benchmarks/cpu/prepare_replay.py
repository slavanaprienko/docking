"""Pack the frozen CPU replay inputs without accessing reference poses or results."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile


COUNTS = {("astex", 0): 235, ("astex", 1): 877, ("posebusters", 0): 308,
          ("wierbowski", 1): 178, ("tide", 1): 33, ("posex", 1): 463}
ALIGNDOCK_COUNTS = {("aligndock", 1): 369}
REPLAY_COUNTS = {**COUNTS, **ALIGNDOCK_COUNTS}


def token(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Invalid case identifier {value!r}")
    return value


def sources(frontier, harbor):
    """Yield panel metadata and the explicitly permitted prepared input paths."""
    for row in json.loads((frontier / "roster.json").read_text()):
        panel, key, site = token(row["panel"]), token(row["key"]), row["site"]
        if panel == "posex" or (panel, site) not in COUNTS:
            raise ValueError(f"Unexpected frontier stratum {panel}/{site}")
        directory = frontier / "inputs" / panel / key
        names = ["protein.pdb", "query.sdf", "box.json"]
        if site:
            names.append("site.sdf")
        yield dict(panel=panel, key=key, site=site), {name: directory / name for name in names}

    for key in json.loads((harbor / "roster.json").read_text()):
        key = token(key)
        entry = key[:4]
        directory = harbor / "cases" / entry / entry
        yield dict(panel="posex", key=key, site=1), {
            "protein.pdb": directory / f"{entry}_protein_processed.pdb",
            "site.sdf": directory / f"{entry}_ligand.sdf",
            "query.sdf": harbor / "starts" / f"{key}.sdf",
        }


def aligndock_sources(frontier):
    """Yield only the independent occupied-site AlignDockBench inputs."""
    for row in json.loads((frontier / "aligndock-roster.json").read_text()):
        panel, key, site = token(row["panel"]), token(row["key"]), row["site"]
        if (panel, site) not in ALIGNDOCK_COUNTS or row["failed"]:
            raise ValueError(f"Unexpected AlignDockBench case {panel}/{key}")
        directory = frontier / "inputs" / panel / key
        yield dict(panel=panel, key=key, site=site), {
            name: directory / name for name in ("protein.pdb", "query.sdf", "site.sdf")}


def add_bytes(archive, name, data, previous=None):
    info = tarfile.TarInfo(name)
    info.mode = 0o644
    if previous is not None:
        info.type = tarfile.LNKTYPE
        info.linkname = previous
        archive.addfile(info)
    else:
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))


def pack(rows, output):
    """Keep source bytes exactly and hardlink identical files within the archive."""
    roster, checksums, seen, identities = [], [], {}, set()
    file_count = original_bytes = unique_bytes = 0
    with output.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w|", format=tarfile.PAX_FORMAT) as archive:
            for row, files in rows:
                panel, key = row["panel"], row["key"]
                identity = (panel, key)
                if identity in identities:
                    raise ValueError(f"Duplicate case {panel}/{key}")
                identities.add(identity)
                roster.append(row)
                for name, source in sorted(files.items()):
                    data = source.read_bytes()
                    if not data:
                        raise ValueError(f"Empty input {source}")
                    path = f"inputs/{panel}/{key}/{name}"
                    digest = hashlib.sha256(data).hexdigest()
                    previous = seen.get(digest)
                    add_bytes(archive, path, data, previous)
                    if previous is None:
                        seen[digest] = path
                        unique_bytes += len(data)
                    original_bytes += len(data)
                    file_count += 1
                    checksums.append(f"{digest}  {path}\n")
            add_bytes(archive, "roster.json", (json.dumps(roster, indent=2) + "\n").encode())
            add_bytes(archive, "inputs.sha256", "".join(checksums).encode())
    return dict(cases=len(roster), files=file_count, unique_files=len(seen),
                original_bytes=original_bytes, unique_bytes=unique_bytes, archive_bytes=output.stat().st_size)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier", type=Path, required=True, help="Frozen frontier directory containing roster.json and inputs/")
    parser.add_argument("--harbor", type=Path, help="Frozen PoseX directory containing roster.json, cases/ and starts/")
    parser.add_argument("--aligndock", action="store_true", help="Pack the separate 369-case AlignDockBench roster")
    parser.add_argument("--output", type=Path, required=True, help="New .tar.gz archive")
    args = parser.parse_args(argv)
    if args.aligndock:
        rows = list(aligndock_sources(args.frontier))
        expected = ALIGNDOCK_COUNTS
    else:
        if args.harbor is None:
            parser.error("--harbor is required for the main frozen replay")
        rows = list(sources(args.frontier, args.harbor))
        expected = COUNTS
    counts = {group: sum((row["panel"], row["site"]) == group for row, _ in rows) for group in expected}
    if counts != expected or len(rows) != sum(expected.values()):
        parser.error(f"Frozen panel counts differ: {counts}")
    if args.output.exists():
        parser.error("Choose a new archive path")
    temporary = args.output.with_name(args.output.name + ".partial")
    if temporary.exists():
        parser.error(f"An unfinished archive exists at {temporary}")
    try:
        receipt = pack(rows, temporary)
        temporary.rename(args.output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
