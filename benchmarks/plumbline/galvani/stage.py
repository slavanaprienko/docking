"""Copy only receptor inputs, with content hashes in place of case names."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import tarfile
from io import BytesIO


def archive(sources, output):
    seen = set()
    with tarfile.open(output, "x:gz", compresslevel=1) as dest:
        for path in sources:
            if path.name not in ("protein.pdb", "receptor.cif"):
                raise ValueError("Only receptors can enter preparation")
            data = path.read_bytes()
            key = sha256(data).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            item = tarfile.TarInfo(key + path.suffix)
            item.size = len(data)
            item.mode = 0o444
            dest.addfile(item, BytesIO(data))
        if not seen:
            raise ValueError("No receptors found")
    return len(seen)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["panel", "external"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pattern = "*/inputs/*/protein.pdb" if args.kind == "panel" else "*/receptor.cif"
    sources = sorted(args.directory.glob(pattern))
    total = archive(sources, args.output)
    print(f"{total} distinct receptor files from {len(sources)} inputs")
