"""Reconstruct the two Headwaters evaluation archives without a Git checkout."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import tarfile

from .kit import load

ROOT = Path(__file__).resolve().parents[2]
METADATA = "docking/__init__.py"
DISPATCH = "docking/cli.py"


def snapshot(record, files, root=ROOT):
    """Use the original package metadata and dispatcher, and the live inference code."""
    if set(record["files"]) != set(files):
        raise ValueError("Different runtime file list")
    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as out:
        for name in sorted(files):
            path = root / name
            if name in (METADATA, DISPATCH):
                path = root / "research/tributary/evidence/runtime" / (name + ".txt")
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != record["files"][name]:
                raise ValueError(f"Changed evaluation file {name}")
            if name == METADATA:
                # Only the release number may differ in Jade's package initializer.
                live = (root / name).read_bytes()
                old = re.search(rb'^__version__ = "[0-9.]+"$', raw, re.MULTILINE)
                if (
                    not old
                    or re.sub(
                        rb'^__version__ = "[0-9.]+"$', old[0], live, flags=re.MULTILINE
                    )
                    != raw
                ):
                    raise ValueError("Unexpected code in package initializer")
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            member.mode = 0o755 if name.startswith("bin/") else 0o644
            out.addfile(member, BytesIO(raw))
    data = buffer.getvalue()
    if sha256(data).hexdigest() != record["archive_sha256"]:
        raise ValueError("Reconstructed archive does not match evaluation")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["jade", "tributary"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.study == "jade":
        from research.rapids.validation.freeze import FILES

        folder = "rapids"
    else:
        from .validation.freeze import FILES

        folder = "tributary"
    proof = load(ROOT / "research" / folder / "evidence/freeze.json")
    archive = snapshot(proof, FILES)
    with args.output.open("xb") as stream:
        stream.write(archive)
    print(proof["archive_sha256"], args.output)
