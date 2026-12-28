"""Predict one pose with the Truss energy and a user-supplied search box."""

import argparse
import json
from pathlib import Path

from .truss import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, help_text in (
        ("model", "frozen Truss coefficients (JSON)"),
        ("protein", "protein structure (PDB)"),
        ("query", "single input conformer (SDF)"),
        ("box", "search box (JSON)"),
        ("out", "new file for the predicted pose (SDF)"),
    ):
        parser.add_argument(name, type=Path, help=help_text)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Output file already exists")
    pose = predict(
        a.protein.read_bytes(),
        a.query.read_bytes(),
        a.box.read_bytes(),
        json.loads(a.model.read_bytes()),
    )
    with a.out.open("x", encoding="utf-8") as f:
        f.write(pose)


if __name__ == "__main__":
    main()
