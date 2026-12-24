"""Run site-conditioned conformer generation with an isolated wall-time limit."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def condition_query(method, ligand, destination, marker, elements, timeout=None):
    from . import loom, weft

    if timeout is None:
        generator = loom if method == "loom" else weft
        return generator.add_conformers(ligand, destination, marker, elements, seed=17)
    ligand, destination = Path(ligand).resolve(), Path(destination).resolve()
    if ligand == destination:
        raise ValueError("Conditioned search requires a separate ligand destination")
    with TemporaryDirectory(prefix="trim-condition-") as tmp:
        marker_path = Path(tmp) / "marker.npz"
        receipt = Path(tmp) / "receipt.json"
        np.savez(marker_path, points=marker, elements=elements)
        try:
            subprocess.run(
                [sys.executable, "-m", "docking.refine.conditioning", method,
                 str(ligand), str(destination), str(marker_path), str(receipt)],
                check=True, timeout=timeout, cwd=ROOT,
            )
        except subprocess.TimeoutExpired:
            destination.unlink(missing_ok=True)
            return None
        except subprocess.CalledProcessError as error:
            destination.unlink(missing_ok=True)
            raise RuntimeError(f"Query conditioning exited with status {error.returncode}") from error
        return json.loads(receipt.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("weft", "loom"))
    parser.add_argument("ligand", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("marker", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    with np.load(args.marker, allow_pickle=False) as marker:
        result = condition_query(args.method, args.ligand, args.destination, marker["points"], marker["elements"])
    args.receipt.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
