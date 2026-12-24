"""Isolated query conditioning for bounded Pareto replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from docking.refine import loom, weft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("weft", "loom"))
    parser.add_argument("ligand", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("marker", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    generator = loom if args.method == "loom" else weft
    with np.load(args.marker, allow_pickle=False) as marker:
        result = generator.add_conformers(args.ligand, args.destination, marker["points"], marker["elements"], seed=17)
    args.receipt.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
