"""Replay a fixed pose-agreement rule with no access to experimental coordinates."""
import argparse
import csv
import json
import math
from pathlib import Path

from .stage import PANELS, sha

THRESHOLD = 1.0
PAIRS = {"tack": ("n16", "n4"), "reach": ("q16", "n16")}


def coordinates(sdf):
    """Read one Trim result in the unchanged query atom order and receptor frame."""
    from rdkit import Chem
    mol = Chem.MolFromMolFile(str(sdf), sanitize=False, removeHs=False)
    if mol is None:
        raise ValueError(f"Unreadable shape: {sdf.name}")
    # No superposition. The poses must agree inside the pocket.
    return tuple(a.GetAtomicNum() for a in mol.GetAtoms()), mol.GetConformer().GetPositions()


def discrepancy(first, second):
    import numpy as np
    if first[0] != second[0]:
        raise ValueError("Mismatched query atom order")
    return float(np.sqrt(np.sum((first[1] - second[1]) ** 2, axis=1).mean()))


def rows(study):
    config = json.loads((study / "study.json").read_text())
    if not (study / "finished").is_file():
        raise ValueError("Complete the measurement before replaying a selector")
    seen = 0
    for panel in PANELS:
        for file in sorted((study / "receipts" / panel).glob("*.json")):
            seen += 1
            key = file.stem
            receipt = json.loads(file.read_text())
            for label, (a, b) in PAIRS.items():
                pair = []
                for code in (a, b):
                    if receipt[code]["status"]:
                        break
                    pose = study / "predictions" / panel / code / (key + ".sdf")
                    if sha(pose) != receipt[code]["files"][code]:
                        raise ValueError("Pose fingerprint mismatch")
                    pair.append(coordinates(pose))
                gap = discrepancy(*pair) if len(pair) == 2 else math.inf
                selected = b if gap <= THRESHOLD else "w1"
                yield dict(panel=panel, case=key, selector=label, selected=selected,
                           gap_A=round(gap, 6) if math.isfinite(gap) else "",
                           seconds_sum=sum(receipt[c]["seconds"] for c in dict.fromkeys((a, b, selected))))
    if seen != config["cases"]:
        raise ValueError("Incomplete receipt set")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = list(rows(args.study))
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
