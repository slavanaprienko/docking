"""Count rotatable bonds in the prepared query conformers for reporting only."""

from argparse import ArgumentParser
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

from benchmarks.box.report import registration
from benchmarks.pareto.study import require

EVIDENCE = Path(__file__).parent / "evidence"
DATA = EVIDENCE / "rotors.csv.gz"
COLUMNS = ("panel", "case", "rotors")
BANDS = ("0–3", "4–7", "8+")


def band(n):
    if type(n) is not int or n < 0:
        raise ValueError("Expected a nonnegative rotatable bond count")
    return BANDS[int(n >= 4) + int(n >= 8)]


def export(inputs, output):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    digests = json.loads((EVIDENCE / "guard.json").read_bytes())["panels"]
    panels = {}
    for panel, digest in digests.items():
        raw = (inputs / panel / "panel.json").read_bytes()
        require(sha256(raw).hexdigest() == digest, "Different input panel")
        panels[panel] = json.loads(raw)["sha256"]
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    for panel, case in sorted(registration()):
        path = f"inputs/{case}/query.sdf"
        query = (inputs / panel / path).read_bytes()
        require(sha256(query).hexdigest() == panels[panel][path], "Different query")
        mol = Chem.MolFromMolBlock(query.decode())
        require(mol is not None, "Unreadable query")
        n = rdMolDescriptors.CalcNumRotatableBonds(Chem.RemoveHs(mol), strict=True)
        writer.writerow((panel, case, n))
    with output.open("xb") as f:
        f.write(gzip.compress(stream.getvalue().encode(), mtime=0))


def load(path=DATA):
    with gzip.open(path, "rt", newline="") as stream:
        table = csv.reader(stream)
        require(tuple(next(table)) == COLUMNS, "Unexpected rotor table columns")
        counts = {}
        for case, row in zip(sorted(registration()), table, strict=True):
            require(len(row) == 3 and tuple(row[:2]) == case, "Unexpected query order")
            n = int(row[2])
            require(n >= 0, "Negative rotor count")
            counts[case] = n
    return counts


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--file", type=Path, default=DATA)
    args = parser.parse_args()
    if args.inputs:
        export(args.inputs, args.file)
    entries = load(args.file)
    for group in BANDS:
        print(group, sum(band(n) == group for n in entries.values()))
