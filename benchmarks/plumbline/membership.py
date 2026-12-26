"""Reconstruct training lists and compare their digests with the fit receipts.

Only eligibility flags are exported. Pair IDs and their train/validation split
come from the frozen roster. Validation rows never appear in the export.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from .generate import ROSTER, roster

# The first two rigid force fits predate the explicit projection field.
RIGID_RECEIPT = {
    "parameters",
    "ridge",
    "roster",
    "limit",
    "train",
    "poses",
    "skipped",
    "selection",
}


def eligible(row, *, root, mixed=False):
    if row["split"] != "train":
        raise ValueError("Cannot use validation data to reconstruct training")
    pair = row["pair"]
    path = root / ("candidates" if mixed else "pools") / (pair + ".npz")
    if not path.is_file():
        return 0, 0
    with np.load(path) as record:
        if str(record["pair"]) != pair:
            raise ValueError("Mismatched training archive")
        rmsd = record["labels"][1] if mixed else record["rmsd"]
    if rmsd.ndim != 1 or not len(rmsd) or not np.isfinite(rmsd).all():
        raise ValueError("Invalid training distances")
    score = len(rmsd) >= 2 and rmsd.min() <= 4.0 and np.ptp(rmsd) >= 0.25
    if mixed:
        return int(score), int(score and rmsd.min() <= 2 < rmsd.max())
    if not (root / "features" / path.name).is_file():
        raise ValueError("Missing contact matrix for an archived pool")
    return int(score), int(rmsd.min() <= 3.3)


def training(limit):
    rows = roster()
    if type(limit) is not int or not 1 <= limit <= len(rows):
        raise ValueError("Invalid training prefix")
    return [(i, r) for i, r in enumerate(rows[:limit]) if r["split"] == "train"]


def header(mixed):
    return ("index", "nominated", "margin") if mixed else ("index", "energy", "force")


def export(path, root, *, limit, mixed, workers):
    rows = training(limit)
    lookup = partial(eligible, root=root, mixed=mixed)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(header(mixed))
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(rows), 512):
            block = rows[start : start + 512]
            choices = pool.map(lookup, (row for _, row in block))
            for (i, _), bits in zip(block, choices, strict=True):
                writer.writerow([i, *bits])
    with path.open("xb") as f:
        f.write(gzip.compress(text.getvalue().encode(), mtime=0))


def selection(path, *, mixed, limit):
    labels = header(mixed)
    choices = {key: [] for key in labels[1:]}
    with gzip.open(path, "rt", newline="") as f:
        data = csv.reader(f)
        if tuple(next(data)) != labels:
            raise ValueError("Unexpected training columns")
        for (index, row), (i, a, b) in zip(training(limit), data, strict=True):
            if str(index) != i or a not in ("0", "1") or b not in ("0", "1"):
                raise ValueError("Invalid training position or decision")
            if mixed and b > a:
                raise ValueError("A margin example lacks a nomination")
            for label, bit in zip(labels[1:], (a, b), strict=True):
                if bit == "1":
                    choices[label].append((index, row["pair"]))
    return choices


def field_selection(path, limit):
    """Read one inclusion bit per training row of the force experiment."""
    bits = path.read_text(encoding="ascii").removesuffix("\n")
    if not bits or set(bits) - {"0", "1"}:
        raise ValueError("Expected one bit per training example")
    return {
        "force": [
            (i, r["pair"])
            for (i, r), flag in zip(training(limit), bits, strict=True)
            if flag == "1"
        ]
    }


def verify(choices, receipt):
    if receipt.get("registered", receipt.get("roster")) != ROSTER:
        raise ValueError("Different training roster")
    if "criterion" in receipt:
        targets = {
            "pennant": "margin",
            "vernier": "margin",
            "vote_after_two_flexible_updates": "nominated",
        }
        if receipt["criterion"] not in targets:
            raise ValueError("Unknown nomination criterion")
        label = targets[receipt["criterion"]]
    else:
        rigid = set(receipt) == RIGID_RECEIPT and receipt["parameters"] == 68
        label = "force" if rigid or "projection" in receipt else "energy"
    if label not in choices:
        raise ValueError(f"Missing eligibility flags for {label}")
    keys = [k for i, k in choices[label] if i < receipt["limit"]]
    digest = sha256("\n".join(keys).encode()).hexdigest()
    if not keys or len(keys) != receipt["train"] or digest != receipt["selection"]:
        raise ValueError("Training membership does not match the recorded fit")
    return label, len(keys)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("receipts", nargs="*", type=Path)
    p.add_argument("--source", type=Path)
    panel = p.add_mutually_exclusive_group()
    panel.add_argument("--mixed", action="store_true")
    panel.add_argument("--field", action="store_true", help="Read the Astrolabe membership bits")
    p.add_argument("--limit", type=int, default=44628)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.source is not None and args.field:
        p.error("The field fit records its own membership during optimization")
    if args.source is not None:
        export(
            args.file,
            args.source,
            limit=args.limit,
            mixed=args.mixed,
            workers=args.workers,
        )
    entries = (
        field_selection(args.file, args.limit)
        if args.field
        else selection(args.file, mixed=args.mixed, limit=args.limit)
    )
    for key, pairs in entries.items():
        print(key, len(pairs))
    for filename in args.receipts:
        print(filename.name, *verify(entries, json.loads(filename.read_bytes())))
