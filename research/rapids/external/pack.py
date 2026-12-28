"""Custodian side. Check the original and companion panels, export three inputs only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from docking_benchmarks.evaluate import DATA, COMPANIONS, validate_roster
from docking_benchmarks.fingerprints import ENGINE_FILES

SIZES = dict(astex=1112, posex=463, posebusters=308, wierbowski=178, tide=33)
SIZES.update({"astex-reverse": 488, "redocking": 352})


def fingerprint(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(primary, companions):
    with (DATA / "headwaters/legacy.csv").open(newline="") as stream:
        approved = [
            (r["panel"], r["case"])
            for r in csv.DictReader(stream)
            if r["use"] in ("original", "companion")
            and not r["training_id"]
            and r["reason"] == "historical_benchmark"
        ]
    batches = {}
    for panel, size in SIZES.items():
        base = (companions if panel in COMPANIONS else primary) / panel
        rows = validate_roster(base, panel)
        if len(rows) != size or any(r["status"] != "included" for r in rows):
            raise ValueError(f"Incomplete or changed panel {panel}")
        for row in rows:
            key = row["target"]
            batches[panel, key] = base / "inputs" / key
    if len(batches) != sum(SIZES.values()) or sorted(batches) != sorted(approved):
        raise ValueError("Mismatch with Headwaters historical exclusions")
    return batches


def add(archive, key, data):
    # A fixed timestamp makes the packet digest reproducible with the same zlib.
    archive.writestr(ZipInfo(key), data, compress_type=ZIP_DEFLATED, compresslevel=2)


def pack(primary, companions, dest):
    paths = manifest(primary, companions)
    entries = sorted(paths)
    random.Random(17).shuffle(entries)
    dest.mkdir(parents=True, exist_ok=False)
    packet = dest / "external.zip"
    seen, inputs = set(), []
    with ZipFile(packet, "x") as archive:
        for i in entries:
            rows = []
            for file in ENGINE_FILES:
                b = (paths[i] / file).read_bytes()
                h = hashlib.sha256(b).hexdigest()
                if h not in seen:
                    add(archive, h, b)
                    seen.add(h)
                rows.append(h)
            inputs.append(rows)
        add(archive, "cases.json", json.dumps(inputs).encode())
    with (dest / "order.json").open("x") as f:
        json.dump(dict(entries=entries, packet=fingerprint(packet)), f)
    print(len(entries), "cases", len(seen), "input files", fingerprint(packet))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "companions", "destination"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    pack(a.primary, a.companions, a.destination)
