"""Check the anonymous case mapping and seal a complete external run before scoring."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from zipfile import ZipFile

from . import infer, pack
from research.tributary.kit import digest, load, sha, write


def checked(staging, results):
    manifest = load(results / "manifest.json")
    key = load(staging / "order.json")
    entries = key["entries"]
    packet = staging / "external.zip"
    if not (
        manifest["packet"] == key["packet"] == sha(packet)
        and manifest["runner"] == sha(infer.__file__)
        and manifest["command"] == infer.COMMAND
        and manifest["workers"] == infer.WORKERS
        and manifest["timeout"] == infer.TIMEOUT
        and manifest["cases"] == infer.COUNT
        and manifest["calls"] == sha(results / "calls.jsonl")
        and len(entries) == len(set(map(tuple, entries))) == infer.COUNT
        and Counter(p for p, _ in entries) == pack.SIZES
    ):
        raise ValueError("External packet, order or inference program differs")
    calls = [
        json.loads(row) for row in (results / "calls.jsonl").read_text().splitlines()
    ]
    if [r["number"] for r in calls] != list(range(len(entries))) or Counter(
        r["status"] for r in calls
    ) != manifest["status"]:
        raise ValueError("One outcome required per case")
    predictions = results / "predictions"
    computed = {}
    for i, r in enumerate(calls):
        if (
            not math.isfinite(r["seconds"])
            or r["seconds"] <= 0
            or r["status"] not in {"ok", "timeout", "error", "no_output"}
        ):
            raise ValueError("Unexpected outcome")
        if r["status"] == "ok":
            target = predictions / f"{i}.sdf"
            if (
                r["code"] != 0
                or target.is_symlink()
                or not target.is_file()
                or not target.stat().st_size
                or sha(target) != r["sha256"]
            ):
                raise ValueError("Missing or changed prediction")
            computed[target.name] = r["sha256"]
        elif r["sha256"] is not None:
            raise ValueError("Output attached to a failed command")
    if set(computed) != {s.name for s in predictions.iterdir()}:
        raise ValueError("Unrecorded output")
    return (
        entries,
        calls,
        dict(
            order=sha(staging / "order.json"),
            receipt=sha(results / "manifest.json"),
            predictions=digest(computed),
            **manifest,
        ),
    )


def seal(staging, results, destination):
    _, _, receipt = checked(staging, results)
    write(destination, dict(sealed=datetime.now(timezone.utc).isoformat(), **receipt))
    print(receipt["status"], receipt["predictions"])


def restore(staging, results, seal_file, destination):
    """On the judge only. Reconstitute registered panel layouts, then verify each input."""
    entries, calls, receipt = checked(staging, results)
    saved = load(seal_file)
    saved.pop("sealed")
    if receipt != saved:
        raise ValueError("External submission changed after sealing")
    destination.mkdir(exist_ok=False)
    for p in pack.SIZES:
        base = destination / p
        (base / "inputs").mkdir(parents=True)
        (base / "predictions").mkdir()
        # The matched CPU study used the corrected Astex protein files.
        if p == "astex":
            write(base / "panel.json", dict(panel=p, repaired=True))
        with (base / "roster.csv").open("x", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["target", "status"])
            writer.writerows(
                [name, "included"] for panel, name in entries if p == panel
            )
    with ZipFile(staging / "external.zip") as archive:
        cases = json.loads(archive.read("cases.json"))
        for i, ((panel, name), r, h) in enumerate(
            zip(entries, calls, cases, strict=True)
        ):
            if not name or Path(name).name != name or name in (".", ".."):
                raise ValueError("Bad case name")
            base = destination / panel
            infer.inputs(archive, h, base / "inputs" / name)
            if r["status"] == "ok":
                (base / "predictions" / (name + ".sdf")).write_bytes(
                    (results / "predictions" / f"{i}.sdf").read_bytes()
                )
    roots = pack.manifest(destination, destination)
    if set(roots) != set(map(tuple, entries)):
        raise ValueError("External case mapping")
    print("Verified", len(roots), "registered input triples")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["seal", "restore"])
    for name in ("staging", "results", "seal_file"):
        p.add_argument(name, type=Path)
    p.add_argument("--dest", type=Path)
    a = p.parse_args()
    if a.task == "seal" and a.dest is None:
        seal(a.staging, a.results, a.seal_file)
    elif a.task == "restore" and a.dest is not None:
        restore(a.staging, a.results, a.seal_file, a.dest)
    else:
        p.error("Use --dest only with restore")
