#!/usr/bin/env python3
"""Prepare selected standard protein chains for experimental Fixed Dock use."""

import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import sys
import time


def _digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def _versions():
    versions = {}
    for package in ("gemmi", "numpy", "OpenMM", "pdbfixer"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receptor", type=Path, required=True, help="PDB or PDBx/mmCIF coordinates")
    parser.add_argument("--chain", action="append", required=True, help="author protein chain ID; repeat to retain chains")
    parser.add_argument("--center", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                        help="supplied pocket center in input-frame Å")
    parser.add_argument("--out-dir", type=Path, required=True, help="new output directory")
    parser.add_argument("--omit-heterogen", action="append", default=[], metavar="CHAIN:SEQ:COMP",
                        help="explicit nonmetal, noncovalent residue omission; repeat as needed")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--no-minimization", action="store_true", help="repair only, without OBC2 minimization")
    options.add_argument("--frames-ps", type=int, nargs="+", metavar="PS",
                         help="sample restrained protein snapshots at increasing nonnegative integer times in ps")
    parser.add_argument("--md-platform", choices=("CPU", "OpenCL"),
                        help="OpenMM platform for the optional trajectory (default CPU)")
    args = parser.parse_args(argv)
    if args.md_platform and not args.frames_ps:
        parser.error("--md-platform requires --frames-ps")
    if args.frames_ps and (args.frames_ps[0] < 0 or args.frames_ps != sorted(set(args.frames_ps))):
        parser.error("--frames-ps requires strictly increasing nonnegative integers")
    if not args.receptor.is_file() or args.receptor.suffix.lower() not in {".pdb", ".ent", ".cif", ".mmcif"}:
        parser.error("--receptor must be an existing PDB or mmCIF file")
    if not all(math.isfinite(coordinate) for coordinate in args.center):
        parser.error("--center requires finite coordinates")
    if len(args.chain) != len(set(args.chain)):
        parser.error("each --chain must be distinct")
    if (len(args.omit_heterogen) != len(set(args.omit_heterogen)) or
            any(len(key.split(":")) != 3 for key in args.omit_heterogen)):
        parser.error("each --omit-heterogen must be a distinct CHAIN:SEQ:COMP identity")
    try:
        args.out_dir.mkdir()
    except OSError as error:
        parser.error(f"could not create new output directory: {error}")
    return args


def main(argv=None):
    args = _arguments(argv)
    report = {"status": "running", "input_file": args.receptor.name,
              "center_A": args.center, "requested_author_chains": args.chain,
              "explicit_heterogen_omissions": args.omit_heterogen, "versions": _versions(),
              "platform": "OpenMM CPU", "threads": 1, "pH": 7.0, "outputs": {}, "seconds": {},
              "minimization_status": "not_started" if not args.no_minimization else "not_requested"}
    started = time.perf_counter()
    status = 0
    try:
        report["input_sha256"] = _digest(args.receptor)
        import numpy as np
        from structure import read_selection, write_cif
        begin = time.perf_counter()
        selection = read_selection(args.receptor, args.chain, np.asarray(args.center), args.omit_heterogen)
        report["input_selection"] = selection.audit
        report["seconds"]["parse_and_validate"] = time.perf_counter() - begin
        with (args.out_dir / "original.cif").open("x") as stream:
            write_cif(stream, selection, selection.all_atoms)
        report["outputs"]["original"] = "original.cif"
        from relax import prepare
        prepared = prepare(selection, args.out_dir, report, args.no_minimization)
        if args.frames_ps:
            from snapshots import sample_frames
            sample_frames(selection, *prepared, args.out_dir, report, args.frames_ps, args.md_platform or "CPU")
        report["status"] = "repair_only" if args.no_minimization else "accepted"
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error), **getattr(error, "details", {})}
        if report["minimization_status"] == "running":
            report["minimization_status"] = "failed"
        if report.get("sampling", {}).get("status") == "running":
            report["sampling"]["status"] = "failed"
        print(f"receptor preparation failed: {error}", file=sys.stderr)
        status = 1
    report["seconds"]["wall"] = time.perf_counter() - started
    report["output_sha256"] = {name: _digest(args.out_dir / filename) for name, filename in report["outputs"].items()}
    path = args.out_dir / "quality.json"
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with path.open("x") as stream:
        stream.write(content)
    print(path)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
