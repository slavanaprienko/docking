"""Run Fixed Dock on PDB, mmCIF, and common ligand file formats."""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .inputs import prepare_library, receptor_input, save_inputs
from .receptor import pocket_center
from benchmarks.dock_shortlist import apply_site_manifest, pocket_center as predicted_center


def native_binary(explicit):
    if explicit:
        path = explicit.resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Expected a native executable at {path}.")
        return str(path)
    local = Path(__file__).resolve().parents[1] / "build" / "fixed-dock"
    binary = local if local.is_file() else shutil.which("fixed-dock")
    if binary is None:
        raise ValueError("Build the native engine into build/ or supply --native /path/to/fixed-dock.")
    return str(binary)


def dock(args):
    binary = None
    if args.device == "cpu":
        binary = native_binary(args.native)
    else:
        try:
            from .gpu.cli import Backend
        except ImportError as exc:
            raise RuntimeError(f"Install the optional PyTorch backend dependencies ({exc}).") from exc
        backend = Backend(args)
    if args.site_manifest:
        apply_site_manifest(args)
    source = args.receptor
    out = args.out_dir.absolute()
    with TemporaryDirectory(prefix="fixed-dock-") as temporary:
        work = Path(temporary)
        args.receptor, args.chain = receptor_input(source, work, args.chain)
        if args.predicted_pockets is not None:
            center = predicted_center(args)
        else:
            center = pocket_center(args.receptor, args.chain, args.center, args.cocrystal_instance,
                                   args.site_residues)
        if not all(math.isfinite(x) for x in (*center, *args.size)) or min(args.size) <= 0:
            raise ValueError("Use a finite center and positive box widths in angstroms.")
        rows, prepared, tagged = prepare_library(args, work)

        if binary is None:
            backend.prepare(args, tagged)
        out.mkdir(parents=True)
        if args.keep_prepared:
            save_inputs(out, args.receptor, prepared)
        rc = None
        if binary is None:
            backend.run(args, prepared, center, out)
        elif prepared:
            paths = work / "ligands.txt"
            paths.write_text("".join(f"{path}\n" for path, _ in prepared))
            command = [binary, "--receptor", str(args.receptor), "--ligand-list", str(paths), "--scores-out", "-",
                       "--center", *map(str, center), "--size", *map(str, args.size),
                       "--seed", str(args.seed), "--threads", str(args.threads), "--modes", str(args.modes)]
            if tagged or args.ligand_protonation != "auto":
                command.extend(("--ligand-protonation", args.ligand_protonation))
            for flag, value in (("--chain", args.chain), ("--grid-cache", args.grid_cache),
                                ("--score-weights", args.score_weights), ("--pose-ranker", args.pose_ranker)):
                if value is not None:
                    command.extend((flag, str(value)))
            if args.preset:
                command.append("--" + args.preset)
            else:
                command.extend(("--starts", str(args.starts), "--box-restart", str(args.box_restart)))
            if args.relax_box:
                command.append("--relax-box")
            if args.diverse_conformers:
                command.append("--diverse-conformers")
            if args.staged:
                command.append("--staged")
            if not args.scores_only:
                command.extend(("--out-dir", str(out / "poses")))
            with (out / "native.tsv").open("w") as stdout, (out / "native.log").open("w") as stderr:
                rc = subprocess.run(command, stdout=stdout, stderr=stderr, check=False).returncode
            with (out / "native.tsv").open() as stream:
                for expected, result in enumerate(csv.DictReader(stream, delimiter="\t"), 1):
                    path, row = prepared[expected - 1]
                    if result["index"] != str(expected) or result["ligand"] != path.stem:
                        raise ValueError("Native score rows do not match the prepared ligand order.")
                    row.update(heavy_atoms=result["heavy_atoms"], score=result["score"],
                               poses=result.get("poses", ""))
                    if result["score"] == "NA":
                        row.update(status="no_pose", error="No native pose fit inside the box.")
                    else:
                        row["status"] = "docked"
                        if not args.scores_only:
                            pose = Path("poses") / f"ligand-{expected}-poses.cif"
                            if not (out / pose).is_file():
                                raise ValueError(f"Missing native pose file {pose}.")
                            row["pose_file"] = str(pose)
            for _, row in prepared:
                if row["status"] == "not_scored":
                    row["error"] = "The native run stopped before scoring this ligand. See native.log."

        with (out / "scores.tsv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        report = dict(receptor=str(source), native=binary, label_chain=args.chain, center=center, size=args.size,
                      threads=args.threads, seed=args.seed, requested=len(rows),
                      ligand_protonation=args.ligand_protonation, tagged_inputs=tagged,
                      search_preset=args.preset, modes=args.modes, staged=args.staged,
                      starts=args.starts, box_restart=args.box_restart,
                      basin_restart={"thorough": 128, "iterative": 1536}.get(args.preset, 0),
                      relax_box=args.relax_box or bool(args.preset),
                      diverse_conformers=args.diverse_conformers or bool(args.preset),
                      score_weights=str(args.score_weights) if args.score_weights else None,
                      pose_ranker=str(args.pose_ranker) if args.pose_ranker else None,
                      docked=sum(row["status"] == "docked" for row in rows), native_exit=rc)
        report["device"] = args.device
        if binary is None:
            report.update(backend.metadata)
        (out / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Docked {report['docked']}/{report['requested']} ligands. Results: {out / 'scores.tsv'}")
    return int(report["docked"] != report["requested"] or rc not in (None, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "torch-cpu"), default="cpu",
                        help="Native CPU (default), experimental CUDA, or PyTorch CPU for testing")
    parser.add_argument("--receptor", type=Path, help="Protein PDB or mmCIF")
    parser.add_argument("--chain", help="PDB author chain or mmCIF label chain")
    parser.add_argument("--ligand", type=Path, action="append", default=[], help="Ligand file, repeatable")
    parser.add_argument("--ligand-protonation", choices=("auto", "infer", "supplied"), default="auto",
                        help="Use tagged CCD states by default, infer common basic groups, or keep supplied states")
    parser.add_argument("--smiles", action="append", default=[], help="Literal SMILES, repeatable")
    pocket = parser.add_mutually_exclusive_group(required=True)
    pocket.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"))
    pocket.add_argument("--site-residues", nargs="+", metavar="LABEL_SEQ_ID")
    pocket.add_argument("--cocrystal-instance", metavar="LIGAND", help="Ligand label chain or author chain:residue")
    pocket.add_argument("--predicted-pockets", type=Path, help="P2Rank predictions CSV")
    pocket.add_argument("--site-manifest", type=Path, help="site.json from predict_site.py")
    parser.add_argument("--pocket-rank", type=int, default=1)
    parser.add_argument("--size", type=float, nargs=3, default=[20.0] * 3)
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for poses and score tables")
    parser.add_argument("--scores-only", action="store_true")
    parser.add_argument("--keep-prepared", action="store_true", help="Save converted receptor and ligand library")
    parser.add_argument("--regenerate-3d", action="store_true", help="Embed supplied ligand structures afresh")
    parser.add_argument("--native", type=Path, help="Path to the fixed-dock executable")
    parser.add_argument("--grid-cache", type=Path)
    parser.add_argument("--score-weights", type=Path)
    parser.add_argument("--pose-ranker", type=Path,
                        help="Select poses with an FDPOSE1 model. Implies --thorough unless --iterative is set.")
    presets = parser.add_mutually_exclusive_group()
    presets.add_argument("--thorough", dest="preset", action="store_const", const="thorough",
                         help="Expand conformer sampling and refinement to up to 1,152 starts per ligand")
    presets.add_argument("--iterative", dest="preset", action="store_const", const="iterative",
                         help="Run independent basin walks with up to 2,560 refinements per ligand")
    parser.add_argument("--starts", type=int, help="Primary search budget (96 native, 256 PyTorch)")
    parser.add_argument("--box-restart", type=int,
                        help="Additional refinements from rotations at the pocket center")
    parser.add_argument("--relax-box", action="store_true",
                        help="Let box restart placements move up to 3 angstroms before selection")
    parser.add_argument("--diverse-conformers", action="store_true",
                        help="Include more varied ligand shapes alongside low-strain conformers")
    parser.add_argument("--staged", action="store_true",
                        help="Probe more primary placements briefly and refine promising ones")
    parser.add_argument("--modes", type=int, default=9)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not args.ligand and not args.smiles:
        parser.error("Supply at least one --ligand or --smiles.")
    if args.site_manifest and (args.receptor is not None or args.chain is not None):
        parser.error("--site-manifest supplies the receptor and chain.")
    if not args.site_manifest and args.receptor is None:
        parser.error("Supply --receptor or --site-manifest.")
    if args.site_residues and args.chain is None:
        parser.error("--site-residues requires --chain.")
    if args.pose_ranker and not args.preset:
        args.preset = "thorough"
    if args.preset:
        if args.starts is not None or args.box_restart is not None or args.staged:
            parser.error("The preset sets the search budget. Omit --starts, --box-restart and --staged.")
        args.starts, args.box_restart = 768, 256
    else:
        if args.starts is None:
            args.starts = 96 if args.device == "cpu" else 256
        args.box_restart = 0 if args.box_restart is None else args.box_restart
    if min(args.threads, args.modes, args.pocket_rank, args.starts) < 1 or args.seed < 0:
        parser.error("Use positive thread, mode, pocket rank, and start counts and a nonnegative seed.")
    if args.relax_box and not args.box_restart:
        parser.error("--relax-box requires a positive --box-restart.")
    if args.box_restart < 0 or args.starts + args.box_restart > 100000:
        parser.error("Use nonnegative --box-restart and at most 100000 total starts.")
    try:
        return dock(args)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, AttributeError) as error:
        parser.exit(2, f"fixed-dock: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
