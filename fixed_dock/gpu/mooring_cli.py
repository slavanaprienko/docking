"""File interface for the frozen Mooring GPU workflow."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from rdkit import Chem

from fixed_dock.inputs import prepare_library, receptor_input, save_inputs
from fixed_dock.site import cocrystal_coordinates, site_coordinates
from . import mooring


def write_poses(path, mol, title, result, order):
    pose = Chem.Mol(mol)
    pose.SetProp("_Name", str(title))
    conf = pose.GetConformer()
    with Chem.SDWriter(str(path)) as writer:
        for rank, i in enumerate(order, 1):
            for j, point in enumerate(result.poses[i]):
                conf.SetAtomPosition(j, point.tolist())
            pose.SetIntProp("rank", rank)
            pose.SetDoubleProp("pose_score", float(result.scores[i]))
            pose.SetDoubleProp("contest_score", float(result.direct[i]))
            pose.SetDoubleProp("site_overlap", float(result.prior[i]))
            pose.SetDoubleProp("search_energy", float(result.energy[i]))
            writer.write(pose)


def run(args):
    out = args.out_dir.absolute()
    with TemporaryDirectory(prefix="mooring-") as temp:
        work = Path(temp)
        receptor, chain = receptor_input(args.receptor, work, args.chain)
        site = (
            site_coordinates(args.site, heavy_only=args.lodestar, with_elements=args.lodestar)
            if args.site
            else cocrystal_coordinates(receptor, args.cocrystal_instance, with_elements=args.lodestar)
        )
        elements = None
        if args.lodestar:
            site, elements = site
        rows, prepared, tagged = prepare_library(args, work)
        if tagged and args.ligand_protonation == "auto":
            raise ValueError(
                "Mooring requires inferred ligand protonation. Use --ligand-protonation infer."
            )
        backend = mooring.Mooring(
            receptor,
            site,
            chain=chain,
            site_elements=elements,
            device="cuda" if args.device == "cuda" else "cpu",
        )
        out.mkdir(parents=True)
        if args.keep_prepared:
            save_inputs(out, receptor, prepared)
        if not args.scores_only and prepared:
            (out / "poses").mkdir()
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(args.threads)
            for path, row in prepared:
                try:
                    mol, result = backend.predict(path)
                    order = result.order[: args.modes]
                    if not len(order):
                        raise ValueError("No finite ranked result")
                except (ValueError, KeyError, RuntimeError) as exc:
                    row.update(status="no_pose", error=str(exc))
                    continue
                if not args.scores_only:
                    pose = Path("poses") / f"ligand-{row['index']}-poses.sdf"
                    write_poses(out / pose, mol, row["id"], result, order)
                    row["pose_file"] = str(pose)
                row.update(
                    status="docked",
                    heavy_atoms=mol.GetNumAtoms(),
                    score=float(result.scores[order[0]]),
                    poses=len(order),
                )
        finally:
            torch.set_num_threads(previous)
        with (out / "scores.tsv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        report = dict(
            mode="mooring",
            lodestar=args.lodestar,
            device=args.device,
            receptor=str(args.receptor),
            label_chain=chain,
            site=str(args.site) if args.site else None,
            cocrystal_instance=args.cocrystal_instance,
            center=site.mean(0).tolist(),
            site_atoms=len(site),
            requested=len(rows),
            docked=sum(row["status"] == "docked" for row in rows),
            ligand_protonation=args.ligand_protonation,
            score_definition="Within-ligand Contest z-score + 6 * centered site overlap"
            + (" + Lodestar scaffold correction" if args.lodestar else "")
            + " (higher is better)",
            starts=mooring.STARTS,
            steps=mooring.STEPS,
            keep=mooring.KEEP,
            conformer_trials=mooring.SHAPES,
            radius=mooring.RADIUS,
            seed=mooring.SEED,
            placement_trials=mooring.PLACEMENT_TRIALS,
            repair=True,
            modes=args.modes,
            threads=args.threads,
            torch_version=str(torch.__version__),
        )
        if args.device == "cuda":
            report.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
        (out / "run.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    print(
        f"Docked {report['docked']}/{report['requested']} ligands. Results: {out / 'scores.tsv'}"
    )
    return int(report["docked"] != report["requested"])


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--receptor", type=Path, required=True, help="Protein PDB or mmCIF"
    )
    parser.add_argument("--chain", help="PDB author chain or mmCIF label chain")
    site = parser.add_mutually_exclusive_group(required=True)
    site.add_argument(
        "--site", type=Path, help="Positioned independent site molecule SDF, MOL or PDB"
    )
    site.add_argument(
        "--cocrystal-instance",
        help="Independent ligand label chain or author chain:residue",
    )
    parser.add_argument(
        "--ligand",
        type=Path,
        action="append",
        default=[],
        help="Query ligand file, repeatable",
    )
    parser.add_argument(
        "--smiles", action="append", default=[], help="Query SMILES, repeatable"
    )
    parser.add_argument(
        "--ligand-protonation", choices=("auto", "infer"), default="infer"
    )
    parser.add_argument("--lodestar", action="store_true", help="Rerank by shared scaffold with the site molecule")
    parser.add_argument("--regenerate-3d", action="store_true")
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--scores-only", action="store_true")
    parser.add_argument("--keep-prepared", action="store_true")
    parser.add_argument("--modes", type=int, default=9)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cuda", "torch-cpu"), default="cuda")
    args = parser.parse_args(argv)
    if not (args.ligand or args.smiles):
        parser.error("Supply at least one query --ligand or --smiles")
    if args.threads < 1 or not 1 <= args.modes <= mooring.KEEP:
        parser.error(f"Use positive thread counts and 1 to {mooring.KEEP} modes")
    try:
        return run(args)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
    ) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
