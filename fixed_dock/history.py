"""Prepare a pocket once and use earlier bound ligands to rank new poses."""

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from rdkit import Chem, rdBase

from benchmarks.pose_ranking.archive import predict, predict_guided
from benchmarks.pose_ranking.history import guide_mappings, plan_history, rank_prepared
from benchmarks.run import ATOM_FIELDS, place, read_ccd_block
from .inputs import Record, heavy_graph, prepare_library, save_inputs, supplied_protonation
from .residue_contacts import overlap_scores
from .templates import digest, load_contacts, load_pocket, prepare


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RANKER = ROOT / "benchmarks/weights/pose-pool.fdpose"


def exporter(explicit):
    name = "fixed-dock-pose-archive"
    if explicit:
        path = explicit
    else:
        path = ROOT / "build" / name
        if not path.is_file() and shutil.which(name):
            path = Path(shutil.which(name))
    if not path.is_file():
        raise ValueError(f"Run cmake --build build --target {name} or supply --archive-binary PATH")
    return path.resolve()


def write_poses(out, row, graph, archive, indices):
    """The native archive stores only heavy atoms. Keep those coordinates in both formats."""
    name = "candidate_" + str(row["index"])
    target = out / "poses" / f"ligand-{row['index']}-poses.cif"
    doc = gemmi.cif.Document()
    block = doc.add_new_block("fixed_dock")
    block.set_pair("_fixed_dock_archive.heavy_only", "yes")
    scores = block.init_loop("_fixed_dock_pose.", ["model_id", "score", "candidate_index"])
    for model, idx in enumerate(indices, 1):
        scores.add_row([str(model), f"{float(archive['native_energy'][idx]):.9g}", str(idx)])
    # Adding a loop can invalidate earlier loop handles in Gemmi.
    positions = block.init_loop("_atom_site.", ["id", *ATOM_FIELDS, "auth_comp_id", "auth_atom_id",
                                                 "B_iso_or_equiv"])
    serial = 0
    with Chem.SDWriter(str(target.with_suffix(".sdf"))) as writer:
        for model, idx in enumerate(indices, 1):
            points = archive["poses_A"][idx]
            energy = float(archive["native_energy"][idx])
            placed = place(graph, points.astype(float))
            placed.SetProp("_Name", " ".join(row["id"].splitlines()))
            placed.SetIntProp("fixed_dock_rank", model)
            placed.SetDoubleProp("fixed_dock_native_score", energy)
            placed.SetIntProp("fixed_dock_candidate_index", int(idx))
            writer.write(placed)
            for atom, xyz in zip(graph.GetAtoms(), points, strict=True):
                serial += 1
                label = gemmi.cif.quote(atom.GetProp("ccd_name"))
                positions.add_row([str(serial), "HETATM", atom.GetSymbol().upper(), label, name, "A",
                                   "1", ".", ".", *(f"{x:.9g}" for x in xyz), "1", str(model), "A",
                                   "1", "?", name, label, "0"])
    doc.write_file(str(target))
    row.update(score=f"{float(archive['native_energy'][indices[0]]):.9g}", poses=len(indices),
               pose_file=str(target.relative_to(out)), status="docked")


def search(binary, receptor, file, profile, plan, args):
    """Run the complete base search even when the pocket supplies a usable guide."""
    mappings = guide_mappings(plan) if args.guided else []
    inputs = (binary, receptor, file, profile["center"], profile["size"])
    options = dict(chain=profile["label_chain"] or "", seed=args.seed, ranker=args.pose_ranker,
                   timeout=args.timeout)
    if mappings:
        base, arms = predict_guided(*inputs, mappings=mappings, arms="release", **options)
        archive = arms["release"]
        archive["baseline_indices"] = base["baseline_indices"]
    else:
        base = archive = predict(*inputs, **options)
    details = dict(base_pool=len(base["poses_A"]), base_learned_order=base["ranked_indices"].tolist(),
                   guide_maps=len(mappings), guided_starts=archive.get("starts", 0),
                   added_poses=len(archive["poses_A"]) - len(base["poses_A"]))
    return archive, details


def run(args):
    binary = exporter(args.archive_binary)
    receptor, profile, templates = load_pocket(args.pocket)
    if args.contact_prior:
        protein, library = load_contacts(args.pocket, profile, receptor)
    out = args.out_dir
    if not args.pose_ranker.is_file():
        raise ValueError(f"Missing pose ranker {args.pose_ranker}")
    with TemporaryDirectory(prefix="fixed-dock-history-") as temporary:
        table, prepared, tagged = prepare_library(args, Path(temporary))
        if not table:
            raise ValueError("No ligand records")
        out.mkdir(parents=True)
        (out / "poses").mkdir()
        if args.save_archives:
            (out / "archives").mkdir()
        save_inputs(out, receptor, prepared)
        with (out / "ranking.jsonl").open("w", encoding="utf-8") as report:
            for file, row in prepared:
                info = dict(index=row["index"], id=row["id"])
                try:
                    block = gemmi.cif.read_file(str(file)).sole_block()
                    supplied = supplied_protonation(Record(block.name, block))
                    info["ligand_protonation"] = "supplied" if supplied else "infer"
                    query = heavy_graph(read_ccd_block(block, file.name)[0])
                    row["heavy_atoms"] = query.GetNumAtoms()
                    plan = plan_history(query, templates, query_source_id=row["id"], pocket_center=profile["center"])
                    archive, details = search(binary, receptor, file, profile, plan, args)
                    overlap, sources = None, []
                    if args.contact_prior:
                        overlap, sources = overlap_scores(plan, protein, library, archive["poses_A"],
                                                          supplied=supplied)
                    ranking = rank_prepared(plan, archive, contact_overlap=overlap)
                    order = ranking.with_history if ranking.with_contacts is None else ranking.with_contacts
                    indices = order[:args.modes]
                    info.update(details, contact_sources=sources, history_order=ranking.with_history.tolist(),
                                contacts_used=ranking.with_contacts is not None)
                    info.update(pool=len(archive["poses_A"]), templates=[asdict(t) for t in ranking.templates],
                                rejected=[asdict(t) for t in ranking.rejected], confidence=ranking.confidence,
                                native_order=archive["baseline_indices"].tolist(),
                                learned_order=archive["ranked_indices"].tolist(),
                                template_order=ranking.aligned_only.tolist(), final_order=order.tolist())
                    if args.save_archives:
                        if overlap is not None:
                            archive["contact_overlap"] = overlap
                        np.savez_compressed(out / "archives" / (file.stem + ".npz"),
                                            **archive, template_scores=ranking.scores)
                    if len(indices):
                        write_poses(out, row, query, archive, indices)
                    else:
                        row.update(status="no_pose", error="No pose inside the search box")
                except (RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
                    row.update(status="failed", error=str(error))
                info.update(status=row["status"], error=row["error"])
                report.write(json.dumps(info, allow_nan=False) + "\n")
        with (out / "scores.tsv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(table)
    summary = dict(receptor="prepared/receptor.cif", label_chain=profile["label_chain"],
                   center=profile["center"], size=profile["size"], seed=args.seed,
                   search_preset="thorough", modes=args.modes, heavy_only=True, threads=1,
                   guided=args.guided, contact_prior=args.contact_prior,
                   ligand_protonation=args.ligand_protonation, tagged_inputs=tagged,
                   requested=len(table), docked=sum(row["status"] == "docked" for row in table),
                   templates=len(templates), pocket_sha256=digest(args.pocket / "pocket.json"),
                   ranker_sha256=digest(args.pose_ranker), native_sha256=digest(binary),
                   numpy=np.__version__, rdkit=rdBase.rdkitVersion)
    (out / "run.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Docked {summary['docked']}/{summary['requested']} ligands. Results in {out}")
    return int(summary["docked"] != summary["requested"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("prepare", help="Align earlier co-crystals and verify bound ligands")
    create.add_argument("--receptor", type=Path, required=True)
    create.add_argument("--chain", help="Protein chain to dock (default all)")
    site = create.add_mutually_exclusive_group(required=True)
    site.add_argument("--center", nargs=3, type=float)
    site.add_argument("--cocrystal-instance", help="Ligand label chain or author chain:residue defining the center")
    site.add_argument("--site-residues", nargs="+", help="Protein label sequence IDs on --chain")
    create.set_defaults(predicted_pockets=None)
    create.add_argument("--size", nargs=3, type=float, default=(20., 20., 20.))
    create.add_argument("--template", nargs=4, action="append", default=[],
                        metavar=("COMPLEX", "PROTEIN_CHAIN", "LIGAND_CHAIN", "CCD"),
                        help="Earlier co-crystal and its ligand CCD file, repeatable")
    create.add_argument("--bound", type=Path, action="append", default=[],
                        help="Bound SDF, MOL or MOL2 in the receptor frame, repeatable")
    create.add_argument("--calibrate", action="store_true",
                        help="Redock earlier ligands for fixed_dock.refine --pocket")
    create.add_argument("--archive-binary", type=Path)
    create.add_argument("--threads", type=int, default=1)
    create.add_argument("--timeout", type=float, default=180., help="Seconds per calibration search")
    create.add_argument("--out-dir", type=Path, required=True)
    dock = commands.add_parser("dock", help="Rank a new query library against the prepared pocket")
    dock.add_argument("--pocket", type=Path, required=True)
    dock.add_argument("--ligand", type=Path, action="append", default=[], help="Ligand file, repeatable")
    dock.add_argument("--smiles", action="append", default=[], help="SMILES text, repeatable")
    dock.add_argument("--regenerate-3d", action="store_true")
    dock.add_argument("--ligand-protonation", choices=("auto", "supplied", "infer"), default="auto")
    dock.add_argument("--archive-binary", type=Path, help="Path to fixed-dock-pose-archive")
    dock.add_argument("--pose-ranker", type=Path, default=DEFAULT_RANKER)
    dock.add_argument("--modes", type=int, default=9, help="Number of poses to save, 1 to 24")
    dock.add_argument("--seed", type=int, default=1)
    dock.add_argument("--timeout", type=float, default=180., help="Native search limit in seconds per ligand")
    dock.add_argument("--guided", action="store_true",
                      help="Add up to 96 searches from shared co-crystal cores and release the restraints")
    dock.add_argument("--contact-prior", action="store_true",
                      help="Favor directional contacts observed in mapped protein-ligand complexes")
    dock.add_argument("--save-archives", action="store_true", help="Save the full pose pools and scores as NPZ")
    dock.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("Choose a new output directory")
    if args.action == "prepare":
        if not 1 <= args.threads <= 256 or not math.isfinite(args.timeout) or args.timeout <= 0:
            parser.error("Use 1 to 256 threads and a finite positive timeout")
        if args.site_residues and not args.chain:
            parser.error("--site-residues requires --chain")
    else:
        if not (args.ligand or args.smiles):
            parser.error("Supply at least one --ligand or --smiles")
        if not 1 <= args.modes <= 24 or not 0 <= args.seed < 2 ** 64:
            parser.error("Use 1 to 24 modes and an unsigned 64-bit seed")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            parser.error("Use a positive finite timeout")
    try:
        return prepare(args) if args.action == "prepare" else run(args)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f"fixed-dock history: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
