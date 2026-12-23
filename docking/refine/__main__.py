"""Rank native poses using atom environments, interaction geometry and optional earlier complexes."""

import argparse
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from rdkit import rdBase

from benchmarks.dock_shortlist import apply_site_manifest, pocket_center as predicted_center
from benchmarks.pose_ranking.archive import predict
from benchmarks.run import read_ccd_block
from docking.history import exporter
from docking.inputs import Record, heavy_graph, prepare_library, receptor_input, save_inputs, supplied_protonation
from docking.receptor import pocket_center
from docking.templates import digest

from ._prepared import reuse_receptor
from ._worker import LibrarySearch, pipeline
from .choice._trees import load_forests
from .output import save
from .prediction import refine
from .rigid._models import load
from .rigid._native import library, native_path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "benchmarks" / "weights"


def check_models(args):
    models = args.model_dir.resolve(strict=True)
    hashes = {"pose_ranker": digest(args.pose_ranker)}
    if args.method != "rigid":
        load_forests(models / "choice")
        hashes["choice_manifest"] = digest(models / "choice" / "manifest.json")
    if args.method != "choice":
        load(models / "rigid")
        hashes["rigid_manifest"] = digest(models / "rigid" / "manifest.json")
    if args.method == "precision":
        from .precision import coefficients
        coefficients(models)
        hashes["physics"] = digest(models / "physics.json")
    for key in ("meridian_model", "sextant_model", "quay_model"):
        path = getattr(args, key)
        if path is not None:
            hashes[key] = digest(path)
    return hashes


def predict_one(args, binary, native, receptor, chain, center, path, row, out, search=None, pocket=None):
    block = gemmi.cif.read_file(str(path)).sole_block()
    graph = heavy_graph(read_ccd_block(block, path.name)[0])
    row["heavy_atoms"] = graph.GetNumAtoms()
    if search is None:
        site_options = {}
        if args.site_search is not None:
            field = path.parent / "site-field.txt"
            field.write_text("\n".join(" ".join(map(str, [*xyz, int(z)]))
                                       for xyz, z in zip(args.site_prior.points, args.site_prior.elements)) + "\n")
            site_options = dict(site_field=field, site_strength=args.site_search, site_extra=args.site_extra)
        if args.pocket_triplets:
            site_options["pocket_triplets"] = True
        pool = predict(binary, receptor, path, center, args.size, chain=chain or "", seed=args.seed,
                       ranker=args.pose_ranker, timeout=args.timeout, threads=args.threads, budget=args.search_budget,
                       **site_options)
    else:
        pool = search(path)
    if tuple(pool["ccd_names"]) != tuple(a.GetProp("ccd_name") for a in graph.GetAtoms()):
        raise ValueError("Archive heavy-atom order does not match prepared CCD")
    options = dict(chain=chain, modes=args.modes, threads=args.threads - args.search_workers)
    if args.method == "precision":
        from .precision import predict as rank_precision
        plan, examples = None, None
        if pocket is not None:
            from benchmarks.pose_ranking.history import plan_history
            templates, examples = pocket
            plan = plan_history(graph, templates, query_source_id=row["id"], pocket_center=center)
        if args.site_prior is not None:
            options.update(inlay=args.site_prior, elements=[a.GetAtomicNum() for a in graph.GetAtoms()])
        if args.site_early or args.meridian_model is not None or args.sextant_model is not None or args.wide_rank or args.quay_model is not None:
            from .frontier import predict as rank_precision
            options.update(site_early=args.site_early, meridian_model=args.meridian_model, sextant_model=args.sextant_model, wide_rank=args.wide_rank, quay_model=args.quay_model)
        result = rank_precision(receptor, path, pool, args.model_dir, native,
                                plan=plan, examples=examples, **options)
    else:
        result = refine(receptor, path, pool, args.model_dir, native, **options,
                        rerank=args.method != "rigid", move=args.method != "choice")
    if args.fender:
        from .fender import refine_result
        result = refine_result(receptor, graph, result, chain)
    save(out, row, graph, pool, result)
    tagged = supplied_protonation(Record(block.name, block))
    return dict(**result.diagnostics, ligand_protonation="supplied" if tagged else "infer",
                original_energy=result.input_energy.tolist(), ligand_sha256=digest(path),
                baseline_pose_sha256=digest(out / row["baseline_pose_file"]),
                pose_sha256=digest(out / row["pose_file"]), input_pose_sha256=digest(out / row["input_pose_file"]))


def run(args):
    target = args.out_dir.absolute()
    if target.exists() or target.is_symlink():
        raise ValueError("Choose a new output directory")
    if args.site_manifest:
        apply_site_manifest(args)
    binary = exporter(args.archive_binary)
    native = native_path(args.refinement_library, binary)
    lib = library(native)
    if args.method == "precision":
        from .physics.basis import _configure
        _configure(lib)
    checks = check_models(args)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".refine-", dir=target.parent) as tmp:
        work = Path(tmp)
        pocket = None
        if args.pocket:
            from .calibration import load as load_calibration
            receptor, profile, templates, examples = load_calibration(args.pocket)
            chain, center, args.size = profile["label_chain"], profile["center"], profile["size"]
            pocket = templates, examples
        else:
            receptor, chain = receptor_input(args.receptor, work, args.chain)
            center = (predicted_center(args) if args.predicted_pockets is not None else
                      pocket_center(receptor, chain, args.center, args.cocrystal_instance, args.site_residues))
        if not all(math.isfinite(x) for x in (*center, *args.size)) or min(args.size) <= 0:
            raise ValueError("Use a finite center and positive box widths")
        args.site_prior = None
        if args.inlay or args.rosette:
            from .inlay import Inlay
            from .rosette import Rosette
            from docking.site import site_coordinates, cocrystal_coordinates
            atoms = (site_coordinates(args.site, with_elements=True) if args.site else
                     cocrystal_coordinates(receptor, args.cocrystal_instance, with_elements=True))
            args.site_prior = (Rosette if args.rosette else Inlay)(*atoms)
        rows, prepared, _ = prepare_library(args, work)
        if not rows:
            raise ValueError("No ligand records")
        conformer_counts = {}
        if args.arclight:
            from .arclight import add_conformers
            for path, row in prepared:
                conformer_counts[row["index"]] = add_conformers(path, seed=args.seed % (2**31 - 1))
        out = work / "run"
        for part in ("poses", "before", "baseline"):
            (out / part).mkdir(parents=True)
        save_inputs(out, receptor, prepared)
        for row in rows:
            row.update(input_native_score="", input_pose_file="", baseline_pose_file="", fallback="")
        notes = {}
        session = nullcontext()
        args.search_workers = (args.threads // 2 if args.pipeline and len(prepared) > 1 else 0)
        executor = ThreadPoolExecutor(max_workers=1) if args.search_workers else nullcontext()
        if len(prepared) > 1 and args.site_search is None:
            session = LibrarySearch(binary, receptor, center, args.size, chain=chain or "",
                                    ranker=args.pose_ranker, threads=args.search_workers or args.threads, seed=args.seed,
                                    timeout=args.timeout, budget=args.search_budget, pocket_triplets=args.pocket_triplets)
        cache = reuse_receptor() if len(prepared) > 1 else nullcontext()
        with cache, session as worker, executor as queue:
            for path, row, search in pipeline(queue, worker, prepared):
                try:
                    diagnostic = predict_one(args, binary, native, receptor, chain, center, path, row, out, search, pocket)
                except (ValueError, RuntimeError, KeyError, IndexError, FloatingPointError,
                        np.linalg.LinAlgError, subprocess.TimeoutExpired) as exc:
                    for directory in ("before", "poses", "baseline"):
                        for suffix in ("sdf", "cif"):
                            (out / directory / f"ligand-{row['index']}-poses.{suffix}").unlink(missing_ok=True)
                    row.update(status="docking_failed", error=str(exc), poses="", pose_file="",
                               input_native_score="", input_pose_file="", baseline_pose_file="", fallback="")
                    diagnostic = dict(error=str(exc))
                if args.arclight:
                    diagnostic["alternate_conformers"] = conformer_counts[row["index"]]
                notes[row["index"]] = diagnostic
        with (out / "ranking.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                note = dict(index=row["index"], id=row["id"], status=row["status"],
                            **notes.get(row["index"], {"error": row["error"]}))
                f.write(json.dumps(note, allow_nan=False) + "\n")
        with (out / "scores.tsv").open("w", encoding="utf-8", newline="") as f:
            table = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t")
            table.writeheader()
            table.writerows(rows)
        report = dict(method=args.method, pipeline_workers=args.search_workers,
                      search_budget=args.search_budget, inlay=args.inlay, rosette=args.rosette,
                      center=list(center), label_chain=chain, size=args.size,
                      seed=args.seed, threads=args.threads,
                      requested=len(rows), modes=args.modes, docked=sum(r["status"] == "docked" for r in rows),
                      fallbacks=sum(bool(r["fallback"]) for r in rows), models=checks,
                      receptor_sha256=digest(receptor), library_sha256=digest(out / "prepared/library.cif"),
                      archive_binary_sha256=digest(binary), refinement_library_sha256=digest(native),
                      versions=dict(rdkit=rdBase.rdkitVersion, gemmi=gemmi.__version__, numpy=np.__version__),
                      notes=["baseline/ stores the initial pose ranking from the archive model.",
                             "before/ and poses/ contain the same selected candidates in the same order.",
                             "Input energies belong to the unadjusted coordinates in before/.",
                             "Archive indices are zero-based. Ligand indices and ranks are one-based.",
                             "The adjusted poses have no recomputed energy or activity prediction."])
        if args.site_search is not None:
            report.update(site_search=args.site_search, site_extra=args.site_extra)
        if args.arclight:
            report["arclight"] = True
        if args.pocket_triplets:
            report["pocket_triplets"] = True
        if args.wide_rank:
            report["wide_rank"] = True
        if args.fender:
            report["fender"] = True
        if args.pocket:
            report["pocket_sha256"] = digest(args.pocket / "pocket.json")
        (out / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if target.exists() or target.is_symlink():
            raise ValueError("Output directory appeared during the run")
        out.rename(target)
    print(f"Docked {report['docked']}/{report['requested']} ligands. "
          f"Retained the original ranking for {report['fallbacks']} undersized pools.")
    return int(report["docked"] != report["requested"])


def main(argv=None, *, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--receptor", type=Path, help="Protein PDB or mmCIF")
    p.add_argument("--chain", help="PDB author chain or mmCIF label chain")
    p.add_argument("--ligand", type=Path, action="append", default=[], help="Ligand file, repeatable")
    p.add_argument("--smiles", action="append", default=[])
    p.add_argument("--regenerate-3d", action="store_true")
    location = p.add_mutually_exclusive_group(required=True)
    location.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"))
    location.add_argument("--site", type=Path, help="Positioned SDF, MOL or PDB defining an independent site box")
    location.add_argument("--site-residues", nargs="+", metavar="LABEL_SEQ_ID")
    location.add_argument("--cocrystal-instance", metavar="LIGAND")
    location.add_argument("--predicted-pockets", type=Path)
    location.add_argument("--site-manifest", type=Path)
    location.add_argument("--pocket", type=Path, help="A directory from docking.history prepare")
    p.add_argument("--pocket-rank", type=int, default=1)
    p.add_argument("--size", type=float, nargs=3, help="Box widths in Å (default 20 20 20)")
    p.add_argument("--method", choices=("precision", "both", "choice", "rigid"), default="precision",
                   help="Use precision (default), the 0.8 pair of stages (both), or one 0.8 stage")
    p.add_argument("--pipeline", action="store_true",
                   help="Overlap search and ranking in a library with at least two threads")
    p.add_argument("--search-budget", choices=("full", "half", "quarter"), default="full",
                   help="Scale the number of search starts, restarts and initial conformers")
    scoring = p.add_mutually_exclusive_group()
    scoring.add_argument("--rosette", action="store_true",
                         help="Rank poses by agreement with the reference molecule's atomic neighborhoods")
    scoring.add_argument("--inlay", action="store_true",
                   help="Use the reference ligand shape and elements to rank Trim poses")
    p.add_argument("--site-search", type=float,
                   help="Split native search between ordinary and site-guided starts with the chosen attraction strength")
    p.add_argument("--site-extra", action="store_true", help="Retain the full ordinary budget and add a guided half search")
    p.add_argument("--site-early", action="store_true", help="Select detailed candidates after scoring the independent marker")
    p.add_argument("--meridian-model", type=Path, help="Optional external-training nonlinear ranker")
    p.add_argument("--sextant-model", type=Path, help="Optional template-conditioned ranker")
    p.add_argument("--quay-model", type=Path, help="Optional ranker trained on external cross-docking candidate archives")
    p.add_argument("--arclight", action="store_true", help="Generate additional independent ligand conformations")
    p.add_argument("--pocket-triplets", action="store_true", help="Generate initial placements from receptor pharmacophore triangles")
    p.add_argument("--wide-rank", action="store_true", help="Evaluate chemical and physical corrections before narrowing the native archive")
    p.add_argument("--fender", action="store_true", help="Apply bounded steric and intramolecular-strain correction to the ranked poses")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1, help="Native search and refinement workers per ligand (1 to 256)")
    p.add_argument("--modes", type=int, default=9)
    p.add_argument("--timeout", type=float, default=180., help="Seconds per native search")
    p.add_argument("--archive-binary", type=Path)
    p.add_argument("--refinement-library", type=Path)
    p.add_argument("--pose-ranker", type=Path, default=WEIGHTS / "pose-pool.fdpose")
    p.add_argument("--model-dir", type=Path, default=WEIGHTS / "refinement")
    p.add_argument("--out-dir", type=Path, required=True)
    p.set_defaults(ligand_protonation="auto")
    args = p.parse_args(argv)
    if not 1 <= args.threads <= 256:
        p.error("Use 1 to 256 threads")
    if not (args.receptor or args.site_manifest or args.pocket) or not (args.ligand or args.smiles):
        p.error("Supply a receptor, site manifest or prepared pocket and at least one ligand file or SMILES")
    if args.pocket and (args.chain or args.receptor or args.size or args.method != "precision"):
        p.error("--pocket requires precision and supplies the receptor, chain and box")
    if (args.inlay or args.rosette) and (args.method != "precision" or not (args.site or args.cocrystal_instance)):
        p.error("--inlay and --rosette require precision and either --site or --cocrystal-instance")
    if args.site_search is not None and (not args.rosette or args.pipeline or not 0 < args.site_search <= 8):
        p.error("--site-search requires --rosette, no pipeline, and a strength in (0, 8]")
    if (args.site_early or args.meridian_model is not None or args.sextant_model is not None or args.wide_rank or args.quay_model is not None) and (args.method != "precision" or args.pocket):
        p.error("Experimental ranking requires an ordinary precision workflow")
    if (args.site_early or args.sextant_model is not None or args.quay_model is not None) and not args.rosette:
        p.error("Site-aware ranking requires --rosette")
    if args.site_extra and args.site_search is None:
        p.error("--site-extra requires --site-search")
    if args.site:
        if args.size is not None:
            p.error("--site supplies the box center and size")
        from docking.site import site_box
        try:
            args.center, args.size = site_box(args.site)
        except (ValueError, OSError, RuntimeError) as error:
            p.error(str(error))
    args.size = args.size or [20.] * 3
    if args.site_manifest and (args.chain or args.receptor):
        p.error("--site-manifest already supplies the receptor and chain")
    if args.pocket_rank != 1 and args.predicted_pockets is None:
        p.error("--pocket-rank requires --predicted-pockets")
    if args.pocket_rank < 1 or not 1 <= args.modes <= 9 or not 0 <= args.seed < 2**64:
        p.error("Use a positive pocket rank, 1 to 9 modes and an unsigned 64-bit seed")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("Use a finite positive timeout")
    try:
        return run(args)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, AttributeError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
