"""Rank native poses using atom environments, interaction geometry and optional earlier complexes."""

import argparse
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import json
import math
from pathlib import Path
import subprocess
import shutil
import sys
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from rdkit import rdBase

from benchmarks.dock_shortlist import apply_site_manifest, pocket_center as predicted_center
from benchmarks.pose_ranking.archive import BUDGETS, predict
from benchmarks.run import read_ccd_block
from docking import __version__
from docking.history import exporter
from docking.inputs import Record, heavy_graph, prepare_library, receptor_input, save_inputs, supplied_protonation
from docking.receptor import pocket_center
from docking.templates import digest

from ._prepared import reuse_receptor
from ._worker import LibrarySearch, pipeline
from .choice._trees import load_forests
from .output import save
from .prediction import refine
from .profiles import DEFAULT, PROFILES
from .rigid._models import load
from .rigid._native import library, native_path

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "benchmarks" / "weights"


def check_models(args):
    models = args.model_dir.resolve(strict=True)
    hashes = {"pose_ranker": digest(args.pose_ranker)}
    if args.archive_only:
        return hashes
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
        if args.accurate:
            from .accurate import check_models as check_accuracy_models
            hashes.update(check_accuracy_models(models, args.rosette, ensemble=args.ensemble, portable=args.portable))
    return hashes


def predict_one(args, binary, native, receptor, chain, center, path, row, out, search=None, pocket=None):
    block = gemmi.cif.read_file(str(path)).sole_block()
    graph = heavy_graph(read_ccd_block(block, path.name)[0])
    row["heavy_atoms"] = graph.GetNumAtoms()
    conditioning = {}
    if search is None:
        pool = predict(binary, receptor, path, center, args.size, chain=chain or "", seed=args.seed,
                       ranker=args.pose_ranker, timeout=args.timeout, threads=args.threads, budget=args.search_budget,
                       **args.site_options)
    else:
        pool = search(path)
        if args.condition:
            pool, conditioning = pool
    if tuple(pool["ccd_names"]) != tuple(a.GetProp("ccd_name") for a in graph.GetAtoms()):
        raise ValueError("Archive heavy-atom order does not match prepared CCD")
    options = dict(chain=chain, modes=args.modes, threads=args.threads - args.search_workers)
    if args.archive_only:
        from .sprint import select
        result = select(pool, graph, native, args.site_prior, args.modes)
    elif args.box_selector is not None:
        result = args.box_selector.predict(receptor, path, graph, pool, args.model_dir, native,
                                           center, args.size, **options)
    elif args.accurate:
        from .accurate import predict as rank_accurate
        result = rank_accurate(receptor, path, graph, pool, args.model_dir, native,
                               prior=args.site_prior, conditioned=conditioning.get("weft_conditioned", False),
                               ensemble=args.ensemble, portable=args.portable, **options)
    elif args.method == "precision":
        from .precision import predict as rank_precision
        plan, examples = None, None
        if pocket is not None:
            from benchmarks.pose_ranking.history import plan_history
            templates, examples = pocket
            plan = plan_history(graph, templates, query_source_id=row["id"], pocket_center=center)
        if args.site_prior is not None:
            options.update(inlay=args.site_prior, elements=[a.GetAtomicNum() for a in graph.GetAtoms()])
        if args.rosette or args.wide_rank:
            from .frontier import predict as rank_frontier
            result = rank_frontier(receptor, path, pool, args.model_dir, native,
                                   wide_rank=args.wide_rank, **options)
        else:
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
    return dict(**result.diagnostics, **conditioning, ligand_protonation="supplied" if tagged else "infer",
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
    if args.method == "precision" and not args.archive_only:
        from .physics.basis import _configure
        _configure(lib)
    checks = check_models(args)
    args.box_selector = None
    if args.portable and args.accurate and not (args.rosette or args.archive_only):
        from . import passage
        args.box_selector = passage.load(args.model_dir, ensemble=args.ensemble)
        checks.update(args.box_selector.hashes)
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
            if args.box_only and args.cocrystal_instance:
                from docking.receptor import separate_site
                from docking.site import point_box
                filtered = work / "box-protein.cif"
                center, widths = point_box(np.asarray(separate_site(receptor, args.cocrystal_instance, filtered)))
                receptor = filtered
                if not args.size_supplied:
                    args.size = widths
            else:
                center = (predicted_center(args) if args.predicted_pockets is not None else
                          pocket_center(receptor, chain, args.center, args.cocrystal_instance, args.site_residues))
        args.site_prior = None
        args.site_options = {}
        if args.inlay or args.rosette:
            from docking.site import site_coordinates, cocrystal_coordinates, point_box
            atoms = (site_coordinates(args.site, with_elements=True) if args.site else
                     cocrystal_coordinates(receptor, args.cocrystal_instance, with_elements=True))
            from .inlay import Inlay
            from .rosette import Rosette
            args.site_prior = (Rosette if args.rosette else Inlay)(*atoms)
            if args.cocrystal_instance and args.rosette:
                center, widths = point_box(atoms[0])
                if not args.size_supplied:
                    args.size = widths
            if args.rosette:
                field = work / "site-field.txt"
                field.write_text("\n".join(" ".join(map(str, [*xyz, int(z)]))
                                           for xyz, z in zip(*atoms)) + "\n", encoding="utf-8")
                args.site_options = dict(site_field=field, site_strength=1.6, site_extra=True)
        if not all(math.isfinite(x) for x in (*center, *args.size)) or min(args.size) <= 0:
            raise ValueError("Use a finite center and positive box widths")
        rows, prepared, _ = prepare_library(args, work)
        if not rows:
            raise ValueError("No ligand records")
        out = work / "run"
        for part in ("poses", "before", "baseline"):
            (out / part).mkdir(parents=True)
        save_inputs(out, receptor, prepared)
        if args.site_options:
            shutil.copyfile(args.site_options["site_field"], out / "prepared/site-field.txt")
        for row in rows:
            row.update(input_native_score="", input_pose_file="", baseline_pose_file="", fallback="")
        notes = {}
        session = nullcontext()
        args.search_workers = (args.threads // 2 if args.pipeline and len(prepared) > 1 else 0)
        executor = ThreadPoolExecutor(max_workers=1) if args.search_workers else nullcontext()
        if len(prepared) > 1:
            session = LibrarySearch(binary, receptor, center, args.size, chain=chain or "",
                                    ranker=args.pose_ranker, threads=args.search_workers or args.threads, seed=args.seed,
                                    timeout=args.timeout, budget=args.search_budget, **args.site_options)
        # Scoring, voting and repair can reuse the same receptor even for one ligand.
        cache = reuse_receptor()
        if args.ensemble and not args.portable:
            import torch
            torch.set_num_threads(args.threads - args.search_workers)
        with cache, session as worker, executor as queue:
            if args.condition:
                from .accurate import search_site
                if worker is None:
                    def worker(path):
                        return predict(binary, receptor, path, center, args.size, chain=chain or "",
                                       seed=args.seed, ranker=args.pose_ranker, timeout=args.timeout,
                                       threads=args.threads, budget=args.search_budget, **args.site_options)
                worker = partial(search_site, search=worker, prior=args.site_prior,
                                 directory=out / "prepared/conditioned", minimum=args.weft_min_rotors)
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
        import scipy
        import threadpoolctl
        report = dict(method=args.method, pipeline_workers=args.search_workers,
                      box_only=args.box_only or (args.accurate and not args.rosette), native_timeout_s=args.timeout,
                      regenerate_3d=args.regenerate_3d, ligand_protonation=args.ligand_protonation,
                      search_budget=args.search_budget, inlay=args.inlay, rosette=args.rosette,
                      site_search=args.site_options.get("site_strength"),
                      site_extra=bool(args.site_options.get("site_extra")), quay=args.rosette and not args.archive_only,
                      wide_rank=args.wide_rank, fender=args.fender,
                      profile=args.profile, accurate_profile=args.accurate, ensemble=args.ensemble,
                      center=list(center), label_chain=chain, size=args.size,
                      seed=args.seed, threads=args.threads,
                      requested=len(rows), modes=args.modes, docked=sum(r["status"] == "docked" for r in rows),
                      fallbacks=sum(bool(r["fallback"]) for r in rows), models=checks,
                      receptor_sha256=digest(receptor), library_sha256=digest(out / "prepared/library.cif"),
                      archive_binary_sha256=digest(binary), refinement_library_sha256=digest(native),
                      versions=dict(docking=__version__, python=sys.version.split()[0],
                                    rdkit=rdBase.rdkitVersion, gemmi=gemmi.__version__,
                                    numpy=np.__version__, scipy=scipy.__version__,
                                    threadpoolctl=threadpoolctl.__version__),
                      notes=["baseline/ stores the initial pose ranking from the archive model.",
                             "before/ and poses/ contain the same selected candidates in the same order.",
                             "Input energies belong to the unadjusted coordinates in before/.",
                             "Archive indices are zero-based. Ligand indices and ranks are one-based.",
                             "The adjusted poses have no recomputed energy or activity prediction."])
        if args.accurate:
            from .accurate import ENSEMBLE_THRESHOLD, WEFT_TIMEOUT
            report.update(ensemble_threshold=ENSEMBLE_THRESHOLD if args.ensemble else None,
                          weft_min_rotors=args.weft_min_rotors if args.condition else None,
                          conditioning_timeout=WEFT_TIMEOUT if args.condition else None)
            if args.box_selector is not None:
                report.update(box_selector="passage", box_coefficients=list(args.box_selector.coefficients),
                              ensemble_threshold=0.0 if args.ensemble else None)
            if args.ensemble:
                report["ensemble_runtime"] = "tiller" if args.portable else "torch"
                if not args.portable:
                    report["versions"]["torch"] = str(torch.__version__)
            if args.rosette and not args.archive_only:
                from .quay import QUAY_SHA
                if (args.ensemble and not args.portable) or checks["quay"] != QUAY_SHA:
                    import lightgbm
                    report["versions"]["lightgbm"] = lightgbm.__version__
                    report["quay_runtime"] = "lightgbm"
                else:
                    report["quay_runtime"] = "numpy"
        if args.site_options:
            report["site_field_sha256"] = digest(out / "prepared/site-field.txt")
        if args.pocket:
            report["pocket_sha256"] = digest(args.pocket / "pocket.json")
        (out / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if target.exists() or target.is_symlink():
            raise ValueError("Output directory appeared during the run")
        out.rename(target)
    print(f"Docked {report['docked']}/{report['requested']} ligands. "
          f"Used the native shortlist for {report['fallbacks']} undersized pools.")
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
    location.add_argument("--site", type=Path, help="Co-crystallized reference ligand in SDF, MOL or PDB format. Use --box-only to retain just its box.")
    location.add_argument("--site-residues", nargs="+", metavar="LABEL_SEQ_ID")
    location.add_argument("--cocrystal-instance", metavar="LIGAND")
    location.add_argument("--predicted-pockets", type=Path)
    location.add_argument("--site-manifest", type=Path)
    location.add_argument("--pocket", type=Path, help="A directory from docking.history prepare")
    p.add_argument("--pocket-rank", type=int, default=1)
    p.add_argument("--size", type=float, nargs=3, help="Box widths in Å (default 20 20 20)")
    p.add_argument("--method", choices=("precision", "both", "choice", "rigid"), default="precision",
                   help="Choose the full Trim workflow (precision) or individual refinement stages")
    p.add_argument("--pipeline", action="store_true",
                   help="Overlap search and ranking in a library with at least two threads")
    p.add_argument("--profile", choices=tuple(PROFILES),
                   help="Sprint uses native ranking, Scout adds interaction scoring, Cruise adds "
                        "a neural ensemble and Deep (default) expands the search. "
                        "Run 'docking profiles' for measured times and accuracy.")
    p.add_argument("--search-budget", choices=BUDGETS,
                   help="Override the profile’s number of search starts, restarts and initial conformers")
    scoring = p.add_mutually_exclusive_group()
    scoring.add_argument("--rosette", action="store_true",
                         help="Rank poses by agreement with the reference ligand's atomic neighborhoods")
    scoring.add_argument("--inlay", action="store_true",
                   help="Use the reference ligand shape and elements to rank Trim poses")
    scoring.add_argument("--box-only", action="store_true",
                         help="Use only the box center and dimensions for the pocket. Automatic with --center.")
    p.add_argument("--wide-rank", action="store_true",
                   help="Evaluate physical and chemical corrections across the full box-search archive (default for ordinary precision boxes)")
    p.add_argument("--fender", action=argparse.BooleanOptionalAction, default=None,
                   help="Apply bounded contact and strain repair (default for precision)")
    p.add_argument("--seed", type=int, help="Native search seed (default 17 for ordinary precision, 1 for earlier methods)")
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
    if args.method == "precision" and (args.site or args.cocrystal_instance) and not (args.inlay or args.box_only):
        args.rosette = True
    if args.fender is None:
        args.fender = args.method == "precision"
    if args.fender and args.method != "precision":
        p.error("Fender repair requires precision")
    if args.box_only and not (args.site or args.cocrystal_instance or args.center is not None):
        p.error("--box-only requires --center, --site or --cocrystal-instance")
    if args.wide_rank and (args.method != "precision" or args.pocket or args.rosette or args.inlay):
        p.error("--wide-rank requires an ordinary precision box (use --box-only for an occupied site)")
    if (args.inlay or args.rosette) and (args.method != "precision" or not (args.site or args.cocrystal_instance)):
        p.error("--inlay and --rosette require precision and either --site or --cocrystal-instance")
    args.accurate = args.method == "precision" and not (args.inlay or args.pocket)
    if args.profile and not args.accurate:
        p.error("--profile requires ordinary precision docking without --pocket or --inlay")
    if args.accurate and not args.profile:
        args.profile = DEFAULT
    selected = PROFILES[args.profile] if args.profile else None
    args.archive_only = selected is not None and selected.archive_only
    if args.archive_only and args.wide_rank:
        p.error("The sprint profile uses the native archive and cannot use --wide-rank")
    args.ensemble = selected is not None and selected.ensemble
    args.portable = args.model_dir.resolve() == (WEIGHTS / "refinement").resolve()
    args.weft_min_rotors = selected.weft_min_rotors if selected else None
    args.condition = args.rosette and args.weft_min_rotors is not None
    args.search_budget = args.search_budget or (selected.budget if selected else "full")
    if args.accurate and not args.rosette and not args.archive_only:
        args.wide_rank = True
    if args.seed is None:
        args.seed = 17 if args.accurate else 1
    args.size_supplied = args.size is not None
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
        # Keep the small dense layers on one CPU thread. Native search has its
        # own worker budget and can run concurrently with library ranking.
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api="blas"):
            return run(args)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, AttributeError, ImportError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
