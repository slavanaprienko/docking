"""Cache chemical features for the exact union of frozen external Sieve checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import gemmi
import numpy as np

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import braid, precision, rosette, sieve
from .generate_sieve import digest, ids


ROOT = Path("build/frontier")


def metadata(path, source_plan, blocked, *, validation):
    sieve.configuration(str(path.resolve()))
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["plan_sha256"] != source_plan:
        raise ValueError("Sieve checkpoint was trained against another raw-archive plan")
    if validation and not receipt["final_fit"].startswith("training families only"):
        raise ValueError("Use the pre-refit Sieve validation-selection checkpoint")
    if not validation and not receipt["final_fit"].startswith("all available external families"):
        raise ValueError("The optional deployment Sieve must be the all-family refit")
    for row in receipt["training"] + receipt["validation"]:
        if any(endpoint[:4] in blocked for endpoint in row["pair"].split("__")):
            raise ValueError("Sieve checkpoint contains a blocked inference endpoint")
    return receipt


def marker(corpus, donor):
    with np.load(corpus / donor / "coordinates.npz") as data:
        points = data["references_A"][int(data["primary_reference"])]
        elements = np.asarray([gemmi.Element(value).atomic_number for value in data["ccd_elements"]])
    return points, elements


def generation(request):
    row, arm, args = request
    pair, family = row["pair"], row["family"]
    query, donor = pair.split("__")
    name = pair + "." + arm
    source = args.input / "archives" / (name + ".npz")
    models = {"validation": args.sieve}
    if args.refit_sieve is not None:
        models["refit"] = args.refit_sieve
    destinations = {variant: args.output / variant / (name + ".npz") for variant in models}
    if all(path.is_file() for path in destinations.values()):
        return name, "cached"
    if not source.is_file():
        return name, "missing_raw_archive"
    try:
        with np.load(source) as data:
            if (str(data["feature_version"]), str(data["pair"]), str(data["family"]), str(data["arm"])) != (sieve.VERSION, pair, family, arm):
                raise ValueError("Source archive identity differs from its sealed plan")
            pool = {field: data[field] for field in ("poses_A", "native_energy", "evidence", "preference", "ccd_names",
                                                    "baseline_indices", "ranked_indices", "site_extra", "shape_extra") if field in data}
            full_features, rmsd, ordinary = (data[field] for field in ("features", "rmsd", "ordinary"))
        xyz, energy, evidence, preference, names, base, ranked = precision.validate(pool)
        if min(len(base), len(ranked)) < 24:
            return name, "undersized_ordinary_fallback"
        cold = precision.candidates(evidence, preference)
        if not np.array_equal(cold, ordinary) or full_features.shape[0] != len(xyz) or rmsd.shape != (len(xyz),) or not np.isfinite(rmsd).all():
            raise ValueError("Incomplete or misaligned full Sieve archive")
        receptor = args.corpus / donor / "receptor.cif"
        ligand = args.input / "ligands" / (query + ".cif")
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        if tuple(names) != tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms()):
            raise ValueError("Query atom order differs from the native archive")
        elements = np.asarray([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        points, point_elements = marker(args.corpus, donor) if arm == "site" else (None, None)
        prior = rosette.Rosette(points, point_elements).adjustment(xyz, elements) if arm == "site" else np.zeros(len(xyz))
        prior -= prior[cold].mean()
        selections = {}
        for variant, model in models.items():
            if destinations[variant].is_file():
                continue
            scores = sieve.predict_features(model, full_features)
            budget, diversity = sieve.configuration(str(model.resolve()))
            selected, added = sieve.select(xyz, scores, cold, additional=budget, diversity=diversity)
            selections[variant] = selected, added, scores
        # Both exact checkpoint unions share the ordinary candidate shortlist.
        # Evaluate each unique pose's local chemistry only once, then calculate
        # relative features separately within each actual downstream union.
        combined = np.unique(np.concatenate([selected for selected, _, _ in selections.values()]))
        local, atom, summary, linear = braid.local_inputs(receptor, ligand, pool, combined, cold, args.models,
                                                          precision.library(args.native), threads=1)
        counts = {}
        for variant, (selected, added, scores) in selections.items():
            index = np.searchsorted(combined, selected)
            features = braid.features(xyz[selected], elements, points, point_elements, energy[selected], local[index],
                                      evidence[selected], preference[selected], atom[index], linear[index], prior[selected],
                                      summary[index], full_features, scores, selected, cold, added)
            correction = atom[index] + linear[index] + prior[selected]
            partial = destinations[variant].with_suffix(".partial.npz")
            np.savez_compressed(partial, format=braid.VERSION, family=family, pair=pair, arm=arm,
                                features=features, xyz=xyz[selected], rmsd=rmsd[selected], indices=selected, added=added,
                                evidence=evidence[selected], preference=preference[selected], correction=correction,
                                raw_oracle=bool((rmsd <= 2).any()), cold_oracle=bool((rmsd[cold] <= 2).any()))
            partial.replace(destinations[variant])
            counts[variant] = [len(selected), int(rmsd[selected].min() <= 2)]
        return name, "ok", counts
    except Exception as error:
        return name, "failed", repr(error)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="External Sieve full-archive generation directory")
    parser.add_argument("--sieve", type=Path, required=True, help="Sieve training-family-only validation checkpoint")
    parser.add_argument("--refit-sieve", type=Path, help="Optional all-family Sieve refit for the final deployment union")
    parser.add_argument("--exclude", action="append", type=Path, default=[], help="Additional inference endpoint lists")
    parser.add_argument("--corpus", type=Path, default=ROOT / "combined-corpus")
    parser.add_argument("--models", type=Path, default=Path("benchmarks/weights/refinement"))
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Optional deterministic prefix of source training pairs")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.limit < 0:
        parser.error("Invalid generation budget")
    source_path = args.input / "training-plan.json"
    source = json.loads(source_path.read_text())
    if source["format"] != sieve.VERSION:
        parser.error("Incompatible source Sieve training plan")
    blocked = set(source["blocked"]).union(*(ids(path) for path in args.exclude))
    primary = metadata(args.sieve, digest(source_path), blocked, validation=True)
    refit = metadata(args.refit_sieve, digest(source_path), blocked, validation=False) if args.refit_sieve else None
    rows = [row for row in source["pairs"] if not any(endpoint[:4] in blocked for endpoint in row["pair"].split("__"))]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        parser.error("No eligible external archives")
    args.output.mkdir(parents=True, exist_ok=True)
    variants = dict(validation=primary["model_sha256"])
    if refit:
        variants["refit"] = refit["model_sha256"]
    config = dict(format=braid.VERSION, feature_sha256=braid.feature_signature(), source_plan_sha256=digest(source_path),
                  source_native=json.loads((args.input / "native.json").read_text()), native_sha256=digest(args.native),
                  weights_sha256=braid.weights_hash(str(args.models.resolve())), variants=variants, blocked=sorted(blocked),
                  validation_sieve_training_families=sorted({row["family"] for row in primary["training"]}),
                  validation_sieve_selection_families=sorted({row["family"] for row in primary["validation"]}),
                  pairs=rows, arms=source["arms"])
    plan = args.output / "plan.json"
    if plan.is_file() and json.loads(plan.read_text()) != config:
        parser.error("Existing Braid generation plan differs")
    plan.write_text(json.dumps(config, indent=2) + "\n")
    for variant in variants:
        (args.output / variant).mkdir(exist_ok=True)
    (args.output / "finished").unlink(missing_ok=True)
    print("Braid external pairs", len(rows), "families", len({row["family"] for row in rows}), "variants", list(variants), flush=True)
    with ProcessPoolExecutor(args.workers) as workers, (args.output / "generation.jsonl").open("a") as log:
        for result in workers.map(generation, [(row, arm, args) for row in rows for arm in source["arms"]], chunksize=1):
            log.write(json.dumps(result) + "\n")
            log.flush()
            print(*result, flush=True)
    (args.output / "finished").touch()


if __name__ == "__main__":
    main()
