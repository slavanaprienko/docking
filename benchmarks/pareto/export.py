"""Export measurements from private inference receipts without including structures."""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .consensus import PAIRS, rows as selections
from .run import molecule, order, recipe
from .score import library_index, methods
from .stage import PANELS
from .study import (COLD, COLD_COMMIT, COLUMNS, LEGACY_COMMIT, LIBRARY, RESULTS, WARM, WARM_COMMIT,
                    digest, finite, independent_roster, outcome, read, require, verify_inputs)

TIMINGS = ("search", "conditioning", "shortlist", "shift", "spinnaker", "ensemble", "contexts",
           "ballast", "rigging", "repair", "export")
DETAILS = ("panel", "case", "method", "cpu", "order", "pool", "rescored", "fallback", "conditioned",
           "conditioning_fallback", "rotors", "spinnaker", "promoted_from", "selected")
LIBRARY_FIELDS = ("batch", "method", "cpu", "order", "size", "seconds", "cases")


def load(path):
    return json.loads(path.read_bytes())


@contextmanager
def table(path, fields):
    """Gzip without host filenames or timestamps for stable re-exports."""
    with path.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as z:
        with TextIOWrapper(z, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fields, lineterminator="\n")
            writer.writeheader()
            yield writer


def descriptor(source, method, expected):
    spec = load(source / "study.json")
    finished = (source / "finished").read_text().strip()
    require(datetime.fromisoformat(finished) > datetime.fromisoformat(spec["started"]), "Invalid clock")
    require(tuple(spec["treatments"]) == expected, f"Unexpected {method} configurations")
    require(spec["workers"] == 16 and "EPYC 7713" in spec["cpu"], "Unexpected CPU study")
    if method == "batch":
        require(spec["cases"] == 935 and spec["batches"] == 240, "Expected the shared-pocket subset")
    else:
        require(not spec["per_panel"] and spec["cases"] == 2772, "Expected the full study")
        require(spec["cold"] == (method == "cold") and spec["shadow"] == (["w1"] if method == "warm" else []),
                "Unknown measurement mode")
    fields = ("cpu", "workers", "cases", "treatments", "panel_sha256", "site_sha256", "started")
    return spec, dict({field: spec[field] for field in fields}, finished=finished)


def verify_run(report, label, occupied, signatures, requested=1, modes=1):
    profile, budget, box = recipe(label)
    site = occupied and not box
    require(report.get("profile") == profile and report["rosette"] == site and report["seed"] == 17
            and report["search_budget"] == budget and report["requested"] == requested
            and report["threads"] == 1 and report["modes"] == modes and report["fender"], f"Wrong command {label}")
    if profile is not None:
        require(report["ensemble"] == (profile in ("deep", "cruise")), "Wrong shortlist ranker")
        require(report["weft_min_rotors"] == (4 if (site and profile == "deep") else None),
                "Inconsistent Weft setting")
    key = label + ("-site" if site else "-bounds")
    signature = {k: report[k] for k in ("models", "versions", "archive_binary_sha256",
                                        "refinement_library_sha256")}
    require(signatures.setdefault(key, signature) == signature, f"Programs or models changed for {key}")
    return (report["center"], report["size"], report["receptor_sha256"], report["library_sha256"])


def pose_digest(path, expected):
    if not expected:
        require(not path.exists(), "Unexpected pose from failed invocation")
        return ""
    require(digest(path) == expected, f"Modified prediction {path.name}")
    return sha256(molecule(path.read_text()).encode()).hexdigest()


def detail(call, name, panel, key, position, warm):
    info = call.get("info", {})
    item = dict(panel=panel, case=key, method=name, cpu=call["cpu"], order=position,
                pool=info.get("pool_size"), rescored=info.get("rescored_candidates"),
                fallback=int(bool(info.get("fallback"))), conditioned=int(bool(info.get("weft_conditioned"))),
                conditioning_fallback=int(bool(info.get("conditioning_fallback"))),
                rotors=info.get("rotors"), spinnaker=int(bool(info.get("spinnaker"))),
                promoted_from=info.get("ensemble_original_rank"), selected=(info.get("selected") or [None])[0])
    if warm:
        require(not set(call["stages"]).difference(TIMINGS), "Unknown stage timing")
        for stage, value in call["stages"].items():
            item[stage] = finite(value)
    else:
        require(not call["stages"], "Stage timing inside a fresh command")
    return item


def scores(row, panel, case, label, pose, flags):
    require(row["case"] == case and row["batch"] == "corrected", "Wrong scoring inputs")
    require((row["status"] == "0") == bool(pose), "Score and command disagree")
    record = dict(panel=panel, case=case, method=label, pose=pose,
                  rmsd_angstrom=row["rmsd_angstrom"], within_2A=row["within_2A"],
                  valid_top1=row["valid_top1"], checks="".join(row[name] or "-" for name in flags),
                  error=row["evaluation_error"], seconds=row["seconds"])
    outcome(record)
    return record


def read_scores(path):
    results = {}
    for row in read(path):
        key = row["case"], row["engine"]
        require(key not in results, f"Duplicate score {key}")
        results[key] = row
    return results


def extract(root, output, registry, label, spec, signatures, flags):
    source = root / label
    warm = label == "warm"
    prefix = "reference-" if warm else ""
    choices = methods(spec)
    with table(output / f"{label}.csv.gz", COLUMNS) as rows, \
            table(output / f"{label}-calls.csv.gz", DETAILS + (TIMINGS if warm else ())) as calls:
        for panel in PANELS:
            all_rows = read_scores(root / "scored" / (panel + ".csv"))
            selected = {(k, m.removeprefix(prefix)): r for (k, m), r in all_rows.items()
                        if m.startswith("reference-") == warm}
            expected = {k for p, k in registry if p == panel}
            files = {f.stem: f for f in (source / "receipts" / panel).glob("*.json")}
            require(files.keys() == expected, f"Receipt roster mismatch {panel}")
            for key in sorted(expected):
                requested = load(files[key])
                plan = sorted(spec["treatments"], key=lambda name: order(f"{panel}/{key}/{name}"))
                require(list(requested) == plan, f"Wrong method order at {panel}/{key}")
                require(len({x["cpu"] for x in requested.values()}) == 1, "Case moved between CPUs")
                inputs = []
                case = registry[panel, key]
                for index, name in enumerate(plan):
                    call = requested[name]
                    if not call["status"]:
                        require(call["run"]["docked"] == 1, "Missing successful prediction")
                        inputs.append(verify_run(call["run"], name, case.occupied, signatures))
                    calls.writerow(detail(call, name, panel, key, index, warm))
                require(all(item == inputs[0] for item in inputs), f"Prepared inputs changed at {panel}/{key}")
                for name, arm in sorted(choices.items()):
                    row = selected.pop((key, name))
                    call = requested[arm]
                    require(row["site"] == case.site and row["cpu"] == spec["cpu"], "Site or CPU mismatch")
                    measured = call["seconds"] if arm == name else None
                    require((float(row["seconds"]) if row["seconds"] else None) == measured, "Timing mismatch")
                    require((row["status"] == "0") == (call["status"] == 0), "Failure mismatch")
                    signature = None if call["status"] else call["files"][name]
                    path = source / "predictions" / panel / name / (key + ".sdf")
                    rows.writerow(scores(row, panel, key, name, pose_digest(path, signature), flags))
            require(not selected, f"Unexpected scores {panel}")


def extract_library(root, output, registry, cold, signatures, flags):
    bundle = root / "batch"
    members = library_index(bundle, cold)
    with table(output / "batch-calls.csv.gz", LIBRARY_FIELDS) as calls:
        for path in sorted((bundle / "receipts").glob("*.json")):
            records = load(path)
            names = sorted(LIBRARY, key=lambda label: order(path.stem + "/" + label))
            require([r["engine"] for r in records] == names, "Wrong batch order")
            require(len({r["cpu"] for r in records}) == 1, "Batch moved between CPUs")
            for i, call in enumerate(records):
                cases = [tuple(x.split("/")) for x in call["cases"]]
                sites = {registry[key].occupied for key in cases}
                require(len(sites) == 1, "Mixed pocket sources in one library")
                if call["run"]:
                    verify_run(call["run"], call["engine"], sites.pop(), signatures, len(cases))
                calls.writerow(dict(batch=path.stem, method=call["engine"], cpu=call["cpu"], order=i,
                                    size=len(cases), seconds=finite(call["seconds"], positive=True),
                                    cases=" ".join(call["cases"])))
    with table(output / "batch.csv.gz", COLUMNS) as rows:
        for panel in PANELS:
            path = root / "scored/library" / (panel + ".csv")
            raw = read_scores(path) if path.exists() else {}
            for (p, key), group in sorted(members.items()):
                if p != panel:
                    continue
                for name, signature in sorted(group.items()):
                    row = raw.pop((key, "library-" + name))
                    require(row["site"] == registry[p, key].site and not row["seconds"] and
                            row["cpu"] == cold["cpu"], "Unexpected clock or pocket source")
                    pose = bundle / "predictions" / panel / name / (key + ".sdf")
                    rows.writerow(scores(row, panel, key, name, pose_digest(pose, signature), flags))
            require(not raw, "Unexpected batched score")


def prepare(args):
    root = args.measurements
    registry = independent_roster(args.benchmark)
    from docking_benchmarks.protocol import FLAGS

    info = {}
    configs = {}
    for name, codes in (("cold", COLD), ("warm", WARM), ("batch", LIBRARY)):
        configs[name], info[name] = descriptor(root / name, name, codes)
    for key in ("cpu", "panel_sha256", "site_sha256", "workers"):
        require(info["warm"][key] == info["cold"][key] == info["batch"][key], f"Mismatched {key}")
    require(info["warm"]["finished"] <= info["cold"]["started"] < info["cold"]["finished"]
            <= info["batch"]["started"], "Clocks overlapped")
    inputs = verify_inputs(args.benchmark, info["cold"], registry)
    versions = dict(cold=COLD_COMMIT, warm=WARM_COMMIT, legacy=LEGACY_COMMIT)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        folder = Path(scratch) / "results"
        folder.mkdir()
        with (folder / "cases.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["panel", "case", "cohort", "site", "group"])
            for (panel, key), case in sorted(registry.items()):
                writer.writerow([panel, key, case.cohort, case.site, case.group])
        signatures = dict(cold={}, warm={})
        for label in ("cold", "warm"):
            extract(root, folder, registry, label, configs[label], signatures[label], FLAGS)
        extract_library(root, folder, registry, configs["cold"], signatures["cold"], FLAGS)
        # Recompute the pose-agreement choices and compare with the pre-scoring log.
        expected = list(read(root / "consensus.csv"))
        require(len(expected) == len(registry) * len(PAIRS), "Incomplete pre-scoring selection log")
        with table(folder / "consensus.csv.gz", tuple(expected[0])) as writer:
            for previous, fresh in zip(expected, selections(root / "cold"), strict=True):
                require(previous == {k: str(v) for k, v in fresh.items()}, "Changed selector log")
                writer.writerow(fresh)
        checksums = {p.name: digest(p) for p in folder.iterdir()}
        manifest = dict(sha256=checksums, flags=FLAGS, versions=versions, measurements=info,
                        models=signatures, inputs=inputs)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False, sort_keys=True) + "\n")
        folder.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="Independent benchmark checkout")
    parser.add_argument("measurements", type=Path, help="Parent of warm, cold, batch, consensus.csv and scored")
    parser.add_argument("--output", type=Path, default=RESULTS, help="New directory for public numerical records")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
