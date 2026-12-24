"""Apply the independent suite's corrected first-pose verifier after all calls finish."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import sys

from .companion import EXTRA
from .run import molecule, order
from .stage import PANELS, sha


def answer_dir(base, panel):
    if panel in ("astex-reverse", "redocking"):
        return base / "work/prepared" / panel / "answers"
    if panel == "astex-sites":
        return base / "work/astex-answers"
    if panel.startswith("posex"):
        return base / "sources/posex_set.zip"
    if panel == "tide":
        return base / "build/tide/answers"
    if panel == "tide-added":
        return base / "build/tide-answers"
    return base / "work" / (panel + "-answers")


def methods(study):
    result = {name: name for name in study["treatments"]}
    for name in study["shadow"]:
        for label in ("archive", "raw", "prefix", "secondary", "expanded", "rigging", "ballast", "shift"):
            result[name + "-" + label] = name
    if not study["cold"]:
        for name in ("q32", "q16"):
            if name in result:
                result[name + "-archive"] = name
    return result


def checked_prediction(path, record, name):
    if record["status"]:
        if path.exists() or record["files"]:
            raise ValueError(f"Output for failed case {path.stem}/{name}")
        return None
    if record["files"][name] != sha(path):
        raise ValueError(f"Changed pose for {path.stem}/{name}")
    return molecule(path.read_text())


def library_index(root, study):
    """Index all multi-query outputs. The clock covers each entire command."""
    if root is None:
        return {}
    if not (root / "finished").is_file():
        raise ValueError("Complete the library run before scoring")
    spec = json.loads((root / "study.json").read_text())
    if study["per_panel"] or any(spec[k] != study[k] for k in ("site_sha256", "panel_sha256")):
        raise ValueError("The full study and library run must use the same inputs")
    index = {}
    batches = list((root / "receipts").glob("*.json"))
    if len(batches) != spec["batches"]:
        raise ValueError("Missing library receipts")
    for path in batches:
        calls = json.loads(path.read_text())
        names = sorted(r["engine"] for r in calls)
        if names != sorted(spec["treatments"]):
            raise ValueError("Missing or repeated library treatments")
        cases = calls[0]["cases"]
        identity = sha256("\n".join(cases).encode()).hexdigest()[:16]
        if identity != path.stem or len(cases) < 2:
            raise ValueError("Invalid library identity")
        for row in calls:
            if row["cases"] != cases or row["batch"] != identity:
                raise ValueError("Mismatched library requests")
            for case, digest in zip(cases, row["poses"], strict=True):
                panel, key = case.split("/")
                group = index.setdefault((panel, key), {})
                if row["engine"] in group:
                    raise ValueError("Repeated library case")
                group[row["engine"]] = digest
    if len(index) != spec["cases"]:
        raise ValueError("Incomplete set of batched cases")
    return index


def shard(opts, panel, rows, studies, libraries):
    from docking_benchmarks.evaluate import evaluate_one, references
    from docking_benchmarks.poses import make_evaluator

    evaluator = make_evaluator()
    args = SimpleNamespace(root=opts.inputs / panel, panel=panel, corrected=True,
                           case=False, answers=answer_dir(opts.benchmark, panel))
    outputs = []
    with references(args.answers, panel, rows) as context:
        for row in rows:
            key = row["target"]
            scored = {}
            for source, prefix, study in studies:
                meta = source / "receipts" / panel / (key + ".json")
                receipt = json.loads(meta.read_text())
                for name, treatment in methods(study).items():
                    record = receipt[treatment]
                    args.predictions = source / "predictions" / panel / name
                    prediction = args.predictions / (key + ".sdf")
                    identity = checked_prediction(prediction, record, name)
                    # Only reuse a test within this exact case and molecular block.
                    if identity not in scored:
                        scored[identity] = evaluate_one(args, row, name, evaluator, context)
                    result = dict(scored[identity], engine=prefix + name, cpu=study["cpu"],
                                  seconds=record["seconds"] if treatment == name else None)
                    outputs.append(result)
            for name, digest in libraries.get((panel, key), {}).items():
                args.predictions = opts.library / "predictions" / panel / name
                prediction = args.predictions / (key + ".sdf")
                record = dict(status=int(digest is None), files={name: digest} if digest else {})
                identity = checked_prediction(prediction, record, name)
                if identity not in scored:
                    scored[identity] = evaluate_one(args, row, name, evaluator, context)
                outputs.append(dict(scored[identity], engine="library-" + name,
                                    cpu=studies[0][2]["cpu"], seconds=None))
    return outputs


def studies(args):
    sources = [(args.study, "")]
    if args.reference:
        sources.append((args.reference, "reference-"))
    result = []
    for source, prefix in sources:
        if not (source / "finished").is_file():
            raise ValueError("Finish the measurements before scoring the predictions")
        spec = json.loads((source / "study.json").read_text())
        if result:
            for field in ("cases", "per_panel", "site_sha256", "panel_sha256"):
                if result[0][2][field] != spec[field]:
                    raise ValueError(f"Different study {field}")
        result.append((source, prefix, spec))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path, help="Also score a second run on the same cases")
    p.add_argument("--library", type=Path, help="Score all batched predictions under the same protocol")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--panels", nargs="+", choices=(*PANELS, *EXTRA), default=PANELS)
    args = p.parse_args()
    if args.workers < 1 or len(set(args.panels)) != len(args.panels):
        p.error("Provide distinct panels and at least one scoring worker")
    jobs = studies(args)
    study = jobs[0][2]
    libraries = library_index(args.library, study)
    sys.path.insert(0, str(args.benchmark.resolve()))
    from docking_benchmarks.evaluate import save, validate_roster

    names = [prefix + name for _, prefix, config in jobs for name in methods(config)]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for panel in args.panels:
            file = args.out / (panel + ".csv")
            if file.exists():
                raise FileExistsError(file)
            root = args.inputs / panel
            if sha(root / "panel.json") != study["panel_sha256"][panel]:
                raise ValueError(f"Inconsistent inputs for {panel}")
            rows = sorted(validate_roster(root, panel), key=lambda row: order(panel + "/" + row["target"]))
            rows = rows[:study["per_panel"] or None]
            n = min(args.workers, len(rows))
            subset = {case: items for case, items in libraries.items() if case[0] == panel}
            tasks = [pool.submit(shard, args, panel, rows[i::n], jobs, subset) for i in range(n)]
            outputs = []
            for i, task in enumerate(as_completed(tasks), 1):
                outputs.extend(task.result())
                print(f"{panel} finished {i}/{len(tasks)} shards", flush=True)
            if len(outputs) != len(rows) * len(names) + sum(map(len, subset.values())):
                raise ValueError(f"Incomplete output for {panel}")
            grouped = [r for r in outputs if r["engine"].startswith("library-")]
            if grouped:
                save(grouped, args.out / "library" / file.name)
            outputs = [r for r in outputs if not r["engine"].startswith("library-")]
            save(outputs, file)
            print(panel, len(rows), dict(Counter(row["engine"] for row in outputs if row["valid_top1"])),
                  "failures", sum(bool(r["evaluation_error"]) for r in outputs), flush=True)


if __name__ == "__main__":
    main()
