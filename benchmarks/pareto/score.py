"""Apply the independent suite's corrected first-pose verifier after all calls finish."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import sys

from .run import molecule, order
from .stage import PANELS, sha


def answer_dir(base, panel):
    if panel.startswith("posex"):
        return base / "sources/posex_set.zip"
    if panel == "tide":
        return base / "build/tide/answers"
    if panel == "tide-added":
        return base / "build/tide-answers"
    return base / "work" / (panel + "-answers")


def methods(study):
    result = {name: name for name in study["treatments"]}
    if study["cold"]:
        return result
    for name in study["shadow"]:
        for label in ("archive", "raw", "prefix", "secondary", "expanded", "rigging", "ballast", "shift"):
            result[name + "-" + label] = name
    return result


def shard(opts, panel, rows, study, labels):
    from docking_benchmarks.evaluate import evaluate_one, references
    from docking_benchmarks.poses import make_evaluator

    evaluator = make_evaluator()
    args = SimpleNamespace(root=opts.inputs / panel, panel=panel, corrected=True,
                           case=False, answers=answer_dir(opts.benchmark, panel))
    outputs = []
    with references(args.answers, panel, rows) as context:
        for row in rows:
            key = row["target"]
            meta = opts.study / "receipts" / panel / (key + ".json")
            receipt = json.loads(meta.read_text())
            scored = {}
            for name, treatment in labels.items():
                record = receipt[treatment]
                args.predictions = opts.study / "predictions" / panel / name
                prediction = args.predictions / (key + ".sdf")
                if record["status"]:
                    if prediction.exists() or record["files"]:
                        raise ValueError(f"Output for failed case {key}/{name}")
                    identity = None
                else:
                    if record["files"][name] != sha(prediction):
                        raise ValueError(f"Changed pose for {key}/{name}")
                    # Reuse the same test only for the same case and molecular block.
                    identity = molecule(prediction.read_text())
                if identity not in scored:
                    scored[identity] = evaluate_one(args, row, name, evaluator, context)
                result = dict(scored[identity], engine=name, cpu=study["cpu"],
                              seconds=record["seconds"] if treatment == name else None)
                outputs.append(result)
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    args = p.parse_args()
    if args.workers < 1 or len(set(args.panels)) != len(args.panels):
        p.error("Provide distinct panels and at least one scoring worker")
    if not (args.study / "finished").is_file():
        p.error("Finish the measurement before scoring the predictions")
    study = json.loads((args.study / "study.json").read_text())
    sys.path.insert(0, str(args.benchmark.resolve()))
    from docking_benchmarks.evaluate import save, validate_roster

    names = methods(study)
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
            tasks = [pool.submit(shard, args, panel, rows[i::n], study, names) for i in range(n)]
            outputs = []
            for task in as_completed(tasks):
                outputs.extend(task.result())
            if len(outputs) != len(rows) * len(names):
                raise ValueError(f"Incomplete output for {panel}")
            save(outputs, file)
            print(panel, len(rows), dict(Counter(row["engine"] for row in outputs if row["valid_top1"])),
                  "failures", sum(bool(r["evaluation_error"]) for r in outputs), flush=True)


if __name__ == "__main__":
    main()
