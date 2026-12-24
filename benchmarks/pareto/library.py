"""Time real multi-query calls with identical receptor, pocket and marker bytes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import run
from .stage import sha


def groups(cases):
    by_pocket = defaultdict(list)
    for item in cases:
        _, _, source, site = item
        key = (sha(source / "protein.pdb"), sha(source / "box.json"), sha(site) if site else "")
        by_pocket[key].append(item)
    return [sorted(batch) for _, batch in sorted(by_pocket.items()) if len(batch) >= 2]


def batch_call(batch, root, names):
    _, _, source, site = batch[0]
    cases = [f"{panel}/{key}" for panel, key, _, _ in batch]
    identity = sha256("\n".join(cases).encode()).hexdigest()[:16]
    records = []
    for name in sorted(names, key=lambda label: run.order(identity + "/" + label)):
        with TemporaryDirectory(prefix="trim-library-") as scratch:
            out = Path(scratch) / "run"
            args = run.arguments(source.resolve(), site.resolve() if site else None, name, out)
            for _, _, other, _ in batch[1:]:
                args.extend(["--ligand", str(other.resolve() / "query.sdf")])
            start = run.stamp()
            status, seconds, err = run.invoke(args, cold=True)
            # A partial library returns nonzero. Keep its per-ligand results.
            report = {}
            if (out / "run.json").is_file():
                report = json.loads((out / "run.json").read_text())
                profile, budget, box = run.recipe(name)
                expected = json.loads((source / "box.json").read_text())
                with (out / "scores.tsv").open() as file:
                    table = list(csv.DictReader(file, delimiter="\t"))
                if (len(table) != len(batch) or report["requested"] != len(batch)
                        or [int(r["index"]) for r in table] != list(range(1, len(batch) + 1))
                        or report["profile"] != profile or report["search_budget"] != budget
                        or report["threads"] != 1 or report["modes"] != 1 or report["seed"] != 17
                        or report["rosette"] != (site is not None and not box)
                        or any(abs(a-b) > 1e-7 for i, field in enumerate(("center", "size"))
                               for a, b in zip(report[field], expected[i], strict=True))):
                    raise ValueError(f"Wrong library inputs for {identity}/{name}")
                ok = [row["status"] == "docked" for row in table]
                if sum(ok) != report["docked"] or bool(status) == all(ok):
                    raise ValueError(f"Inconsistent library outcome for {identity}/{name}")
            elif not status:
                raise ValueError(f"Missing report for {identity}/{name}")
            else:
                ok = [False] * len(batch)
            hashes = []
            for i, (panel, key, _, _) in enumerate(batch, 1):
                pose = out / f"poses/ligand-{i}-poses.sdf"
                if not ok[i-1]:
                    if pose.exists():
                        raise ValueError("Output for a failed ligand")
                    hashes.append(None)
                    continue
                if pose.read_text().count("$$$$") != 1:
                    raise ValueError("Expected one first pose")
                target = root / "predictions" / panel / name / (key + ".sdf")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(pose.read_bytes())
                hashes.append(sha(target))
            records.append(dict(batch=identity, cpu=run.CPU, cases=cases, engine=name,
                                seconds=seconds, poses=hashes, started=start, status=status, run=report,
                                error=err[-500:] if status else ""))
    destination = root / "receipts" / (identity + ".json")
    temp = destination.with_suffix(".partial")
    temp.write_text(json.dumps(records, allow_nan=False) + "\n")
    temp.replace(destination)
    return identity, len(batch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("markers", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--treatments", nargs="+", default=["q32", "n16", "n4", "w1"])
    p.add_argument("--limit", type=int, help="Restrict to this many shared pockets for a smoke test")
    args = p.parse_args()
    for v in run.THREAD_VARS:
        os.environ[v] = "1"
    cpus = (sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
            else [None] * (os.cpu_count() or 1))
    if not 1 <= args.workers <= len(cpus) or (args.limit is not None and args.limit < 1):
        p.error("Invalid worker count or sample size")
    if len(set(args.treatments)) != len(args.treatments) or "v015" in args.treatments:
        p.error("Use distinct current treatments for the library run")
    for name in args.treatments:
        run.recipe(name)
    batches = groups(run.cases(args.inputs, args.markers))[:args.limit]
    info = dict(cpu=run.cpu_model(), workers=args.workers, batches=len(batches),
                started=run.stamp(), cases=sum(map(len, batches)), treatments=args.treatments,
                site_sha256=sha(args.markers / "sha256.json"),
                panel_sha256={p: sha(args.inputs / p / "panel.json") for p in run.PANELS})
    args.out.mkdir(parents=True)
    (args.out / "study.json").write_text(json.dumps(info, indent=2) + "\n")
    (args.out / "receipts").mkdir()
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    for cpu in cpus[:args.workers]:
        queue.put(cpu)
    with ProcessPoolExecutor(args.workers, initializer=run.worker, initargs=(queue, True),
                             mp_context=ctx) as pool:
        jobs = [pool.submit(batch_call, group, args.out, args.treatments) for group in batches]
        for i, job in enumerate(as_completed(jobs), 1):
            print(run.stamp(), i, *job.result(), flush=True)
    (args.out / "finished").write_text(run.stamp() + "\n")


if __name__ == "__main__":
    main()
