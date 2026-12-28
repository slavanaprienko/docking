"""Apply the pinned physical checks to the exported training-fold predictions."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from .kit import Training, digest, load, sha, write
from .physical import setup, summarize, read_records


def evaluate(job):
    from docking_benchmarks.poses import score_pose

    kit, predictions, rows = job
    t, judge = setup(kit)
    results = []
    for row in rows:
        i = row["id"]
        with TemporaryDirectory() as temp:
            root = t.data.extract(i, Path(temp) / "inputs", labels=True)
            cache = {}
            methods = {}
            for method in ("flint", "canopy"):
                pose = predictions / method / (i + ".sdf")
                saved = sha(pose)
                if saved != row["sdf"][method]:
                    raise ValueError("Modified prediction")
                # The property block identifies the engine. Cache only the
                # identical molecular record in this one case.
                block = pose.read_bytes().split(b"M  END", 1)[0]
                if block not in cache:
                    try:
                        r = score_pose(judge, root, pose, root / "truth.sdf")
                        cache[block] = dict(
                            rmsd=r["rmsd"],
                            hit=r["joint"],
                            geometry=r["geometry"],
                            failed=[k for k, v in r["flags"].items() if not v],
                        )
                    except (
                        OSError,
                        RuntimeError,
                        ValueError,
                        IndexError,
                        KeyError,
                        TypeError,
                        AssertionError,
                        OverflowError,
                        StopIteration,
                    ) as exc:
                        cache[block] = dict(
                            rmsd=None,
                            hit=False,
                            geometry=False,
                            failed=[type(exc).__name__],
                        )
                methods[method] = cache[block]
            results.append(dict(id=i, evaluations=methods))
    return results


def main(kit, predictions, output, workers):
    with Training(kit) as t:
        manifest = load(predictions / "manifest.json")
        rows = read_records(predictions)
        if (
            manifest["data"] != t.provenance()
            or manifest["jobs_sha256"] != digest(rows)
            or [r["id"] for r in rows] != t.ids
        ):
            raise ValueError("Expected unmodified training-fold predictions")
        folds = {i: f for f, (_, check) in enumerate(t.folds, 1) for i in check}
        groups = defaultdict(list)
        for row in rows:
            name = row["id"]
            if folds[name] != row["fold"]:
                raise ValueError("Wrong fold")
            # Schedule the judge by query to reuse its internal energy cache.
            # Predictions already exist and the scorer evaluates each independently.
            groups[t.data.rows[name]["files"]["query.sdf"]].append(row)
        output.mkdir(parents=True, exist_ok=False)
        jobs = [(kit, predictions, group) for group in groups.values()]
        start = monotonic()
        results = {}
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as ex:
            for j, scored in enumerate(ex.map(evaluate, jobs), 1):
                results.update({r["id"]: r for r in scored})
                if j % 20 == 0:
                    print(
                        f"{j}/{len(jobs)} inputs, {len(results)} cases in {monotonic() - start:.1f}s",
                        flush=True,
                    )
        ordered = [results[i] for i in t.ids]
        metrics = {
            m: {k: summarize(t, ordered, m, k) for k in ("cross", "redock")}
            for m in ("flint", "canopy")
        }
        write(output / "scores.json", ordered)
        write(
            output / "manifest.json",
            dict(
                input=digest(manifest),
                data=t.provenance(),
                scores=digest(ordered),
                source=sha(__file__),
                metrics=metrics,
            ),
        )
        print(metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "predictions", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=1)
    main(**vars(p.parse_args()))
