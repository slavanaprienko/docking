"""Interleave full commands and require byte equality with frozen predictions."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import os
import platform
import subprocess
import sys

import numpy as np

from research.quartz import clock
from research.tributary.kit import Training, digest, load, sha, write
from . import bezel, capsule, ephemeris, horologe, zenith
from .samples import require

PROFILES = {
    "balance": ("analemma", "response.rings.5.first", 5, "direct"),
    "kepler": ("kepler", "learned.start.5.first", 5, "learned"),
    "mean": ("kepler", "mean.start.9.pair", 9, "mean"),
}
NAMES = ("truss", *PROFILES)
MARGIN = 1.25


def weights(k, control, models, choices, fitting):
    m = control["parameters"][str(k)]
    original = dict(
        energy=dict(zip(control["terms"], m["score"], strict=True)),
        force=m["force"],
        selector=m["selector"],
    )
    columns = bezel.fields(control)["original"]
    require(np.all((columns < 13) | (columns >= 386)), "Unmatched measurements")
    columns = np.where(columns < 13, columns, columns - 373)
    artifacts = {"truss": dict(base=original, method="truss", count=999)}
    for key, (source, tag, n, method) in PROFILES.items():
        info = choices[source]["models"]
        fit = info[tag]["weights"][str(k)]
        trained = fit["fitting"] if key == "balance" else fit["train"]
        record = info[f"{tag}.hold{MARGIN:g}"]
        require(
            trained == digest(fitting)
            and record["margin"] == MARGIN
            and record["base"] == tag
            and record["count"] == 999 + len(fit["beta"]) + len(models[(k,)])
            and record["count"] <= 4096,
            "Changed deployed parameters",
        )
        artifacts[key] = dict(
            method=method,
            base=original,
            columns=columns.tolist(),
            selector=fit["beta"],
            field=models[(k,)].tolist(),
            limit=n,
            count=record["count"],
            margin=MARGIN,
        )
    return artifacts


def stage(kit, base, folder):
    with Training(kit) as t:
        s, records, models, _, stamp = zenith.read(t, base)
        control = load(base / "ephemeris/control.json")
        ephemeris.verify(t, control)
        choices = {k: load(base / (k + ".json")) for k in ("analemma", "kepler")}
        for table in choices.values():
            require(
                table["predictions"] == digest(table["choices"])
                and table["study"] == digest(s.header),
                "Unverified choices",
            )
        for key, (_, tag, _, _) in PROFILES.items():
            if key != "balance":
                require(
                    choices["kepler"]["models"][tag]["source_hash"] == stamp,
                    "Unrecognized motion",
                )
        panels = {
            k: [t.ids.index(name) for name in names]
            for k, names in clock.panel(t).items()
        }
        folder.mkdir(exist_ok=False)
        checks = {}
        for k, (fitting, _) in enumerate(t.folds, 1):
            for profile, data in weights(k, control, models, choices, fitting).items():
                fname = f"{k}-{profile}.json"
                write(folder / fname, data)
                checks[fname] = sha(folder / fname)
        rows = {}
        for i in sorted(set().union(*panels.values())):
            path = folder / str(i)
            path.mkdir()
            inputs = t.inputs(t.ids[i])
            for name, data in zip(clock.INPUTS, inputs, strict=True):
                (path / name).write_bytes(data)
            mol, _ = t.targets.molecule(inputs[1])
            raw = capsule.get(base / "zenith", records[i])
            held = ~raw["fit"]
            xyz = raw["xyz"][held]
            require(
                np.array_equal(raw["ids"][held], s.grid[s.check[i], : len(xyz)]),
                "Unmatched geometry",
            )
            expect = {"truss": control["expected"][i]}
            for key, (source, tag, n, _) in PROFILES.items():
                pick = choices[source]["choices"][f"{tag}.hold{MARGIN:g}"][i]
                require(0 <= pick < min(n, len(xyz)), "Missing frozen pose")
                expect[key] = ephemeris.fingerprint(mol, xyz[pick])
            rows[str(i)] = dict(
                fold=records[i]["fold"],
                expect=expect,
                inputs={n: sha(path / n) for n in clock.INPUTS},
            )
        write(
            folder / "study.json",
            dict(
                weights=checks,
                cases=rows,
                panels=panels,
                source=stamp,
                command=sha(horologe.__file__),
                proof={k: digest(v) for k, v in choices.items()},
                stage=sha(__file__),
            ),
        )
        print(len(rows), "distinct training cases", len(rows) * len(NAMES), "commands")


def timed(env, folder, out, key, profile, case):
    source = folder / key
    target = out / (key + "-" + profile + ".sdf")
    cmd = [
        sys.executable,
        "-m",
        "research.armillary.horologe",
        folder / f"{case['fold']}-{profile}.json",
        *(source / n for n in clock.INPUTS),
        target,
    ]
    start = perf_counter()
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
    elapsed = perf_counter() - start
    require(
        sha(target) == case["expect"][profile],
        f"Inconsistent {profile} prediction on training row {key}",
    )
    return dict(index=int(key), profile=profile, seconds=elapsed)


def summarize(rows, panels):
    values = {(r["index"], r["profile"]): r["seconds"] for r in rows}
    require(
        len(rows) == len(values) == len(NAMES) * len(set().union(*panels.values())),
        "Incomplete timing sample",
    )
    report = {}
    for k, cases in panels.items():
        elapsed = np.array([[values[i, method] for i in cases] for method in NAMES])
        require(np.isfinite(elapsed).all() and elapsed.min() > 0, "Invalid time")
        ix = np.random.default_rng(17).integers(len(cases), size=(10000, len(cases)))
        samples = elapsed[:, ix].mean(2)
        summary = {}
        for j, (profile, times) in enumerate(zip(NAMES, elapsed, strict=True)):
            ratio = samples[j] / samples[0]
            summary[profile] = dict(
                mean=times.mean(),
                p50=np.median(times),
                p90=np.quantile(times, 0.90),
                ratio=times.mean() / elapsed[0].mean(),
                interval=np.quantile(ratio, [0.025, 0.975]).tolist(),
            )
        report[k] = dict(n=len(cases), stats=summary)
    return report


def run(folder, out, workers, smoke):
    book = load(folder / "study.json")
    require(
        book["command"] == sha(horologe.__file__) and book["stage"] == sha(__file__),
        "Changed command",
    )
    for name, checksum in book["weights"].items():
        require(sha(folder / name) == checksum, "Changed coefficients")
    for i, r in book["cases"].items():
        require(
            all(sha(folder / i / n) == r["inputs"][n] for n in clock.INPUTS),
            "Changed inputs",
        )
    panels = book["panels"]
    if smoke:
        panels = {
            "smoke": [
                next(int(i) for i, r in book["cases"].items() if r["fold"] == k)
                for k in range(1, 6)
            ]
        }
    ids = set().union(*panels.values())
    jobs = [(str(i), p) for p in NAMES for i in ids]
    jobs.sort(key=lambda pair: digest(["Armillary/latency", pair]))
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("KIT", "WORK", "PYTHONPATH", "SCORER_SOURCE", "SCORER_PYTHON")
    }
    for k in clock.THREADS:
        env[k + ("_NUM_THREADS" if k != "VECLIB_MAXIMUM" else "_THREADS")] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    out.mkdir(exist_ok=False)
    start = perf_counter()
    rows = []
    with TemporaryDirectory() as scratch, (out / "times.jsonl").open("x") as stream:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(timed, env, folder, Path(scratch), i, p, book["cases"][i])
                for i, p in jobs
            ]
            try:
                for task in as_completed(futures):
                    row = task.result()
                    rows.append(row)
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    if len(rows) in (1, len(jobs)) or not len(rows) % 25:
                        print(
                            len(rows),
                            len(jobs),
                            round(perf_counter() - start, 2),
                            flush=True,
                        )
            except Exception:
                for task in futures:
                    task.cancel()
                raise
    cpu = platform.processor()
    proc = Path("/proc/cpuinfo")
    if proc.exists():
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in proc.read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    stats = summarize(rows, panels)
    write(
        out / "summary.json",
        dict(
            summary=stats,
            cpu=cpu,
            threads=1,
            smoke=smoke,
            workers=workers,
            elapsed=perf_counter() - start,
            commands=len(rows),
            cases=len(ids),
            study=digest(book),
            records=digest(rows),
            source=sha(__file__),
            config=sha(horologe.__file__),
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--kit", type=Path)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.kit:
        stage(a.kit, a.folder, a.out)
    else:
        run(a.folder, a.out, a.workers, a.smoke)
