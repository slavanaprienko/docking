"""Run the proposed installed command on fresh training inputs and verify every pose."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from time import perf_counter
import sys
import subprocess
import shutil
import sysconfig
import json
import numpy as np
from research.tributary.kit import Training, load, digest, sha, write
from docking.saros import require

MODULES = (
    "tributary/_rill",
    "keystone/_key",
    "keystone/_skin",
    "keystone/_trellis",
    "saros/_libration",
    "saros/_sundog",
)
HERE = Path(__file__).resolve().parents[2]


def prepare(root, cfg, folder):
    libraries = {}
    for stem in MODULES:
        key = "docking/" + stem + sysconfig.get_config_var("EXT_SUFFIX")
        libraries[key] = sha(HERE / key)
    for k in range(1, 6):
        for name, fingerprint in {**cfg["source"], **libraries}.items():
            src = HERE / name
            dst = root / str(k) / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            require(sha(dst) == fingerprint, "Changed runtime")
        for name, model in [("truss", "keystone/truss"), ("saros", "saros/model")]:
            fn = f"{k}-{name}.json"
            target = root / str(k) / "docking" / (model + ".json")
            shutil.copyfile(folder / fn, target)
            require(sha(target) == cfg["weights"][fn], "Changed coefficients")
    return libraries


def command(env, root, i, profile, record, raw):
    from research.quartz import clock

    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)
        files = [path / k for k in clock.INPUTS]
        target = path / "pose.sdf"
        for f, b, h in zip(files, raw, record["inputs"], strict=True):
            require(sha256(b).hexdigest() == h, "Unrecognized input")
            f.write_bytes(b)
        folder = root / str(record["fold"])
        cmd = [sys.executable, "-I", "-B", folder / "bin" / profile, *files, target]
        start = perf_counter()
        subprocess.run(cmd, check=True, env=env, cwd=path, stdout=subprocess.DEVNULL)
        seconds = perf_counter() - start
        checked = sha(target)
        require(checked == record[profile], f"Different first pose {profile} {i}")
        return dict(index=i, profile=profile, sha256=checked, seconds=seconds)


def validate(cfg, results, expected):
    records = {}
    for r in results:
        i, p = r["index"], r["profile"]
        require(
            (i, p) in expected
            and (i, p) not in records
            and r["sha256"] == cfg["cases"][i][p]
            and np.isfinite(r["seconds"])
            and r["seconds"] > 0,
            "Duplicated, missing or altered replay",
        )
        records[i, p] = r["seconds"]
    return records


def summary(records, panels):
    report = {}
    for name, ids in panels.items():
        times = np.array([[records[i, p] for i in ids] for p in ("truss", "saros")])
        draw = np.random.default_rng(17).integers(len(ids), size=(10000, len(ids)))
        a, b = times[:, draw].mean(2)
        report[name] = dict(
            n=len(ids),
            ratio=float(times[1].mean() / times[0].mean()),
            interval=np.quantile(b / a, [0.025, 0.975]).tolist(),
        )
        for k, v in zip(("truss", "saros"), times, strict=True):
            report[name][k] = dict(
                mean=float(v.mean()),
                median=float(np.median(v)),
                p90=float(np.quantile(v, 0.9)),
            )
    return report


def run(kit, folder, out, workers, smoke, seeds):
    from research.quartz import clock
    from research.tributary.sample import machine
    from . import telescope

    cfg = load(folder / "replay.json")
    require(
        (cfg["candidate"]["study"], cfg["candidate"]["method"]) == telescope.WINNER
        and cfg["candidate"]["gate"]
        and cfg["candidate"]["kind"] == "prediction",
        "Not the selected candidate",
    )
    require(1 <= workers <= 128, "Bad worker count")
    require(
        cfg["code"] == sha(telescope.__file__) and cfg["source"] == telescope.source(),
        "Different runtime or protocol",
    )
    with Training(kit) as t:
        require(
            cfg["training"] == t.provenance() and len(t.ids) == len(cfg["cases"]),
            "Different training packet",
        )
        panels = {
            k: [t.ids.index(i) for i in panel] for k, panel in clock.panel(t).items()
        }
        require(cfg["panels"] == panels and len(t.ids) == 4469, "Changed timing panel")
        matched = set().union(*panels.values())
        ids = range(len(t.ids))
        if smoke:
            ids = [
                next(i for i in ids if cfg["cases"][i]["fold"] == k)
                for k in range(1, 6)
            ]
            matched = set(ids)
        expected = {(i, "saros") for i in ids} | {(i, "truss") for i in matched}
        tasks = sorted(expected, key=lambda p: digest(["Armillary/confirmation", p]))
        out.mkdir(exist_ok=False)
        env = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", OMP_WAIT_POLICY="PASSIVE")
        for tag in clock.THREADS:
            env[tag + ("_THREADS" if tag == "VECLIB_MAXIMUM" else "_NUM_THREADS")] = "1"
        results = []
        with TemporaryDirectory() as tmp, (out / "progress.jsonl").open("x") as log:
            root = Path(tmp)
            libraries = prepare(root, cfg, folder)
            settings = dict(
                source=sha(__file__),
                input=digest(cfg),
                environment=machine(),
                libraries=libraries,
                workers=workers,
                smoke=smoke,
            )
            write(out / "start.json", settings)

            def record(r):
                results.append(r)
                log.write(json.dumps(r) + "\n")
                log.flush()

            for directory in seeds:
                prior = load(directory / "start.json")
                require(prior == settings, "Different replay settings")
                with (directory / "progress.jsonl").open() as fp:
                    for r in map(json.loads, fp):
                        record(r)
            done = validate(cfg, results, expected)
            start = perf_counter()
            with ThreadPoolExecutor(workers) as pool:
                futures = []
                try:
                    for i, p in tasks:
                        if (i, p) not in done:
                            futures.append(
                                pool.submit(
                                    command,
                                    env,
                                    root,
                                    i,
                                    p,
                                    cfg["cases"][i],
                                    t.inputs(t.ids[i]),
                                )
                            )
                    for f in as_completed(futures):
                        record(f.result())
                        if (
                            len(results) in (1, 10, len(tasks))
                            or len(results) % 100 == 0
                        ):
                            print(
                                len(results),
                                len(tasks),
                                round(perf_counter() - start, 2),
                                flush=True,
                            )
                except Exception:
                    for f in futures:
                        f.cancel()
                    raise
    times = validate(cfg, results, expected)
    require(len(times) == len(expected), "Incomplete replay")
    report = summary(times, {"smoke": ids} if smoke else cfg["panels"])
    evidence = dict(
        **settings,
        threads=1,
        replayed=len(results),
        outputs=sha(out / "progress.jsonl"),
        cases=len(ids),
        comparisons=len(matched),
        timings=report,
    )
    values = np.array([times[i, "saros"] for i in ids])
    evidence["invocation_seconds"] = dict(
        mean=float(values.mean()),
        median=float(np.median(values)),
        p90=float(np.quantile(values, 0.9)),
        maximum=float(values.max()),
    )
    write(out / "verified.json", evidence)
    print(report, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "folder", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seeds", type=Path, nargs="*", default=[])
    run(**vars(p.parse_args()))
