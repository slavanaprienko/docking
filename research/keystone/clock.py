"""Replay fresh command invocations, verify the SDF and time the whole prediction."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from docking.keystone import lantern
from docking.tributary import chemistry, output
from research.quartz import clock
from research.tributary.kit import Training, load, digest, sha, write
from research.tributary.sample import read_case, read_jobs, machine
from . import motif

TRIPLE = lantern.TRIPLE
CORE = ("first", "reach")
BASE = {
    "jade": ("jade", CORE),
    "foil": ("jade", TRIPLE),
    "strong": ("shell-tight", TRIPLE),
    "coupled": ("shell", TRIPLE),
    "rigid": ("cover", TRIPLE),
    "pellicle": ("shell", CORE),
    "short": ("shell", ("first", "folio")),
    "long": ("shell", ("reach", "folio")),
}


def source(root, method):
    if method in BASE:
        return (
            ("dovetail", method)
            if (root / "dovetail").is_dir()
            else ("motif", "jade-control" if method == "jade" else "surface-plus-folio")
        )
    if method in motif.TRIALS:
        return "motif", method
    if method.startswith("braid-"):
        return "braid", method[6:]
    if method.startswith("optic-"):
        return "tandem", method[6:]
    if method.startswith("fanfare-"):
        return "fanfare", method[8:]
    if method.startswith("crown-"):
        return "crown", method[6:]
    if method.startswith("cadence-"):
        return "cadence", method[8:]
    if method == "truss":
        return "truss", "truss"
    raise ValueError("Unknown method")


def specs(t, root, profiles):
    folder = root / "fits" if (root / "fits").is_dir() else root / "anchor"
    table = (
        root / "shoal-fit.json"
        if (root / "shoal-fit.json").exists()
        else folder / "shoal-fit.json"
    )
    weights, lineage = motif.folds(t, folder, surface=table)
    scores = load(table)["specs"]
    assigned = {i: f for f, (_, ids) in enumerate(t.folds, 1) for i in ids}
    stores = {}
    fits = {}
    models = {}
    for method in profiles:
        series, which = source(root, method)
        if series not in stores:
            path = root / series
            m = load(path / "manifest.json")
            rows = read_jobs(path)
            if (
                m["data"] != t.provenance()
                or [(r["id"], r["fold"]) for r in rows]
                != [(i, assigned[i]) for i in t.ids]
                or m["jobs_sha256"] != digest(rows)
            ):
                raise ValueError("Incorrect timing control")
            stores[series] = (path, m, rows)
        path, m, rows = stores[series]
        at = m["names"].index(which) if series != "tandem" else None
        if series == "truss":
            from . import truss

            file = root / "truss-fit.json"
            terms = load(file)["terms"]
            _, fitted, evidence = truss.models(t, root, file)
            if (
                m["models"] != evidence
                or m["source"] != sha(truss.__file__)
                or m["parameters"] != {"truss": 999}
            ):
                raise ValueError("Unmatched Truss run")
            for fold, (energy, force, selector) in fitted.items():
                models[method, fold] = dict(
                    energy=dict(zip(terms, energy, strict=True)),
                    force=force.tolist(),
                    selector=selector,
                )
            lineage[method] = dict(
                stage=series,
                name=which,
                at=at,
                pool=digest(m),
                launcher=sha(Path(lantern.__file__).with_name("__main__.py")),
            )
            continue
        key, parts = BASE.get(method, motif.TRIALS.get(method, ("shell-tight", TRIPLE)))
        if series == "motif" and (key, parts) != motif.TRIALS[which]:
            raise ValueError("Wrong timing source")
        if series == "braid" and series not in fits:
            fit = load(path / "fits.json")
            if digest(fit) != m["models"] or fit["train"] != t.provenance():
                raise ValueError("Different orientation models")
            fits[series] = fit["models"]
        if series == "tandem" and series not in fits:
            from . import sight

            poses, fit, _ = sight.read(t, root)
            fits[series] = fit["models"]
            stores[series] = (path, dict(m, selected=poses["predictions"]), rows)
        if series in ("fanfare", "crown"):
            from . import fanfare

            if series == "crown":
                from . import crown

                runner, panels, fit_dir = crown, crown.METHODS, root
            else:
                runner, panels, fit_dir = fanfare, motif.TRIALS, folder
            if m["source"] != sha(runner.__file__) or m["selections"] != fanfare.FITS:
                raise ValueError("Different search and selection")
            if series not in fits:
                fits[series] = fanfare.selectors(t, fit_dir)[0]
            raw, rule = which.rsplit("-", 1)
            key, parts = panels[raw]
        if series == "cadence" and series not in fits:
            fit = load(root / "cadence-fit.json")
            if digest(fit) != m["fit"] or fit["data"] != t.provenance():
                raise ValueError("Different contact scores")
            fits[series] = fit["models"]
        for f, (train, test) in enumerate(t.folds, 1):
            energy, force = weights[f]
            cols = list(range(373)) if key == "jade" else scores[key]["columns"]
            rank = energy[key][cols].tolist()
            selector = {}
            if series in ("braid", "tandem"):
                selector = fits[series][which]["coefficients"][str(f)]
                limit = fits[series][which]["settings"]["limit"]
            if series in ("fanfare", "crown"):
                selector, limit = fits[series][f][rule]
            if series == "cadence":
                chosen = fits[series][which]["folds"][str(f)]
                if chosen["fit"] != digest(train) or chosen["check"] != digest(test):
                    raise ValueError("Wrong purged split")
                rank = chosen["coefficients"]
                cols = list(range(len(rank)))
            model = dict(
                branches=parts,
                columns=cols,
                score=rank,
                force=force.tolist(),
                selector=selector,
            )
            if selector:
                model["limit"] = limit
            lantern.decode(model)
            models[method, f] = model
        lineage[method] = dict(stage=series, name=which, at=at, pool=digest(m))
    return stores, models, assigned, lineage


def stage(t, root, profiles, tmp, smoke):
    stores, models, assigned, origin = specs(t, root, profiles)
    panels = clock.panel(t)
    if smoke:
        panels = {"smoke": panels["groups"][:2]}
    keep = set().union(*panels.values())
    files = {}
    stamps = {}
    for j, ((method, fold), model) in enumerate(models.items()):
        file = tmp / f"fit-{j}.json"
        write(file, model)
        files[method, fold] = file
        stamps[f"{method}/{fold}"] = digest(model)
    jobs = []
    for idx, i in enumerate(t.ids):
        if i not in keep:
            continue
        base = tmp / str(idx)
        base.mkdir()
        data = t.inputs(i)
        mol = chemistry.prepare(*data).mol
        inputs = [base / f for f in clock.INPUTS]
        for path, content in zip(inputs, data, strict=True):
            path.write_bytes(content)
        for j, method in enumerate(profiles):
            info = origin[method]
            folder, meta, rows = stores[info["stage"]]
            saved = read_case(folder, rows[idx])
            if info["stage"] == "tandem":
                selected = meta["selected"][info["name"]]["choice"][idx]
                xyz = saved["xyz"][saved["outer"] == assigned[i]][selected]
            else:
                xyz = saved["xyz"][info["at"]]
            expect = output.as_sdf(mol, xyz, engine="keystone")
            command = [
                sys.executable,
                "-B",
                "-m",
                "docking.keystone" if method == "truss" else "docking.keystone.lantern",
                files[method, assigned[i]],
                *inputs,
                base / f"{j}.sdf",
            ]
            jobs.append((i, method, command, expect))
    jobs.sort(key=lambda entry: digest(["Keystone/commands", entry[0], entry[1]]))
    return jobs, panels, origin, stamps


def run(kit, root, out, profiles, workers, smoke):
    if len(set(profiles)) != len(profiles) or "jade" not in profiles or workers < 1:
        raise ValueError("Unique profiles including Jade required")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("KIT", "WORK", "PYTHONPATH", "SCORER_SOURCE", "SCORER_PYTHON")
    }
    for key in clock.THREADS:
        env[key + ("_NUM_THREADS" if key != "VECLIB_MAXIMUM" else "_THREADS")] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    with TemporaryDirectory() as folder:
        with Training(kit) as t:
            jobs, panels, origin, models = stage(t, root, profiles, Path(folder), smoke)
            data = t.provenance()
        results = []
        start = monotonic()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for j, row in enumerate(ex.map(partial(clock.one, env=env), jobs), 1):
                results.append(row)
                if j % 50 == 0:
                    print(j, len(jobs), round(monotonic() - start, 1), flush=True)
    score = clock.summarize(results, panels, profiles)
    cpu = platform.processor()
    path = Path("/proc/cpuinfo")
    if path.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in path.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    for panel, rows in score.items():
        print(panel, {k: round(v["mean"], 3) for k, v in rows.items()}, flush=True)
    if not smoke:
        write(out.with_suffix(".private.json"), results)
        write(
            out,
            dict(
                data=data,
                source=sha(__file__),
                program=sha(lantern.__file__),
                helper=sha(clock.__file__),
                models=models,
                panels=digest(panels),
                inputs=origin,
                machine=machine(),
                cpu=cpu,
                threads=1,
                workers=workers,
                seconds=score,
                replayed=len(jobs),
                records=digest(results),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("profiles", nargs="+")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    run(**vars(p.parse_args()))
