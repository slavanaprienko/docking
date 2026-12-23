"""Run serial cold-start CPU jobs. Directory layout is documented in PROTOCOL.md."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

env = os.environ.copy()
env.pop("PYTHONPATH", None)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[key] = "1"
env["CUDA_VISIBLE_DEVICES"] = ""
root = Path("build/tide").resolve()
methods = sys.argv[1:] or ["trim", "vina", "qvina2"]
roster = [r["target"] for r in csv.DictReader(Path(__file__).with_name("ledger.csv").open())
          if r["status"] == "included"]
for i, key in enumerate(roster):
    source = root / "inputs" / key
    pdbqt = root / "pdbqt" / key
    center, size = json.loads((source / "box.json").read_text())
    box = [item for name, values in (("center", center), ("size", size))
           for axis, v in zip("xyz", values) for item in ("--" + name + "_" + axis, str(v))]
    index = i % len(methods)
    for engine in methods[index:] + methods[:index]:
        d = root / "runs" / key / engine
        d.mkdir(exist_ok=True, parents=True)
        if (d / "result.json").exists():
            continue
        if engine == "trim":
            cmd = [sys.executable, "-m", ".".join((next(p.parent.name for p in (root / "release").glob("*/cli.py") if (p.parent / "refine").is_dir()), "refine")), "--rosette", "--threads", "1",
                   "--site", source / "site.sdf", "--receptor", source / "protein.pdb", "--ligand",
                   source / "query.sdf", "--out-dir", d / "out", "--seed", "17", "--modes", "9"]
        else:
            cmd = [root / engine, "--cpu", "1", "--seed", "17", "--num_modes", "9",
                   "--exhaustiveness", "8", *box]
            if engine == "gnina":
                cmd += ["--cnn", "fast", "--cnn_scoring", "rescore", "--no_gpu",
                        "-r", source / "protein.pdb", "-l", source / "query.sdf", "-o", d / "out.sdf"]
            else:
                cmd += ["--receptor", pdbqt / "protein.pdbqt", "--ligand", pdbqt / "query.pdbqt",
                        "--out", d / "out.pdbqt"]
        with (d / "log").open("w") as log:
            start = time.monotonic()
            try:
                status = subprocess.run(cmd, cwd=root / "release", env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=300).returncode
            except subprocess.TimeoutExpired:
                status = 124
            elapsed = time.monotonic() - start
        r = dict(target=key, engine=engine, seconds=elapsed, status=status)
        (d / "result.json").write_text(json.dumps(r))
        print(r, flush=True)
