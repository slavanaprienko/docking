"""Train with geometric labels and a clash proxy, holding the evaluation fixed.

No physical verdict is inferred here. The official evaluator still checks
the actual first-pose choices separately, with no clearance approximation.
"""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from rdkit import Chem
from docking.tributary.output import as_sdf
from hashlib import sha256
from time import monotonic
from research.rapids import channel
from research.tributary.kit import digest, load, write, sha
from . import capsule, quadrant, umbra


def one(job):
    kit, control, folder, r = job
    t, c, _ = umbra.state(kit, control)
    i = r["index"]
    p = capsule.get(folder, r)
    k = t.ids[i]
    query, _ = t.targets.molecule(t.inputs(k)[1])
    truth = Chem.MolFromMolBlock(
        t.data.read(k, "truth.sdf").decode(), sanitize=False, removeHs=False
    )
    pos = p["xyz"]
    held = p["fold"] == c["member"][i]
    picked = np.flatnonzero(held & (p["origin"] == 0))[r["choice"]]
    actual = sha256(as_sdf(query, pos[picked], engine="keystone").encode()).hexdigest()
    if actual != c["expected"][i]:
        raise ValueError("Wrong archived control")
    d = quadrant.measured(truth, query, pos)
    if d is None or not np.array_equal(
        d[held], channel.measured(truth, query, pos[held])
    ):
        d = np.asarray(channel.measured(truth, query, pos))
    if len(d) != len(pos) or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Invalid distances")
    return i, r["sha256"], d[~held].tolist(), d[held].tolist()


def run(kit, base, out, workers):
    table = load(base / "azimuth/manifest.json")
    start = monotonic()
    jobs = [
        (kit, base / "ephemeris/control.json", base / "azimuth", r)
        for r in table["rows"]
    ]
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        results = []
        for row in pool.map(one, jobs, chunksize=5):
            results.append(row)
            if len(results) % 500 == 0:
                print(len(results), round(monotonic() - start, 1), flush=True)
    files = {}
    for key, j in [("fit", 2), ("check", 3)]:
        file = out / (key + ".json")
        write(file, [dict(index=r[0], source=r[1], poses=r[j]) for r in results])
        files[key] = sha(file)
    write(
        out / "manifest.json",
        dict(
            files=files,
            table=digest(table),
            source=sha(__file__),
            method=sha(quadrant.__file__),
            scorer=sha(channel.__file__),
        ),
    )
    print("Scorer-SDF checks", len(results), round(monotonic() - start, 1))


def data(base, *, check=False):
    folder = base / "apogee"
    book = load(folder / "manifest.json")
    table = load(base / "azimuth/manifest.json")
    key = "check" if check else "fit"
    path = folder / (key + ".json")
    if (
        book["files"][key] != sha(path)
        or book["table"] != digest(table)
        or book["source"] != sha(__file__)
        or book["method"] != sha(quadrant.__file__)
        or book["scorer"] != sha(channel.__file__)
    ):
        raise ValueError("Different proxy analysis")
    rows = load(path)
    if [(m["index"], m["source"]) for m in rows] != [
        (k, r["sha256"]) for k, r in enumerate(table["rows"])
    ]:
        raise ValueError("Pose set changed")
    return rows, digest(book)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, required=True)
    run(**vars(p.parse_args()))
