"""Where does a near-native pose first appear in an untouched search pool?

This diagnostic applies only to cases already in the evaluation frame. PoseX
needs a separate protein alignment for each pose. Its cases are out of scope.
The scoring step starts after all predictions and archive digests are sealed.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache, partial
import gzip
from hashlib import sha256
from io import StringIO
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.box.judge import seal, verify
from benchmarks.pareto.run import molecule
from benchmarks.pareto.score import answer_dir
from benchmarks.pareto.stage import sha
from benchmarks.pareto.study import require

LIMIT = 128
ORDERS = ("minimum", "compact", "wall")
COLUMNS = ("panel", "case", "pool", "archive", "n", *ORDERS, "joint", "failed", "trace")


def preserve(case, pool, values, wall, path):
    """Keep the actual mol blocks and permutations. No answer files are needed."""
    xyz = pool["poses_A"]
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "raw.sdf"
        case.write(target, xyz, range(len(xyz)), guard=False)
        blob = gzip.compress(target.read_bytes(), compresslevel=1, mtime=0)
    with path.open("xb") as f:
        np.savez(
            f,
            xyz=xyz,
            sdf=np.frombuffer(blob, dtype=np.uint8),
            minimum=np.argsort(pool["native_energy"], kind="stable"),
            compact=np.argsort(-values, kind="stable"),
            wall=np.argsort(wall - values, kind="stable"),
        )
    return sha(path)


def restore(path, row, folder):
    require(sha(path) == row["archive"], "Changed archive")
    with np.load(path, allow_pickle=False) as data:
        xyz = data["xyz"]
        orders = {k: data[k] for k in ORDERS}
        items = gzip.decompress(data["sdf"].tobytes()).decode().split("$$$$\n")
    n = row["candidates"]
    require(
        0 < len(xyz) == n == len(items) - 1
        and not items.pop()
        and np.isfinite(xyz).all()
        and sha256(xyz.tobytes()).hexdigest() == row["pool"],
        "Pool differs from prediction",
    )
    for name, ids in orders.items():
        require(
            ids.dtype.kind in "iu"
            and ids.shape == (n,)
            and np.array_equal(np.sort(ids), np.arange(n)),
            "Invalid permutation",
        )
        if name != "wall":
            choice = row["methods"][name]
            saved = folder / name / (row["case"] + ".sdf")
            require(
                choice["selected"] == [int(ids[0])]
                and sha(saved) == choice["sha256"]
                and molecule(items[ids[0]]) == molecule(saved.read_text()),
                "Raw winner differs from the published first pose",
            )
    return xyz, orders, items


def possible(xyz, centers):
    """Centroid distance is a lower bound under any permutation of heavy atoms."""
    # The search stores full precision. Each coordinate rounds to four decimals
    # in the mol block. Use an extra 0.001 Å, well above sqrt(3) * 0.00005.
    x = xyz.astype(float).mean(axis=1)
    return np.any(np.linalg.norm(x[:, None] - centers[None], axis=-1) <= 2.001, axis=1)


def first_hits(orders, eligible, near, physical):
    """A zero rank denotes a miss. Short-circuit only after the first success."""
    found = {}
    for k, ids in orders.items():
        found[k] = next(
            (i for i, j in enumerate(ids, 1) if eligible[j] and near(int(j))), 0
        )
    trace = []
    found["joint"] = 0
    for rank, j in enumerate(orders["wall"][:LIMIT], 1):
        if not eligible[j] or not near(int(j)):
            continue
        flags, error = physical(int(j))
        trace.append([rank, flags, error])
        if not error and flags == "1" * 20:
            found["joint"] = rank
            break
    return found, trace


@lru_cache(maxsize=1)
def evaluator():
    from docking_benchmarks.poses import make_evaluator

    return make_evaluator()


def inspect(pair, *, benchmark, inputs, study, archive):
    from posebusters.modules.rmsd import robust_rmsd
    from posebusters.tools.loading import safe_load_mol
    from rdkit import Chem

    panel, key = pair
    require(not panel.startswith("posex"), "PoseX needs pose-specific alignment")
    folder = study / panel
    row = json.loads((folder / (key + ".json")).read_bytes())
    require((row["panel"], row["case"]) == pair, "Mismatched prediction identity")
    xyz, orders, items = restore(archive / panel / (key + ".npz"), row, folder)
    truth = answer_dir(benchmark, panel) / key / "truth.sdf"
    source = inputs / panel / "inputs" / key
    ev = evaluator()
    ref = safe_load_mol(truth, **ev.config["loading"]["mol_true"])
    require(ref is not None, "Missing reference molecule")
    heavy = Chem.RemoveHs(ref, sanitize=False)
    centers = np.array([c.GetPositions().mean(axis=0) for c in heavy.GetConformers()])
    require(
        len(centers) and np.isfinite(centers).all(), "Invalid experimental coordinates"
    )
    mask = (
        possible(xyz, centers)
        if heavy.GetNumAtoms() == xyz.shape[1]
        else np.ones(len(xyz), dtype=bool)
    )
    failed = set()
    with TemporaryDirectory() as tmp:

        @lru_cache(maxsize=None)
        def check(j):
            out = verify(source, molecule(items[j]), Path(tmp), ev, truth, None)
            if out[-1]:
                failed.add(j)
            return out

        @lru_cache(maxsize=None)
        def near(j):
            # Mirror the SDF round trip in docking_benchmarks.poses.score_pose,
            # then invoke the pinned PoseBusters RMSD routine without Kabsch.
            try:
                mol = Chem.MolFromMolBlock(molecule(items[j]))
                require(mol is not None, "Missing prediction")
                mol.SetProp("_Name", "")
                pred = Chem.MolFromMolBlock(
                    Chem.MolToMolBlock(mol),
                    sanitize=False,
                    removeHs=False,
                    strictParsing=False,
                )
                values = [
                    robust_rmsd(ref, pred, conf_id_probe=i, heavy_only=True)
                    for i in range(ref.GetNumConformers())
                ]
                if np.isfinite(values).all():
                    return min(values) <= 2.0
            except (
                ArithmeticError,
                AssertionError,
                RuntimeError,
                ValueError,
                TypeError,
            ):
                pass
            return bool(check(j)[3])

        def physical(j):
            _, _, flags, is_near, _, error = check(j)
            require(is_near or error, "Geometry screen disagrees with verifier")
            return flags, error

        result, trace = first_hits(orders, mask, near, physical)
    return dict(
        panel=panel,
        case=key,
        pool=row["pool"],
        archive=row["archive"],
        n=row["candidates"],
        **result,
        failed=len(failed),
        trace=json.dumps(trace, separators=(",", ":")),
    )


def run(args):
    args.studies, args.pilot = [args.study], False
    ((_, _, keys, _),) = seal(args)
    keys = sorted(p for p in keys if not p[0].startswith("posex"))
    require(len(keys) == 1846, "Changed fixed-frame roster")
    work = partial(
        inspect,
        benchmark=args.benchmark,
        inputs=args.inputs,
        study=args.study,
        archive=args.archive,
    )
    rows = {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(work, k): k for k in keys}
        with args.out.with_suffix(".jsonl").open("x") as f:
            for i, item in enumerate(as_completed(futures), 1):
                k = futures[item]
                rows[k] = item.result()
                print(json.dumps(rows[k]), file=f, flush=True)
                if i <= 3 or i % 50 == 0 or i == len(keys):
                    print(i, len(keys), flush=True)
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[k] for k in keys)
    with args.out.open("xb") as f:
        f.write(gzip.compress(out.getvalue().encode(), mtime=0))


def validate(row):
    n = int(row["n"])
    value = {k: int(row[k]) for k in (*ORDERS, "joint", "failed")}
    require(
        n > 0
        and all(0 <= x <= n for x in value.values())
        and len({value[k] > 0 for k in ORDERS}) == 1,
        "A permutation cannot change full-pool geometry recovery",
    )
    trace = json.loads(row["trace"])
    eligible = 0 < value["wall"] <= LIMIT
    require(bool(trace) == eligible, "Missing physical evaluation")
    last, hit = 0, 0
    for rank, flags, error in trace:
        require(
            not hit
            and last < rank <= min(n, LIMIT)
            and (last > 0 or rank == value["wall"])
            and len(flags) == 20
            and (
                (not error and set(flags) <= {"0", "1"})
                or (error and set(flags) <= {"0", "1", "-"})
            ),
            "Invalid verification order or result",
        )
        last = rank
        if not error and flags == "1" * 20:
            hit = rank
    require(hit == value["joint"], "Joint hit does not have 20 passes on that pose")
    return dict(n=n, checked=len(trace), **value)


def describe(scores, final, keys):
    cutoffs = (1, 9, 32, LIMIT)
    by_rank = {
        name: {k: sum(0 < scores[i][name] <= k for i in keys) for k in cutoffs}
        for name in (*ORDERS, "joint")
    }
    misses = [k for k in keys if not final[k].hit]
    raw = sum(scores[k]["wall"] > 0 for k in keys)
    return dict(
        n=len(keys),
        candidates=sum(scores[k]["n"] for k in keys),
        median=float(np.median([scores[k]["n"] for k in keys])),
        geometry_in_pool=raw,
        ranks=by_rank,
        tested=sum(scores[k]["checked"] for k in keys),
        failures=sum(scores[k]["failed"] for k in keys),
        final_valid=len(keys) - len(misses),
        valid_without_valid_nominee=sum(
            final[k].hit and not scores[k]["joint"] for k in keys
        ),
        missed_despite_valid_nominee=sum(bool(scores[k]["joint"]) for k in misses),
        missed_unusable_nominees=sum(
            not scores[k]["joint"] and 0 < scores[k]["wall"] <= LIMIT for k in misses
        ),
        missed_below_cutoff=sum(scores[k]["wall"] > LIMIT for k in misses),
        missed_no_near_pose=sum(scores[k]["wall"] == 0 for k in misses),
    )


def summarize(folder, predictions=None):
    from benchmarks.box.report import outcomes, registration
    from . import flexibility
    from .waterline import integrity

    cases = registration()
    integrity(folder, cases)
    methods = outcomes([folder / "scores.csv.gz"], cases)
    subset = {k: v for k, v in cases.items() if not k[0].startswith("posex")}
    with gzip.open(folder / "candidates.csv.gz", "rt", newline="") as f:
        pools = {
            (r["panel"], r["case"]): (r["pool"], r["n"]) for r in csv.DictReader(f)
        }
    data = {}
    with gzip.open(folder / "seabed.csv.gz", "rt", newline="") as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames) == COLUMNS, "Wrong archive columns")
        for row in reader:
            k = row["panel"], row["case"]
            require(
                k in subset
                and k not in data
                and pools[k] == (row["pool"], row["n"])
                and len(bytes.fromhex(row["archive"])) == 32,
                "Unknown, repeated or changed pool",
            )
            if predictions:
                source = predictions / "waterline" / k[0] / (k[1] + ".json")
                record = json.loads(source.read_bytes())
                require(record["archive"] == row["archive"], "Wrong pool receipt")
            values = validate(row)
            for name in ("minimum", "compact"):
                winner = methods["waterline/" + name][k]
                require(
                    winner.near == (values[name] == 1),
                    f"RMSD mismatch for {k}/{name}",
                )
            data[k] = values
    require(data.keys() == subset.keys(), "Incomplete diagnostics")
    final = methods["waterline/lugwall"]
    parts = {k.family for k in subset.values()}
    result = {"pooled": describe(data, final, subset)}
    for panel in sorted(parts):
        keys = [k for k, c in subset.items() if c.family == panel]
        result[panel] = describe(data, final, keys)
    rotors = flexibility.load()
    for band in flexibility.BANDS:
        keys = [k for k in subset if flexibility.band(rotors[k]) == band]
        result[band + " rotatable bonds"] = describe(data, final, keys)
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="cmd", required=True)
    generate = commands.add_parser("run")
    for arg in ("benchmark", "inputs", "study", "archive", "out"):
        generate.add_argument(arg, type=Path)
    generate.add_argument("--workers", type=int, default=4)
    report = commands.add_parser("report")
    report.add_argument("folder", type=Path)
    report.add_argument("--predictions", type=Path)
    args = p.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        print(json.dumps(summarize(args.folder, args.predictions), indent=2))
