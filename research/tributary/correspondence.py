"""Training-only diagnostic of aromatic atom equivalence in the RMSD calculation.

Do not change submissions or the official endpoint. Recreate the evaluated
molecular records, then repeat only the RMSD calculation on aromatic copies.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from docking.tributary.output import as_sdf
from .kit import Training, digest, load, sha, write
from .physical import read_records, setup

AROMATIC = "e182fd39021af520794cef080e37c6855666f4c40c1591780c2fc838332a007c"
NAMES = ("rill", "flint_raw", "flint", "canopy")


def measure(job):
    from docking_benchmarks.aromatic import aromatic_copy
    from posebusters.modules.rmsd import check_rmsd
    from posebusters.tools.loading import safe_load_mol, safe_supply_mols
    from rdkit import Chem

    kit, base, row, header = job
    train, judge = setup(kit)
    case = row["id"]
    src = base / "first" / (case + ".npz")
    if sha(src) != header["sha256"]:
        raise ValueError("Changed search cache")
    with np.load(src, allow_pickle=False) as a:
        coords = a["xyz"]
    with TemporaryDirectory() as tmp:
        root = train.data.extract(case, Path(tmp) / "case", labels=True)
        query, _ = train.targets.molecule((root / "query.sdf").read_bytes())
        cfg = judge.config["loading"]
        truth = safe_load_mol(path=root / "truth.sdf", **cfg["mol_true"])
        canonical = aromatic_copy(truth)
        values = {}
        for name in NAMES:
            if name in ("rill", "flint_raw"):
                pick = 0 if name == "rill" else row["selected"][0]
                source = root / "output.sdf"
                source.write_text(as_sdf(query, coords[pick]))
            else:
                source = base / "first-oof" / name / (case + ".sdf")
                if sha(source) != row["sdf"][name]:
                    raise ValueError("Changed predictions")
            pred = root / "prediction.sdf"
            mol = Chem.SDMolSupplier(str(source))[0]
            mol.SetProp("_Name", "")
            Chem.MolToMolFile(mol, str(pred))
            raw = next(iter(safe_supply_mols(pred, indices=[0], **cfg["mol_pred"])))
            original = check_rmsd(raw, truth)["results"]["rmsd"]
            aromatic = check_rmsd(aromatic_copy(raw), canonical)["results"]["rmsd"]
            values[name] = dict(
                target=row["rmsd"][name],
                original=float(original),
                aromatic=float(aromatic),
            )
    return dict(id=case, values=values)


def main(kit, base, output, workers):
    from docking_benchmarks import aromatic

    if sha(aromatic.__file__) != AROMATIC:
        raise ValueError("Use the Headwaters 1.0.0 diagnostic")
    with Training(kit) as t:
        hdr = load(base / "first/manifest.json")
        meta = load(base / "first-oof/manifest.json")
        poses = read_records(base / "first-oof")
        entries = read_records(base / "first")
        if (
            meta["data"] != t.provenance()
            or meta["pool"] != digest(hdr)
            or digest(poses) != meta["jobs_sha256"]
            or digest(entries) != hdr["jobs_sha256"]
            or any([r["id"] for r in group] != t.ids for group in (poses, entries))
        ):
            raise ValueError("Unverified training predictions")
        output.mkdir(parents=True, exist_ok=False)
        start = monotonic()
        jobs = [(kit, base, r, h) for r, h in zip(poses, entries, strict=True)]
        results = []
        with (
            ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn")
            ) as ex,
            (output / "jobs.jsonl").open("x") as f,
        ):
            for r in ex.map(measure, jobs, chunksize=8):
                results.append(r)
                f.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
                if len(results) % 500 == 0:
                    print(
                        f"{len(results)} cases in {monotonic() - start:.1f}s",
                        flush=True,
                    )
        report = {}
        for task in ("cross", "redock"):
            report[task] = {}
            for name in NAMES:
                records = [
                    r["values"][name]
                    for r in results
                    if t.data.rows[r["id"]]["task"] == task
                ]
                x, y, z = [
                    np.array([s[k] for s in records])
                    for k in ("target", "original", "aromatic")
                ]
                report[task][name] = dict(
                    cases=len(x),
                    training_2A=int((x <= 2).sum()),
                    registered_2A=int((y <= 2).sum()),
                    aromatic_2A=int((z <= 2).sum()),
                    registered_disagreements=int(((x <= 2) != (y <= 2)).sum()),
                    aromatic_disagreements=int(((x <= 2) != (z <= 2)).sum()),
                    different_distances_1e_3=int((np.abs(x - y) > 0.001).sum()),
                    aromatic_different_distances_1e_3=int(
                        (np.abs(x - z) > 0.001).sum()
                    ),
                    aromatic_max_absolute_delta=float(np.max(np.abs(x - z))),
                )
        write(
            output / "manifest.json",
            dict(
                role="train",
                source=sha(__file__),
                pose_table=digest(meta),
                jobs_sha256=digest(results),
                diagnostic=AROMATIC,
                counts=report,
            ),
        )
        print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=4)
    main(**vars(p.parse_args()))
