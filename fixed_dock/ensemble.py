"""Rank saved poses from several receptor conformations in a shared pocket frame."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial.distance import cdist

from .ensemble_contacts import CCD_NAMES, FIELDS, SCHEMA, atom_names
from .interactions import poses
from .templates import alignment, digest, trace


def select(groups, modes, method):
    """Return (source, local mode) pairs. Coordinates must share atom order and frame."""
    if method not in ("consensus", "roundrobin") or modes < 1:
        raise ValueError("Use a positive mode count and consensus or roundrobin")
    candidates = [(i, j) for i, group in enumerate(groups) for j in range(len(group))]
    if not candidates:
        return []
    xyz = np.stack([groups[i][j] for i, j in candidates]).astype(float)
    if xyz.ndim != 3 or not xyz.shape[1] or xyz.shape[2] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite heavy-atom coordinates")
    if sum(bool(len(group)) for group in groups) == 1:
        return candidates[:modes]
    flat = xyz.reshape(len(xyz), -1)
    distances = cdist(flat, flat, "sqeuclidean") / xyz.shape[1]
    kernel = np.exp(-.5 * distances / 1.32**2)
    order = np.argsort([j for _, j in candidates], kind="stable")
    available = np.ones(len(candidates), bool)
    weights = np.exp(-np.array([j for _, j in candidates]) / 2.5)
    # Give each search equal mass when fewer poses were returned for some runs.
    if len({len(group) for group in groups if len(group)}) > 1:
        totals = np.bincount([i for i, _ in candidates], weights=weights)
        weights /= [totals[i] for i, _ in candidates]
    selected = []
    while available.any() and len(selected) < modes:
        if method == "consensus":
            choice = int(np.argmax(np.where(available, kernel @ weights, -1.)))
        else:
            choice = int(order[available[order]][0])
        selected.append(choice)
        weights *= 1 - kernel[choice]
        available[distances[choice] < 1.65**2] = False
    selected.extend(int(k) for k in order if k not in selected)
    return [candidates[k] for k in selected[:modes]]


def load_runs(paths):
    if len(paths) < 2 or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Supply at least two distinct run directories")
    sources, tables = [], []
    for path in paths:
        for filename in ("run.json", "scores.tsv", "prepared/receptor.cif", "prepared/library.cif"):
            if not (path / filename).resolve().is_relative_to(path.resolve()):
                raise ValueError(f"Expected {filename} inside the run directory")
        info = json.loads((path / "run.json").read_text(encoding="utf-8"))
        receptor = path / "prepared/receptor.cif"
        library = path / "prepared/library.cif"
        if not receptor.is_file() or not library.is_file():
            raise ValueError(f"{path} needs prepared inputs. Use --keep-prepared when docking")
        with (path / "scores.tsv").open(encoding="utf-8", newline="") as stream:
            table = list(csv.DictReader(stream, delimiter="\t"))
        if not table or [int(row["index"]) for row in table] != list(range(1, info["requested"] + 1)):
            raise ValueError(f"Inconsistent ligand indices in {path}")
        ids = [r["id"] for r in table]
        fingerprint = digest(library)
        if tables and (fingerprint != sources[0]["library_sha256"] or ids != [r["id"] for r in tables[0]]):
            raise ValueError("Each run must use the same prepared ligand library and IDs in the same order")
        center = np.asarray(info["center"], float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError(f"Invalid pocket center in {path}")
        mobile = trace(receptor, info["label_chain"], center)
        if not sources:
            anchor, origin = mobile, center
            fit = dict(rotation=np.eye(3).tolist(), shift=[0., 0., 0.], ca_rmsd_A=0.)
        else:
            fit = alignment(anchor, mobile, origin)
        offset = float(np.linalg.norm(center @ fit["rotation"] + fit["shift"] - origin))
        if offset > 7.5:
            raise ValueError(f"Aligned pocket centers differ by {offset:.2f} Å at {path}")
        sources.append(dict(source=len(sources) + 1, run=path.name, label_chain=info["label_chain"] or None,
                            alignment_chain=mobile[0], center_A=center.tolist(), center_offset_A=offset,
                            to_first=fit, library_sha256=fingerprint, receptor_sha256=digest(receptor),
                            scores_sha256=digest(path / "scores.tsv"), run_sha256=digest(path / "run.json")))
        tables.append(table)
    return sources, tables


def combine(paths, destination, modes=9, method="consensus"):
    """Select poses after alignment, then export each in its own receptor frame."""
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose a new output directory")
    if not 1 <= modes <= 24:
        raise ValueError("Use 1 to 24 modes")
    if method not in ("consensus", "roundrobin"):
        raise ValueError("Use consensus or roundrobin")
    sources, tables = load_runs(paths)
    library = gemmi.cif.read_file(str(paths[0] / "prepared/library.cif"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    summary = dict(schema=SCHEMA, method=method, modes=modes, requested=len(tables[0]), ranked=0, poses=0,
                   coordinate_frame="source_receptor", sources=sources, ligands=[], missing=[])
    with TemporaryDirectory(dir=destination.parent) as temporary:
        out = Path(temporary) / "ensemble"
        (out / "receptors").mkdir(parents=True)
        for path, source in zip(paths, sources, strict=True):
            source["receptor"] = f"receptors/receptor-{source['source']}.cif"
            shutil.copyfile(path / "prepared/receptor.cif", out / source["receptor"])
            if digest(out / source["receptor"]) != source["receptor_sha256"]:
                raise ValueError("The source receptor changed while copying the ensemble inputs")
        with (out / "ensemble.tsv").open("w", encoding="utf-8", newline="") as stream, \
                Chem.SDWriter(str(out / "ensemble.sdf")) as writer:
            table = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
            table.writeheader()
            for rows in zip(*tables, strict=True):
                ligands, groups, hashes = [], [], []
                for path, row, source in zip(paths, rows, sources, strict=True):
                    local = []
                    if row["status"] == "docked":
                        local = list(poses(path, row, library, modes))
                        if not local:
                            raise ValueError("A docked ligand has no poses")
                    else:
                        summary["missing"].append(dict(index=int(row["index"]), source=source["source"],
                                                       status=row["status"]))
                    fit = source["to_first"]
                    groups.append([mol.GetConformer().GetPositions() @ fit["rotation"] + fit["shift"]
                                   for _, mol in local])
                    ligands.append(local)
                    hashes.append(digest(path / row["pose_file"]) if local else None)
                pairs = select(groups, modes, method)
                summary["ranked"] += bool(pairs)
                for rank, (i, j) in enumerate(pairs, 1):
                    model, mol = ligands[i][j]
                    source = sources[i]
                    record = dict(index=rows[i]["index"], id=rows[i]["id"], rank=rank,
                                  source=source["source"], source_model=model, receptor=source["receptor"],
                                  label_chain=source["label_chain"] or "", pose_sha256=hashes[i])
                    names = atom_names([atom.GetProp("ccd_name") for atom in mol.GetAtoms()], mol.GetNumAtoms())
                    if rank == 1:
                        summary["ligands"].append(dict(index=int(record["index"]), id=record["id"],
                                                       heavy_atoms=len(names), ccd_atom_names=names))
                    elif names != summary["ligands"][-1]["ccd_atom_names"]:
                        raise ValueError("Ensemble poses disagree on the original CCD atom order")
                    table.writerow(record)
                    title = " ".join(record["id"].splitlines())
                    mol.SetProp("_Name", f"candidate_{record['index']}" if title.lstrip().startswith("$$$$") else title)
                    for field in FIELDS:
                        value = json.dumps(record[field], ensure_ascii=True) if field == "id" else str(record[field])
                        mol.SetProp("fixed_dock_" + field, value)
                    mol.SetProp(CCD_NAMES, json.dumps(names, ensure_ascii=True))
                    writer.write(mol)
                    summary["poses"] += 1
        for extension in ("sdf", "tsv"):
            summary[f"ensemble_{extension}_sha256"] = digest(out / f"ensemble.{extension}")
        (out / "ensemble.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n",
                                           encoding="utf-8")
        out.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=Path, required=True, help="Run directory, repeat per receptor")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("consensus", "roundrobin"), default="consensus")
    parser.add_argument("--modes", type=int, default=9, help="Maximum modes per input and per ligand output")
    args = parser.parse_args()
    try:
        summary = combine(args.run, args.out_dir, args.modes, args.method)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"fixed-dock ensemble: {error}\n")
    print(f"Ranked {summary['ranked']}/{summary['requested']} ligands across {len(args.run)} runs. "
          f"Saved {summary['poses']} poses in their source receptor frames.")
    return int(bool(summary["missing"]))


if __name__ == "__main__":
    raise SystemExit(main())
