"""Replay the original FDPOSE1 training matrix from a native thorough archive.

Only the native compact contact block is read from the C++ feature matrix.
NumPy reconstructs the original training reductions, including the binary16
round trip. This module is a training artifact generator.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


FEATURES = 195
CONTACTS = slice(4, 85)


def _squared_distances(xyz):
    centered = (xyz - xyz.mean(axis=0)).reshape(len(xyz), -1)
    centered = centered.astype(np.float32) / np.sqrt(np.float32(xyz.shape[1]))
    norm2 = (centered * centered).sum(axis=1)
    return np.maximum(norm2[:, None] + norm2[None, :] - 2 * (centered @ centered.T), 0)


def _support(xyz, energy):
    """Recreate the 29 float32 columns before the historical binary16 round trip."""
    relative = np.clip(energy - energy.min(), 0, 100)
    probability = np.exp(-relative / 3.75)
    probability /= probability.sum()
    best = np.argmin(relative)
    row_ids = np.arange(len(xyz))
    columns = []
    for positions, radii in ((xyz, (.6, 1.4, 2.5, 4.)),
                             (xyz.mean(axis=1, keepdims=True), (1.2, 2.5))):
        distance2 = _squared_distances(positions)
        np.fill_diagonal(distance2, 1.e5)
        columns.append(np.sqrt(np.minimum(np.min(distance2, axis=1), 256)))
        columns.append(np.sqrt(np.minimum(np.where(row_ids == best, 0., distance2[:, best]), 400)))
        for radius in radii:
            weight = np.exp(distance2 * (-.5 / radius**2))
            mass = weight.sum(axis=1)
            columns.extend((
                np.log1p(mass),
                np.log1p(100 * (weight @ probability)),
                ((weight @ relative) - mass * relative) / (1 + mass),
                np.log1p(np.sum(distance2 < radius * radius, axis=1)),
            ))
    columns.append(np.sqrt(np.mean(np.sum((xyz - xyz.mean(1, keepdims=True))**2, axis=2), axis=1)))
    return np.column_stack(columns).astype(np.float32)


def from_contacts(poses, native_energy, contacts):
    """Replay all 195 historical columns in first-occurrence pose order.

    Inputs are the distinct in-box heavy coordinates, their raw native
    energies, and the 81 compact contacts for exactly those poses. Original
    contact tables use binary16. Archive contacts already sit on that grid.
    """
    xyz = np.asarray(poses, dtype=np.float32, order="C")
    energy = np.asarray(native_energy, dtype=np.float32, order="C")
    contacts = np.asarray(contacts, dtype=np.float16, order="C").astype(np.float32)
    if (xyz.ndim != 3 or xyz.shape[2] != 3 or not all(xyz.shape)
            or energy.shape != (len(xyz),) or contacts.shape != (len(xyz), 81)
            or not all(np.isfinite(x).all() for x in (xyz, energy, contacts))):
        raise ValueError("Expected finite, aligned heavy poses, energies, and compact contacts")

    support = _support(xyz, energy).astype(np.float16).astype(np.float32)
    # Keep argpartition order through the float32 reductions. Stable sorting
    # of the same energy quintile can change the original reduction bits.
    quintile = len(energy) // 5
    anchor = np.argpartition(energy, quintile)[:max(10, quintile)]
    reference = contacts[anchor]
    energy_z = (energy - np.median(energy[anchor])) / max(energy[anchor].std(), .5)
    contact_z = (contacts - reference.mean(0)) / np.maximum(reference.std(0), .01)
    heavy = xyz.shape[1]
    matrix = np.column_stack((
        np.full(len(energy), heavy, dtype=np.float32),
        energy / np.sqrt(np.float32(heavy)),
        energy - energy.min(),
        energy_z,
        contacts,
        np.clip(contact_z, -8., 8.),
        support,
    )).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite historical training features")
    return matrix


def from_archive(archive):
    """Rebuild historical training features from a decoded --training archive."""
    feature_rows = np.asarray(archive["features"])
    if feature_rows.ndim != 2 or feature_rows.shape[1] != FEATURES:
        raise ValueError("Expected an FDARCH1 training archive with 195 native columns")
    return from_contacts(archive["poses_A"], archive["native_energy"], feature_rows[:, CONTACTS])


def training_arrays(archive, rmsd):
    """Attach labels computed separately and assemble the original training table."""
    features = from_archive(archive)
    energy = np.asarray(archive["native_energy"], dtype=np.float32)
    indices = np.asarray(archive["baseline_indices"])
    rmsd = np.asarray(rmsd, dtype=np.float64)
    if (indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= len(energy))
            or rmsd.shape != energy.shape or np.any(rmsd < 0) or not np.isfinite(rmsd).all()):
        raise ValueError("Invalid training baseline indices or RMSDs")
    return {
        "native_energy": energy,
        "features": features,
        "baseline_indices": indices.astype(np.int64),
        "rmsd_A": rmsd,
    }


def _dataset():
    if __package__:
        from . import dataset
    else:
        import dataset
    return dataset


def _label_worker(case_file, data, poses, target):
    """Run in the independently pinned historical RDKit environment."""
    from rdkit import rdBase

    dataset = _dataset()
    row = json.loads(case_file.read_text(encoding="utf-8"))
    with TemporaryDirectory(dir=case_file.parent) as folder:
        _, _, graph, names, reference = dataset.inputs(row, data, Path(folder))
        with np.load(poses, allow_pickle=False) as geometry:
            if list(geometry["ccd_names"]) != names:
                raise ValueError("Label graph atom order differs from the saved pose pool")
            rmsd = dataset.labels(graph, reference, geometry["poses_A"])
        np.savez(target, rmsd_A=rmsd, rdkit=rdBase.rdkitVersion)


def replay_case(row, data, binary, output, *, label_python=None):
    """Search with the prepared inputs, then label the resulting pose pool."""
    from rdkit import rdBase

    dataset = _dataset()
    key = row["directory"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ValueError("Invalid development case identifier")
    destination = output / (key + ".npz")
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder)
        receptor, ligand, graph, names, reference = dataset.inputs(row, data, scratch)
        bank = dataset.predict(binary, receptor, ligand, row["center_A"], [20] * 3,
                               training=True, timeout=180)
        if list(bank["ccd_names"]) != names:
            raise ValueError("Native atom order differs from the development CCD")
        if label_python is None:
            rmsd = dataset.labels(graph, reference, bank["poses_A"])
            label_version = rdBase.rdkitVersion
        else:
            # The label process opens the deposited reference after the native
            # search has returned. The native call took only prepared inputs.
            request = scratch / "case.json"
            request.write_text(json.dumps(row), encoding="utf-8")
            geometry = scratch / "poses.npz"
            np.savez(geometry, poses_A=bank["poses_A"], ccd_names=bank["ccd_names"])
            reply = scratch / "rmsds.npz"
            subprocess.run(
                [str(label_python), "-B", str(Path(__file__).resolve()), "_labels",
                 str(request), str(data), str(geometry), str(reply)],
                check=True, timeout=180,
            )
            with np.load(reply, allow_pickle=False) as result:
                rmsd = result["rmsd_A"]
                label_version = str(result["rdkit"])
        contents = training_arrays(bank, rmsd)
        ready = scratch / "training.npz"
        np.savez(ready, **contents)
        destination.hardlink_to(ready)
    return {
        "case": key,
        "poses": len(rmsd),
        "sha256": sha256(destination.read_bytes()).hexdigest(),
        "numpy": np.__version__,
        "label_rdkit": label_version,
    }


def main():
    if len(sys.argv) == 6 and sys.argv[1] == "_labels":
        _label_worker(*(Path(arg) for arg in sys.argv[2:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Root containing structures/ and components/")
    parser.add_argument("output", type=Path, help="Directory for historical training tables")
    parser.add_argument("--binary", required=True, type=Path, help="Built fixed-dock-pose-archive")
    parser.add_argument("--label-python", type=Path, help="Python with the historical RDKit label runtime")
    parser.add_argument("--case", action="append", help="Select a registered PDB_CCD case, repeatable")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().with_name("development.json")
    rows = json.loads(manifest.read_text(encoding="utf-8"))["items"]
    if args.case:
        keys = {row["directory"] for row in rows}
        if set(args.case) - keys:
            parser.error("Unknown development case")
        rows = [row for row in rows if row["directory"] in args.case]
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / (row["directory"] + ".npz")).exists() for row in rows):
        parser.error("Choose a fresh output directory or select only missing cases with --case")
    for row in rows:
        print(json.dumps(replay_case(row, args.data, args.binary, args.output,
                                     label_python=args.label_python)), flush=True)


if __name__ == "__main__":
    main()
