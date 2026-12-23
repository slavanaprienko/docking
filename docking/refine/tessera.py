"""Evaluate the learned native pair-energy basis on frozen ligand poses."""

from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from scipy import sparse


WIDTH = 33 * 33 * 3 * 2 * 13


def pair_features(binary, receptor, ligand, xyz, *, timeout=120, native_energy=False):
    """Return the residual basis, optionally with continuous native receptor energies."""
    xyz = np.asarray(xyz)
    poses, heavy, coordinates = xyz.shape
    if coordinates != 3 or not poses or not heavy or not np.isfinite(xyz).all():
        raise ValueError("Invalid Tessera input poses")
    payload = str(poses) + "\n" + "\n".join(" ".join(map(str, row)) for row in xyz.reshape(-1, 3)) + "\n"
    command = [str(binary), str(receptor), str(ligand)]
    if native_energy:
        command.append("--native-energy")
    result = subprocess.run(command, input=payload, text=True,
                            capture_output=True, check=True, timeout=timeout)
    lines = result.stdout.splitlines()
    expected = ["WIDTH", str(WIDTH), str(heavy)] + (["NATIVE1"] if native_energy else [])
    if not lines or lines[0].split() != expected or len(lines) != poses + 1:
        raise ValueError("Native pair-feature dimensions changed")
    indptr = [0]
    indices, values, energies = [], [], []
    for line in lines[1:]:
        fields = line.split()
        if native_energy:
            energies.append(float(fields.pop(0)))
        count, *entries = fields
        if int(count) != len(entries):
            raise ValueError("Native pair-feature record is truncated")
        for entry in entries:
            index, value = entry.split(":")
            indices.append(int(index))
            values.append(float(value))
        indptr.append(len(indices))
    matrix = sparse.csr_matrix((np.asarray(values, np.float32), np.asarray(indices, np.int32),
                                np.asarray(indptr, np.int32)), shape=(poses, WIDTH))
    if not np.isfinite(matrix.data).all() or np.max(matrix.indices, initial=0) >= WIDTH or np.min(matrix.indices, initial=0) < 0:
        raise ValueError("Invalid pair-field basis")
    if native_energy:
        energies = np.asarray(energies, dtype=np.float32)
        if not np.isfinite(energies).all():
            raise ValueError("Invalid native receptor energies")
        return matrix, energies
    return matrix


@lru_cache(maxsize=2)
def load(path):
    with Path(path).open() as file:
        if file.readline().strip() != "FDPAIR1":
            raise ValueError("Unknown Tessera model format")
        coefficients = np.loadtxt(file, dtype=np.float32).reshape(-1)
    if coefficients.shape != (WIDTH,) or not np.isfinite(coefficients).all() or np.max(np.abs(coefficients)) > 2.:
        raise ValueError("Invalid Tessera coefficients")
    return coefficients


def energy(model, binary, receptor, ligand, poses, native_energy, strength):
    matrix = pair_features(binary, receptor, ligand, poses)
    correction = matrix @ load(str(Path(model).resolve()))
    return np.asarray(native_energy) + strength * correction
