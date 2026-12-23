"""Fit native-grid residual pair potentials on external docking archives."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import sparse


ROOT = Path("build/frontier")
DATA = ROOT / "tessera-data"
WIDTH = 33 * 33 * 3 * 2 * 13
SHARD_SIZE = 256


def choose_candidates(rmsd, energy, seed):
    """Include the best geometry, credible low-energy errors and varied decoys."""
    near = np.flatnonzero(rmsd <= 2.)
    close = np.argsort(rmsd, kind="stable")[:4]
    if len(near):
        close = np.union1d(close, near[np.argsort(energy[near], kind="stable")[:4]])[:8]
    far = np.flatnonzero(rmsd > 2.)
    hard = far[np.argsort(energy[far], kind="stable")[:8]]
    candidates = np.union1d(close, hard)
    remaining = np.setdiff1d(np.arange(len(rmsd)), candidates)
    rng = np.random.default_rng(seed)
    extra = rng.choice(remaining, min(4, len(remaining)), replace=False)
    return np.union1d(candidates, extra)


def prepare(request):
    path, corpus, binary = request
    try:
        with np.load(path) as data:
            if "archive_xyz" not in data:
                return None
            xyz, raw, rmsd = data["archive_xyz"], data["features"], data["rmsd"]
            family = str(data["family"]).split("-")[0]
        if len(xyz) < 24 or not np.isfinite(rmsd).all():
            return None
        query, donor = path.stem.split("__")
        receptor = corpus / donor / "receptor.cif"
        ligand = ROOT / "quay-ligands" / f"{query}.cif"
        heavy = xyz.shape[1]
        # Quay's 16th raw column is the ordinary native energy per heavy atom.
        energy = raw[:, 15] * heavy
        seed = int(hashlib.sha256(path.stem.encode()).hexdigest()[:8], 16)
        ids = choose_candidates(rmsd, energy, seed)
        payload = str(len(ids)) + "\n" + "\n".join(" ".join(map(str, row)) for row in xyz[ids].reshape(-1, 3)) + "\n"
        result = subprocess.run([str(binary), str(receptor), str(ligand)], input=payload, text=True,
                                capture_output=True, check=True, timeout=120)
        lines = result.stdout.splitlines()
        if lines[0].split() != ["WIDTH", str(WIDTH), str(heavy)] or len(lines) != len(ids) + 1:
            raise ValueError("Native pair-feature dimensions changed")
        indptr = [0]
        indices, values = [], []
        for line in lines[1:]:
            count, *entries = line.split()
            if int(count) != len(entries):
                raise ValueError("Native pair-feature record is truncated")
            for entry in entries:
                index, value = entry.split(":")
                indices.append(int(index))
                values.append(float(value))
            indptr.append(len(indices))
        matrix = sparse.csr_matrix((np.asarray(values, np.float32), np.asarray(indices, np.int32),
                                    np.asarray(indptr, np.int32)), shape=(len(ids), WIDTH))
        if not np.isfinite(matrix.data).all() or np.max(matrix.indices, initial=0) >= WIDTH:
            raise ValueError("Invalid pair-field basis")
        partition = int(hashlib.sha256(("quay-family17" + family).encode()).hexdigest()[:8], 16) % 5
        return dict(pair=path.stem, family=family, validation=partition == 0, matrix=matrix,
                    energy=energy[ids], rmsd=rmsd[ids], heavy=heavy)
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        return dict(pair=path.stem, error=str(error)[:400])


def save_shard(path, rows):
    matrix = sparse.vstack([r["matrix"] for r in rows], format="csr")
    target = path.with_suffix(".tmp.npz")
    np.savez_compressed(target, data=matrix.data, indices=matrix.indices, indptr=matrix.indptr,
                        counts=np.array([len(r["rmsd"]) for r in rows]),
                        energy=np.concatenate([r["energy"] for r in rows]), rmsd=np.concatenate([r["rmsd"] for r in rows]),
                        heavy=np.array([r["heavy"] for r in rows]), family=np.array([r["family"] for r in rows]),
                        validation=np.array([r["validation"] for r in rows]), pairs=np.array([r["pair"] for r in rows]))
    target.replace(path)


def generate(args):
    blocked = set(json.loads((ROOT / "train-excluded.json").read_text()))
    blocked.update((ROOT / "aligndock/exclude.txt").read_text().splitlines())
    paths = [p for p in (ROOT / "quay").glob("*.npz") if not p.name.endswith(".tmp.npz")]
    assert all(key[:4] not in blocked for path in paths for key in path.stem.split("__"))
    paths.sort(key=lambda path: hashlib.sha256(("tessera17" + path.stem).encode()).digest())
    if args.limit:
        paths = paths[:args.limit]
    DATA.mkdir(exist_ok=True)
    manifest = DATA / "manifest.json"
    metadata = dict(width=WIDTH, shard_size=SHARD_SIZE, pairs=[path.stem for path in paths],
                    binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest())
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Tessera data already generated from a different archive or native basis")
    manifest.write_text(json.dumps(metadata))
    with ProcessPoolExecutor(args.workers) as pool:
        for start in range(0, len(paths), SHARD_SIZE):
            destination = DATA / f"block-{start // SHARD_SIZE:04d}.npz"
            if destination.exists():
                continue
            group = paths[start:start + SHARD_SIZE]
            rows = []
            for result in pool.map(prepare, [(path, args.corpus, args.binary.resolve()) for path in group], chunksize=2):
                if result is None:
                    continue
                if "error" in result:
                    print("failed", result["pair"], result["error"], flush=True)
                else:
                    rows.append(result)
            if rows:
                save_shard(destination, rows)
            print("prepared", min(start + SHARD_SIZE, len(paths)), "of", len(paths), "usable", len(rows), flush=True)


def read(path, validation):
    with np.load(path) as data:
        counts = data["counts"]
        selected = data["validation"] == validation
        if not np.any(selected):
            return None
        keep = np.repeat(selected, counts)
        matrix = sparse.csr_matrix((data["data"], data["indices"], data["indptr"]), shape=(len(keep), WIDTH))[keep]
        return (matrix, data["energy"][keep], data["rmsd"][keep], counts[selected], data["heavy"][selected],
                data["family"][selected])


def group_softmax(values, offsets, counts):
    centered = values - np.repeat(np.maximum.reduceat(values, offsets), counts)
    weight = np.exp(np.maximum(-60., centered))
    return weight / np.repeat(np.add.reduceat(weight, offsets), counts)


def gradient(batch, coefficients, family_weights):
    matrix, energy, rmsd, counts, heavy, families = batch
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    scale = np.repeat(1.5 * np.sqrt(heavy / 25.), counts)
    near = rmsd <= 2.
    valid = np.add.reduceat(near.astype(np.int32), offsets) > 0
    score = -(energy + matrix @ coefficients) / scale
    p = group_softmax(score, offsets, counts)
    t = group_softmax(-rmsd / .85 + near, offsets, counts)
    positive = group_softmax(np.where(near, score, -1.e6), offsets, counts) * near
    weight = np.array([family_weights[family] for family in families]) * np.where(valid, 1., .2)
    weight = np.repeat(weight / max(weight.sum(), 1.e-8), counts)
    deriv = (t - p + .7 * (positive - p) * np.repeat(valid, counts)) * weight / scale
    # Apply a smoothness prior over adjacent radial knots in every chemical channel.
    smooth = np.zeros_like(coefficients).reshape(-1, 13)
    difference = np.diff(coefficients.reshape(-1, 13), axis=1)
    smooth[:, :-1] -= difference
    smooth[:, 1:] += difference
    grad = np.asarray(matrix.T @ deriv).ravel() + .015 * coefficients + .03 * smooth.ravel()
    loss = -np.sum(weight * t * np.log(np.maximum(p, 1.e-20)))
    return grad, float(loss)


def validate(paths, coefficients):
    strengths = (0., .25, .5, .75, 1., 1.5)
    hits = Counter()
    cases = oracle = 0
    for path in paths:
        batch = read(path, True)
        if batch is None:
            continue
        matrix, energy, rmsd, counts, _, _ = batch
        correction = matrix @ coefficients
        offsets = np.r_[0, np.cumsum(counts)]
        for start, end in zip(offsets[:-1], offsets[1:], strict=True):
            cases += 1
            oracle += int(rmsd[start:end].min() <= 2)
            for strength in strengths:
                choice = start + np.argmin(energy[start:end] + strength * correction[start:end])
                hits[strength] += int(rmsd[choice] <= 2)
    return cases, oracle, dict(hits)


def train(args):
    paths = sorted(DATA.glob("block-*.npz"))
    if not paths:
        raise ValueError("No Tessera training shards")
    families = Counter()
    for path in paths:
        with np.load(path) as data:
            families.update(data["family"][~data["validation"]].tolist())
    weights = {family: 1. / np.sqrt(count) for family, count in families.items()}
    coefficients = np.zeros(WIDTH, dtype=np.float32)
    first, second = np.zeros_like(coefficients), np.zeros_like(coefficients)
    rng = np.random.default_rng(17)
    steps = 0
    best = -1
    for epoch in range(1, args.epochs + 1):
        losses = []
        for i in rng.permutation(len(paths)):
            batch = read(paths[i], False)
            if batch is None:
                continue
            grad, loss = gradient(batch, coefficients, weights)
            steps += 1
            first = .9 * first + .1 * grad
            second = .999 * second + .001 * np.square(grad)
            coefficients -= .008 * (first / (1. - .9 ** steps)) / (np.sqrt(second / (1. - .999 ** steps)) + 1.e-8)
            coefficients = np.clip(coefficients, -.75, .75)
            # Preserve the steep native repulsion at the start of each curve.
            coefficients.reshape(-1, 13)[:, 0] = 0.
            losses.append(loss)
        cases, oracle, hits = validate(paths, coefficients)
        selected = max(hits, key=lambda strength: (hits[strength], -strength))
        print("epoch", epoch, "loss", round(float(np.mean(losses)), 5), "validation", cases,
              "oracle", oracle, "top1", hits, "strength", selected, flush=True)
        if hits[selected] > best:
            best = hits[selected]
            path = ROOT / "tessera.txt"
            temporary = path.with_suffix(".tmp")
            with temporary.open("w") as file:
                file.write("FDPAIR1\n")
                np.savetxt(file, coefficients.reshape(-1, 13), fmt="%.7g")
            temporary.replace(path)
            (ROOT / "tessera.json").write_text(json.dumps(dict(epoch=epoch, validation_cases=cases,
                    validation_oracle=oracle, baseline=hits[0.], validation_hits=best, strength=selected,
                    coefficients=WIDTH, training_families=len(families), training_cases=sum(families.values())), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if not args.train_only:
        generate(args)
    train(args)
