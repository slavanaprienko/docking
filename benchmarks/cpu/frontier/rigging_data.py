"""Pack external variable-sized pose lists for inexpensive repeated CPU epochs."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from docking.refine import binnacle, rigging
from train_flotilla import SOURCES, blocked_endpoints, validation_family


def archive_requests(root, limit):
    blocked = blocked_endpoints(root)
    requests, excluded = [], Counter()
    for source in SOURCES:
        folder = root / source
        if not folder.is_dir():
            raise ValueError(f"Missing external archive directory {folder}")
        for path in folder.glob("*.npz"):
            if path.name.endswith(".tmp.npz"):
                continue
            if any(endpoint[:4].upper() in blocked for endpoint in path.stem.split("__")):
                excluded[source] += 1
                continue
            requests.append((source, path))
    requests.sort(key=lambda item: hashlib.sha256(("rigging17/" + item[0] + "/" + item[1].stem).encode()).digest())
    if limit:
        requests = requests[:limit]
    digest = hashlib.sha256()
    for source, path in requests:
        digest.update(f"{source}/{path.stem}/{path.stat().st_size}\n".encode())
    manifest = dict(version=1, archives=len(requests), archive_sha256=digest.hexdigest(),
                    excluded=dict(excluded), atom_width=rigging.ATOM_WIDTH, box_width=rigging.BOX_WIDTH,
                    marker_width=rigging.MARKER_WIDTH, limit=limit)
    return requests, manifest


def moments(array):
    values = array.reshape(-1, array.shape[-1]).astype(np.float32, copy=False)
    return values.sum(0, dtype=np.float64), np.square(values).sum(0, dtype=np.float64), len(values)


def read_archive(request):
    source, path = request
    try:
        with np.load(path, allow_pickle=False) as data:
            if "atom_environment" not in data:
                return source, path.stem, "no atom environment"
            family = str(data["family"]).split("-")[0]
            y = np.asarray(data["shortlist_rmsd"], dtype=np.float32)
            edges = np.asarray(data["edges"])
            marker = source != "ballast-redocks"
            geometry = data["shortlist"][:, :rigging.MARKER_WIDTH] if marker else None
            atom, box, geometry = rigging.common_features(data["atom_environment"], data["short_box"], geometry)
        if (not family or y.shape != (SOURCES[source],) or not np.isfinite(y).all() or (y < 0).any()
                or len(atom) != len(y) or edges.ndim != 2 or edges.shape[1] != 2
                or edges.dtype.kind not in "iu" or (edges < 0).any() or (edges >= atom.shape[1]).any()):
            raise ValueError("Invalid shortlist family, label or ligand graph")
        stats = {}
        if not validation_family(family):
            stats["atom"] = moments(atom)
            stats["box"] = moments(box)
            if marker:
                stats["marker"] = moments(geometry)
        return source, path.stem, dict(family=family, atom=atom, edges=edges.astype(np.int32),
                                       context=np.column_stack((box, geometry)), rmsd=y, marker=marker, stats=stats)
    except (OSError, ValueError, KeyError, IndexError) as error:
        return source, path.stem, f"{type(error).__name__}: {error}"


def prepared_archives(pool, requests):
    # Bound decompressed results waiting for the single packed-file writer.
    for start in range(0, len(requests), 512):
        yield from pool.map(read_archive, requests[start:start + 512], chunksize=4)


def pack(root, cache, workers, limit):
    requests, manifest = archive_requests(root, limit)
    if cache.exists():
        if json.loads((cache / "manifest.json").read_text())["inputs"] != manifest:
            raise ValueError("Rigging cache was packed from a different archive inventory")
        return
    temp = cache.with_name(cache.name + ".partial")
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    source_names, keys, families, heavy, poses, markers = [], [], [], [], [], []
    contexts, distances, edges = [], [], []
    atom_offsets, pose_offsets, edge_offsets = [0], [0], [0]
    failures = []
    accepted = Counter()
    stats = {name: [np.zeros(width, dtype=np.float64), np.zeros(width, dtype=np.float64), 0]
             for name, width in (("atom", rigging.ATOM_WIDTH), ("box", rigging.BOX_WIDTH),
                                 ("marker", rigging.MARKER_WIDTH))}
    print("packing", len(requests), "external archives into", cache, flush=True)
    with (temp / "atoms.f16").open("wb") as stream, ProcessPoolExecutor(workers) as pool:
        for i, (source, key, row) in enumerate(prepared_archives(pool, requests), 1):
            if isinstance(row, str):
                failures.append((source, key, row))
            else:
                source_names.append(source)
                keys.append(key)
                families.append(row["family"])
                npose, natom, _ = row["atom"].shape
                heavy.append(natom)
                poses.append(npose)
                markers.append(row["marker"])
                np.ascontiguousarray(row["atom"]).tofile(stream)
                atom_offsets.append(atom_offsets[-1] + row["atom"].size)
                pose_offsets.append(pose_offsets[-1] + npose)
                edge_offsets.append(edge_offsets[-1] + len(row["edges"]))
                contexts.append(row["context"])
                distances.append(row["rmsd"])
                edges.append(row["edges"])
                for name, values in row["stats"].items():
                    for j, value in enumerate(values):
                        stats[name][j] += value
                accepted[source] += 1
            if i % 2000 == 0:
                print("packed", i, "accepted", sum(accepted.values()), "skipped", len(failures), flush=True)
    if not keys or any(count == 0 for _, _, count in stats.values()):
        raise ValueError("Not enough valid external archives for all normalization statistics")
    normalization = {}
    for name, (total, squares, count) in stats.items():
        mean = total / count
        normalization[name + "_mean"] = mean.astype(np.float32)
        normalization[name + "_scale"] = np.sqrt(np.maximum(.0025, squares / count - mean * mean)).astype(np.float32)
    np.savez(temp / "index.npz", source=np.asarray(source_names), key=np.asarray(keys), family=np.asarray(families),
             heavy=np.asarray(heavy, dtype=np.int32), poses=np.asarray(poses, dtype=np.int32), marker=np.asarray(markers),
             atom_offsets=np.asarray(atom_offsets, dtype=np.int64), pose_offsets=np.asarray(pose_offsets, dtype=np.int64),
             edge_offsets=np.asarray(edge_offsets, dtype=np.int64), context=np.concatenate(contexts),
             rmsd=np.concatenate(distances), edges=np.concatenate(edges), **normalization)
    receipt = dict(inputs=manifest, accepted=dict(accepted), failures=failures,
                   atoms_bytes=atom_offsets[-1] * 2, poses=pose_offsets[-1])
    (temp / "manifest.json").write_text(json.dumps(receipt, indent=2))
    temp.replace(cache)
    print("packed", len(keys), "groups", pose_offsets[-1], "poses", receipt["atoms_bytes"], "atom bytes", flush=True)


class Packed:
    def __init__(self, path):
        self.manifest = json.loads((path / "manifest.json").read_text())
        with np.load(path / "index.npz", allow_pickle=False) as data:
            self.index = dict(data)
        self.atom = np.memmap(path / "atoms.f16", dtype=np.float16, mode="r")
        if len(self.atom) != self.index["atom_offsets"][-1]:
            raise ValueError("Packed atom file does not match its index")
        self.stats = {name: torch.from_numpy(self.index[name]) for name in self.index
                      if name.endswith(("_mean", "_scale"))}
        validation = np.asarray([validation_family(family) for family in self.index["family"]])
        self.train, self.valid = np.flatnonzero(~validation), np.flatnonzero(validation)

    def batches(self, ids, atom_budget, max_batch, generator=None):
        groups = defaultdict(list)
        for i in ids:
            count = int(self.index["heavy"][i])
            groups[(int(self.index["poses"][i]), (count + 7) // 8 * 8)].append(i)
        batches = []
        for (poses, atoms), indices in sorted(groups.items()):
            indices = np.asarray(indices, dtype=np.intp)
            if generator is not None:
                generator.shuffle(indices)
            size = max(1, min(max_batch, atom_budget // (poses * atoms)))
            batches.extend(indices[start:start + size] for start in range(0, len(indices), size))
        if generator is not None:
            generator.shuffle(batches)
        return batches

    def collate(self, ids):
        heavy = int(self.index["heavy"][ids].max())
        poses = int(self.index["poses"][ids[0]])
        batch = len(ids)
        x = np.zeros((batch, poses, heavy, rigging.ATOM_WIDTH), dtype=np.float32)
        links = np.zeros((batch, heavy, heavy), dtype=np.float32)
        mask = np.zeros((batch, heavy), dtype=bool)
        context = np.empty((batch, poses, rigging.BOX_WIDTH + rigging.MARKER_WIDTH), dtype=np.float32)
        rmsd = np.empty((batch, poses), dtype=np.float32)
        for j, i in enumerate(ids):
            atoms = int(self.index["heavy"][i])
            a, b = self.index["atom_offsets"][i:i + 2]
            x[j, :, :atoms] = self.atom[a:b].reshape(poses, atoms, rigging.ATOM_WIDTH)
            a, b = self.index["edge_offsets"][i:i + 2]
            links[j, :atoms, :atoms] = binnacle.adjacency(self.index["edges"][a:b], atoms)
            mask[j, :atoms] = True
            a, b = self.index["pose_offsets"][i:i + 2]
            context[j], rmsd[j] = self.index["context"][a:b], self.index["rmsd"][a:b]
        features = torch.from_numpy(x)
        features.sub_(self.stats["atom_mean"]).div_(self.stats["atom_scale"]).clamp_(-8, 8)
        return (features, torch.from_numpy(links), torch.from_numpy(mask),
                torch.from_numpy(context[:, :, :rigging.BOX_WIDTH]),
                torch.from_numpy(context[:, :, rigging.BOX_WIDTH:]), torch.from_numpy(rmsd),
                torch.from_numpy(self.index["marker"][ids]))
