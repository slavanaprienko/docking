"""Cache exact archived shortlist teacher scores without copying packed atom tensors."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from docking.refine import ballast, binnacle, rigging


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration(data, checkpoints, spinnaker):
    inventory = hashlib.sha256()
    for name in ("source", "key", "family", "pose_offsets"):
        inventory.update(data.index[name].tobytes())
    return dict(version=1, archive_sha256=data.manifest["inputs"]["archive_sha256"],
                inventory_sha256=inventory.hexdigest(), ballast_sha256=[sha256(path) for path in checkpoints],
                spinnaker_sha256=sha256(spinnaker), groups=len(data.index["key"]),
                poses=int(data.index["pose_offsets"][-1]), standardization_floor=.2,
                ensemble_threshold=.15)


def raw_context(root, data, i):
    source, key = str(data.index["source"][i]), str(data.index["key"][i])
    a, b = data.index["pose_offsets"][i:i + 2]
    packed = data.index["context"][a:b]
    if source == "ballast-redocks":
        # The packed box context is the original archived short_box array.
        return packed[:, :rigging.BOX_WIDTH]
    path = root / source / (key + ".npz")
    with np.load(path, allow_pickle=False) as archive:
        context = np.asarray(archive["shortlist"], dtype=np.float32)
        box = np.asarray(archive["short_box"], dtype=np.float32)
        labels = np.asarray(archive["shortlist_rmsd"], dtype=np.float32)
        family = str(archive["family"]).split("-")[0]
    if (context.ndim != 2 or len(context) != b - a or not np.isfinite(context).all()
            or family != data.index["family"][i] or not np.array_equal(labels, data.index["rmsd"][a:b])
            or not np.array_equal(box, packed[:, :rigging.BOX_WIDTH])
            or not np.array_equal(context[:, :rigging.MARKER_WIDTH], packed[:, rigging.BOX_WIDTH:])):
        raise ValueError(f"Teacher archive no longer matches packed row {source}/{key}")
    return context


def raw_atoms(data, ids):
    heavy = int(data.index["heavy"][ids].max())
    poses = int(data.index["poses"][ids[0]])
    features = np.zeros((len(ids), poses, heavy, rigging.ATOM_WIDTH), dtype=np.float32)
    links = np.zeros((len(ids), heavy, heavy), dtype=np.float32)
    mask = np.zeros((len(ids), heavy), dtype=bool)
    for j, i in enumerate(ids):
        atoms = int(data.index["heavy"][i])
        a, b = data.index["atom_offsets"][i:i + 2]
        features[j, :, :atoms] = data.atom[a:b].reshape(poses, atoms, rigging.ATOM_WIDTH)
        a, b = data.index["edge_offsets"][i:i + 2]
        links[j, :atoms, :atoms] = binnacle.adjacency(data.index["edges"][a:b], atoms)
        mask[j, :atoms] = True
    return tuple(map(torch.from_numpy, (features, links, mask)))


def teacher_predictions(model, state, raw, links, masks, context, *, site):
    category = "shortlist" if site else "short_box"
    if raw.shape[-1] != len(state["atom_mean"]) or context.shape[-1] != len(state[category + "_mean"]):
        raise ValueError(f"Teacher checkpoint does not match the archived {category} feature width")
    with torch.inference_mode():
        atoms = ballast.normalize(raw, state["atom_mean"], state["atom_scale"])
        values = ballast.normalize(context, state[category + "_mean"], state[category + "_scale"])
        kwargs = {"site" if site else "box": values}
        output = ballast.ranking_score(model(atoms, links, masks, **kwargs)[category]).numpy()
    if not np.isfinite(output).all():
        raise ValueError("Teacher produced nonfinite scores")
    return output, float(state["penalties"][category]), float(state["thresholds"][category])


def teacher_targets(rankings, *, spinnaker=False):
    """Reproduce the native teacher decision and its standardized logit distribution."""
    count, poses = rankings[0][0].shape
    cost = np.log1p(np.arange(poses))
    standardized, raw = [], []
    for predictions, penalty, threshold in rankings:
        if predictions.shape != (count, poses) or not np.isfinite([penalty, threshold]).all():
            raise ValueError("Invalid checkpoint score or calibration")
        adjusted = predictions - penalty * cost
        raw.append(adjusted)
        standardized.append(np.clip((adjusted - adjusted.mean(1, keepdims=True)) /
                                    np.maximum(adjusted.std(1, keepdims=True), .2), -2.5, 2.5))
    logits = np.mean(standardized, axis=0)
    scores = raw[0] if spinnaker else logits
    threshold = rankings[0][2] if spinnaker else .15
    best = scores.argmax(1)
    selected = np.where(scores[np.arange(count), best] - scores[:, 0] >= threshold, best, 0)
    return logits.astype(np.float32), selected.astype(np.int16)


def save(path, data, config, logits, selected):
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, configuration=json.dumps(config, sort_keys=True), logits=logits,
                        selected=selected, source=data.index["source"], key=data.index["key"],
                        family=data.index["family"], pose_offsets=data.index["pose_offsets"])
    temporary.replace(path)


def read(path, data, config):
    with np.load(path, allow_pickle=False) as archive:
        if json.loads(str(archive["configuration"])) != config:
            raise ValueError("Teacher cache was generated from a different corpus or checkpoints")
        if any(not np.array_equal(archive[name], data.index[name]) for name in ("source", "key", "family", "pose_offsets")):
            raise ValueError("Teacher cache inventory no longer matches packed rows")
        logits, selected = archive["logits"], archive["selected"]
    if (logits.shape != (config["poses"],) or selected.shape != (config["groups"],)
            or not np.isfinite(logits).all() or selected.dtype.kind != "i" or (selected < -1).any()
            or (selected >= data.index["poses"]).any()):
        raise ValueError("Invalid teacher score cache")
    return logits, selected


def heldout_metrics(data, logits, selected):
    result = {}
    for source in sorted(set(data.index["source"][data.valid])):
        ids = data.valid[data.index["source"][data.valid] == source]
        y, predicted = [], []
        for i in ids:
            a, b = data.index["pose_offsets"][i:i + 2]
            y.append(data.index["rmsd"][a:b])
            predicted.append(logits[a:b])
        truth = np.stack(y)
        score = np.stack(predicted)
        rows = np.arange(len(ids))
        actual = truth[rows, selected[ids]]
        result[str(source)] = dict(cases=len(ids), baseline=int((truth[:, 0] <= 2.).sum()),
                                   teacher=int((actual <= 2.).sum()), teacher_raw=int((truth[rows, score.argmax(1)] <= 2.).sum()),
                                   oracle=int((truth.min(1) <= 2.).sum()), mean_rmsd=float(actual.mean()))
    return result


def generate(data, root, path, checkpoints, spinnaker, *, workers, atom_budget, max_batch):
    config = configuration(data, checkpoints, spinnaker)
    if path.exists():
        logits, selected = read(path, data, config)
        if (selected < 0).any():
            raise ValueError("Teacher cache is incomplete")
        if not path.with_suffix(".json").exists():
            path.with_suffix(".json").write_text(json.dumps(dict(configuration=config,
                                                                heldout=heldout_metrics(data, logits, selected)), indent=2))
        print("loaded cached teacher scores for", config["groups"], "groups", flush=True)
        return logits, selected, config
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npz")
    logits, selected = (read(partial, data, config) if partial.exists() else
                        (np.zeros(config["poses"], dtype=np.float32), np.full(config["groups"], -1, dtype=np.int16)))
    completed = int((selected >= 0).sum())
    print("teacher scoring", config["groups"], "groups, cached", completed, flush=True)
    start, last_checkpoint = time.monotonic(), completed
    with ThreadPoolExecutor(workers) as executor:
        for source in ("quay", "ballast-redocks", "spinnaker"):
            ids = np.flatnonzero((data.index["source"] == source) & (selected < 0))
            if not len(ids):
                continue
            models = [ballast.load(str(path.resolve())) for path in ((spinnaker,) if source == "spinnaker" else checkpoints)]
            for batch in data.batches(ids, atom_budget, max_batch):
                values = np.stack(list(executor.map(lambda i: raw_context(root, data, i), batch)))
                raw, links, masks = raw_atoms(data, batch)
                context = torch.from_numpy(values)
                rankings = [teacher_predictions(model, state, raw, links, masks, context,
                                                site=source != "ballast-redocks") for model, state in models]
                score, choice = teacher_targets(rankings, spinnaker=source == "spinnaker")
                for j, i in enumerate(batch):
                    a, b = data.index["pose_offsets"][i:i + 2]
                    logits[a:b] = score[j]
                    selected[i] = choice[j]
                completed += len(batch)
                if completed - last_checkpoint >= 2000:
                    save(partial, data, config, logits, selected)
                    last_checkpoint = completed
                    print("teacher scored", completed, "of", config["groups"], "seconds",
                          round(time.monotonic() - start, 1), flush=True)
    if (selected < 0).any():
        raise ValueError("Some packed rows have no teacher scores")
    save(path, data, config, logits, selected)
    partial.unlink(missing_ok=True)
    receipt = dict(configuration=config, heldout=heldout_metrics(data, logits, selected), seconds=time.monotonic() - start)
    path.with_suffix(".json").write_text(json.dumps(receipt, indent=2))
    print("teacher held-out", receipt["heldout"], flush=True)
    return logits, selected, config
