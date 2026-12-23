"""Train a native interaction residual with crystal-local landscape supervision."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit

from benchmarks.cpu.frontier import train_tessera as tessera
from docking.refine.tessera import WIDTH, load, pair_features


ROOT = tessera.ROOT
DATA = ROOT / "breakwater-data"
STRENGTHS = (0., .25, .5, .75, 1., 1.5)
RADII = (.5, 1., 2.)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def exclusions():
    sources = (ROOT / "train-excluded.json", ROOT / "aligndock/exclude.txt")
    blocked = set(json.loads(sources[0].read_text())) | set(sources[1].read_text().splitlines())
    return {entry.strip().upper() for entry in blocked if entry.strip()}, {p.name: sha256(p) for p in sources}


def validation_family(family):
    return int(hashlib.sha256(("quay-family17" + family).encode()).hexdigest()[:8], 16) % 5 == 0


def perturbations(reference, key):
    """Crystal, then consecutive +/- pairs of translations and rotations."""
    reference = np.asarray(reference, dtype=np.float64)
    if reference.ndim != 2 or reference.shape[1] != 3 or not len(reference) or not np.isfinite(reference).all():
        raise ValueError("Invalid crystal coordinates")
    seed = int(hashlib.sha256(("breakwater17" + key).encode()).hexdigest()[:16], 16)
    axes = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0].T
    center = reference.mean(0)
    relative = reference - center
    poses = [reference]
    for distance in RADII:
        for axis in axes:
            displacement = distance * axis
            poses.extend((reference + displacement, reference - displacement))
            parallel = (relative @ axis)[:, None] * axis
            perpendicular = relative - parallel
            radius = np.sqrt(np.square(perpendicular).sum(1).mean())
            # A pure rotation cannot displace a short lever arm by arbitrarily
            # many angstroms. Skip impossible or nearly identical +/- pairs.
            if distance >= 1.99 * radius:
                continue
            angle = 2 * np.arcsin(distance / (2 * radius))
            mean = center + parallel + np.cos(angle) * perpendicular
            delta = np.sin(angle) * np.cross(axis, perpendicular)
            poses.extend((mean + delta, mean - delta))
    xyz = np.asarray(poses, dtype=np.float32)
    rmsd = np.sqrt(np.square(xyz.astype(np.float64) - reference).sum(2).mean(1))
    rmsd[0] = 0.
    return xyz, rmsd.astype(np.float32)


def crystal_coordinates(directory):
    """Explicitly map experimental atom IDs to the native CCD heavy-atom order."""
    import gemmi

    with np.load(directory / "coordinates.npz", allow_pickle=False) as data:
        reference = data["references_A"][int(data["primary_reference"])]
        names = data["ccd_names"].tolist()
        elements = data["ccd_elements"].tolist()
    if len(names) != len(set(names)) or reference.shape != (len(names), 3) or len(elements) != len(names):
        raise ValueError("Invalid crystal atom mapping")
    lookup = {name: (i, str(element).upper()) for i, (name, element) in enumerate(zip(names, elements, strict=True))}
    block = gemmi.cif.read_file(str(directory / "ligand.cif")).sole_block()
    order = []
    for row in block.find("_chem_comp_atom.", ["atom_id", "type_symbol"]):
        name, element = (gemmi.cif.as_string(value) for value in row)
        element = element.upper()
        if element in ("H", "D"):
            continue
        index, expected = lookup[name]
        if expected != element:
            raise ValueError("Crystal and CCD element mappings differ")
        order.append(index)
    if sorted(order) != list(range(len(names))):
        raise ValueError("Crystal and native CCD heavy-atom sets differ")
    return reference[order]


def prepare(request):
    directory, case, binary = request
    try:
        reference = crystal_coordinates(directory)
        xyz, rmsd = perturbations(reference, case["key"])
        matrix, energy = pair_features(binary, directory / "receptor.cif", directory / "ligand.cif",
                                       xyz, native_energy=True)
        return dict(pair=case["key"], family=case["family"], validation=case["validation"],
                    matrix=matrix, energy=energy, rmsd=rmsd, heavy=len(reference))
    except (ValueError, OSError, RuntimeError, KeyError, IndexError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        return dict(pair=case["key"], error=detail[:400])


def generate(args):
    blocked, exclusion_hashes = exclusions()
    cases = []
    excluded = 0
    for directory in args.corpus.iterdir():
        metadata = directory / "preparation.json"
        if not metadata.is_file():
            continue
        info = json.loads(metadata.read_text())
        if directory.name[:4].upper() in blocked or str(info["entry"]).upper() in blocked:
            excluded += 1
            continue
        if directory.name[:4].upper() != str(info["entry"]).upper():
            raise ValueError(f"External preparation identity differs for {directory.name}")
        family = str(info["accession"]).split("-")[0]
        coordinates = directory / "coordinates.npz"
        ligand = directory / "ligand.cif"
        cases.append(dict(key=directory.name, family=family, validation=validation_family(family),
                          preparation_sha256=sha256(metadata),
                          coordinates_sha256=sha256(coordinates) if coordinates.is_file() else None,
                          ligand_sha256=sha256(ligand) if ligand.is_file() else None))
    cases.sort(key=lambda case: hashlib.sha256(("breakwater17" + case["key"]).encode()).digest())
    eligible = len(cases)
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("No eligible external complexes")
    args.data.mkdir(parents=True, exist_ok=True)
    manifest = args.data / "manifest.json"
    metadata = dict(schema="breakwater-local-1", width=WIDTH, radii_A=RADII,
                    shard_size=tessera.SHARD_SIZE, native_energy="continuous-default-grid-pair-score",
                    binary_sha256=sha256(args.binary), exclusions=exclusion_hashes,
                    excluded_entries=len(blocked), excluded_complexes=excluded,
                    eligible_complexes=eligible, cases=cases)
    # JSON normalizes tuple-valued configuration, including the RMS radii.
    metadata = json.loads(json.dumps(metadata))
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Breakwater data already generated from a different roster or native exporter")
    write_json(manifest, metadata)
    print("external complexes", eligible, "requested", len(cases), "excluded", excluded, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for start in range(0, len(cases), tessera.SHARD_SIZE):
            group = cases[start:start + tessera.SHARD_SIZE]
            destination = args.data / f"block-{start // tessera.SHARD_SIZE:04d}.npz"
            receipt = destination.with_suffix(".json")
            keys = [case["key"] for case in group]
            if receipt.exists():
                previous = json.loads(receipt.read_text())
                if previous["requested"] != keys or bool(previous["accepted"]) != destination.exists():
                    raise ValueError(f"Inconsistent local shard receipt {receipt}")
                continue
            rows, failures = [], []
            requests = [(args.corpus / case["key"], case, args.binary.resolve()) for case in group]
            for result in pool.map(prepare, requests, chunksize=2):
                if "error" in result:
                    failures.append(result)
                    print("failed", result["pair"], result["error"], flush=True)
                else:
                    rows.append(result)
            if rows:
                tessera.save_shard(destination, rows)
            else:
                destination.unlink(missing_ok=True)
            write_json(receipt, dict(requested=keys, accepted=[row["pair"] for row in rows],
                                     failures=failures))
            print("prepared", min(start + tessera.SHARD_SIZE, len(cases)), "of", len(cases),
                  "usable", len(rows), "failed", len(failures), flush=True)


def audit(directory, blocked, *, local=False):
    """Verify the same accession partitions and exclusions across both objectives."""
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["width"] != WIDTH:
        raise ValueError("Tessera and Breakwater feature widths differ")
    if local:
        roster = {case["key"]: case["family"] for case in manifest["cases"]}
    else:
        roster = dict.fromkeys(manifest["pairs"])
    if any(endpoint[:4].upper() in blocked for key in roster for endpoint in key.split("__")):
        raise ValueError(f"Excluded benchmark endpoint in {manifest_path}")
    paths = sorted(directory.glob("block-*.npz"))
    if not paths:
        raise ValueError(f"No training shards in {directory}")
    families = Counter()
    seen, validation_families = set(), set()
    valid_count = train_rows = valid_rows = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            keys = data["pairs"].tolist()
            for key, family, valid, count in zip(keys, data["family"], data["validation"],
                                                 data["counts"], strict=True):
                if key not in roster or key in seen or bool(valid) != validation_family(str(family)):
                    raise ValueError(f"Invalid or duplicated split record {key} in {path}")
                if local and (roster[key] != family or count < 3 or count % 2 != 1):
                    raise ValueError(f"Invalid local perturbation group {key} in {path}")
                seen.add(key)
                if valid:
                    valid_count += 1
                    validation_families.add(str(family))
                    valid_rows += int(count)
                else:
                    families[str(family)] += 1
                    train_rows += int(count)
        if local:
            receipt = json.loads(path.with_suffix(".json").read_text())
            if receipt["accepted"] != keys:
                raise ValueError(f"Local shard receipt does not match {path}")
    if not families or not valid_count:
        raise ValueError(f"Both accession partitions are required in {directory}")
    if local:
        accounted, failed = set(), set()
        for path in sorted(directory.glob("block-*.json")):
            receipt = json.loads(path.read_text())
            accepted = set(receipt["accepted"])
            errors = {row["pair"] for row in receipt["failures"]}
            requested = set(receipt["requested"])
            if requested != accepted | errors or accepted & errors or requested & accounted or not accepted <= seen:
                raise ValueError(f"Incomplete or repeated local shard receipt {path}")
            accounted.update(requested)
            failed.update(errors)
        if accounted != set(roster) or seen | failed != accounted:
            raise ValueError("Generate all requested local shards before training")
    if set(families) & validation_families:
        raise ValueError("Training and validation accession overlap")
    receipt = dict(manifest_sha256=sha256(manifest_path), requested=len(roster), usable=len(seen),
                   failures_or_missing=len(roster) - len(seen), shards=len(paths),
                   training_cases=sum(families.values()), validation_cases=valid_count,
                   training_rows=train_rows, validation_rows=valid_rows,
                   training_accessions=sorted(families), validation_accessions=sorted(validation_families))
    return paths, families, receipt


def local_layout(counts, heavy, rmsd):
    if np.any(counts < 3) or np.any(counts % 2 != 1) or np.any(heavy < 1) or len(rmsd) != counts.sum():
        raise ValueError("Malformed symmetric local perturbation groups")
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    center = np.repeat(offsets, counts)
    relative = np.arange(len(center)) - center
    perturb = relative != 0
    plus = np.flatnonzero(relative % 2 == 1)
    minus = plus + 1
    scale = np.repeat(1.5 * np.sqrt(heavy / 25.), counts)
    if (not np.isfinite(rmsd).all() or not np.allclose(rmsd[offsets], 0.)
            or not np.allclose(rmsd[plus], rmsd[minus], atol=2.e-4)
            or np.any(rmsd[perturb] < .499) or np.any(rmsd[perturb] > 2.001)):
        raise ValueError("Malformed symmetric local perturbations")
    return offsets, center, perturb, plus, minus, scale


def local_gradient(batch, coefficients, family_weights, symmetry_weight=.5):
    matrix, energy, rmsd, counts, heavy, families = batch
    offsets, center, perturb, plus, minus, scale = local_layout(counts, heavy, rmsd)
    values = energy + matrix @ coefficients
    weights = np.array([family_weights[family] for family in families])
    weights /= weights.sum()
    endpoint_weights = np.repeat(weights / (counts - 1), counts)
    endpoint_weights[~perturb] = 0.

    # Every perturbation must lie above the crystal by a displacement-dependent
    # margin, in the same ligand-size-normalized energy units as Tessera.
    margin = .25 + .5 * np.square(rmsd)
    difference = (values - values[center]) / scale
    error = margin - difference
    loss = np.sum(endpoint_weights * np.logaddexp(0., error))
    deriv = -endpoint_weights * expit(error) / scale
    deriv[offsets] -= np.add.reduceat(deriv, offsets)

    # Central differences estimate the local rigid-body slope. Robust Huber
    # loss emphasizes near-crystal stationarity and tolerates steep, asymmetric
    # repulsion farther away. Both signs remain independently margin-supervised.
    distance = .5 * (rmsd[plus] + rmsd[minus])
    denominator = 2 * distance * scale[plus]
    slope = (values[plus] - values[minus]) / denominator
    pair_weight = symmetry_weight * 2 * endpoint_weights[plus] / (1 + np.square(distance))
    magnitude = np.abs(slope)
    loss += np.sum(pair_weight * np.where(magnitude <= 1., .5 * np.square(slope), magnitude - .5))
    slope_derivative = pair_weight * np.clip(slope, -1., 1.) / denominator
    deriv[plus] += slope_derivative
    deriv[minus] -= slope_derivative
    return np.asarray(matrix.T @ deriv).ravel(), float(loss)


def validate_local(paths, coefficients):
    metrics = {strength: Counter() for strength in STRENGTHS}
    for path in paths:
        batch = tessera.read(path, True)
        if batch is None:
            continue
        matrix, energy, rmsd, counts, heavy, _ = batch
        offsets, center, perturb, plus, minus, scale = local_layout(counts, heavy, rmsd)
        correction = matrix @ coefficients
        near = rmsd[plus] <= 1.001
        for strength, row in metrics.items():
            values = energy + strength * correction
            difference = values - values[center]
            wins = difference > 0
            slope = np.abs(values[plus] - values[minus]) / (2 * rmsd[plus] * scale[plus])
            row.update(dict(perturbations=int(perturb.sum()), wins=int(wins[perturb].sum()),
                            near_pairs=int(near.sum()), near_pair_wins=int((wins[plus] & wins[minus] & near).sum()),
                            cases=len(counts), crystal_first=int(np.sum(np.add.reduceat(wins, offsets) == counts - 1)),
                            near_slope_sum=float(slope[near].sum())))
    return {strength: dict(row, discrimination=row["wins"] / row["perturbations"],
                           near_pair_discrimination=row["near_pair_wins"] / row["near_pairs"],
                           near_mean_absolute_slope=row["near_slope_sum"] / row["near_pairs"])
            for strength, row in metrics.items()}


def checkpoint_metrics(decoy_paths, local_paths, coefficients):
    cases, oracle, hits = tessera.validate(decoy_paths, coefficients)
    if not oracle:
        raise ValueError("No near-native geometry in the held-out Tessera candidate pools")
    local = validate_local(local_paths, coefficients)
    scores = {}
    for strength in STRENGTHS:
        # Normalize the listwise endpoint by its achievable near-native oracle.
        # Local discrimination includes both overall ranking and near-crystal
        # pairs where the energy increases in both directions.
        geometric = hits[strength] / oracle
        landscape = .5 * (local[strength]["discrimination"] + local[strength]["near_pair_discrimination"])
        scores[strength] = 2 * geometric * landscape / max(geometric + landscape, 1.e-12)
    strength = max(STRENGTHS[1:], key=lambda value: (scores[value], hits[value],
                                                   -local[value]["near_mean_absolute_slope"], -value))
    return dict(validation_cases=cases, validation_oracle=oracle, geometric_hits=hits,
                local=local, joint_score=scores, strength=strength, score=scores[strength])


def save_model(path, coefficients):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        stream.write("FDPAIR1\n")
        np.savetxt(stream, coefficients.reshape(-1, 13), fmt="%.7g")
    temporary.replace(path)


def train(args):
    blocked, exclusion_hashes = exclusions()
    decoy_paths, decoy_families, decoy_receipt = audit(args.tessera_data, blocked)
    local_paths, local_families, local_receipt = audit(args.data, blocked, local=True)
    accessions_train = set(decoy_families) | set(local_families)
    accessions_valid = set(decoy_receipt["validation_accessions"]) | set(local_receipt["validation_accessions"])
    if accessions_train & accessions_valid:
        raise ValueError("An accession occurs in both training and validation objectives")
    decoy_weights = {family: 1. / np.sqrt(count) for family, count in decoy_families.items()}
    local_weights = {family: 1. / np.sqrt(count) for family, count in local_families.items()}
    initial_strength = args.initial_strength
    if initial_strength is None:
        prior_receipt = args.initial_field.with_suffix(".json")
        initial_strength = float(json.loads(prior_receipt.read_text())["strength"]) if prior_receipt.exists() else 1.
    if not np.isfinite(initial_strength) or not 0 < initial_strength <= 8:
        raise ValueError("Invalid initial Tessera field strength")
    coefficients = np.clip(load(str(args.initial_field.resolve())) * initial_strength, -1.5, 1.5)
    coefficients.reshape(-1, 13)[:, 0] = 0.
    first, second = np.zeros_like(coefficients), np.zeros_like(coefficients)
    rng = np.random.default_rng(17)
    steps = 0
    best = -1.
    history = []
    receipt = dict(schema="breakwater-1", coefficients=WIDTH, exclusions=exclusion_hashes,
                   excluded_entries=len(blocked), initial_field_sha256=sha256(args.initial_field),
                   initial_strength=initial_strength, tessera=decoy_receipt, crystal_local=local_receipt,
                   local_weight=args.local_weight, symmetry_weight=args.symmetry_weight,
                   learning_rate=args.learning_rate, history=history)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(epoch, decoy_losses, local_losses):
        nonlocal best
        metrics = checkpoint_metrics(decoy_paths, local_paths, coefficients)
        metrics.update(epoch=epoch,
                       decoy_loss=float(np.mean(decoy_losses)) if decoy_losses else None,
                       local_loss=float(np.mean(local_losses)) if local_losses else None)
        history.append(metrics)
        if metrics["score"] > best:
            best = metrics["score"]
            save_model(args.output, coefficients)
            receipt.update(epoch=epoch, strength=metrics["strength"], best=metrics,
                           model_sha256=sha256(args.output))
        write_json(args.output.with_suffix(".json"), receipt)
        print("epoch", epoch, "decoy loss", metrics["decoy_loss"], "local loss", metrics["local_loss"],
              "strength", metrics["strength"], "joint", round(metrics["score"], 6),
              "geometric", metrics["geometric_hits"], "local discrimination",
              {strength: round(row["discrimination"], 4) for strength, row in metrics["local"].items()}, flush=True)

    evaluate(0, [], [])
    for epoch in range(1, args.epochs + 1):
        decoy_losses, local_losses = [], []
        decoy_order = rng.permutation(len(decoy_paths))
        local_order = rng.permutation(len(local_paths))
        batches = max(len(decoy_order), len(local_order))
        for i in range(batches):
            grad = np.zeros_like(coefficients)
            # Distribute both objectives over one deterministic pass through
            # each shard set. Scale the contributions by their update frequency.
            for j in range(i * len(decoy_order) // batches, (i + 1) * len(decoy_order) // batches):
                batch = tessera.read(decoy_paths[decoy_order[j]], False)
                if batch is not None:
                    contribution, loss = tessera.gradient(batch, coefficients, decoy_weights)
                    grad += contribution * (batches / len(decoy_order))
                    decoy_losses.append(loss)
            for j in range(i * len(local_order) // batches, (i + 1) * len(local_order) // batches):
                batch = tessera.read(local_paths[local_order[j]], False)
                if batch is not None:
                    contribution, loss = local_gradient(batch, coefficients, local_weights, args.symmetry_weight)
                    grad += contribution * (args.local_weight * batches / len(local_order))
                    local_losses.append(loss)
            steps += 1
            first = .9 * first + .1 * grad
            second = .999 * second + .001 * np.square(grad)
            coefficients -= args.learning_rate * (first / (1. - .9 ** steps)) / (np.sqrt(second / (1. - .999 ** steps)) + 1.e-8)
            np.clip(coefficients, -1.5, 1.5, out=coefficients)
            coefficients.reshape(-1, 13)[:, 0] = 0.
        evaluate(epoch, decoy_losses, local_losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "combined-corpus")
    parser.add_argument("--binary", type=Path, default=Path("build/docking-pair-features"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--tessera-data", type=Path, default=tessera.DATA)
    parser.add_argument("--initial-field", type=Path, default=ROOT / "tessera.txt")
    parser.add_argument("--initial-strength", type=float)
    parser.add_argument("--output", type=Path, default=ROOT / "breakwater.txt")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--local-weight", type=float, default=1.)
    parser.add_argument("--symmetry-weight", type=float, default=.5)
    parser.add_argument("--learning-rate", type=float, default=.004)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    if (args.workers <= 0 or args.epochs < 0 or args.limit < 0 or args.local_weight <= 0
            or args.symmetry_weight < 0 or args.learning_rate <= 0
            or not np.isfinite([args.local_weight, args.symmetry_weight, args.learning_rate]).all()):
        parser.error("invalid Breakwater training configuration")
    if not args.train_only:
        generate(args)
    if not args.generate_only:
        train(args)


if __name__ == "__main__":
    main()
