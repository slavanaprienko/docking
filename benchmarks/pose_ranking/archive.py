"""Read the native thorough pose archive without chemistry or label dependencies.

The little-endian FDARCH1 format stores a header, length-prefixed UTF-8 heavy
atom names, and each distinct pose in first-occurrence search order. A pose
stores its original zero-based index, native energy, and float32 XYZ data.
Baseline records carry a zero-based pose index and the original selected mode
energy. Optional sections hold ranked indices and per-pose evidence/preference
or per-pose feature vectors. The trailing CRC-32 covers every preceding byte.

All exposed indices refer to rows of poses_A. Native energies belong to the
first occurrence of each exact heavy geometry. Baseline selection order comes
from the original search, before archive deduplication.

The optional FDHIST1 sidecar binds itself to the base archive CRC and appends
guided candidates and combined-pool ranking traces for each requested arm.
"""

import math
import operator
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import zlib

import numpy as np


_MAGIC = b"FDARCH1\0"
_HEADER = struct.Struct("<8s7IQ6f")
_U32 = struct.Struct("<I")
_MAX_POOL = 1152  # Thorough starts + box restarts + basin restarts.
_MAX_MODES = 24
_FEATURES = 195
_RANKED, _TRAINING = 1, 2
_BASELINE = np.dtype([("index", "<u4"), ("score", "<f4")])
_GUIDE_MAGIC = "FDHMAP1"
_HISTORICAL_MAGIC = b"FDHIST1\0"
_HISTORICAL_HEADER = struct.Struct("<8s5I")
_HISTORICAL_ARM = struct.Struct("<3I")
_ARM_IDS = {"free": (1,), "release": (2,), "both": (1, 2)}
_ARM_NAMES = {1: "free", 2: "release"}
_MAX_MAPPINGS, _MAX_GUIDED_STARTS, _MIN_MAPPED_ATOMS, _STAGES = 8, 96, 6, 3
_MAX_GUIDE_BYTES = 1024 * 1024


def _box(center, size):
    """Apply the same float32 range and representability checks as the exporter."""
    vectors = []
    for name, values in (("center", center), ("size", size)):
        try:
            vector = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{name} requires three finite coordinates") from error
        if vector.shape != (3,) or not np.isfinite(vector).all() or np.any(np.abs(vector) > 10000):
            raise ValueError(f"{name} requires three finite coordinates within 10000 angstroms")
        vectors.append(vector.astype(np.float32))
    center32, size32 = vectors
    with np.errstate(divide="ignore", over="ignore"):
        if (
            np.any(size32 <= 0) or not np.isfinite(np.float32(1) / size32).all()
            or np.any(center32 - size32 * np.float32(.5) >= center32 + size32 * np.float32(.5))
        ):
            raise ValueError("each box width must be positive and representable at its center")
    return tuple(center32.tolist() + size32.tolist())


def _read_names(body, offset, count):
    if count > (len(body) - offset) // (_U32.size + 1):
        raise ValueError("native pose archive lacks its heavy-atom names")
    names = []
    for _ in range(count):
        if offset + _U32.size > len(body):
            raise ValueError("truncated native pose archive name length")
        length, = _U32.unpack_from(body, offset)
        offset += _U32.size
        if not 0 < length <= len(body) - offset:
            raise ValueError("invalid native pose archive name length")
        try:
            name = bytes(body[offset:offset + length]).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("invalid UTF-8 heavy-atom name") from error
        if "\0" in name:
            raise ValueError("NUL in native heavy-atom name")
        names.append(name)
        offset += length
    if len(set(names)) != count:
        raise ValueError("repeated native heavy-atom names")
    return names, offset


def _valid_indices(indices, pose_count):
    return np.all(indices < pose_count) and len(np.unique(indices)) == len(indices)


def decode(payload, *, expected_box=None, expected_seed=None, expected_mode=None, site_extra=False):
    """Decode checked FDARCH1 bytes into independent NumPy arrays."""
    if len(payload) < _HEADER.size + _U32.size:
        raise ValueError("truncated native pose archive header")
    body = memoryview(payload)[:-_U32.size]
    stored_crc, = _U32.unpack_from(payload, len(body))
    if zlib.crc32(body) != stored_crc:
        raise ValueError("native pose archive checksum mismatch")
    magic, flags, raw, count, heavy, baseline_count, ranked_count, feature_count, seed, *bounds = _HEADER.unpack_from(body)
    if magic != _MAGIC:
        raise ValueError("invalid native pose archive version")
    if flags not in (0, _RANKED, _TRAINING):
        raise ValueError("invalid native pose archive mode")
    if not (
        0 <= count <= raw <= (_MAX_POOL * 3 // 2 if site_extra else _MAX_POOL) and (raw == 0) == (count == 0)
        and bool(baseline_count) == bool(count) and baseline_count <= min(count, _MAX_MODES) and heavy > 0
        and ranked_count == (min(count, _MAX_MODES) if flags == _RANKED else 0)
        and feature_count == (_FEATURES if flags == _TRAINING else 0)
    ):
        raise ValueError("invalid native pose archive counts")
    box = _box(bounds[:3], bounds[3:])
    if (
        (expected_box is not None and expected_box != box)
        or (expected_seed is not None and expected_seed != seed)
        or (expected_mode is not None and expected_mode != flags)
    ):
        raise ValueError("native pose archive does not match the requested box, seed or mode")

    names, offset = _read_names(body, _HEADER.size, heavy)
    pose_bytes = count * (8 + 12 * heavy)
    baseline_bytes = _BASELINE.itemsize * baseline_count
    ranked_bytes = 4 * ranked_count + (8 * count if flags == _RANKED else 0)
    if len(body) != offset + pose_bytes + baseline_bytes + ranked_bytes + 4 * count * feature_count:
        raise ValueError("native pose archive length does not match its counts")

    record = np.dtype([("origin", "<u4"), ("energy", "<f4"), ("xyz", "<f4", (heavy, 3))])
    poses = np.frombuffer(body, record, count=count, offset=offset)
    offset += pose_bytes
    baseline = np.frombuffer(body, _BASELINE, count=baseline_count, offset=offset)
    offset += baseline_bytes
    first = poses["origin"].astype(np.int64)
    xyz = poses["xyz"].copy()
    energy = poses["energy"].copy()
    if count and (first[0] != 0 or first[-1] >= raw or np.any(np.diff(first) <= 0)):
        raise ValueError("native pose archive lost first-occurrence order")
    if not all(np.isfinite(values).all() for values in (xyz, energy, baseline["score"])):
        raise ValueError("native pose archive contains nonfinite coordinates or energies")
    if count > 1 and len(np.unique(xyz.reshape(count, heavy * 3), axis=0)) != count:
        raise ValueError("native pose archive contains repeated heavy geometry")
    if not _valid_indices(baseline["index"], count) or np.any(np.diff(baseline["score"]) < 0):
        raise ValueError("invalid baseline mode mapping or energy order")

    result = {
        "poses_A": xyz, "native_energy": energy, "baseline_indices": baseline["index"].copy(),
        "ccd_names": np.array(names),
    }
    if flags == _RANKED:
        indices = np.frombuffer(body, "<u4", count=ranked_count, offset=offset)
        scores = np.frombuffer(body, "<f4", count=2 * count, offset=offset + 4 * ranked_count).reshape(count, 2)
        if not _valid_indices(indices, count) or not np.isfinite(scores).all():
            raise ValueError("invalid learned ranking indices or scores")
        result.update(ranked_indices=indices.copy(), evidence=scores[:, 0].copy(), preference=scores[:, 1].copy())
    elif flags == _TRAINING:
        features = np.frombuffer(body, "<f4", count=count * feature_count, offset=offset).reshape(count, feature_count)
        if not np.isfinite(features).all():
            raise ValueError("native pose archive contains nonfinite features")
        result["features"] = features.copy()
    return result


def _request(binary, receptor, ligand, center, size, chain, seed, timeout):
    try:
        seed = operator.index(seed)
    except TypeError as error:
        raise ValueError("seed must be an unsigned 64-bit integer") from error
    if not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if not isinstance(chain, str):
        raise TypeError("chain must be a string")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")

    box = _box(center, size)
    command = [
        os.fspath(binary), "--receptor", os.fspath(receptor), "--ligand", os.fspath(ligand),
        "--center", *map(str, box[:3]), "--size", *map(str, box[3:]),
        "--chain", chain, "--seed", str(seed),
    ]
    return command, box, seed


def _run(command, timeout):
    result = subprocess.run(command, capture_output=True, check=False, timeout=timeout)
    if result.returncode:
        reason = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"native pose archive exporter exited {result.returncode}: {reason}")
    return result.stdout


BUDGETS = ("full", "half", "quarter", "eighth", "sixteenth", "thirtysecond")


def predict(binary, receptor, ligand, center, size, *, chain="", seed=1, ranker=None, training=False,
            timeout=120, threads=1, budget="full", site_field=None, site_strength=1.6, site_extra=False,
            pocket_triplets=False, fragment_beam=False, pair_field=None, pair_strength=1.0,
            spacing=None, undertow=None, proposals=None):
    """Run the native thorough exporter on prepared mmCIF and CCD inputs.

    Center and independent box widths are in angstroms. Ranker is an FDPOSE1
    file. Training requests the inference-compatible feature matrix without
    applying a learned ranker. One worker by default.

    Pair field is an optional FDPAIR1 file for interaction-grid sampling.
    Archive energies always use the original native scoring function.
    Optional spacing changes only the unranked search map resolution (angstroms).
    Proposals supply query coordinates for unconstrained local optimization.
    """
    if budget not in BUDGETS or (training and budget != "full"):
        raise ValueError("Unknown search budget or reduced budget for training")
    if ranker is not None and training:
        raise ValueError("ranker and training are mutually exclusive")
    command, box, seed = _request(binary, receptor, ligand, center, size, chain, seed, timeout)
    if proposals is not None:
        if (training or ranker is not None or budget != "full" or site_field is not None or
                fragment_beam or pocket_triplets or pair_field is not None or undertow is not None):
            raise ValueError("Use proposals only for standalone refinement")
        command.extend(("--proposals", os.fspath(proposals)))
    try:
        workers = operator.index(threads)
    except TypeError as error:
        raise ValueError("threads must be an integer from 1 to 256") from error
    if isinstance(threads, bool) or not 1 <= workers <= 256:
        raise ValueError("threads must be an integer from 1 to 256")
    if budget != "full":
        command.extend(("--search-budget", budget))
    if spacing is not None:
        if ranker is not None or training or not np.isfinite(spacing) or not 0.25 <= spacing <= 1.0:
            raise ValueError("Use 0.25–1.0 Å spacing for unranked single archives only")
        command.extend(("--spacing", str(float(spacing))))
    if site_field is not None:
        if training or ranker is None or not np.isfinite(site_strength) or not 0 < site_strength <= 8:
            raise ValueError("Site field requires ranked inference and strength in (0, 8]")
        command.extend(("--site-field", os.fspath(site_field), "--site-strength", str(site_strength)))
        if site_extra:
            command.append("--site-extra")
    elif site_extra:
        raise ValueError("Additional site search requires a marker")
    if undertow is not None:
        if ranker is not None or training or pair_field is not None:
            raise ValueError("Undertow requires an unranked archive and no other pair field")
        if not np.isfinite(pair_strength) or not 0 < pair_strength <= 8:
            raise ValueError("Undertow strength must be in (0, 8]")
        command.extend(("--undertow", os.fspath(undertow), "--pair-strength", str(pair_strength)))
    if pair_field is not None:
        if not np.isfinite(pair_strength) or not 0 < pair_strength <= 8:
            raise ValueError("Pair field strength must be in (0, 8]")
        command.extend(("--pair-field", os.fspath(pair_field), "--pair-strength", str(pair_strength)))
    if pocket_triplets:
        command.append("--pocket-triplets")
    if fragment_beam:
        command.append("--fragment-beam")
    if workers != 1:
        command.extend(("--threads", str(workers)))
    mode = 0
    if ranker is not None:
        command.extend(("--pose-ranker", os.fspath(ranker)))
        mode = _RANKED
    elif training:
        command.append("--training")
        mode = _TRAINING
    result = decode(_run(command, timeout), expected_box=box, expected_seed=seed, expected_mode=mode,
                    site_extra=site_extra)
    if site_extra:
        result["site_extra"] = True
    if fragment_beam:
        result["fragment_beam"] = True
    return result


def _guide(mappings):
    if not isinstance(mappings, (list, tuple)) or not 1 <= len(mappings) <= _MAX_MAPPINGS:
        raise ValueError("mappings requires one to eight historical mappings")
    lines = [_GUIDE_MAGIC]
    total_starts = 0
    names = set()
    for mapping in mappings:
        if not isinstance(mapping, (list, tuple)) or len(mapping) != 2:
            raise ValueError("each historical mapping requires a start budget and atom targets")
        budget, targets = mapping
        if isinstance(budget, (bool, np.bool_)):
            raise ValueError("each historical start budget must be a positive integer")
        try:
            starts = operator.index(budget)
        except TypeError as error:
            raise ValueError("each historical start budget must be a positive integer") from error
        if not 1 <= starts <= _MAX_GUIDED_STARTS - total_starts:
            raise ValueError("historical start budgets must be positive and sum to at most 96")
        total_starts += starts
        if not isinstance(targets, (list, tuple)) or len(targets) < _MIN_MAPPED_ATOMS:
            raise ValueError("each historical mapping requires at least six heavy atom targets")
        lines.append(f"map {starts} {len(targets)}")
        seen = set()
        for target in targets:
            if not isinstance(target, (list, tuple)) or len(target) != 2:
                raise ValueError("each historical atom target requires a CCD name and XYZ coordinates")
            name, xyz = target
            if (not isinstance(name, str) or not name or
                    any(char.isspace() or not char.isprintable() for char in name)):
                raise ValueError("historical CCD atom names must be nonempty printable tokens")
            if name in seen:
                raise ValueError(f"duplicate query atom in historical mapping: {name}")
            seen.add(name)
            try:
                if np.iscomplexobj(xyz):
                    raise ValueError("complex coordinates")
                point = np.asarray(xyz, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("each historical atom target requires three finite coordinates") from error
            if point.shape != (3,) or not np.isfinite(point).all() or np.any(np.abs(point) > 10000):
                raise ValueError("historical atom coordinates must be finite and within 10000 angstroms")
            coordinates = (format(float(value), ".9g") for value in point.astype(np.float32))
            lines.append(" ".join((name, *coordinates)))
        names.update(seen)
    guide = ("\n".join(lines) + "\n").encode("utf-8")
    if len(guide) > _MAX_GUIDE_BYTES:
        raise ValueError("historical guide exceeds 1 MiB")
    return guide, names, total_starts


def _decode_historical(payload, base, base_wire, expected_arms, max_starts):
    if len(payload) < _HISTORICAL_HEADER.size + _U32.size:
        raise ValueError("truncated historical sidecar header")
    body = memoryview(payload)[:-_U32.size]
    checksum, = _U32.unpack_from(payload, len(body))
    if zlib.crc32(body) != checksum:
        raise ValueError("historical sidecar checksum mismatch")
    magic, base_crc, count, heavy, starts, arm_count = _HISTORICAL_HEADER.unpack_from(body)
    if magic != _HISTORICAL_MAGIC:
        raise ValueError("invalid historical sidecar version")
    expected_crc, = _U32.unpack_from(base_wire, len(base_wire) - _U32.size)
    if base_crc != expected_crc:
        raise ValueError("historical sidecar does not match the base archive checksum")
    if ((count, heavy, 3) != base["poses_A"].shape or heavy != len(base["ccd_names"])
            or starts > max_starts or arm_count != len(expected_arms)):
        raise ValueError("historical sidecar counts do not match the request or base archive")

    record = np.dtype([("stage", "<u4"), ("energy", "<f4"), ("xyz", "<f4", (heavy, 3))])
    offset = _HISTORICAL_HEADER.size
    guided = {}
    for expected_arm in expected_arms:
        if offset + _HISTORICAL_ARM.size > len(body):
            raise ValueError("truncated historical arm header")
        arm, added, selected = _HISTORICAL_ARM.unpack_from(body, offset)
        offset += _HISTORICAL_ARM.size
        if arm != expected_arm:
            raise ValueError("historical sidecar arm order does not match the request")
        total = count + added
        if added > starts * _STAGES or selected != min(total, _MAX_MODES):
            raise ValueError("invalid historical arm counts")
        end = offset + added * record.itemsize + selected * 4 + total * 8
        if end > len(body):
            raise ValueError("historical arm length does not match its counts")
        extra = np.frombuffer(body, record, count=added, offset=offset)
        offset += added * record.itemsize
        ranked = np.frombuffer(body, "<u4", count=selected, offset=offset)
        offset += selected * 4
        evidence = np.frombuffer(body, "<f4", count=total, offset=offset)
        preference = np.frombuffer(body, "<f4", count=total, offset=offset + total * 4)
        offset = end
        stages = extra["stage"]
        if np.any(stages >= _STAGES) or np.any(np.bincount(stages, minlength=_STAGES) > starts):
            raise ValueError("invalid historical candidate stages")
        if not _valid_indices(ranked, total):
            raise ValueError("invalid historical ranking indices")
        if not all(np.isfinite(values).all() for values in (extra["energy"], extra["xyz"], evidence, preference)):
            raise ValueError("historical sidecar contains nonfinite pose data or scores")
        poses = np.concatenate((base["poses_A"], extra["xyz"]))
        if added and len(np.unique(poses.reshape(total, heavy * 3), axis=0)) != total:
            raise ValueError("historical sidecar contains repeated heavy geometry")
        guided[_ARM_NAMES[arm]] = {
            "ccd_names": base["ccd_names"].copy(), "poses_A": poses,
            "native_energy": np.concatenate((base["native_energy"], extra["energy"])),
            "ranked_indices": ranked.copy(), "evidence": evidence.copy(), "preference": preference.copy(),
            "extra_stages": stages.copy(), "starts": starts,
        }
    if offset != len(body):
        raise ValueError("historical sidecar contains unexpected trailing data")
    return guided


def predict_guided(binary, receptor, ligand, center, size, *, mappings, chain="", seed=1,
                   ranker, arms="release", timeout=180, budget="full",
                   site_field=None, site_strength=1.6, site_extra=False):
    """Run the native archive exporter with optional historical scaffold arms.

    Each mapping is ``(num_starts, [(query_ccd_name, (x, y, z)), ...])``.
    Donor coordinates, the box center, and independent box widths are in
    angstroms. ``ranker`` is a required FDPOSE1 path and ``arms`` is
    ``"free"``, ``"release"``, or ``"both"``.

    Return ``(base, guided)``, where ``base`` is the ordinary ranked archive
    and ``guided`` maps each requested arm to its combined pose pool. Each
    arm contains ``ccd_names``, ``poses_A``, ``native_energy``,
    ``ranked_indices``, ``evidence``, ``preference``, ``extra_stages``, and
    ``starts``. Ranking indices refer to the combined pool. Its first
    ``len(base["poses_A"])`` poses are unchanged baseline candidates. The
    zero-based ``extra_stages`` correspond only to the appended candidates.
    ``starts`` counts the actual guide starts shared by the requested arms.
    """
    if not isinstance(arms, str) or arms not in _ARM_IDS:
        raise ValueError("arms must be free, release, or both")
    try:
        ranker_path = os.fspath(ranker)
    except TypeError as error:
        raise ValueError("guided search requires a ranker file") from error
    if not ranker_path:
        raise ValueError("guided search requires a ranker file")
    command, box, seed = _request(binary, receptor, ligand, center, size, chain, seed, timeout)
    if budget not in BUDGETS:
        raise ValueError("Unknown guided search budget")
    if budget != "full":
        command.extend(("--search-budget", budget))
    if site_field is not None:
        if not np.isfinite(site_strength) or not 0 < site_strength <= 8:
            raise ValueError("Site strength must be in (0, 8]")
        command.extend(("--site-field", os.fspath(site_field), "--site-strength", str(site_strength)))
        if site_extra:
            command.append("--site-extra")
    elif site_extra:
        raise ValueError("Additional site search requires a marker")
    guide, names, max_starts = _guide(mappings)
    with TemporaryDirectory(prefix="docking-historical-") as directory:
        input_path = Path(directory) / "mappings.txt"
        output_path = Path(directory) / "poses.fdhist"
        input_path.write_bytes(guide)
        command.extend(("--pose-ranker", ranker_path, "--historical-guide", os.fspath(input_path),
                        "--historical-output", os.fspath(output_path), "--historical-arms", arms))
        base_wire = _run(command, timeout)
        base = decode(base_wire, expected_box=box, expected_seed=seed, expected_mode=_RANKED, site_extra=site_extra)
        unknown = names - set(base["ccd_names"])
        if unknown:
            raise ValueError(f"historical mappings contain names absent from the base CCD archive: {', '.join(sorted(unknown))}")
        max_added = max_starts * _STAGES
        arm_size = (_HISTORICAL_ARM.size + max_added * (8 + 12 * len(base["ccd_names"]))
                    + _MAX_MODES * 4 + (len(base["poses_A"]) + max_added) * 8)
        maximum = _HISTORICAL_HEADER.size + len(_ARM_IDS[arms]) * arm_size + _U32.size
        try:
            with output_path.open("rb") as stream:
                sidecar = stream.read(maximum + 1)
        except OSError as error:
            raise ValueError("native pose archive exporter did not provide a readable historical sidecar") from error
        if len(sidecar) > maximum:
            raise ValueError("historical sidecar exceeds the requested search budget")
        guided = _decode_historical(sidecar, base, base_wire, _ARM_IDS[arms], max_starts)
    return base, guided
