"""Prepare an anonymous directory of receptor structures, with no ligand inputs.

The two structure readers strip nonprotein groups, hydrogens and metadata.
The only interface to either external program is the same canonical ATOM stream.
An input index maps byte-level SHA-256 to the digest of that stream.
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from functools import partial
import gzip
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import math
from pathlib import Path
import signal
import subprocess
from time import perf_counter

import gemmi
from scipy.spatial import cKDTree

from benchmarks.prepare_receptor import provider_pdb, read_selected

SCHEMA = "galvani-protein-1"
VARIANTS = {
    "build": ("-NOFLIP", "-NOADJust"),
    "orient": ("-NOFLIP",),
    "flip": ("-FLIP",),
}
TITRATION = {
    "COO": {"ASP", "GLU"},
    **{x: {x} for x in ("HIS", "CYS", "LYS", "TYR", "ARG")},
}


def digest(blob):
    return sha256(blob).hexdigest()


def identity(path, chain=None):
    """Return exactly the same label identifiers used by the docking reader."""
    if path.suffix.lower() == ".pdb":
        s = gemmi.read_structure(str(path), format=gemmi.CoorFormat.Pdb)
        s.setup_entities()
        s.assign_label_seq_id(force=True)
        document = s.make_mmcif_document()
    elif path.suffix.lower() in (".cif", ".mmcif"):
        document = gemmi.cif.read(str(path))
    else:
        raise ValueError("Expected a PDB or mmCIF receptor")
    model, atoms = read_selected(document.sole_block(), chain)
    pdb, reverse, skipped = provider_pdb(atoms)
    if not all(row.startswith(("ATOM  ", "TER", "END")) for row in pdb.splitlines()):
        raise ValueError("Unexpected records in protein stream")
    return pdb, reverse, model, len(skipped)


def parse_atoms(pdb):
    """Read our canonical PDB or its Reduce output in canonical residue order."""
    atoms = []
    for row in pdb.splitlines():
        if not row.startswith("ATOM  "):
            continue
        key = (row[21], int(row[22:26]))
        point = [float(row[i : i + 8]) for i in (30, 38, 46)]
        if not all(map(math.isfinite, point)):
            raise ValueError("Nonfinite protein coordinates")
        atoms.append(
            (
                key,
                row[17:20].strip(),
                row[12:16].strip(),
                row[76:78].strip().upper(),
                point,
            )
        )
    return atoms


def residues(atoms):
    result = {}
    for key, code, *_ in atoms:
        if result.setdefault(key, code) != code:
            raise ValueError("Inconsistent residue identity")
    return result


def pka(pdb, order):
    """Side-chain estimates only. Ignore artificial chain termini."""
    from propka.run import single

    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        model = single(
            "protein.pdb",
            optargs=("--log-level", "ERROR"),
            stream=StringIO(pdb),
            write_pka=False,
        )
    values = {}
    for site in model.conformations["AVR"].get_titratable_groups():
        code = site.atom.res_name.strip()
        if code not in TITRATION.get(site.type, ()):
            continue
        # PROPKA uses COO for both the side chain and C-terminus.
        # A terminal Glu, for example, can have both CD and OXT sites.
        if (
            site.type == "COO"
            and site.atom.name.strip() != {"ASP": "CG", "GLU": "CD"}[code]
        ):
            continue
        idx = order[site.atom.chain_id, site.atom.res_num]
        if idx in values:
            raise ValueError("Repeated titration site")
        coupled = (
            site.coupled_titrating_group is not None
            or bool(site.non_covalently_coupled_groups)
            or bool(site.covalently_coupled_groups)
        )
        if math.isfinite(site.pka_value):
            values[idx] = [idx, code, round(float(site.pka_value), 6), bool(coupled)]
    return sorted(values.values())


def hydrogens(pdb, atoms, order, binary, mode):
    """Retain only polar H positions and verified N/Q/H heavy-atom corrections."""
    proc = subprocess.run(
        [str(binary), "-QUIET", "-NUClear", "-LIMIT30", *VARIANTS[mode], "-"],
        input=pdb,
        text=True,
        capture_output=True,
        timeout=90,
        check=True,
    )
    out = parse_atoms(proc.stdout)
    heavy = {(k, c, n, e): x for k, c, n, e, x in out if e != "H"}
    if len(heavy) != len(atoms) or sum(r[3] != "H" for r in out) != len(atoms):
        raise ValueError("Changed heavy-atom inventory")
    changes = []
    coords = []
    for k, c, n, e, point in atoms:
        new = heavy[k, c, n, e]
        coords.append(new)
        if new != point:
            if (
                mode != "flip"
                or c not in ("ASN", "GLN", "HIS")
                or n in ("N", "CA", "C", "O", "OXT")
            ):
                raise ValueError("Unexpected move by Reduce")
            changes.append([order[k], n, new])
    hs = [a for a in out if a[3] == "H"]
    if not hs:
        raise ValueError("No hydrogens built")
    distances, ids = cKDTree(coords).query([h[-1] for h in hs])
    result = []
    for atom, i, distance in zip(hs, ids, distances):
        k, c, n, e, _ = atoms[i]
        if atom[0] == k and 0.7 < distance < 1.5 and e in ("N", "O", "S"):
            result.append([order[k], n, atom[-1]])
    return dict(hydrogen=result, moved=changes)


def timeout(*_):
    raise TimeoutError("Exceeded the per-protein time limit")


def solve(pdb, *, binary):
    """The computation has no path, case name, box, query, or target identifier."""
    atoms = parse_atoms(pdb)
    order = {key: i for i, key in enumerate(residues(atoms))}
    result = dict(
        schema=SCHEMA,
        protein=digest(pdb.encode()),
        atoms=len(atoms),
        residues=len(order),
    )
    error, times = {}, {}
    for name in ("pka", *VARIANTS):
        start = perf_counter()
        try:
            if name == "pka":
                previous = signal.signal(signal.SIGALRM, timeout)
                try:
                    signal.alarm(120)
                    result[name] = pka(pdb, order)
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, previous)
            else:
                result[name] = hydrogens(pdb, atoms, order, binary, name)
        except Exception as exc:
            # Record rather than discard a failing receptor. Its failed arm
            # falls back to the fixed preparation at inference.
            error[name] = type(exc).__name__ + ": " + str(exc)[:150]
        times[name] = round(perf_counter() - start, 6)
    return result, error, times


def normalize(path, *, root):
    raw = digest(path.read_bytes())
    if path.stem != raw:
        raise ValueError("Inputs must be named by SHA-256 of the receptor bytes")
    start = perf_counter()
    pdb, reverse, _, skipped = identity(path)
    key = digest(pdb.encode())
    with gzip.GzipFile(root / (raw + ".gz"), "wb", compresslevel=1, mtime=0) as out:
        out.write(pdb.encode())
    return raw, key, len(reverse), skipped, round(perf_counter() - start, 6)


def process(row, *, root, binary):
    key, raw = row
    data = gzip.decompress((root / "streams" / (raw + ".gz")).read_bytes())
    if digest(data) != key:
        raise ValueError("Corrupt canonical protein stream")
    result, errors, times = solve(data.decode(), binary=binary)
    out = json.dumps(
        result, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    encoded = gzip.compress(out, compresslevel=2, mtime=0)
    (root / "states" / (key + ".json.gz")).write_bytes(encoded)
    stats = {
        k: len(set(e[0] for e in result.get(k, {}).get("moved", []))) for k in VARIANTS
    }
    return dict(
        protein=key,
        content=digest(encoded),
        residues=result["residues"],
        atoms=result["atoms"],
        sites=len(result.get("pka", [])),
        changes=stats,
        error=errors,
        seconds=times,
    )


def run(args):
    source, root = args.inputs, args.output
    files = sorted(source.iterdir())
    if not files or any(
        p.is_symlink() or not p.is_file() or p.suffix not in (".pdb", ".cif")
        for p in files
    ):
        raise ValueError("Expected a flat, receptor-only directory")
    root.mkdir(parents=True, exist_ok=False)
    for name in ("states", "streams"):
        (root / name).mkdir()
    config = dict(
        schema=SCHEMA,
        propka=version("propka"),
        gemmi=gemmi.__version__,
        reduce=digest(args.reduce.read_bytes()),
        variants=VARIANTS,
        source=digest(Path(__file__).read_bytes()),
    )
    (root / "recipe.json").write_text(json.dumps(config, sort_keys=True) + "\n")
    start = perf_counter()
    op = partial(normalize, root=root / "streams")
    with ProcessPoolExecutor(args.workers) as pool:
        index = {}
        with (root / "index.jsonl").open("x") as log:
            for i, row in enumerate(pool.map(op, files, chunksize=4), 1):
                raw, key, *_ = row
                index.setdefault(key, raw)
                log.write(json.dumps(row) + "\n")
                if i % 500 == 0 or i == len(files):
                    print(
                        "normalized",
                        i,
                        len(index),
                        round(perf_counter() - start, 1),
                        flush=True,
                    )
        op = partial(process, root=root, binary=args.reduce)
        counts = Counter()
        with (root / "report.jsonl").open("x") as log:
            for i, record in enumerate(pool.map(op, sorted(index.items())), 1):
                log.write(json.dumps(record, sort_keys=True) + "\n")
                counts.update(record["error"].keys())
                if i <= 3 or i % 100 == 0 or i == len(index):
                    log.flush()
                    print(
                        "prepared",
                        i,
                        len(index),
                        dict(counts),
                        round(perf_counter() - start, 1),
                        flush=True,
                    )
    manifest = "".join(
        digest((root / n).read_bytes()) + "  " + n + "\n"
        for n in ("recipe.json", "index.jsonl", "report.jsonl")
    )
    (root / "seal.sha").write_text(manifest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reduce", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
