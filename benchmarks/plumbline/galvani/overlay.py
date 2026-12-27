"""Apply receptor-only preparations to the actual input structure.

Only protein H, named side-chain atom coordinates and explicit His states
may change. Nonprotein records, including any cofactors, are left in place.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import gemmi
import numpy as np

from benchmarks.prepare_receptor import RING, outward, write_overlay

from .bank import Bank
from .charges import PH
from .prepare import digest, identity, residues

# Initial and optimized H use the same hydrogen inventory. The next arms
# expose a specific histidine state to the native atom typer and then permit
# flips. The pKa arm changes histidine protonation only in this native run.
MODES = ("built", "oriented", "tautomer", "titrated", "flipped")
PROVIDER = dict(
    built="build",
    oriented="orient",
    tautomer="orient",
    titrated="orient",
    flipped="flip",
)


def materialize(protein, mode):
    key = PROVIDER[mode]
    state = protein.state
    required = {
        key,
        *(("orient",) if mode == "built" else ()),
        *(("pka",) if mode == "titrated" else ()),
    }
    if required.intersection(protein.errors):
        raise RuntimeError("Required protein preparation failed")
    entries = state[key]
    coords = {(i, n): p for i, n, p in entries["moved"]}
    attached = defaultdict(list)
    for i, n, xyz in entries["hydrogen"]:
        attached[i, n].append(xyz)
    if mode == "built":
        # Reduce -NOADJust can leave both H atoms on a neutral His.
        # Copy the optimized inventory, keeping the unrotated coordinates.
        target = defaultdict(list)
        for i, n, x in state["orient"]["hydrogen"]:
            target[i, n].append(x)
        attached = {
            k: attached[k] if len(attached[k]) == len(h) else h
            for k, h in target.items()
        }
    if mode in ("built", "oriented"):
        return coords, attached, {}
    mapping = residues(protein.atoms)
    ids = {k: i for i, k in enumerate(mapping)}
    points = defaultdict(dict)
    for k, c, n, _, x in protein.atoms:
        if c == "HIS":
            i = ids[k]
            points[i][n] = np.array(coords.get((i, n), x), float)
    charged = {
        i
        for i, c, x, coupled in state.get("pka", [])
        if c == "HIS" and not coupled and x >= PH
    }
    states = {}
    for i, g in points.items():
        if not set(RING) <= g.keys():
            continue
        axes = dict(
            ND1=outward(g["ND1"], [g["CG"], g["CE1"]]),
            NE2=outward(g["NE2"], [g["CD2"], g["CE1"]]),
        )
        if any(axis is None for axis in axes.values()):
            continue
        if mode == "titrated" and i in charged:
            for n, axis in axes.items():
                if not attached.get((i, n)):
                    attached[i, n] = [(g[n] + 1.01 * axis).tolist()]
        delta, epsilon = (bool(attached.get((i, n))) for n in ("ND1", "NE2"))
        if delta or epsilon:
            states[i] = "HIP" if delta and epsilon else "HID" if delta else "HIE"
    return coords, attached, states


def input_document(path):
    if path.suffix == ".pdb":
        s = gemmi.read_structure(str(path), format=gemmi.CoorFormat.Pdb)
        s.setup_entities()
        s.assign_label_seq_id(force=True)
        return s.make_mmcif_document()
    return gemmi.cif.read(str(path))


def write_structure(
    doc, source, output, model, keys, coords, attached, states, mode, *, additions=None
):
    """Use local copies of residue identifiers for new atoms, keeping heavy atom order."""
    table = doc.sole_block().find_mmcif_category("_atom_site.")
    fields = {name.split(".")[1]: i for i, name in enumerate(table.tags)}
    lookup = {key: i for i, key in enumerate(keys)}
    parents = {}
    original = {}
    remove = []
    changed = set()
    last_id = 0
    for idx, row in enumerate(table):
        last_id = max(last_id, int(row[fields["id"]]))
        if row.str(fields["pdbx_PDB_model_num"]) != model:
            continue
        ident = tuple(
            row.str(fields[name]) if name in fields else ""
            for name in ("label_asym_id", "label_seq_id", "pdbx_PDB_ins_code")
        )
        if ident not in lookup:
            continue
        i = lookup[ident]
        n = row.str(fields["label_atom_id"])
        el = row.str(fields["type_symbol"]).upper()
        if el in ("H", "D", "T"):
            remove.append(idx)
            continue
        original.setdefault(i, list(row))
        if (i, n) in coords:
            for axis, value in zip("xyz", coords[i, n], strict=True):
                row[fields["Cartn_" + axis]] = f"{value:.3f}"
            changed.add((i, n))
        if (i, n) in attached:
            parents[i, n] = list(row)
    for pair in additions or {}:
        i, _ = pair
        parents[pair] = original[i]
    if set(coords) != changed or set(attached) - set(parents):
        raise ValueError("Prepared atoms do not match the input receptor")
    for idx in reversed(remove):
        del table[idx]

    def add(template, name, element, xyz):
        nonlocal last_id
        last_id += 1
        row = template.copy()
        fields_to_set = dict(
            id=str(last_id),
            type_symbol=element,
            label_atom_id=name,
            auth_atom_id=name,
            label_alt_id=".",
            pdbx_formal_charge="?",
            occupancy="1",
        )
        for k, v in fields_to_set.items():
            if k in fields:
                row[fields[k]] = v
        for axis, v in zip("xyz", xyz, strict=True):
            row[fields["Cartn_" + axis]] = f"{v:.3f}"
        table.append_row(row)

    counts = Counter()
    for pair, locations in sorted(attached.items()):
        i, n = pair
        for xyz in locations:
            counts[i] += 1
            add(parents[i, n], f"H{counts[i]:02d}", "H", xyz)
    for (i, n), (element, xyz) in sorted((additions or {}).items()):
        add(original[i], n, element, xyz)
    if states:
        rows = [
            dict(identity=keys[i], state=state) for i, state in sorted(states.items())
        ]
        write_overlay(doc, source, output, rows, model, PH, mode)
    else:
        doc.write_file(str(output))
    return dict(
        added_h=sum(counts.values()),
        removed_h=len(remove),
        states=dict(Counter(states.values())),
        moved_atoms=len(coords),
        moved_residues=len({i for i, _ in coords}),
        added_heavy=len(additions or {}),
    )


def produce(source, *, bank, root, modes=MODES):
    raw = digest(source.read_bytes())
    folder = root / raw
    folder.mkdir()
    protein = bank.by_digest(raw)
    pdb, reverse, model, _ = identity(source)
    if digest(pdb.encode()) != protein.key:
        raise ValueError("Wrong protein cache entry")
    keys = list(reverse.values())
    doc = input_document(source).as_string()
    metrics = dict(source=raw, protein=protein.key, methods={})
    for mode in modes:
        start = perf_counter()
        out = folder / (mode + ".cif")
        try:
            coords, attached, states = materialize(protein, mode)
        except RuntimeError as e:
            metrics["methods"][mode] = dict(fallback=str(e))
            continue
        result = write_structure(
            gemmi.cif.read_string(doc),
            source,
            out,
            model,
            keys,
            coords,
            attached,
            states,
            mode,
        )
        metrics["methods"][mode] = dict(
            result,
            sha256=digest(out.read_bytes()),
            seconds=round(perf_counter() - start, 6),
        )
    (folder / "descriptor.json").write_text(json.dumps(metrics, sort_keys=True) + "\n")
    return raw, digest((folder / "descriptor.json").read_bytes())


def batch(args):
    bank = Bank(args.bank)
    paths = sorted(args.inputs.iterdir())
    if len(paths) != len(bank.index) or any(x.stem not in bank.index for x in paths):
        raise ValueError("Receptor inputs do not correspond to the sealed preparation")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    op = partial(produce, bank=bank, root=root)
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        outputs = {}
        for i, (key, value) in enumerate(pool.map(op, paths), 1):
            outputs[key] = value
            if i <= 3 or i % 100 == 0 or i == len(paths):
                print(
                    "rendered",
                    i,
                    len(paths),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
    (root / "manifest.json").write_text(
        json.dumps(
            dict(
                bank=bank.seal,
                names=MODES,
                code=digest(Path(__file__).read_bytes()),
                records=outputs,
            ),
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("inputs", "bank", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    batch(p.parse_args())
