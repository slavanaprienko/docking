"""Audit reuse of ligand chemistry without reading experimental coordinates.

The training inventory and the query audit run separately. Only hashes of
connectivity graphs leave the training machine. All training ligand files
count, even if a search failed or a pair was not selected for the final fit.
"""

from argparse import ArgumentParser
from collections import defaultdict, deque
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import fmean

from rdkit import Chem, rdBase

from benchmarks.pareto.study import require
from benchmarks.plumbline.generate import ROSTER, roster

HERE = Path(__file__).parent
HEADER = ("panel", "case", "graph", "training", "corpus")
LEVELS = ("same_graph", "same_core", "generic_core", "new_core", "acyclic")


def canonical(nodes, atomic_numbers, adjacency, *, generic=False):
    """Ignore bond orders, chirality, formal charge, isotope and atom numbering."""
    if not nodes:
        return ""
    mol = Chem.RWMol()
    index = {}
    for i in sorted(nodes):
        atom = Chem.Atom(6 if generic else atomic_numbers[i])
        atom.SetNoImplicit(True)
        index[i] = mol.AddAtom(atom)
    for i in sorted(nodes):
        for j in sorted(adjacency[i].intersection(nodes)):
            if i < j:
                mol.AddBond(index[i], index[j], Chem.BondType.SINGLE)
    code = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    return sha256(code.encode()).hexdigest()


def keys(molecule):
    """Use the largest heavy-atom component, then prune terminal branches."""
    require(molecule is not None, "Unreadable ligand")
    numbers = {
        atom.GetIdx(): atom.GetAtomicNum()
        for atom in molecule.GetAtoms()
        if atom.GetAtomicNum() > 1
    }
    require(bool(numbers), "Empty heavy-atom graph")
    neighbors = {i: set() for i in numbers}
    for bond in molecule.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in numbers and j in numbers:
            neighbors[i].add(j)
            neighbors[j].add(i)
    parts = []
    remaining = set(numbers)
    while remaining:
        group = set()
        todo = {remaining.pop()}
        while todo:
            entry = todo.pop()
            group.add(entry)
            todo.update(neighbors[entry] - group)
        remaining -= group
        parts.append((len(group), canonical(group, numbers, neighbors), group))
    _, graph, part = max(parts, key=lambda r: r[:2])
    core = set(part)
    leaves = deque(i for i in part if len(neighbors[i]) < 2)
    while leaves:
        terminal = leaves.popleft()
        if terminal not in core:
            continue
        core.remove(terminal)
        for j in neighbors[terminal] & core:
            if len(neighbors[j] & core) < 2:
                leaves.append(j)
    return (
        graph,
        canonical(core, numbers, neighbors),
        canonical(core, numbers, neighbors, generic=True),
    )


def members():
    ids = defaultdict(set)
    for row in roster():
        ids[row["split"]].update(row["pair"].split("__"))
    require(ids["train"].isdisjoint(ids["valid"]), "Overlapping external splits")
    return [(split, key) for split in ("train", "valid") for key in sorted(ids[split])]


def save(path, text):
    with path.open("xb") as file:
        file.write(gzip.compress(text.encode(), mtime=0))


def inventory(args):
    from benchmarks.plumbline.extend import read_graph

    lines = io.StringIO()
    writer = csv.writer(lines, lineterminator="\n")
    writer.writerow(("split", "id", "graph", "core", "generic"))
    for i, (split, key) in enumerate(members(), 1):
        lig = read_graph(args.corpus / key / "ligand.cif")
        writer.writerow([split, sha256(key.encode()).hexdigest(), *keys(lig)])
        if i % 1000 == 0:
            print(i, flush=True)
    save(args.out, lines.getvalue())
    print("Complete", i, rdBase.rdkitVersion, ROSTER, flush=True)


def load_inventory(path):
    pools = {k: (set(), set(), set()) for k in ("training", "corpus")}
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        require(
            next(reader) == ["split", "id", "graph", "core", "generic"],
            "Incomplete inventory",
        )
        for (expected, key), row in zip(members(), reader, strict=True):
            split, token, *hashes = row
            require(
                (split, token) == (expected, sha256(key.encode()).hexdigest())
                and len(hashes) == 3
                and hashes[0]
                and bool(hashes[1]) == bool(hashes[2])
                and all(not h or len(bytes.fromhex(h)) == 32 for h in hashes),
                "Different training molecule",
            )
            for i, h in enumerate(hashes):
                if h:
                    pools["corpus"][i].add(h)
                    if split == "train":
                        pools["training"][i].add(h)
    return pools


def category(query, pool):
    if query[0] in pool[0]:
        return "same_graph"
    if not query[1]:
        return "acyclic"
    if query[1] in pool[1]:
        return "same_core"
    return "generic_core" if query[2] in pool[2] else "new_core"


def audit(args):
    from benchmarks.box.report import registration

    reference = load_inventory(args.inventory)
    digests = json.loads((HERE / "evidence/guard.json").read_bytes())["panels"]
    panels = {}
    for panel, expected in digests.items():
        raw = (args.inputs / panel / "panel.json").read_bytes()
        require(sha256(raw).hexdigest() == expected, "Changed input manifest")
        panels[panel] = json.loads(raw)["sha256"]
    groups = {}
    lines = io.StringIO()
    writer = csv.writer(lines, lineterminator="\n")
    writer.writerow(HEADER)
    for panel, case in sorted(registration()):
        name = f"inputs/{case}/query.sdf"
        data = (args.inputs / panel / name).read_bytes()
        require(sha256(data).hexdigest() == panels[panel][name], "Different query")
        mol = Chem.MolFromMolBlock(data.decode(), sanitize=False, removeHs=False)
        query = keys(mol)
        index = groups.setdefault(query[0], len(groups))
        writer.writerow(
            [panel, case, index, *(category(query, p) for p in reference.values())]
        )
    save(args.out, lines.getvalue())
    print(
        "Query graphs",
        len(groups),
        "Inventory",
        sha256(args.inventory.read_bytes()).hexdigest(),
    )
    print(
        "Unique graph, core, generic core",
        {k: list(map(len, v)) for k, v in reference.items()},
    )


def read(table, cases):
    """Check the denominator and require one classification per distinct graph."""
    identities, labels = {}, {}
    with gzip.open(table, "rt", newline="") as source:
        data = csv.reader(source)
        require(tuple(next(data)) == HEADER, "Different query columns")
        for key, row in zip(sorted(cases), data, strict=True):
            panel, ligand, raw, train, corpus = row
            i = int(raw)
            require(
                key == (panel, ligand)
                and 0 <= i <= len(labels)
                and train in LEVELS
                and corpus in LEVELS
                and LEVELS.index(corpus) <= LEVELS.index(train)
                and (train != "acyclic" or corpus in ("acyclic", "same_graph"))
                and labels.setdefault(i, (train, corpus)) == (train, corpus),
                "Inconsistent molecular identity or subset",
            )
            identities[key] = i
    return identities, labels


def summarize(table, scores, cases, *, column):
    identities, labels = read(table, cases)
    groups = defaultdict(list)
    for k, graph in identities.items():
        label = labels[graph][column]
        groups[label].append(k)
        groups["all"].append(k)
        if label != "same_graph":
            groups["different_graph"].append(k)
        if label in {"generic_core", "new_core"}:
            groups["different_typed_core"].append(k)
    result = {}
    for name, keys in sorted(groups.items()):
        grouped = defaultdict(list)
        for k in keys:
            grouped[identities[k]].append(k)
        subset = dict(n=len(keys), graphs=len(grouped), methods={})
        for method, data in scores.items():
            require(data.keys() == cases.keys(), "Unmatched score table")
            subset["methods"][method] = dict(
                hits=sum(data[k].hit for k in keys),
                equal_graph_percent=round(
                    100
                    * fmean(
                        fmean(data[k].hit for k in group) for group in grouped.values()
                    ),
                    4,
                ),
            )
        result[name] = subset
    return result


def contrasts(table, scores, cases, *, column, pair, repeats=20000):
    """Assess the paired hit difference for cases without a graph match."""
    from .compare import group_effects
    from .stability import evaluate

    left, right = pair
    require(left != right and {left, right} <= scores.keys(), "Unknown comparison")
    identity, labels = read(table, cases)
    result = {}
    for name, eligible in (
        ("different_graph", set(LEVELS) - {"same_graph"}),
        ("new_core", {"new_core"}),
    ):
        sample = {
            k: c for k, c in cases.items() if labels[identity[k]][column] in eligible
        }
        a, b = ({k: scores[m][k] for k in sample} for m in (left, right))
        estimate = evaluate(sample, b, {left: a}, repeats=repeats)[left]
        result[name] = dict(
            method=left,
            against=right,
            n=len(sample),
            difference_pp=estimate["delta_pp"],
            interval_pp=estimate["marginal"],
            repeats=repeats,
            **group_effects(cases, b, a, sample),
        )
    return result


def analyze(args):
    from benchmarks.box.report import outcomes, registration
    from benchmarks.pareto.study import read as rows
    from benchmarks.trim.ledger import load_controls
    from benchmarks.plumbline.compare import CONTROLS

    cases = registration()
    controls = load_controls(rows(CONTROLS), cases)
    scores = outcomes(args.scores, cases)
    require(scores.keys().isdisjoint(controls), "Conflicting comparison names")
    values = summarize(
        args.table, controls | scores, cases, column=int(args.including_validation)
    )
    for name, data in values.items():
        print(
            name,
            data["n"],
            data["graphs"],
            *(data["methods"][method]["hits"] for method in args.methods),
        )
    if args.contrast:
        differences = contrasts(
            args.table, controls | scores, cases,
            column=int(args.including_validation), pair=args.contrast,
        )
        for label, data in differences.items():
            values[label]["contrast"] = data
            print(label, data["difference_pp"], data["interval_pp"])
    if args.out:
        args.out.write_text(json.dumps(values, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(required=True)
    c = cmd.add_parser("inventory")
    c.add_argument("corpus", type=Path)
    c.add_argument("out", type=Path)
    c.set_defaults(fn=inventory)
    c = cmd.add_parser("audit")
    c.add_argument("inputs", type=Path)
    c.add_argument("inventory", type=Path)
    c.add_argument("out", type=Path)
    c.set_defaults(fn=audit)
    c = cmd.add_parser("report")
    c.add_argument("scores", type=Path, nargs="+")
    c.add_argument("--table", type=Path, default=HERE / "evidence/chartroom.csv.gz")
    c.add_argument("--including-validation", action="store_true")
    c.add_argument("--contrast", nargs=2, metavar=("METHOD", "CONTROL"))
    c.add_argument("--methods", nargs="+", default=["lagoon/first", "GNINA default"])
    c.add_argument("--out", type=Path)
    c.set_defaults(fn=analyze)
    args = p.parse_args()
    args.fn(args)
