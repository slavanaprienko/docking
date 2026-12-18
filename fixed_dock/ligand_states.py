"""Write matched ligand protonation hypotheses for a Fixed Dock experiment."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import gemmi
from rdkit import Chem, rdBase

from benchmarks.ligand_preparation import _preserves_stereo, write_ccd
from benchmarks.run import read_ccd
from .inputs import PROTONATION_TAG, library, prepare_record, validate_molecule


def heavy(molecule):
    if molecule is None:
        raise ValueError("Cannot read the proposed state")
    if any(a.GetIsotope() for a in molecule.GetAtoms()):
        raise ValueError("The protonation workflow does not preserve isotope labels")
    if any(group.GetGroupType() != Chem.StereoGroupType.STEREO_ABSOLUTE for group in molecule.GetStereoGroups()):
        raise ValueError("The protonation workflow does not preserve relative or mixture stereochemistry")
    options = Chem.RemoveHsParameters()
    options.removeDefiningBondStereo = True
    result = Chem.RemoveHs(molecule, options)
    if result.GetNumAtoms() != molecule.GetNumHeavyAtoms():
        raise ValueError("Some hydrogens could not be removed")
    validate_molecule(result)
    return result


def skeleton(molecule):
    elements = tuple(a.GetAtomicNum() for a in molecule.GetAtoms())
    edges = sorted(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in molecule.GetBonds())
    return elements, edges


def complete_labels(parent, state):
    """Recover only singleton heavy-atom correspondences anchored by retained labels."""
    labels = [atom.GetAtomMapNum() for atom in state.GetAtoms()]
    expected = set(range(1, parent.GetNumAtoms() + 1))
    kept = {label for label in labels if label}
    missing = expected - kept
    if not kept <= expected or len(missing) != labels.count(0):
        raise ValueError("The state returned duplicate or invalid atom labels")
    if not missing:
        return labels, ()
    if not kept and len(missing) > 1:
        raise ValueError("The state lost its heavy atom mapping")

    # Bond orders and formal charges may change during protonation. Use only
    # element, connectivity and the atom labels supplied by the provider.
    size = len(labels)
    atoms = list(parent.GetAtoms()) + list(state.GetAtoms())
    mapped = [i if i in kept else 0 for i in range(1, size + 1)] + labels
    colors = [(a.GetAtomicNum(), label) for a, label in zip(atoms, mapped, strict=True)]
    neighbors = [[j.GetIdx() + offset for j in atom.GetNeighbors()]
                 for mol, offset in ((parent, 0), (state, size)) for atom in mol.GetAtoms()]
    while True:
        previous = len(set(colors))
        signatures = [(color, tuple(sorted(colors[j] for j in adjacent)))
                      for color, adjacent in zip(colors, neighbors, strict=True)]
        codes = {}
        colors = [codes.setdefault(s, len(codes)) for s in signatures]
        if Counter(colors[:size]) != Counter(colors[size:]):
            raise ValueError("The proposed state contradicts the labelled heavy atom graph")
        if len(codes) == size:
            lookup = {key: i for i, key in enumerate(colors[:size], 1)}
            return [lookup[c] for c in colors[size:]], tuple(sorted(missing))
        if len(codes) == previous:
            raise ValueError("Ambiguous heavy atom mapping after protonation")


def matched(parent, proposed, method):
    """Require a one-to-one heavy atom mapping before restoring parent geometry."""
    state = heavy(proposed)
    n = parent.GetNumAtoms()
    if state.GetNumAtoms() != n:
        raise ValueError("The state changed the heavy atom count")
    if method == "dimorphite":
        labels, recovered = complete_labels(parent, state)
        state = Chem.RenumberAtoms(state, sorted(range(n), key=labels.__getitem__))
        if recovered:
            state.SetProp("_fixed_dock_recovered", json.dumps(recovered))
    if skeleton(state) != skeleton(parent):
        raise ValueError("The state changed ordered elements or connectivity")
    if method == "obabel":
        if not state.GetNumConformers():
            raise ValueError("Open Babel returned no coordinates")
        delta = state.GetConformer().GetPositions() - parent.GetConformer().GetPositions()
        if not all(math.isfinite(x) and abs(x) <= .001 for x in delta.flat):
            raise ValueError("Open Babel moved or reordered heavy atoms")
    for atom in state.GetAtoms():
        atom.SetAtomMapNum(0)
    state.RemoveAllConformers()
    state.AddConformer(Chem.Conformer(parent.GetConformer()))
    Chem.SanitizeMol(state)
    if not _preserves_stereo(state):
        raise ValueError("The proposed state conflicts with the input geometry")
    Chem.AssignStereochemistryFrom3D(state, replaceExistingTags=True)
    return state


def babel(parent, work, executable, ph):
    source, product = work / "input.mol", work / "output.mol"
    Chem.MolToMolFile(parent, str(source))
    run = subprocess.run(
        [executable, "-imol", source.name, "-omol", "-O", product.name, "-p", str(ph)],
        cwd=work, capture_output=True, text=True, timeout=30,
    )
    if run.returncode != 0 or not product.is_file():
        raise ValueError(f"Open Babel failed with exit code {run.returncode}")
    warnings = sum("warn" in line.lower() for line in run.stderr.splitlines())
    mol = Chem.MolFromMolFile(str(product), removeHs=False)
    if mol is None:
        raw = Chem.MolFromMolFile(str(product), sanitize=False, removeHs=False)
        if raw is not None:
            issues = Chem.DetectChemistryProblems(raw)
            if issues:
                raise ValueError(f"Open Babel produced an invalid molecule ({issues[0].Message()})")
        raise ValueError("Could not read Open Babel output")
    return mol, warnings


def dimorphite(parent, protonate, ph, limit):
    marked = Chem.Mol(parent)
    for i, atom in enumerate(marked.GetAtoms(), 1):
        atom.SetAtomMapNum(i)
    values = protonate(Chem.MolToSmiles(marked), ph_min=ph, ph_max=ph, max_variants=limit)
    if not values:
        raise ValueError("Dimorphite-DL returned no states")
    return [Chem.MolFromSmiles(s) for s in sorted(set(values))]


def block_for(state, work, name, *, preserve_names=False):
    path = write_ccd(Chem.AddHs(state, addCoords=True), work, 0)
    if preserve_names:
        document = gemmi.cif.read_file(str(path))
        block = document.sole_block()
        table = block.find("_chem_comp_atom.", ["atom_id", "pdbx_model_Cartn_x_ideal",
                                                 "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal"])
        names = [a.GetProp("ccd_name") for a in state.GetAtoms()]
        used = set(names)
        if len(used) != len(names):
            raise ValueError("Ring state has duplicate prepared heavy atom names")
        renamed = {}
        coords = state.GetConformer().GetPositions()
        for index, row in enumerate(table):
            original = row.str(0)
            if index < len(names):
                label = names[index]
                for col, value in enumerate(coords[index], 1):
                    row[col] = repr(float(value))
            else:
                label = original
                while label in used:
                    label += "_"
                used.add(label)
            renamed[original] = label
            row[0] = gemmi.cif.quote(label)
        for row in block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2"]):
            row[0] = gemmi.cif.quote(renamed[row.str(0)])
            row[1] = gemmi.cif.quote(renamed[row.str(1)])
        document.write_file(str(path))
    restored = heavy(read_ccd(path)[0])
    if preserve_names and any(a.GetProp("ccd_name") != b.GetProp("ccd_name")
                              for a, b in zip(restored.GetAtoms(), state.GetAtoms(), strict=True)):
        raise ValueError("Writing the ring CCD changed the indexed atom names")
    if skeleton(restored) != skeleton(state):
        raise ValueError("Writing the CCD changed the ordered heavy atom graph")
    if Chem.MolToSmiles(restored) != Chem.MolToSmiles(state):
        if Chem.MolToSmiles(restored, isomericSmiles=False) == Chem.MolToSmiles(state, isomericSmiles=False):
            raise ValueError("The CCD round trip added, removed or changed a stereo assignment")
        raise ValueError("The CCD round trip changed the molecular graph")
    before, after = (m.GetConformer().GetPositions() for m in (state, restored))
    tolerance = 0. if preserve_names else .00001
    if not all(math.isfinite(x) and abs(x) <= tolerance for x in (after - before).flat):
        raise ValueError("Writing the CCD changed heavy atom coordinates")
    doc = gemmi.cif.read_file(str(path))
    doc.sole_block().name = name
    doc.sole_block().set_pair(PROTONATION_TAG, "supplied")
    return doc.as_string()


def enumerate_parent(parent, index, work, ph, limit, providers, *, raw_dimorphite=None,
                     ring_diagnostics=None, ring_issue=None, original_ring_ccd=None):
    states, errors = {}, []
    warnings = 0

    def add(proposed, method):
        if method == "ring" or (method == "input" and set(providers) == {"ring"}):
            state = Chem.Mol(proposed)
            if skeleton(state) != skeleton(parent) or not _preserves_stereo(state):
                raise ValueError("The ring state conflicts with the ordered graph or input geometry")
        else:
            state = matched(parent, proposed, method)
        smiles = Chem.MolToSmiles(state)
        if smiles not in states:
            name = f"p{index:06d}_s{len(states) + 1:02d}"
            if method == "input" and original_ring_ccd is not None:
                document = gemmi.cif.read_file(str(original_ring_ccd))
                original = document.sole_block()
                original.name = name
                original.set_pair(PROTONATION_TAG, "supplied")
                block = document.as_string()
            elif method in ("input", "ring") and set(providers) == {"ring"}:
                block = block_for(state, work, name, preserve_names=True)
            else:
                block = block_for(state, work, name)
            hydrogens = Chem.AddHs(state).GetNumAtoms() - state.GetNumAtoms()
            states[smiles] = dict(block=name, methods=[], smiles=smiles, charge=Chem.GetFormalCharge(state),
                                  hydrogens=hydrogens, cif=block)
        if method not in states[smiles]["methods"]:
            states[smiles]["methods"].append(method)
        if method == "dimorphite" and state.HasProp("_fixed_dock_recovered"):
            labels = json.loads(state.GetProp("_fixed_dock_recovered"))
            states[smiles]["recovered"] = sorted(set(states[smiles].get("recovered", ())).union(labels))

    add(parent, "input")
    for method, tool in providers.items():
        try:
            if method == "ring":
                if ring_issue is not None:
                    details = {"status": "ineligible", "reason": ring_issue, "searched": 0,
                               "accepted": 0, "incomplete": False, "truncated": False,
                               "capped": False, "warnings": [ring_issue]}
                    proposals = ()
                else:
                    enumerate_ring, cap = tool
                    result = enumerate_ring(parent, limit=limit, max_tautomers=cap)
                    details = dict(result.diagnostics, warnings=[])
                    proposals = result.states[1:]
                    if details["incomplete"]:
                        details["warnings"].append("Enumeration incomplete: " + details["enumerator_status"])
                    if details["truncated"]:
                        details["warnings"].append("Ring output truncated at --max-variants")
                if ring_diagnostics is not None:
                    ring_diagnostics.update(details)
            elif method == "obabel":
                mol, warnings = babel(parent, work, tool, ph)
                proposals = [mol]
            else:
                proposals = dimorphite(parent, tool, ph, limit)
                if raw_dimorphite is not None:
                    raw_dimorphite.extend(proposals)
            for proposal in proposals:
                try:
                    add(proposal, method)
                except (RuntimeError, ValueError, KeyError) as exc:
                    errors.append(f"{method} rejected a state ({exc})")
                    if method == "ring" and ring_diagnostics is not None:
                        ring_diagnostics["warnings"].append(f"CCD output rejected: {exc}")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{method} failed ({exc})")
            if method == "ring" and ring_diagnostics is not None:
                ring_diagnostics.update(status="error", warnings=[str(exc)])
    if ring_diagnostics is not None:
        ring_diagnostics["written"] = sum("ring" in state["methods"] for state in states.values())
    return list(states.values()), warnings, errors


def canonical(mol):
    """Remove map numbers before comparing assignments and graph identities."""
    graph = heavy(mol)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    Chem.AssignStereochemistry(graph, cleanIt=True, force=True)
    return Chem.MolToSmiles(graph)


def difference_type(a, b):
    """Classify sets of canonical states at progressively coarser resolution."""
    if a == b:
        return "equal"

    def properties(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Cannot reread a state during representation comparison")
        return (Chem.MolToSmiles(mol, isomericSmiles=False),
                (Chem.GetFormalCharge(mol), Chem.AddHs(mol).GetNumAtoms() - mol.GetNumHeavyAtoms()))

    left = [properties(s) for s in a]
    right = [properties(s) for s in b]
    if {graph for graph, _ in left} == {graph for graph, _ in right}:
        return "stereo_only"
    if {counts for _, counts in left} != {counts for _, counts in right}:
        return "charge_or_hydrogen_set"
    return "other_graph_difference"


def representation_check(parent, states, proposed, protonate, ph, limit):
    """Separate label-dependent provider output from changes during coordinate transfer."""
    plain = Chem.Mol(parent)
    for atom in plain.GetAtoms():
        atom.SetAtomMapNum(0)
    proposals = protonate(Chem.MolToSmiles(plain), ph_min=ph, ph_max=ph, max_variants=limit)
    if not proposals:
        raise ValueError("Dimorphite-DL returned no unlabelled states")
    labelled = {canonical(mol) for mol in proposed}
    unlabelled = {canonical(Chem.MolFromSmiles(text)) for text in proposals}
    accepted = {s["smiles"]: s["block"] for s in states if "dimorphite" in s["methods"]}
    if not labelled:
        raise ValueError("No labelled Dimorphite-DL states")
    if set(accepted) == labelled == unlabelled:
        return None
    return dict(provider=difference_type(labelled, unlabelled),
                conversion=difference_type(labelled, set(accepted)),
                labelled_only_smiles=sorted(labelled - unlabelled),
                unlabelled_only_smiles=sorted(unlabelled - labelled),
                unsaved_smiles=sorted(labelled - accepted.keys()),
                changed_blocks=sorted(accepted[k] for k in accepted.keys() - labelled))


def providers_for(args):
    providers = {}
    versions = {"rdkit": rdBase.rdkitVersion, "gemmi": gemmi.__version__}
    if "obabel" in args.method:
        executable = shutil.which(args.obabel)
        if not executable:
            raise ValueError("Install Open Babel or set --obabel to its executable")
        executable = str(Path(executable).absolute())
        check = subprocess.run([executable, "-V"], check=True, capture_output=True, text=True, timeout=10)
        versions["obabel"] = (check.stdout or check.stderr).strip()
        providers["obabel"] = executable
    if "dimorphite" in args.method:
        try:
            from dimorphite_dl import protonate_smiles
        except ImportError as exc:
            raise ValueError("Install dimorphite_dl to use --method dimorphite") from exc
        versions["dimorphite"] = version("dimorphite_dl")
        providers["dimorphite"] = protonate_smiles
    if "ring" in args.method:
        from ._ring_states import enumerate_ring

        providers["ring"] = (enumerate_ring, args.ring_max_tautomers)
    return providers, versions


def run(args):
    providers, versions = providers_for(args)
    folder = args.out_dir
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / "states.cif"
    report = dict(ph=args.ph, max_variants=args.max_variants, versions=versions, parents=0,
                  with_states=0, multiple_states=0, states=0, parents_with_errors=0,
                  recovered_dimorphite_labels={})
    if "ring" in providers:
        report["ring"] = {"max_tautomers": args.ring_max_tautomers, "parents": {}}
    if "dimorphite" in providers:
        report["representation_check"] = dict(agreed=0, differences={}, unavailable={})
    with (output.open("w", encoding="utf-8") as cif,
          (folder / "states.tsv").open("w", newline="", encoding="utf-8") as mapping,
          (folder / "parents.tsv").open("w", newline="", encoding="utf-8") as audit):
        table = csv.writer(mapping, delimiter="\t")
        parents = csv.writer(audit, delimiter="\t")
        table.writerow(["block", "parent", "id", "methods", "charge", "hydrogens", "smiles"])
        parents.writerow(["parent", "id", "source", "record", "preparation", "states", "babel_warnings",
                          "errors", "dimorphite_provider", "dimorphite_conversion"])
        for index, (filename, ordinal, record) in enumerate(library(args.ligand, args.smiles), 1):
            label = record.name or f"ligand-{index}"
            preparation, states, warnings, errors = "", [], 0, []
            proposed = []
            ring_diagnostics = {} if "ring" in providers else None
            ring_issue = None
            comparison = conversion = ""
            with TemporaryDirectory(prefix="fixed-dock-states-") as tmp:
                try:
                    if record.error:
                        raise ValueError(record.error)
                    if isinstance(record.payload, Chem.Mol):
                        heavy(record.payload)
                    elif isinstance(record.payload, gemmi.cif.Block):
                        symbols = record.payload.find_values("_chem_comp_atom.type_symbol")
                        if any(gemmi.cif.as_string(symbol).upper() in ("D", "T") for symbol in symbols):
                            raise ValueError("The protonation workflow does not preserve isotope labels")
                    elif isinstance(record.payload, str):
                        parsed = Chem.MolFromSmiles(record.payload)
                        if parsed is None:
                            raise ValueError("Invalid SMILES")
                        # The whitespace library reader puts CXSMILES extensions in the name.
                        if record.name.startswith("|"):
                            extended = Chem.MolFromSmiles(f"{record.payload} {record.name}")
                            if extended is not None:
                                parsed = extended
                        heavy(parsed)
                    path, preparation = prepare_record(record, Path(tmp), index, args.regenerate_3d)
                    prepared = read_ccd(path)[0]
                    parent = heavy(prepared)
                    if ring_diagnostics is not None:
                        conservative = Chem.RemoveHs(prepared)
                        if any(atom.GetAtomicNum() == 1 for atom in conservative.GetAtoms()):
                            ring_issue = "Stereo-preserving H removal left explicit H; no ring alternatives"
                        elif (skeleton(conservative) != skeleton(parent)
                              or Chem.MolToSmiles(conservative) != Chem.MolToSmiles(parent)):
                            ring_issue = "Hydrogen removal changed the parent representation; no ring alternatives"
                    original_ring_ccd = None
                    if set(providers) == {"ring"} and Chem.AddHs(prepared).GetNumAtoms() == prepared.GetNumAtoms():
                        original_ring_ccd = path
                    states, warnings, errors = enumerate_parent(
                        parent, index, Path(tmp), args.ph, args.max_variants, providers, raw_dimorphite=proposed,
                        ring_diagnostics=ring_diagnostics, ring_issue=ring_issue,
                        original_ring_ccd=original_ring_ccd,
                    )
                except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
                    errors.append(str(exc))
            if ring_diagnostics is not None:
                if not ring_diagnostics:
                    ring_diagnostics.update(status="preparation_failed", warnings=errors.copy(), written=0)
                report["ring"]["parents"][str(index)] = ring_diagnostics
                if ring_diagnostics.get("warnings"):
                    print(f"Ring provider for input {index}: " + " | ".join(ring_diagnostics["warnings"]))
            if "dimorphite" in providers:
                check = report["representation_check"]
                try:
                    if not states:
                        raise ValueError("No prepared states")
                    difference = representation_check(
                        parent, states, proposed, providers["dimorphite"], args.ph, args.max_variants,
                    )
                    if difference is None:
                        check["agreed"] += 1
                        comparison = conversion = "equal"
                    else:
                        check["differences"][str(index)] = difference
                        comparison, conversion = difference["provider"], difference["conversion"]
                except (RuntimeError, ValueError, TypeError, KeyError, IndexError, OSError) as exc:
                    comparison = conversion = "unavailable"
                    check["unavailable"][str(index)] = str(exc)
                    if not errors:
                        errors.append(f"Dimorphite-DL representation check failed ({exc})")
            for state in states:
                if state.get("recovered"):
                    report["recovered_dimorphite_labels"][state["block"]] = state["recovered"]
                cif.write(state["cif"].rstrip() + "\n\n")
                table.writerow([state["block"], index, label, ",".join(state["methods"]),
                                state["charge"], state["hydrogens"], state["smiles"]])
            parents.writerow([index, label, filename, ordinal, preparation, len(states), warnings,
                              " | ".join(errors), comparison, conversion])
            report["parents"] += 1
            report["with_states"] += bool(states)
            report["multiple_states"] += len(states) > 1
            report["states"] += len(states)
            report["parents_with_errors"] += bool(errors)
    with output.open("rb") as stream:
        report["states_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if "dimorphite" in providers:
        differences = report["representation_check"]["differences"]
        if differences:
            labelled = sum(row["provider"] != "equal" for row in differences.values())
            written = sum(row["conversion"] != "equal" for row in differences.values())
            print(f"Review summary.json for {labelled} provider differences and {written} conversion differences.")
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {report['states']} states for {report['with_states']}/{report['parents']} input ligands.")
    return int(bool(report["parents_with_errors"]) or not report["parents"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ligand", type=Path, action="append", default=[], help="Ligand file, repeatable")
    parser.add_argument("--smiles", action="append", default=[], help="Literal SMILES, repeatable")
    parser.add_argument("--method", nargs="+", required=True, choices=("obabel", "dimorphite", "ring"))
    parser.add_argument("--ph", type=float, default=7.0)
    parser.add_argument("--max-variants", type=int, default=8, help="Dimorphite-DL variant limit per input")
    parser.add_argument("--ring-max-tautomers", type=int, default=128, help="Ring enumeration search cap")
    parser.add_argument("--obabel", default="obabel", help="Open Babel executable")
    parser.add_argument("--regenerate-3d", action="store_true", help="Embed supplied ligand structures afresh")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.ligand and not args.smiles:
        parser.error("Supply --ligand or --smiles")
    if not math.isfinite(args.ph) or args.max_variants < 1:
        parser.error("Use a finite pH and a positive variant limit")
    if args.ring_max_tautomers < 1:
        parser.error("Use a positive ring search cap")
    try:
        return run(args)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f"fixed-dock ligand states: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
