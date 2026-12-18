"""Write matched ligand protonation hypotheses for a Fixed Dock experiment."""

import argparse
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


def matched(parent, proposed, method):
    """Require a one-to-one heavy atom mapping before restoring parent geometry."""
    state = heavy(proposed)
    n = parent.GetNumAtoms()
    if state.GetNumAtoms() != n:
        raise ValueError("The state changed the heavy atom count")
    if method == "dimorphite":
        labels = [a.GetAtomMapNum() for a in state.GetAtoms()]
        missing = set(range(1, n + 1)).difference(labels)
        # A rewritten nitro oxygen may lose its map. Only one missing index
        # is unambiguous. Check every ordered element and edge below.
        if len(missing) == 1 and labels.count(0) == 1:
            labels[labels.index(0)] = missing.pop()
        if sorted(labels) != list(range(1, n + 1)):
            raise ValueError("The state lost its heavy atom mapping")
        state = Chem.RenumberAtoms(state, sorted(range(n), key=labels.__getitem__))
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
    return Chem.MolFromMolFile(str(product), removeHs=False), warnings


def dimorphite(parent, protonate, ph, limit):
    marked = Chem.Mol(parent)
    for i, atom in enumerate(marked.GetAtoms(), 1):
        atom.SetAtomMapNum(i)
    values = protonate(Chem.MolToSmiles(marked), ph_min=ph, ph_max=ph, max_variants=limit)
    if not values:
        raise ValueError("Dimorphite-DL returned no states")
    return [Chem.MolFromSmiles(s) for s in sorted(set(values))]


def block_for(state, work, name):
    path = write_ccd(Chem.AddHs(state, addCoords=True), work, 0)
    restored = heavy(read_ccd(path)[0])
    if skeleton(restored) != skeleton(state) or Chem.MolToSmiles(restored) != Chem.MolToSmiles(state):
        raise ValueError("Writing the CCD changed the molecular graph or stereochemistry")
    before, after = (m.GetConformer().GetPositions() for m in (state, restored))
    if not all(math.isfinite(x) and abs(x) <= .00001 for x in (after - before).flat):
        raise ValueError("Writing the CCD changed heavy atom coordinates")
    doc = gemmi.cif.read_file(str(path))
    doc.sole_block().name = name
    doc.sole_block().set_pair(PROTONATION_TAG, "supplied")
    return doc.as_string()


def enumerate_parent(parent, index, work, ph, limit, providers):
    states, errors = {}, []
    warnings = 0

    def add(proposed, method):
        state = matched(parent, proposed, method)
        smiles = Chem.MolToSmiles(state)
        if smiles not in states:
            name = f"p{index:06d}_s{len(states) + 1:02d}"
            block = block_for(state, work, name)
            hydrogens = Chem.AddHs(state).GetNumAtoms() - state.GetNumAtoms()
            states[smiles] = dict(block=name, methods=[], smiles=smiles, charge=Chem.GetFormalCharge(state),
                                  hydrogens=hydrogens, cif=block)
        if method not in states[smiles]["methods"]:
            states[smiles]["methods"].append(method)

    add(parent, "input")
    for method, tool in providers.items():
        try:
            if method == "obabel":
                mol, warnings = babel(parent, work, tool, ph)
                proposals = [mol]
            else:
                proposals = dimorphite(parent, tool, ph, limit)
            for proposal in proposals:
                try:
                    add(proposal, method)
                except (RuntimeError, ValueError, KeyError) as exc:
                    errors.append(f"{method} rejected a state ({exc})")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{method} failed ({exc})")
    return list(states.values()), warnings, errors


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
    return providers, versions


def run(args):
    providers, versions = providers_for(args)
    folder = args.out_dir
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / "states.cif"
    report = dict(ph=args.ph, max_variants=args.max_variants, versions=versions, parents=0,
                  with_states=0, multiple_states=0, states=0, parents_with_errors=0)
    with (output.open("w", encoding="utf-8") as cif,
          (folder / "states.tsv").open("w", newline="", encoding="utf-8") as mapping,
          (folder / "parents.tsv").open("w", newline="", encoding="utf-8") as audit):
        table = csv.writer(mapping, delimiter="\t")
        parents = csv.writer(audit, delimiter="\t")
        table.writerow(["block", "parent", "id", "methods", "charge", "hydrogens", "smiles"])
        parents.writerow(["parent", "id", "source", "record", "preparation", "states", "babel_warnings", "errors"])
        for index, (filename, ordinal, record) in enumerate(library(args.ligand, args.smiles), 1):
            label = record.name or f"ligand-{index}"
            preparation, states, warnings, errors = "", [], 0, []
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
                    parent = heavy(read_ccd(path)[0])
                    states, warnings, errors = enumerate_parent(
                        parent, index, Path(tmp), args.ph, args.max_variants, providers,
                    )
                except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
                    errors.append(str(exc))
            for state in states:
                cif.write(state["cif"].rstrip() + "\n\n")
                table.writerow([state["block"], index, label, ",".join(state["methods"]),
                                state["charge"], state["hydrogens"], state["smiles"]])
            parents.writerow([index, label, filename, ordinal, preparation, len(states), warnings, " | ".join(errors)])
            report["parents"] += 1
            report["with_states"] += bool(states)
            report["multiple_states"] += len(states) > 1
            report["states"] += len(states)
            report["parents_with_errors"] += bool(errors)
    with output.open("rb") as stream:
        report["states_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {report['states']} states for {report['with_states']}/{report['parents']} input ligands.")
    return int(bool(report["parents_with_errors"]) or not report["parents"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ligand", type=Path, action="append", default=[], help="Ligand file, repeatable")
    parser.add_argument("--smiles", action="append", default=[], help="Literal SMILES, repeatable")
    parser.add_argument("--method", nargs="+", required=True, choices=("obabel", "dimorphite"))
    parser.add_argument("--ph", type=float, default=7.0)
    parser.add_argument("--max-variants", type=int, default=8, help="Dimorphite-DL variant limit per input")
    parser.add_argument("--obabel", default="obabel", help="Open Babel executable")
    parser.add_argument("--regenerate-3d", action="store_true", help="Embed supplied ligand structures afresh")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.ligand and not args.smiles:
        parser.error("Supply --ligand or --smiles")
    if not math.isfinite(args.ph) or args.max_variants < 1:
        parser.error("Use a finite pH and a positive variant limit")
    try:
        return run(args)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f"fixed-dock ligand states: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
