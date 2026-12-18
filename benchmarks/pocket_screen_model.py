#!/usr/bin/env python3
"""Rank prepared CCD compounds by a qualified campaign's ligand-only assay model.

Fit on tuning controls only. Higher scores indicate a stronger predicted assay
signal. They are neither binding probabilities nor docking energies.
"""
import argparse
import csv
from hashlib import sha256
import heapq
from itertools import batched
import json
import os
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Crippen, rdFingerprintGenerator as fg, rdMolDescriptors as md
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from calibrate_pocket import ligand_model, ligand_model_from_block
from pocket_campaign import DEFAULT_REQUIREMENTS, assay_checks, assay_metrics, digest, validate_recipe

FORMAT = "fixed-dock-ligand-only-six-kernel-v1"
BATCH = 512
FINGERPRINTS = (
    fg.GetMorganGenerator(radius=2, fpSize=2048),
    fg.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=fg.GetMorganFeatureAtomInvGen()),
    fg.GetRDKitFPGenerator(fpSize=2048),
    fg.GetAtomPairGenerator(fpSize=2048, countSimulation=True),
)


def _features(molecules):
    fingerprints = tuple([generator.GetFingerprint(m) for m in molecules] for generator in FINGERPRINTS)
    descriptors = np.asarray([
        (m.GetNumHeavyAtoms(), Chem.GetFormalCharge(m), Crippen.MolLogP(m), Crippen.MolMR(m),
         md.CalcTPSA(m), md.CalcNumRotatableBonds(m), md.CalcNumHBD(m), md.CalcNumHBA(m),
         md.CalcNumRings(m), md.CalcFractionCSP3(m))
        for m in molecules
    ], dtype=float)
    if not np.isfinite(descriptors).all():
        raise ValueError("Nonfinite ligand descriptors")
    return fingerprints, descriptors


def _kernel(left, right, center, scale):
    """Average four Tanimoto kernels, normalized Morgan bit pairs and a Gaussian."""
    x, a = left
    y, b = right
    gram = np.exp(-cdist((a - center) / scale, (b - center) / scale, "sqeuclidean") / 20.)
    for i, (queries, references) in enumerate(zip(x, y, strict=True)):
        similarity = np.array([DataStructs.BulkTanimotoSimilarity(q, references) for q in queries])
        gram += similarity
        if i == 0:
            # Invert T = shared / (n + m - shared) to count co-occurring bit pairs
            # without constructing the quadratic fingerprint.
            n = np.array([fp.GetNumOnBits() for fp in queries], dtype=float)[:, None]
            m = np.array([fp.GetNumOnBits() for fp in references], dtype=float)[None, :]
            shared = np.rint((n + m) * similarity / (1. + similarity))
            norm = np.sqrt(n * (n - 1.) * m * (m - 1.))
            gram += np.divide(shared * (shared - 1.), norm, out=np.zeros_like(norm), where=norm > 0)
    return gram / 6.


def _tuning(controls):
    return [(key, row) for key, row in sorted(controls.items()) if row["split"] == "tune"]


def fit_model(controls):
    """Fit a JSON-serializable score from the campaign report's controls mapping."""
    references, identities = [], set()
    for key, row in _tuning(controls):
        if row["label"] not in ("active", "inactive", "decoy"):
            raise ValueError(f"Invalid tuning label for {key}")
        path = Path(row["path"])
        checksum = digest(path)
        if "sha256" in row and checksum != row["sha256"]:
            raise ValueError(f"Changed tuning ligand for {key}")
        mol, _ = ligand_model(path)
        identity = Chem.MolToInchiKey(mol)[:14]
        if not identity or identity in identities:
            raise ValueError(f"Missing or duplicate tuning connectivity for {key}")
        identities.add(identity)
        references.append(dict(id=key, label=row["label"], sha256=checksum, smiles=Chem.MolToSmiles(mol)))

    y = np.asarray([r["label"] == "active" for r in references], dtype=float)
    if not y.any() or y.all():
        raise ValueError("The ligand-only model needs active and negative tuning controls")
    ref = _features([Chem.MolFromSmiles(r["smiles"]) for r in references])
    center = ref[1].mean(axis=0)
    scale = ref[1].std(axis=0)
    scale[scale == 0.] = 1.
    gram = _kernel(ref, ref, center, scale)
    gram.flat[::len(gram) + 1] += .25
    # Kernel ridge regression with an unpenalized intercept.
    dual, unit = solve(gram, np.column_stack((y, np.ones(len(y)))), assume_a="pos").T
    intercept = float(dual.sum() / unit.sum())
    return dict(format=FORMAT, rdkit=rdBase.rdkitVersion, references=references,
                center=center.tolist(), scale=scale.tolist(), intercept=intercept,
                coefficients=(dual - intercept * unit).tolist())


def _batches(model, molecules):
    if model["format"] != FORMAT or model["rdkit"] != rdBase.rdkitVersion:
        raise ValueError("Incompatible ligand model or RDKit version")
    center, scale, coef = (np.asarray(model[k], dtype=float) for k in ("center", "scale", "coefficients"))
    offset = float(model["intercept"])
    refs = [Chem.MolFromSmiles(r["smiles"]) for r in model["references"]]
    if (not refs or None in refs or center.shape != (10,) or scale.shape != (10,) or np.any(scale <= 0.)
            or coef.shape != (len(refs),) or not np.isfinite(np.r_[center, scale, coef, offset]).all()):
        raise ValueError("Invalid ligand model parameters")
    reference = _features(refs)
    for batch in batched(molecules, BATCH):
        scores = _kernel(_features(batch), reference, center, scale) @ coef + offset
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite ligand-only score")
        yield batch, scores


def score_model(model, molecules):
    """Score a sequence of RDKit heavy-atom molecules in input order."""
    blocks = [scores for _, scores in _batches(model, molecules)]
    return np.concatenate(blocks) if blocks else np.empty(0)


def _library_molecules(path):
    """Stream prepared data_ records without retaining all library coordinates."""
    def parse(lines):
        block = gemmi.cif.read_string(b"".join(lines)).sole_block()
        mol, _ = ligand_model_from_block(block)
        mol.SetProp("_Name", block.name)
        return mol

    record = []
    multiline = False
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith(b";"):
                multiline = not multiline
            elif not multiline and line.lstrip()[:5].lower() == b"data_":
                if record:
                    yield parse(record)
                    record = []
            elif not record:
                if line.strip() and not line.lstrip().startswith(b"#"):
                    raise ValueError("Expected a prepared CCD data_ block")
                continue
            record.append(line)
    if not record:
        raise ValueError("Empty CCD library")
    yield parse(record)


def _write_table(output, columns, rows):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    stream = temporary.open("x", newline="")
    try:
        with stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(columns)
            writer.writerows(rows)
        # Publish a complete new file without overwriting a concurrent output.
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def _scored_library(model, library):
    index = 0
    for batch, scores in _batches(model, _library_molecules(Path(library))):
        for molecule, score in zip(batch, scores, strict=True):
            index += 1
            yield index, molecule, float(score)


def score_library(model, library, output):
    """Score a multi-block CCD library, preserving the campaign's 1-based indexes."""
    rows = ((i, m.GetProp("_Name"), m.GetNumHeavyAtoms(), score) for i, m, score in _scored_library(model, library))
    _write_table(output, ("index", "ligand", "heavy_atoms", "ligand_only_score"), rows)


def _shortlist_rows(model, library, count):
    # Store only the best twice-budget candidates. The library may be much
    # larger than the shortlist, and molecule coordinates need not be kept.
    pool = []
    for index, molecule, score in _scored_library(model, library):
        priority = score, -index
        if len(pool) == 2 * count and priority <= pool[0][:2]:
            continue
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
        name = molecule.GetProp("_Name")
        parent = Chem.MolToInchiKey(molecule).split("-")[0] if not scaffold else ""
        entry = (score, -index, name, molecule.GetNumHeavyAtoms(), scaffold, parent)
        if len(pool) < 2 * count:
            heapq.heappush(pool, entry)
        else:
            heapq.heapreplace(pool, entry)

    picked, duplicates, groups = [], [], set()
    for entry in sorted(pool, reverse=True):
        _, negative_index, _, _, scaffold, parent = entry
        group = bool(scaffold), scaffold or parent or negative_index
        if group in groups:
            duplicates.append(entry)
            continue
        groups.add(group)
        picked.append(entry)
        if len(picked) == count:
            break
    picked.extend(duplicates[:count - len(picked)])
    for rank, (score, negative_index, ligand, heavy, scaffold, _) in enumerate(picked, 1):
        yield rank, -negative_index, ligand, heavy, score, scaffold


def score_shortlist(model, library, output, count):
    """Prefer distinct scaffolds in the top twice-budget native chemistry scores."""
    if count <= 0:
        raise ValueError("The shortlist count must be positive")
    columns = ("rank", "index", "ligand", "heavy_atoms", "ligand_only_score", "murcko_scaffold")
    _write_table(output, columns, _shortlist_rows(model, library, count))


def _encoding(model):
    return json.dumps(model, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _controls_digest(controls):
    return sha256(_encoding([(k, r["split"], r["label"], r["sha256"])
                             for k, r in sorted(controls.items())])).hexdigest()


def qualify_model(model, controls, requirements):
    """Check an already fitted ligand-only model on the campaign test controls."""
    members = [(key, row) for key, row in sorted(controls.items()) if row["split"] == "test"]

    def molecules():
        for key, row in members:
            path = Path(row["path"])
            if digest(path) != row["sha256"]:
                raise ValueError(f"Changed test ligand for {key}")
            yield ligand_model(path)[0]

    scores = score_model(model, molecules())
    result = assay_metrics(members, scores)
    del result["control_scores"]
    checks = assay_checks(result, requirements)
    return dict(qualified=all(checks.values()), qualification=result, checks=checks)


def fit_bundle(bundle, output):
    """Fit, then test the fixed model separately from the docking qualification."""
    recipe, report = validate_recipe(Path(bundle).resolve())
    controls = report["controls"]
    if any(not r.get("sha256") for r in controls.values()):
        raise ValueError("Campaign report lacks control ligand hashes")
    model = fit_model(controls)
    requirements = {**DEFAULT_REQUIREMENTS, **recipe.get("requirements", {})}
    model.update(qualify_model(model, controls, requirements))
    model["recipe_sha256"] = report["recipe_sha256"]
    model["controls_sha256"] = _controls_digest(controls)
    model["model_sha256"] = sha256(_encoding(model)).hexdigest()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(_encoding(model) + b"\n")
    return model


def load_model(bundle, path):
    recipe, report = validate_recipe(Path(bundle).resolve())
    model = json.loads(Path(path).read_text())
    checksum = model.pop("model_sha256", None)
    if checksum != sha256(_encoding(model)).hexdigest():
        raise ValueError("Changed ligand-only model")
    if model["recipe_sha256"] != report["recipe_sha256"]:
        raise ValueError("Ligand-only model belongs to a different campaign recipe")
    if model["controls_sha256"] != _controls_digest(report["controls"]):
        raise ValueError("Campaign controls differ from the frozen model")
    requirements = {**DEFAULT_REQUIREMENTS, **recipe.get("requirements", {})}
    if not model["qualified"] or not all(assay_checks(model["qualification"], requirements).values()):
        raise ValueError("Ligand-only model failed held-out assay qualification")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Fit on tuning controls from a qualified campaign")
    screen = commands.add_parser("screen", help="Score a prepared CCD library with a ligand-only model")
    shortlist = commands.add_parser("shortlist", help="Select distinct scaffolds within the top twice-budget candidates")
    for command in (fit, screen, shortlist):
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True, help="New model JSON or ligand-only TSV file")
    for command in (screen, shortlist):
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--library", type=Path, required=True)
    shortlist.add_argument("--count", type=int, required=True, help="Maximum number of selected compounds")
    args = parser.parse_args()
    if args.command == "shortlist" and args.count <= 0:
        shortlist.error("--count must be positive")
    if args.command == "fit":
        model = fit_bundle(args.bundle, args.output)
        print("Qualified" if model["qualified"] else "Unqualified", "ligand-only model", model["qualification"])
    else:
        fitted = load_model(args.bundle, args.model)
        if args.command == "shortlist":
            score_shortlist(fitted, args.library, args.output, args.count)
        else:
            score_library(fitted, args.library, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
