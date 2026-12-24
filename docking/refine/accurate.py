"""Trim's independently validated site and box accuracy workflow."""

from dataclasses import replace
from pathlib import Path

import gemmi
import numpy as np
from rdkit.Chem import rdMolDescriptors

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.templates import digest

from .conditioning import condition_query
from .profiles import DEFAULT, PROFILES

QUAY = "quay-2807.txt"
SPINNAKER = "ballast-spinnaker.pt"
BALLOT = ("ballast-secondary.pt", "ballast-expanded.pt")
RIGGING = "rigging.pt"
WEFT_MIN_ROTORS = PROFILES[DEFAULT].weft_min_rotors
WEFT_TIMEOUT = 60.
ENSEMBLE_THRESHOLD = .15


def check_models(model_dir, site, *, ensemble=True, portable=False):
    """Fail before search if a required model cannot be loaded."""
    from . import quay

    models = Path(model_dir)
    hashes = {}
    if site:
        # Load the LightGBM runtime before Torch, including on macOS.
        quay.load(str((models / QUAY).resolve()), compact=portable or not ensemble)
        hashes["quay"] = digest(models / QUAY)
    if not ensemble:
        return hashes
    if portable:
        from . import tiller
    else:
        import torch
        from . import ballast, rigging
        torch.set_num_threads(1)
    for name in (*((SPINNAKER,) if site else ()), *BALLOT, RIGGING):
        path = (models / name).resolve()
        if portable:
            tiller.load(str(path))
        else:
            (rigging if name == RIGGING else ballast).load(str(path))
        hashes[path.stem] = digest(path)
    return hashes


def search_site(path, search, prior, directory, *, minimum=WEFT_MIN_ROTORS):
    """Search the original or independently conditioned CCD, keeping the graph untouched."""
    graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(path)).sole_block())[0])
    rotors = int(rdMolDescriptors.CalcNumRotatableBonds(graph))
    eligible = minimum is not None and rotors >= minimum
    receipt = dict(rotors=rotors, weft_eligible=eligible, weft_conditioned=False)
    if eligible:
        # Each prepared record has a unique filename. Retain the actual search
        # input for replay, and use the original CCD for every ranking feature.
        directory.mkdir(parents=True, exist_ok=True)
        conditioned = directory / Path(path).name
        generation = condition_query("weft", path, conditioned, prior.points, prior.elements, WEFT_TIMEOUT)
        if generation is None:
            receipt["conditioning_fallback"] = dict(reason="timeout", timeout_seconds=WEFT_TIMEOUT, method="weft")
        else:
            receipt.update(weft_conditioned=True, weft_generation=dict(generation, conformers=len(generation["selected"])),
                           conditioned_ligand_sha256=digest(conditioned),
                           conditioned_ligand_file=f"prepared/conditioned/{conditioned.name}")
            path = conditioned
    return search(path), receipt


def ensemble_rankings(model_dir, receptor, ligand, names, ranked, elements, native, *, chain=None,
                      marker=None, marker_elements=None, portable=False):
    """Evaluate the three selector checkpoints using one interaction feature pass."""
    from .context import coordinate_contexts
    if portable:
        from .tiller import ballast_scores, rigging_scores
    else:
        from .ballast import scores as ballast_scores
        from .rigging import scores as rigging_scores

    atom, edges, box, geometry, context = coordinate_contexts(
        receptor, ligand, names, ranked.xyz, elements, ranked.input_energy,
        np.asarray(ranked.diagnostics["atom_adjustment"]), np.asarray(ranked.diagnostics["displacement_A"]),
        native=native, chain=chain, marker=marker, marker_elements=marker_elements)
    rankings = [ballast_scores(model_dir / name, atom, edges, context, site=marker is not None) for name in BALLOT]
    rankings.append(rigging_scores(model_dir / RIGGING, atom, edges, box, geometry))
    return rankings


def promote(ranked, chosen, modes):
    """Move the chosen candidate first while preserving every coordinate and its score."""
    shortlist = ranked.indices.tolist()
    remainder = np.arange(len(shortlist))
    indices = np.r_[chosen, remainder[remainder != chosen]][:modes]
    selected = ranked.indices[indices]
    order = ranked.diagnostics["order"]
    promoted_order = [int(selected[0]), *(value for value in order if value != selected[0])]
    info = dict(ranked.diagnostics, order=promoted_order, selected=selected.tolist(),
                ensemble=True, ensemble_original_rank=chosen + 1, ensemble_shortlist=shortlist,
                ensemble_threshold=ENSEMBLE_THRESHOLD)
    for key in ("atom_adjustment", "step_factor", "displacement_A"):
        info[key] = np.asarray(info[key])[indices].tolist()
    return replace(ranked, indices=selected, input_xyz=ranked.input_xyz[indices],
                   xyz=ranked.xyz[indices], input_energy=ranked.input_energy[indices], diagnostics=info)


def predict(receptor, ligand, graph, pool, model_dir, library_path, *, chain=None, modes=9, threads=1,
            prior=None, conditioned=False, ensemble=True, portable=False):
    """Select candidates before any Fender correction. The ensemble always sees nine modes."""
    from . import frontier, precision

    model_dir = Path(model_dir).resolve()
    names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
    elements = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
    site = prior is not None
    use_spinnaker = ensemble and site and not conditioned
    ranked = frontier.predict(receptor, ligand, pool, model_dir, library_path, chain=chain,
                              modes=9 if ensemble else modes, threads=threads, inlay=prior, elements=elements, wide_rank=not site,
                              quay_model=model_dir / QUAY if site else None, compact_quay=portable or not ensemble, portable=portable,
                              spinnaker_model=model_dir / SPINNAKER if use_spinnaker else None)
    if not ensemble:
        return ranked
    from .context import ensemble_choice

    chosen = 0
    if len(ranked.xyz) > 1:
        rankings = ensemble_rankings(model_dir, receptor, ligand, names, ranked, elements,
                                     precision.library(library_path), chain=chain,
                                     marker=prior.points if site else None,
                                     marker_elements=prior.elements if site else None, portable=portable)
        chosen = ensemble_choice(rankings, threshold=ENSEMBLE_THRESHOLD)
    return promote(ranked, chosen, modes)
