"""Keep pre-adjustment scores tied to their original coordinates."""

from pathlib import Path

import gemmi
from rdkit import Chem

from benchmarks.run import ATOM_FIELDS, place


def write_models(file: Path, row, graph, stage, xyz, indices, energies, displacements):
    """Write heavy-atom mmCIF and SDF with a trace to native candidates."""
    doc = gemmi.cif.Document()
    block = doc.add_new_block("fixed_dock")
    block.set_pair("_fixed_dock_archive.heavy_only", "yes")
    block.set_pair("_fixed_dock_refinement.stage", stage)
    table = block.init_loop("_fixed_dock_origin.", ["rank", "candidate_index", "input_energy", "displacement_A"])
    ranks = list(zip(indices, energies, displacements, strict=True))
    for rank, (candidate, energy, displacement) in enumerate(ranks, 1):
        table.add_row([str(rank), str(candidate), f"{energy:.9g}", f"{displacement:.9g}"])

    sites = block.init_loop("_atom_site.", ["id", *ATOM_FIELDS, "auth_comp_id", "auth_atom_id",
                                             "B_iso_or_equiv"])
    component = f"candidate_{row['index']}"
    serial = 0
    with Chem.SDWriter(str(file.with_suffix(".sdf"))) as sdf:
        for rank, (points, (candidate, energy, displacement)) in enumerate(zip(xyz, ranks, strict=True), 1):
            mol = place(graph, points)
            mol.SetProp("_Name", " ".join(row["id"].splitlines()))
            mol.SetIntProp("fixed_dock_rank", rank)
            mol.SetIntProp("fixed_dock_candidate_index", int(candidate))
            mol.SetDoubleProp("fixed_dock_input_energy", float(energy))
            mol.SetDoubleProp("fixed_dock_displacement_A", float(displacement))
            mol.SetProp("fixed_dock_stage", stage)
            sdf.write(mol)
            for atom, pos in zip(graph.GetAtoms(), points, strict=True):
                serial += 1
                name = gemmi.cif.quote(atom.GetProp("ccd_name"))
                sites.add_row([str(serial), "HETATM", atom.GetSymbol().upper(), name, component, "A",
                               "1", ".", ".", *(f"{v:.12g}" for v in pos), "1", str(rank), "A",
                               "1", "?", component, name, "0"])
    doc.write_file(str(file))


def save(out, row, graph, pool, result):
    """Export the initial ranking and the selected candidates before and after adjustment."""
    basename = f"ligand-{row['index']}-poses.cif"
    initial, selected, adjusted = (out / folder / basename for folder in ("baseline", "before", "poses"))
    previous = pool["ranked_indices"][:len(result.indices)]
    write_models(initial, row, graph, "baseline", pool["poses_A"][previous].astype(float),
                 previous, pool["native_energy"][previous], [0.] * len(previous))
    write_models(selected, row, graph, "selected", result.input_xyz,
                 result.indices, result.input_energy, [0.] * len(result.indices))
    write_models(adjusted, row, graph, "adjusted", result.xyz,
                 result.indices, result.input_energy, result.diagnostics["displacement_A"])
    row.update(status="docked", input_native_score=f"{result.input_energy[0]:.9g}",
               poses=len(result.indices), pose_file=str(adjusted.relative_to(out)),
               input_pose_file=str(selected.relative_to(out)), baseline_pose_file=str(initial.relative_to(out)),
               fallback=result.diagnostics["fallback"] or "")
