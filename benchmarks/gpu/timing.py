from benchmarks.run import CASES, read_ccd, complex_inputs, place
from fixed_dock.inputs import heavy_graph
from fixed_dock.refine import physics
from fixed_dock.refine.rigid import _native
from fixed_dock.gpu.search import search, Torsions
from rdkit.Chem import rdMolAlign
import time
import torch

if __name__ == "__main__":
    torch.set_num_threads(6)
    print("case rotors starts device repetition total_s search_s energy rms1 rms9")
    for case in (CASES[0], CASES[1], CASES[2]):
        for starts in (16, 2048):
            for device in ("cuda", "cpu"):
                for rep in range(3):
                    start = time.perf_counter()
                    file = (
                        case.data_directory / "components" / (case.component + ".cif")
                    )
                    mol = heavy_graph(read_ccd(file)[0])
                    path, ref, center, _ = complex_inputs(case, mol)
                    xyz = mol.GetConformer().GetPositions()
                    names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
                    enc = physics.encode(
                        path,
                        file,
                        names,
                        (xyz - xyz.mean(0) + center)[None],
                        native=_native.library(),
                        chain=case.receptor_chain,
                    )
                    ready = time.perf_counter()
                    score, poses = search(
                        mol, enc, center, device=device, starts=starts
                    )
                    vals = score.cpu().numpy()
                    coords = poses.cpu().numpy()
                    sec = time.perf_counter() - start
                    rms = [
                        rdMolAlign.CalcRMS(place(mol, p.astype(float)), ref)
                        for p in coords
                    ]
                    print(
                        case.entry,
                        Torsions(mol, device="cpu").count,
                        starts,
                        device,
                        rep,
                        round(sec, 4),
                        round(sec - (ready - start), 4),
                        round(float(vals[0]), 3),
                        round(rms[0], 3),
                        round(min(rms), 3),
                        flush=True,
                    )
