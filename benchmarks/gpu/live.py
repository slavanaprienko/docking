"""Score new ideal-start redocks. Report geometry only, in the input frame."""

from argparse import ArgumentParser
from time import perf_counter
import numpy as np
import torch
from rdkit.Chem import rdMolAlign
from benchmarks.run import CASES, HOLDOUT_CASES, read_ccd, place, complex_inputs
from fixed_dock.inputs import heavy_graph
from fixed_dock.refine import physics
from fixed_dock.refine.rigid import _native
from fixed_dock.gpu.dock import dock
from fixed_dock.gpu.conformers import conformers
from fixed_dock.gpu.ranking import Ranker


def run(
    case,
    ranker,
    device,
    starts,
    count=0,
    broad=False,
    repair=False,
    workers=1,
    cuda_graph=False,
    coverage=False,
    shell_weights=None,
):
    t = perf_counter()
    ccd = case.data_directory / "components" / (case.component + ".cif")
    mol = heavy_graph(read_ccd(ccd)[0])
    path, ref, center, _ = complex_inputs(case, mol)
    xyz = mol.GetConformer().GetPositions()
    names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
    enc = physics.encode(
        path,
        ccd,
        names,
        (xyz - xyz.mean(0) + center)[None],
        native=_native.library(),
        chain=case.receptor_chain,
    )
    result = dock(
        mol,
        enc,
        ccd,
        center,
        ranker,
        device=device,
        starts=starts,
        broad=broad,
        coverage=coverage,
        shell_weights=shell_weights,
        repair=repair,
        workers=workers,
        cuda_graph=cuda_graph,
        shapes=conformers(mol, count, threads=4),
    )
    elapsed = perf_counter() - t
    rms = np.array([rdMolAlign.CalcRMS(place(mol, p), ref) for p in result.poses])
    ranked = rms[result.order]
    print(
        case.entry,
        len(rms),
        round(elapsed, 3),
        *(
            round(v, 3)
            for v in (rms[0], ranked[0], min(rms[:9]), min(ranked[:9]), min(rms))
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--starts", type=int, default=2048)
    parser.add_argument("--conformers", type=int, default=0)
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--shell-weights", help="Optional contact table for search")
    parser.add_argument("--broad", action="store_true")
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cuda-graph", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    ranker = Ranker(args.checkpoints, device=args.device)
    weights = np.load(args.shell_weights) if args.shell_weights else None
    print("entry count seconds initial1 contest1 initial9 contest9 best")
    for case in CASES + HOLDOUT_CASES:
        run(
            case,
            ranker,
            args.device,
            args.starts,
            args.conformers,
            args.broad,
            args.repair,
            args.workers,
            args.cuda_graph,
            args.coverage,
            weights,
        )
