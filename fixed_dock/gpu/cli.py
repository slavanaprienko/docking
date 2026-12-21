"""Optional PyTorch docking backend for the file-based CLI."""

from pathlib import Path

import numpy as np
from rdkit import Chem
import torch

from benchmarks.run import read_ccd
from fixed_dock.inputs import heavy_graph
from fixed_dock.refine import physics
from fixed_dock.refine.rigid import _native
from .conformers import conformers
from .dock import dock
from .ranking import Ranker
from .search import PocketGrid


def write_poses(path, mol, title, result, order):
    pose = Chem.Mol(mol)
    pose.SetProp("_Name", str(title))
    conf = pose.GetConformer()
    with Chem.SDWriter(str(path)) as writer:
        for rank, i in enumerate(order, 1):
            for j, point in enumerate(result.poses[i]):
                conf.SetAtomPosition(j, point.tolist())
            pose.SetIntProp("rank", rank)
            pose.SetDoubleProp("search_energy", float(result.energy[i]))
            pose.SetDoubleProp("pose_score", float(result.scores[i]))
            writer.write(pose)


class Backend:
    def __init__(self, args):
        if any(
            (
                args.native,
                args.grid_cache,
                args.score_weights,
                args.pose_ranker,
                args.preset,
                args.staged,
                args.relax_box,
                args.box_restart,
            )
        ):
            raise ValueError(
                "Native executable, caches, weights, presets, staged search and box restarts require --device cpu."
            )
        self.device = "cuda" if args.device == "cuda" else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Check the GPU and PyTorch installation."
            )
        self.metadata = dict(
            pose_ranker="Contest",
            torch_version=str(torch.__version__),
            repair=True,
            score_definition="First pose search energy before repair, lower is better",
        )
        if self.device == "cuda":
            self.metadata.update(
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda
            )

    def prepare(self, args, tagged):
        if len(set(args.size)) != 1:
            raise ValueError("PyTorch docking requires a cubic --size.")
        if args.ligand_protonation == "supplied" or (
            tagged and args.ligand_protonation == "auto"
        ):
            raise ValueError(
                "Use --device cpu for supplied states or explicitly choose --ligand-protonation infer."
            )
        self.lib = _native.library()
        self.protein = physics._protein_rows(
            args.receptor, native=self.lib, chain=args.chain
        )
        weights = Path(__file__).resolve().parents[2] / "benchmarks/weights/contest"
        self.ranker = Ranker(weights, device=self.device)
        self.cache = PocketGrid()

    def predict(self, args, path, center):
        mol = heavy_graph(read_ccd(path)[0])
        names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
        spec = physics._ligand_spec(path, names, native=self.lib)
        p, types, residues, info = self.protein
        ligand = spec.rows(mol.GetConformer().GetPositions()[None])
        encoded = physics.Encoded(
            p, ligand, types, spec.roles, residues, info, names, spec, self.lib
        )
        shapes = (
            conformers(mol, 16, seed=args.seed, threads=args.threads)
            if args.diverse_conformers
            else None
        )
        result = dock(
            mol,
            encoded,
            path,
            center,
            self.ranker,
            device=self.device,
            starts=args.starts,
            radius=args.size[0] / 2,
            seed=args.seed,
            keep=min(args.starts, max(24, args.modes)),
            repair=True,
            cache=self.cache,
            shapes=shapes,
        )
        order = result.order[: args.modes]
        if not len(order) or not all(
            np.isfinite(a[order]).all()
            for a in (result.poses, result.scores, result.energy)
        ):
            raise ValueError("No finite ranked result")
        return mol, result, order

    def run(self, args, prepared, center, out):
        if not args.scores_only and prepared:
            (out / "poses").mkdir()
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(args.threads)
            for index, (path, row) in enumerate(prepared, 1):
                try:
                    mol, result, order = self.predict(args, path, center)
                except (ValueError, KeyError) as exc:
                    row.update(status="no_pose", error=str(exc))
                    continue
                if not args.scores_only:
                    pose = Path("poses") / f"ligand-{index}-poses.sdf"
                    write_poses(out / pose, mol, row["id"], result, order)
                    row["pose_file"] = str(pose)
                row.update(
                    status="docked",
                    heavy_atoms=mol.GetNumAtoms(),
                    score=float(result.energy[order[0]]),
                    poses=len(order),
                )
        finally:
            torch.set_num_threads(previous)
