"""Plumbline's CPU inference path. Only the numerical box locates the pocket."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.pose_ranking.archive import predict
from benchmarks.run import place, read_ccd_block
from docking.inputs import heavy_graph, prepare_library, receptor_input
from docking.refine._prepared import prepared
from docking.refine.choice._site_inputs import Receptor
from docking.refine.fender import rigid_repair
from .basis import describe
from . import undertow

BINARY = Path(__file__).resolve().parents[2] / "build" / "docking-pose-archive"
SAMPLING = ("standard", "rings", "mixed")


def feature_groups(model):
    """Inputs to the shared contact calculation before per-score projections."""
    if model is None:
        return frozenset()
    if model.family == "coracle":
        # The native feature matrix uses the same column order as for Davit.
        # Coracle shares the surface kernels and discards all radial shells.
        return frozenset({"caravel", "nacre", "cove"})
    return frozenset(k.partition(".")[0] for k in model.weights).intersection(
        {"caravel", "fathom", "nacre", "cove", "littoral", "meniscus"}
    )


def combine_pools(ordinary, rings):
    """Count an exactly repeated pose once, in search order, before scoring."""
    names = tuple(ordinary["ccd_names"])
    if names != tuple(rings["ccd_names"]):
        raise ValueError("Inconsistent atom order between searches")
    x = np.concatenate([ordinary["poses_A"], rings["poses_A"]])
    e = np.concatenate([ordinary["native_energy"], rings["native_energy"]])
    if x.shape != (len(e), len(names), 3) or not len(e):
        raise ValueError("Invalid shape in multi-start search")
    ids = np.sort(np.unique(x.reshape(len(x), -1), return_index=True, axis=0)[1])
    return dict(ccd_names=names, native_energy=e[ids], poses_A=x[ids])


@dataclass
class Input:
    receptor: Path
    chain: str | None
    ligand: Path
    graph: Chem.Mol
    center: np.ndarray
    size: np.ndarray
    obstacles: object | None = None

    @property
    def names(self):
        return tuple(a.GetProp("ccd_name") for a in self.graph.GetAtoms())

    @classmethod
    def prepare(
        cls, receptor, ligand, center, size, work, chain=None, *, cofactors=False
    ):
        c, s = np.asarray(center, float), np.asarray(size, float)
        if (
            c.shape != (3,)
            or s.shape != (3,)
            or not np.isfinite((c, s)).all()
            or np.any(s <= 0)
        ):
            raise ValueError("Invalid numerical search box")
        receptor, label = receptor_input(Path(receptor), work, chain)
        args = SimpleNamespace(
            ligand=[Path(ligand)],
            smiles=[],
            regenerate_3d=False,
            ligand_protonation="auto",
        )
        rows, files, _ = prepare_library(args, work)
        if len(rows) != 1:
            raise ValueError("Supply one query ligand per call")
        if len(files) != 1:
            raise ValueError("Query preparation failed: " + rows[0]["error"])
        path, _ = files[0]
        graph = heavy_graph(
            read_ccd_block(gemmi.cif.read_file(str(path)).sole_block(), path.name)[0]
        )
        obstacles = None
        if cofactors:
            from .bollard import Obstacles

            obstacles = Obstacles.read(receptor, label, center=c)
        return cls(receptor, label, path, graph, c, s, obstacles)

    def search(
        self,
        *,
        budget="full",
        seed=17,
        binary=BINARY,
        sampling="standard",
        spacing=None,
        current=None,
        force=None,
    ):
        if sampling not in SAMPLING or not 0 <= seed < 1 << 64:
            raise ValueError("Invalid sampling scheme or seed")
        if current is not None and (
            current not in undertow.CURRENTS or sampling != "mixed" or force is None
        ):
            raise ValueError(
                "The third pass requires mixed sampling and contact forces"
            )
        if sampling != "rings":
            regular = self._search(
                self.ligand,
                budget,
                seed,
                binary,
                contacts=False,
                spacing=spacing if sampling == "standard" else None,
            )
            if sampling == "standard":
                return regular
        from docking.refine import kestrel

        # Keep the two streams fixed whether requested separately or together.
        second = (seed + 14) % (1 << 64)
        with TemporaryDirectory() as d:
            path = Path(d) / "shapes.cif"
            kestrel.append(self.ligand, path, seed=second)
            other = self._search(
                path, budget, second, binary, contacts=True, spacing=spacing
            )
            if current is not None:
                rule = undertow.CURRENTS[current]
                field = None
                if rule.strength:
                    field = Path(d) / "forces.dat"
                    undertow.write(field, force)
                third = self._search(
                    path,
                    budget,
                    (seed + rule.seed_offset) % (1 << 64),
                    binary,
                    contacts=True,
                    spacing=rule.spacing,
                    field=field,
                    strength=rule.strength,
                )
                return combine_pools(combine_pools(regular, other), third)
        return other if sampling == "rings" else combine_pools(regular, other)

    def _search(
        self, ligand, budget, seed, binary, contacts, spacing, field=None, strength=1.0
    ):
        pool = predict(
            binary,
            self.receptor,
            ligand,
            self.center,
            self.size,
            chain=self.chain or "",
            seed=seed,
            budget=budget,
            threads=1,
            timeout=240,
            pocket_triplets=contacts,
            fragment_beam=contacts,
            undertow=field,
            pair_strength=strength,
            spacing=spacing,
        )
        if tuple(pool["ccd_names"]) != self.names or not len(pool["baseline_indices"]):
            raise ValueError("Invalid search result or atom order")
        if any(k in pool for k in ("ranked_indices", "evidence", "preference")):
            raise ValueError("Unexpected learned search scores")
        return pool

    def features(self, pool, model=None):
        from . import cove, nacre

        groups = feature_groups(model)
        base = describe(
            self.receptor,
            self.ligand,
            pool,
            self.center,
            self.size,
            chain=self.chain,
            fathom="fathom" in groups,
            caravel="caravel" in groups,
        )
        solvent, direct = "nacre" in groups, "cove" in groups
        if solvent or direct or "littoral" in groups:
            from docking.refine import physics
            from docking.refine.rigid._native import library

            typed = physics.encode(
                self.receptor,
                self.ligand,
                self.names,
                pool["poses_A"],
                native=library(),
                chain=self.chain,
            )
            if solvent:
                base = nacre.attach(base, nacre.measure(typed))
            if direct:
                direct_terms = cove.measure(typed, paired="meniscus" in groups)
                base = cove.attach(base, direct_terms, solvent=solvent)
            if "littoral" in groups:
                from .basis import Terms
                from .littoral import measure

                extra = measure(typed)
                base = Terms(
                    base.names + extra.names,
                    np.column_stack([base.matrix, extra.matrix]),
                )
        return base

    def correct(self, xyz, ids, force, *, steps=1, flexible=False):
        from .halyard import advance
        from docking.refine import physics
        from docking.refine.rigid._native import library

        result = xyz.astype(np.float64, copy=True)
        atoms = physics.encode(
            self.receptor,
            self.ligand,
            self.names,
            result[ids],
            native=library(),
            chain=self.chain,
        )
        result[ids] = advance(
            self.graph, atoms, self.center, force, steps=steps, flexible=flexible
        )
        return result

    def write(self, path, xyz, ids, scores=None, *, guard=True, strain_guard=False):
        """Resolve severe contacts before writing. Preserve the score order."""
        if strain_guard and not guard:
            raise ValueError("Strain correction requires rigid clash protection")
        protein = (
            prepared(Receptor.from_cif, self.receptor, self.chain) if guard else None
        )
        if guard and self.obstacles is not None:
            protein = self.obstacles.merged(protein)
        blocks, corrected = [], []
        for rank, idx in enumerate(ids, 1):
            pose = place(self.graph, np.asarray(xyz[idx], dtype=np.float64))
            if guard:
                coords, changed = rigid_repair(pose, protein)
                if changed:
                    pose = place(self.graph, coords)
                if strain_guard:
                    from .shroud import protect

                    pose, repaired = protect(pose, self.graph, protein)
                    if repaired:
                        corrected.append(rank)
            fields = f">  <rank>\n{rank}\n\n"
            if scores is not None:
                fields += f">  <plumbline_score>\n{scores[idx]:.9g}\n\n"
            blocks.append(Chem.MolToMolBlock(pose) + fields + "$$$$\n")
        if not blocks:
            raise ValueError("Cannot write an empty pose list")
        Path(path).write_text("".join(blocks))
        return corrected


def diverse(xyz, scores, modes):
    """First mode always maximizes the score. Suppress duplicate alternatives."""
    if (
        not 1 <= modes <= 9
        or not len(xyz)
        or len(xyz) != len(scores)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid mode count or pose scores")
    chosen = []
    for i in np.argsort(-scores, kind="stable"):
        if chosen and np.min(np.square(xyz[chosen] - xyz[i]).sum(2).mean(1)) < 1.0:
            continue
        chosen.append(int(i))
        if len(chosen) == modes:
            break
    return chosen
