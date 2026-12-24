"""Passage. Select a box-only pose and apply optional local corrections.

One run may compare several decision rules on the exact same shortlist.
Every input comes from the protein, the query, the supplied box, or their
joint search. Overall pose support uses symmetry and preserves the receptor
coordinate frame.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import box, breakwater, crosswind, shearwater


@dataclass(frozen=True)
class Rule:
    # 0 scores the rigid adjustment. 1 scores the learned motion, with
    # intermediate values combining the two assessments.
    corrected_vote: float = 0.0
    posterior: bool = True
    move: bool = True
    support: float = 0.0

    def __post_init__(self):
        if not (0 <= self.corrected_vote <= 1 and 0 <= self.support <= 2):
            raise ValueError("Invalid vote or support strength")
        if not self.move and (self.corrected_vote or self.support):
            raise ValueError("Request a pose correction to use motion settings")


@dataclass
class Passage:
    model_dir: object
    receptor: object
    ligand: object
    graph: object
    chain: str | None
    center: object
    native: object
    archive: object
    ranked: object
    models: box.Confidence
    coefficients: tuple
    helm: tuple = ()
    contact: tuple = ()
    source: np.ndarray | None = None

    def __post_init__(self):
        n = 2 + len(self.models.forests) + len(self.models.graphs) + len(self.contact)
        if (
            len(self.coefficients) != n
            or not np.isfinite(self.coefficients).all()
            or min(self.coefficients[:-1]) < 0
            or sum(self.coefficients[:-1]) <= 0
        ):
            raise ValueError("Use frozen calibration weights in voting order")

    @cached_property
    def names(self):
        return tuple(a.GetProp("ccd_name") for a in self.graph.GetAtoms())

    @cached_property
    def forest(self):
        return tuple(t.predict(self.archive.matrix[self.ranked.indices]) for t in self.models.forests)

    @cached_property
    def learned(self):
        values = box.graph_votes(
            self.models,
            self.receptor,
            self.ligand,
            self.names,
            self.archive,
            self.ranked,
            self.native,
            self.chain,
        )
        if self.contact:
            patch = breakwater.interface(
                self.receptor, self.ligand, self.names, self.ranked.input_xyz, self.center, self.chain
            )
            values.extend(
                breakwater.predict(
                    breakwater.load(path, digest),
                    patch.static,
                    patch.values,
                    self.archive.matrix[self.ranked.indices],
                )
                for path, digest in self.contact
            )
        return tuple(values)

    @cached_property
    def local(self):
        if not self.helm:
            raise ValueError("Learned motion requires Helm")
        return shearwater.prepare(
            self.native,
            self.receptor,
            self.ligand,
            self.graph,
            self.ranked.input_xyz,
            self.model_dir,
            self.chain,
            self.center,
            self.helm,
        )

    @cached_property
    def corrected(self):
        return shearwater.correct(
            self.native,
            self.local,
            self.ranked,
            np.zeros(len(self.ranked.xyz)),
            support=0.0,
            learned=1.0,
            stiffness=5.0,
        )

    def vote(self, ranked):
        if not self.coefficients[0]:
            return np.zeros(len(ranked.xyz))
        elements = np.array([a.GetAtomicNum() for a in self.graph.GetAtoms()])
        return box.neural_votes(
            self.model_dir, self.receptor, self.ligand, self.names, ranked, elements, self.native, self.chain
        )[0]

    @cached_property
    def before(self):
        return self.vote(self.ranked)

    @cached_property
    def after(self):
        return self.vote(self.corrected)

    def select(self, rule, modes, method="passage"):
        alpha = rule.corrected_vote
        if alpha == 0:
            prior = self.before
        elif alpha == 1:
            prior = self.after
        else:
            prior = (1 - alpha) * box.standard(self.before) + alpha * box.standard(self.after)
        score = box.lanyard(prior, self.forest, self.learned, self.coefficients)
        coords = self.ranked
        if rule.move:
            if rule.support:
                quality = score / sum(self.coefficients[:-1])
                coords = shearwater.correct(
                    self.native,
                    self.local,
                    self.ranked,
                    quality,
                    learned=1.0,
                    support=rule.support,
                    stiffness=5.0,
                )
            else:
                coords = self.corrected
        if rule.posterior:
            score = crosswind.agreement(
                crosswind.distances(coords.xyz, self.graph), score, source=self.source
            )
        result = box.choose(coords, int(score.argmax()), modes, method=method)
        result.diagnostics.update(
            box_scores=score.tolist(),
            agreement=rule.posterior,
            vote_after_motion=alpha,
            contact_vote=bool(self.contact),
            ensemble=bool(self.coefficients[0]),
            learned_movement=rule.move,
        )
        return result


# The numerical archives contain only model parameters and schema identifiers.
# Voting order is Tiller, Sounder, Gannet, and the initial rank term. The latter
# compensates for agreement between the rankers and the initial search order.
SOUNDER = "82afcd654fba265642f01d64afde6679532dd0c7898185a87c38b6c9a40f6976"
GANNET = "bcb5f51e2972dabbc24a57903e5ced6e012681f042eb568aee6386740e075d9d"
HELM = "7a34a01567bfda47138c6daaae41f2f9992b9da506d097525cd6a3cabc1e6552"
VOTE = (0.6760426173914194, 0.15361893422889683, 0.5093726884205324, -0.3028802895548275)
SCOUT = (0.0, 0.5, 0.5, 0.0)


@dataclass(frozen=True)
class Selector:
    models: box.Confidence
    coefficients: tuple
    rule: Rule
    motion: tuple
    hashes: dict

    @property
    def ensemble(self):
        return bool(self.coefficients[0])

    def predict(
        self,
        receptor,
        ligand,
        graph,
        pool,
        model_dir,
        library_path,
        center,
        size,
        *,
        chain=None,
        modes=9,
        threads=1,
    ):
        """Use only a numerical pocket definition, even when it came from an SDF."""
        from . import accurate, precision, sounder

        _, _, _, _, names, base, ranked = precision.validate(pool)
        if pool.get("site_extra") or pool.get("shape_extra"):
            raise ValueError("The box-only ranker requires a search without reference guidance")
        if tuple(names) != tuple(a.GetProp("ccd_name") for a in graph.GetAtoms()):
            raise ValueError("Archive and query heavy atoms are out of order")
        if min(len(base), len(ranked)) < 24:
            result = accurate.predict(
                receptor,
                ligand,
                graph,
                pool,
                model_dir,
                library_path,
                chain=chain,
                modes=modes,
                threads=threads,
                ensemble=self.ensemble,
                portable=True,
            )
            result.diagnostics["box_selector"] = "short-archive"
            return result
        native = precision.library(library_path)
        archive = sounder.describe(
            receptor,
            ligand,
            pool,
            np.array([a.GetAtomicNum() for a in graph.GetAtoms()]),
            center,
            size,
            model_dir,
            native,
            chain=chain,
            threads=threads,
        )
        adjusted = box.adjust(
            receptor, ligand, pool, archive, archive.ordinary, model_dir, library_path, chain
        )
        decision = Passage(
            model_dir,
            receptor,
            ligand,
            graph,
            chain,
            center,
            native,
            archive,
            adjusted,
            self.models,
            self.coefficients,
            self.motion,
        )
        return decision.select(self.rule, modes)


def load(model_dir, *, ensemble):
    """Validate the pinned numerical weights before submitting any queries."""
    from pathlib import Path
    from . import helm, sounder_tree

    root = Path(model_dir)
    forest = sounder_tree.load(str(root / "sounder.npz"), SOUNDER)
    network = box.network(str(root / "gannet.npz"), GANNET)
    models = box.Confidence((forest,), (network,))
    hashes = {"sounder": SOUNDER, "gannet": GANNET}
    if not ensemble:
        return Selector(models, SCOUT, Rule(move=False), (), hashes)
    movement = (str(root / "helm.npz"), HELM)
    helm.load(*movement)
    hashes["helm"] = HELM
    # Score the same geometry that the agreement calculation will compare.
    return Selector(models, VOTE, Rule(corrected_vote=1.0), (movement,), hashes)
