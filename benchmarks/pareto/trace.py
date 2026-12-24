"""Collect timing and shadow selections in a single-threaded measurement worker."""
from functools import wraps
from time import perf_counter


class Trace:
    def __init__(self):
        from docking.refine import __main__ as cpu
        from docking.refine import accurate, ballast, fender, frontier, rigging, spinnaker
        from docking.refine import precision

        self.reset()
        # Wrap these exact call sites only in the private worker process. The selected
        # pose goes through the unmodified public command. Alternatives run afterwards.
        for module, function, label in (
            (cpu, "predict", "search"), (accurate, "condition_query", "conditioning"),
            (frontier, "predict", "shortlist"), (spinnaker, "choose", "spinnaker"),
            (precision, "_shift", "shift"), (accurate, "ensemble_rankings", "ensemble"),
            (rigging, "coordinate_contexts", "contexts"), (ballast, "scores", "ballast"),
            (rigging, "scores", "rigging"), (fender, "refine_result", "repair"),
            (cpu, "save", "export"),
        ):
            setattr(module, function, self.wrap(getattr(module, function), label))

    def reset(self):
        self.timings = {}
        self.shortlist = self.rankings = self.repair = None

    def wrap(self, fn, label):
        @wraps(fn)
        def timed(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            self.timings[label] = self.timings.get(label, 0.) + perf_counter() - start
            if label == "shortlist":
                self.shortlist = result
            elif label == "ensemble":
                self.rankings = result
            elif label == "repair":
                self.repair = args
            return result
        return timed

    def shadows(self, out):
        """Ablate votes while keeping the actual shortlist, coordinates and repairs."""
        from rdkit import Chem
        from benchmarks.run import place
        from docking.refine import accurate, ballast, fender

        ranked = self.shortlist
        _, graph, selected, chain = self.repair
        votes = self.rankings
        choices = {"prefix": 0}
        for name, indices in (("secondary", [0]), ("expanded", [1]), ("rigging", [2]),
                              ("ballast", [0, 1]), ("all", [0, 1, 2])):
            choices[name] = (ballast.ensemble_choice([votes[i] for i in indices],
                                                    threshold=accurate.ENSEMBLE_THRESHOLD)
                             if votes is not None else 0)
        if ranked.indices[choices["all"]] != selected.indices[0]:
            raise ValueError("Ablation replay differs from the measured selection")
        # The command has finished and its temporary receptor is gone.
        receptor = out / "prepared/receptor.cif"
        final = {}
        for i in sorted(set(choices.values())):
            one = accurate.promote(ranked, i, 1)
            result = fender.refine_result(receptor, graph, one, chain)
            final[i] = Chem.MolToMolBlock(place(graph, result.xyz[0]))
        resolved = {name: final[i] for name, i in choices.items()}
        resolved["shift"] = Chem.MolToMolBlock(place(graph, selected.xyz[0]))
        return resolved, choices
