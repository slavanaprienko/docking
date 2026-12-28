"""Recount every completed training trial from its selections and pose distances.

This pass reads only training records. Output contains counts, comparison
intervals and provenance, with no input files, individual labels or case names.
"""

import argparse
import csv
from pathlib import Path
import statistics

from .diagnose import paired
from .kit import Training, digest, load, write
from .labels import summary
from .physical import summarize
from .sample import read_jobs
from .training import checked_table

FLINT = "flint_nores_0.03_vote_0"
CANOPY = "canopy_256_0.5"
TASKS = ("cross", "redock")


def require(ok, detail):
    if not ok:
        raise ValueError(f"Incomplete or inconsistent evidence for {detail}")


def roster(kit, directory, metadata):
    rows = read_jobs(directory)
    require(
        [r["id"] for r in rows] == kit.ids and digest(rows) == metadata["jobs_sha256"],
        directory,
    )
    return rows


def verify_fit(kit, folder):
    folds = []
    for n, (fit, check) in enumerate(kit.folds, 1):
        model = load(folder / f"fold{n}.json")
        require(
            model["fit_ids"] == digest(fit) and model["check_ids"] == digest(check),
            folder,
        )
        folds.append(digest(model))
    return folds


def pairs(kit, outputs):
    groups = {i: r["group"] for i, r in kit.data.rows.items()}
    results = {}
    for task in TASKS:
        ids = [i for i in kit.ids if kit.data.rows[i]["task"] == task]
        results[task] = {}
        for j, key in enumerate(outputs):
            for before in list(outputs)[:j]:
                results[task][f"{before} to {key}"] = paired(
                    ids, groups, outputs[before], outputs[key]
                )
    return results


class Audit:
    def __init__(self, kit, root, pool):
        self.kit = kit
        self.root = root
        self.pool = pool
        self.files = {}
        self.trials = {}
        self.picks = {}
        self.meta = load(root / pool / "manifest.json")
        require(self.meta["data"] == kit.provenance() and not self.meta["fitted"], pool)
        headers = roster(kit, root / pool, self.meta)
        self.files[pool] = digest(self.meta)
        features = root / (pool + "-x")
        labels = root / (pool + "-labels")
        measurement, _ = checked_table(features, kit, self.meta, headers)
        targets, records = checked_table(labels, kit, self.meta, headers)
        self.files[features.name] = digest(measurement)
        self.files[labels.name] = digest(targets)
        self.dist = {r["id"]: r["rmsd"] for r in records}
        require(all(len(self.dist[r["id"]]) == r["poses"] for r in headers), labels)
        self.bonds = {r["id"]: r["bonds"] for r in headers}
        seconds = [r["prepare_seconds"] + r["search_seconds"] for r in headers]
        self.sampling = dict(
            settings=self.meta["settings"],
            workers=self.meta["workers"],
            starts=sum(r["starts"] for r in headers),
            poses=sum(r["poses"] for r in headers),
            mean_prepare_search=statistics.mean(seconds),
            median_prepare_search=statistics.median(seconds),
            search_sources=self.meta["search_identity"],
            measurement_sources=measurement["machine"]["source"],
            coordinates=digest([r["sha256"] for r in headers]),
            measurements=digest([r["sha256"] for r in read_jobs(features)]),
            targets=targets["jobs_sha256"],
        )
        self.trials["search"] = {
            k: summary(kit, kit.ids, [min(y[:n]) for y in self.dist.values()])
            for k, n in (("top_1", 1), ("top_9", 9), ("top_50", 50), ("any", None))
        }
        require(self.trials["search"] == targets["metrics"], labels)

    def manifest(self, name):
        meta = load(self.root / name / "manifest.json")
        require(
            meta["pool"] == digest(self.meta) and meta["data"] == self.kit.provenance(),
            name,
        )
        self.files[name] = digest(meta)
        return meta

    def selections(self, name, stage):
        folder = self.root / name
        meta = self.manifest(name)
        require(
            meta["features"] == self.files[self.pool + "-x"]
            and meta["labels"] == self.files[self.pool + "-labels"],
            name,
        )
        if stage != "null":
            self.files[name + "_fold_models"] = verify_fit(self.kit, folder)
        if stage == "facet":
            require(digest(read_jobs(folder)) == meta["measurements"], name)
        selected = load(folder / "selection.json")
        require(digest(selected) == meta["selection"], name)
        metrics = {}
        for method, indices in selected.items():
            require(
                set(indices) == self.dist.keys()
                and all(
                    type(j) is int and 0 <= j < len(self.dist[i])
                    for i, j in indices.items()
                ),
                method,
            )
            metrics[method] = summary(
                self.kit, self.kit.ids, [y[indices[i]] for i, y in self.dist.items()]
            )
        if stage == "null":
            require(meta["metrics"] == metrics, name)
            self.sampling["uniform"] = meta["uniform"]
        else:
            require(
                digest(metrics) == meta["metrics"]
                and metrics == load(folder / "metrics.json"),
                name,
            )
        self.trials[stage] = metrics
        if stage == "linear":
            self.picks["flint"] = selected[FLINT]
            self.linear_sha = meta["selection"]
        if stage == "trees":
            self.picks["canopy"] = selected[CANOPY]

    def shifts(self, name):
        meta = self.manifest(name)
        values = load(self.root / name / "distances.json")
        require(
            meta["method"] == FLINT
            and meta["selection"] == self.linear_sha
            and digest(values) == meta["distances"]
            and set(values) == self.dist.keys()
            and digest(load(self.root / name / "weights.json")) == meta["weights"],
            name,
        )
        scores = {
            k: summary(self.kit, self.kit.ids, [values[i][k] for i in self.kit.ids])
            for k in values[self.kit.ids[0]]
        }
        require(
            scores == meta["metrics"]
            and scores["unchanged"] == self.trials["linear"][FLINT],
            name,
        )
        self.trials["eddy"] = scores

    def replay(self):
        name = self.pool + "-oof"
        meta = self.manifest(name)
        records = roster(self.kit, self.root / name, meta)
        fold = {i: j for j, (_, check) in enumerate(self.kit.folds, 1) for i in check}
        for r in records:
            i = r["id"]
            require(
                r["fold"] == fold[i]
                and r["selected"] == [self.picks[k][i] for k in ("flint", "canopy")],
                "deployed selections",
            )
        scores = {
            k: summary(self.kit, self.kit.ids, [r["rmsd"][k] for r in records])
            for k in records[0]["rmsd"]
        }
        require(
            scores == meta["metrics"]
            and scores["rill"] == self.trials["search"]["top_1"]
            and scores["flint"] == self.trials["eddy"]["0.02_once"]
            and scores["canopy_raw"] == self.trials["trees"][CANOPY],
            name,
        )
        self.trials["replay"] = scores
        self.geometry = {
            k: {r["id"]: r["rmsd"][k] <= 2 for r in records}
            for k in ("rill", "flint_raw", "canopy_raw", "flint", "canopy")
        }

    def physics(self, before, after):
        raw = load(self.root / before / "manifest.json")
        corrected = load(self.root / after / "manifest.json")
        require(
            raw["pool"] == digest(self.meta)
            and raw["selection"] == self.linear_sha
            and corrected["input"] == self.files[self.pool + "-oof"]
            and corrected["data"] == self.kit.provenance(),
            "scorer inputs",
        )
        unrefined = roster(self.kit, self.root / before, raw)
        final = load(self.root / after / "scores.json")
        require(
            digest(final) == corrected["scores"]
            and [r["id"] for r in final] == self.kit.ids,
            "scorer outputs",
        )
        for row in unrefined:
            i = row["id"]
            for m, j in (("rill", 0), (FLINT, self.picks["flint"][i])):
                e = row["evaluations"][m]
                require(e.get("index", j) == j, "scored pose")
        self.files[before], self.files[after] = digest(raw), digest(corrected)
        scores, valid = {}, {}
        for name, method, records, meta in (
            ("rill", "rill", unrefined, raw),
            ("flint_raw", FLINT, unrefined, raw),
            ("flint", "flint", final, corrected),
            ("canopy", "canopy", final, corrected),
        ):
            scores[name] = {k: summarize(self.kit, records, method, k) for k in TASKS}
            require(scores[name] == meta["metrics"][method], name)
            valid[name] = {r["id"]: r["evaluations"][method]["hit"] for r in records}
        return dict(scores=scores, differences=pairs(self.kit, valid))

    def save(self, dest):
        with (dest / (self.pool + ".csv")).open("x", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(
                [
                    "stage",
                    "method",
                    "task",
                    "cases",
                    "groups",
                    "hits_2A",
                    "group_2A",
                    "hits_1A",
                    "group_1A",
                ]
            )
            for stage, table in self.trials.items():
                for name, by_task in table.items():
                    for task in TASKS:
                        r = by_task[task]
                        writer.writerow(
                            [
                                stage,
                                name,
                                task,
                                r["n"],
                                r["groups"],
                                r["2"]["hits"],
                                r["2"]["group"],
                                r["1"]["hits"],
                                r["1"]["group"],
                            ]
                        )


def analyze(t, root, label, prefix):
    run = Audit(t, root, label)
    run.selections(prefix + "linear", "linear")
    run.selections(prefix + "canopy", "trees")
    run.shifts(prefix + "eddy")
    if label == "first":
        for name in ("null", "likelihood", "facet"):
            run.selections(name, name)
    run.replay()
    return run


def compare(kit, a, b):
    stable = [i for i in kit.ids if a.bonds[i] < 5]
    require(a.bonds == b.bonds, "query torsions")
    require(
        all(a.dist[i] == b.dist[i] for i in stable),
        "fixed search on low-torsion ligands",
    )
    groups = {i: r["group"] for i, r in kit.data.rows.items()}
    out = dict(unchanged_search=len(stable))
    for task in TASKS:
        ids = [i for i in kit.ids if kit.data.rows[i]["task"] == task]
        out[task] = {}
        for method in a.geometry:
            out[task][method] = paired(
                ids, groups, a.geometry[method], b.geometry[method]
            )
        out[task]["any"] = paired(
            ids, groups, *[{i: min(v.dist[i]) <= 2 for i in ids} for v in (a, b)]
        )
    return out


def main(kit, root, out, extra_physics=False):
    with Training(kit) as t:
        a = analyze(t, root, "first", "")
        b = analyze(t, root, "adapt", "a")
        record = {
            "protocol": t.provenance(),
            "effort": compare(t, a, b),
            "physical": {"first": a.physics("first-pb", "corrected")},
        }
        if extra_physics:
            record["physical"]["adapt"] = b.physics("adapt-pb", "acorrected")
        for run in (a, b):
            record[run.pool] = dict(
                sampling=run.sampling,
                evidence=run.files,
                geometry=pairs(t, run.geometry),
            )
        out.mkdir(parents=True, exist_ok=False)
        for run in (a, b):
            run.save(out)
        write(out / "audit.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("kit", "root", "out"):
        p.add_argument(x, type=Path)
    p.add_argument("--extra-physics", action="store_true")
    main(**vars(p.parse_args()))
