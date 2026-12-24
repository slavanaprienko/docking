"""Normalize published and extension outcomes to a frozen case roster."""

from __future__ import annotations

import csv
from copy import copy
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path(__file__).resolve().parent.relative_to(ROOT) / "registry.json"
FLAGS = (
    "mol_pred_loaded", "mol_true_loaded", "mol_cond_loaded", "sanitization",
    "molecular_formula", "molecular_bonds", "tetrahedral_chirality",
    "double_bond_stereochemistry", "bond_lengths", "bond_angles",
    "internal_steric_clash", "aromatic_ring_flatness", "double_bond_flatness",
    "internal_energy", "minimum_distance_to_protein",
    "minimum_distance_to_organic_cofactors", "minimum_distance_to_inorganic_cofactors",
    "volume_overlap_with_protein", "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors",
)


@dataclass(frozen=True)
class Case:
    id: str
    group: str | None
    site: str


@dataclass(frozen=True)
class Outcome:
    near: bool
    valid: bool
    failure: str | None
    seconds: float | None
    hardware: str | None
    timing: str | None
    source: str


@dataclass
class Cohort:
    spec: dict
    cases: dict[str, Case]
    available: bool

    @property
    def id(self):
        return self.spec["id"]

    @property
    def grouped(self):
        return bool(self.cases) and all(case.group is not None for case in self.cases.values())


@dataclass(frozen=True)
class Summary:
    engine: str
    backend: str
    cases: int
    near: int
    valid: int
    preparation: int
    docking: int
    evaluation: int
    missing: int
    macro: float | None
    unavailable: int = 0

    @property
    def complete(self):
        return self.missing == 0


def read_rows(root, relative_path):
    with (root / relative_path).open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        if not rows.fieldnames or len(set(rows.fieldnames)) != len(rows.fieldnames):
            raise ValueError(f"Invalid CSV header in {relative_path}")
        for line, row in enumerate(rows, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row {relative_path}:{line}")
            yield row


def selected(root, spec):
    for row in read_rows(root, spec["path"]):
        if all(row[key] == value for key, value in spec.get("filter", {}).items()):
            yield row


def read_roster_cases(root, roster, cohort_id):
    lookup = {}
    if "group_lookup" in roster:
        group_spec = roster["group_lookup"]
        for row in selected(root, group_spec):
            case = row[group_spec["case_column"]]
            if case in lookup:
                raise ValueError(f"Duplicate group lookup {cohort_id}:{case}")
            lookup[case] = row[group_spec["group_column"]]
    cases = {}
    for row in selected(root, roster):
        if "case_columns" in roster:
            case = "_".join(row[column] for column in roster["case_columns"])
        else:
            case = row[roster["case_column"]]
        if not case or case in cases:
            raise ValueError(f"Duplicate or empty roster case {cohort_id}:{case}")
        if "group_column" in roster:
            group = row[roster["group_column"]]
        elif "group_case_prefix" in roster:
            group = case.split(roster["group_case_prefix"], 1)[0]
        else:
            group = lookup.get(case)
        site = row[roster["site_column"]] if "site_column" in roster else roster["site"]
        site = roster.get("site_values", {}).get(site, site)
        cases[case] = Case(case, group or None, site)
    return cases


def load_cohort(root, spec, baselines=None):
    roster = spec["roster"]
    external = roster.get("storage") == "baselines"
    if external:
        fallback = read_roster_cases(root, spec["fallback_roster"], spec["id"])
        if baselines is None:
            cases = fallback
        else:
            cases = read_roster_cases(baselines, roster, spec["id"])
            if cases.keys() != fallback.keys():
                raise ValueError(f"External frozen case identities differ from engine receipts: {spec['id']}")
            for case in fallback.values():
                other = cases[case.id]
                if case.site != other.site or case.group is not None and case.group != other.group:
                    raise ValueError(f"External frozen metadata differs from engine receipts: {spec['id']}:{case.id}")
    else:
        if not (root / roster["path"]).exists() and spec.get("optional"):
            return Cohort(spec, {}, False)
        cases = read_roster_cases(root, roster, spec["id"])
    if not cases and roster.get("allow_empty"):
        return Cohort(spec, {}, False)
    if not cases:
        raise ValueError(f"Empty roster {spec['id']}")
    if "expected_cases" in spec and len(cases) != spec["expected_cases"]:
        raise ValueError(f"Frozen roster changed for {spec['id']}: {len(cases)} cases")
    if "expected_groups" in spec:
        groups = {case.group for case in cases.values()}
        # Engine-only receipts retain case/site identities and some group keys.
        # The external roster supplies any remaining group assignments.
        if not (external and baselines is None and None in groups):
            if None in groups or len(groups) != spec["expected_groups"]:
                raise ValueError(f"Frozen group roster changed for {spec['id']}")
    return Cohort(spec, cases, True)


def number(value):
    if value in (None, ""):
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Expected a finite nonnegative number, got {value!r}")
    return result


def bit(value):
    if value not in ("0", "1"):
        raise ValueError(f"Expected binary flag, got {value!r}")
    return value == "1"


def physical_checks(row):
    """Blank flags (e.g. a geometric miss) cannot count toward a joint hit."""
    flags = [row[flag] for flag in FLAGS]
    checked = [bit(value) if value else False for value in flags]
    return all(checked)


def normalize(row, source, cohort):
    format_name = source["format"]
    rmsd = number(row.get("rmsd_angstrom"))
    seconds = number(row.get("seconds"))
    near = rmsd is not None and (rmsd < 2 if cohort.spec["geometry_cutoff"] == "lt" else rmsd <= 2)
    failure = None
    if format_name in {"cpu", "v014", "aligndock"} and row["status"] != "0":
        failure = "preparation" if row.get("evaluation_error") == "preparation_failure" else "docking"
    elif format_name == "cpu" and row.get("evaluation_error"):
        failure = "evaluation"
    elif format_name == "v014" and row["evaluation_status"] != "ok":
        failure = "evaluation"
    elif format_name == "flags" and row.get("failure"):
        if row["failure"] not in {"preparation", "docking", "evaluation"}:
            raise ValueError(f"Unknown failure type {row['failure']}")
        failure = row["failure"]
    elif rmsd is None:
        failure = "evaluation"

    if format_name == "v014":
        valid = bit(row["valid_top1"])
        if near != bit(row["within_2_angstrom"]) or valid and not near:
            raise ValueError("Inconsistent v0.14 geometric/joint success flags")
    elif format_name == "aligndock":
        physical = number(row.get("physical_rmsd_angstrom"))
        valid = rmsd is not None and rmsd <= 2 and physical is not None and physical <= 2 and physical_checks(row)
    elif format_name in {"cpu", "flags"}:
        checks = physical_checks(row)
        valid = near and checks
        if format_name == "cpu":
            if near != bit(row["within_2A"]) or valid != bit(row["valid_top1"]):
                raise ValueError("Inconsistent geometric/joint success flags")
    else:
        raise ValueError(f"Unknown outcome format {format_name}")
    if failure:
        if valid or near:
            raise ValueError("Failed outcome marked as successful")
        valid = near = False
    hardware = source.get("hardware")
    if "hardware_column" in source:
        hardware = row.get(source["hardware_column"]) or None
    return Outcome(near, valid, failure, seconds, hardware, source.get("timing"), source["id"])


class Leaderboard:
    def __init__(self, root=ROOT, registry=REGISTRY, baselines=None):
        self.root = Path(root).resolve()
        registry_path = self.root / registry
        if registry == REGISTRY and not registry_path.is_file():
            raise ValueError("Engine leaderboard root must contain the engine registry")
        self.registry = json.loads(registry_path.read_text())
        if self.registry["version"] != 1:
            raise ValueError("Unsupported registry version")
        if registry == REGISTRY and self.registry.get("repository_kind") != "engine":
            raise ValueError("Engine leaderboard root must contain the engine registry")
        self.data_root = registry_path.parent.parent if self.registry.get("paths_relative_to") == "benchmark_directory" else self.root
        self.baselines = Path(baselines).resolve() if baselines is not None else None
        self.baseline_data_root = None
        self.baseline_rows = 0
        if self.baselines is not None:
            self.validate_baselines()
        elif "baseline_repository" in self.registry:
            external = set(self.registry["baseline_repository"]["cpu_engines"])
            expanded = self.registry["expanded_cpu"]
            expanded["engines"] = [engine for engine in expanded["engines"] if engine not in external]
        self.cohorts = {}
        for spec in self.registry["cohorts"]:
            cohort = load_cohort(self.data_root, spec, self.baseline_data_root)
            if cohort.id in self.cohorts:
                raise ValueError(f"Duplicate cohort {cohort.id}")
            self.cohorts[cohort.id] = cohort
        for cohort in self.cohorts.values():
            for other_id in cohort.spec.get("disjoint_from", []):
                overlap = cohort.cases.keys() & self.cohorts[other_id].cases.keys()
                if overlap:
                    raise ValueError(f"Extension roster {cohort.id} overlaps {other_id}: {sorted(overlap)[:5]}")
        self.outcomes = defaultdict(dict)
        for source in self.registry["sources"]:
            self.load_source(source)
        if self.baselines is not None and self.baseline_rows != self.registry["baseline_repository"]["expected_rows"]:
            raise ValueError(f"External outcome row inventory changed: {self.baseline_rows}")
        for pool in self.registry.get("pools", []):
            self.validate_pool(pool)
        if "expanded_cpu" in self.registry:
            self.validate_expansion(self.registry["expanded_cpu"])

    def validate_baselines(self):
        config = self.registry.get("baseline_repository")
        if not config:
            raise ValueError("The engine registry does not declare an external baseline repository")
        if self.baselines == self.root:
            raise ValueError("--baselines must point to the independent repository, not the engine checkout")
        data = self.baselines / config["data_directory"]
        path = data / config["registry"]
        if data.resolve() == self.data_root.resolve() or not path.is_file():
            raise ValueError("--baselines does not point to the independent benchmark repository")
        metadata = json.loads(path.read_text())
        expansion = metadata.get("expanded_cpu", {})
        if (metadata.get("version") != 1 or "research" in metadata or "current_cpu_release" in metadata
                or set(expansion.get("engines", [])) != set(config["cpu_engines"])
                or set(metadata.get("engine_backends", {})) != set(config["gpu_engines"])):
            raise ValueError("Unexpected independent benchmark registry or engine inventory")
        for key in ("expected_original_cases", "expected_added_cases"):
            if expansion.get(key) != self.registry["expanded_cpu"][key]:
                raise ValueError("External baseline roster denominator differs")
        expected = {c["id"]: c for c in self.registry["cohorts"] if c["roster"].get("storage") == "baselines"}
        actual = {c["id"]: c for c in metadata.get("cohorts", [])}
        if expected.keys() != actual.keys():
            raise ValueError("External baseline cohort inventory differs")
        for cohort_id, spec in expected.items():
            for field in ("expected_cases", "expected_groups", "metric", "protocol"):
                if actual[cohort_id].get(field) != spec.get(field):
                    raise ValueError(f"External baseline cohort definition differs: {cohort_id}:{field}")
        self.baseline_data_root = data

    def source_root(self, source):
        return self.baseline_data_root if source.get("storage") == "baselines" else self.data_root

    def load_source(self, source):
        path = source["path"]
        root = self.source_root(source)
        if root is None:
            return
        if not (root / path).exists() and source.get("optional"):
            return
        expected = {}
        for cohort_id, engines in source.get("expected", {}).items():
            if not self.cohorts[cohort_id].available:
                continue
            for engine in engines:
                backend = source.get("backend", self.registry.get("engine_backends", {}).get(engine, "CPU"))
                key = (cohort_id, backend, engine)
                self.outcomes[key]
                expected[key] = set()
        for row in read_rows(root, path):
            cohort_id = source.get("cohort")
            if "cohort_column" in source:
                raw = row[source["cohort_column"]]
                if "cohort_map" in source and raw not in source["cohort_map"]:
                    raise ValueError(f"Unregistered panel {raw!r} in {path}")
                cohort_id = source.get("cohort_map", {}).get(raw, raw)
            cohort = self.cohorts[cohort_id]
            engine = source.get("engine")
            if "engine_column" in source:
                raw = row[source["engine_column"]]
                engine = source.get("engine_map", {}).get(raw, raw)
            backend = source.get("backend")
            if "backend_column" in source:
                backend = row[source["backend_column"]]
            if not engine or backend not in {"CPU", "GPU"}:
                raise ValueError(f"Invalid engine/backend in {path}")
            entry = (cohort_id, backend, engine)
            if "expected" in source and entry not in expected:
                raise ValueError(f"Unregistered engine or backend in {source['id']}: {engine}")
            case = row["case"]
            if case not in cohort.cases:
                raise ValueError(f"Outcome not in frozen roster {cohort_id}:{case} ({path})")
            record = cohort.cases[case]
            for column in ("group", "template_group", "pocket"):
                if row.get(column) and record.group is not None and row[column] != record.group:
                    raise ValueError(f"Outcome group differs from roster {cohort_id}:{case}")
            if row.get("site") and row["site"] != record.site:
                raise ValueError(f"Outcome site differs from roster {cohort_id}:{case}")
            if cohort_id == "astex" and "occupied" in row:
                if bit(row["occupied"]) != (record.site == "occupied"):
                    raise ValueError(f"Outcome occupancy differs from roster {cohort_id}:{case}")
            outcomes = self.outcomes[entry]
            if case in outcomes:
                raise ValueError(f"Duplicate outcome {cohort_id}:{engine}:{case} ({path})")
            try:
                outcomes[case] = normalize(row, source, cohort)
            except (ValueError, KeyError) as error:
                raise ValueError(f"Invalid outcome {cohort_id}:{engine}:{case} ({path}): {error}") from error
            if source.get("storage") == "baselines":
                expected[entry].add(case)
                self.baseline_rows += 1
        if source.get("storage") == "baselines":
            for (cohort_id, _, engine), cases in expected.items():
                if cases != self.cohorts[cohort_id].cases.keys():
                    raise ValueError(f"Incomplete external baseline receipts: {cohort_id}:{engine}")

    def summary(self, cohort_id, backend, engine, site=None):
        cohort = self.cohorts[cohort_id]
        outcomes = self.outcomes.get((cohort_id, backend, engine), {})
        cases = [case for case in cohort.cases.values() if site is None or case.site == site]
        observed = [outcomes[case.id] for case in cases if case.id in outcomes]
        hits = sum(outcome.valid for outcome in observed)
        macro = None
        if cases and all(case.group is not None for case in cases):
            groups = defaultdict(list)
            for case in cases:
                groups[case.group].append(int(case.id in outcomes and outcomes[case.id].valid))
            macro = sum(sum(values) / len(values) for values in groups.values()) / len(groups)
        return Summary(engine, backend, len(cases), sum(outcome.near for outcome in observed), hits,
                       sum(outcome.failure == "preparation" for outcome in observed),
                       sum(outcome.failure == "docking" for outcome in observed),
                       sum(outcome.failure == "evaluation" for outcome in observed), len(cases) - len(observed), macro,
                       sum(outcome.failure == "unavailable" for outcome in observed))

    def summaries(self, cohort_id, backend, site=None):
        rows = [self.summary(c, b, e, site) for c, b, e in self.outcomes if (c, b) == (cohort_id, backend)]
        return sorted(rows, key=lambda row: (-row.valid, row.engine.casefold()))

    def validate_pool(self, pool):
        ids = pool["cohorts"]
        if len(ids) != len(set(ids)) or not ids:
            raise ValueError("Pool must contain distinct cohorts")
        for cohort_id in ids:
            cohort = self.cohorts[cohort_id]
            if any(cohort.spec[key] != pool[key] for key in ("protocol", "metric")):
                raise ValueError(f"Incompatible endpoint or protocol in pool {pool['title']}: {cohort_id}")

    def pooled(self, pool):
        self.validate_pool(pool)
        backend = pool["backend"]
        candidates = [self.summaries(cohort, backend) for cohort in pool["cohorts"]]
        complete = [{row.engine: row for row in rows if row.complete} for rows in candidates]
        engines = set.intersection(*(set(rows) for rows in complete))
        results = []
        for engine in engines:
            rows = [cohort[engine] for cohort in complete]
            results.append(Summary(engine, backend, sum(r.cases for r in rows), sum(r.near for r in rows),
                                   sum(r.valid for r in rows), sum(r.preparation for r in rows), sum(r.docking for r in rows),
                                   sum(r.evaluation for r in rows), 0, None, sum(r.unavailable for r in rows)))
        return sorted(results, key=lambda row: (-row.valid, row.engine.casefold()))

    def validate_expansion(self, spec):
        """Protect the original and newly frozen denominators and engine identities."""
        original = [family["original"] for family in spec["families"]]
        added = [c for family in spec["families"] for c in family["added"]]
        self.validate_pool(dict(spec, cohorts=original + added))
        self.validate_combination(original + added)
        if len(spec["engines"]) != len(set(spec["engines"])) or not spec["engines"]:
            raise ValueError("Expansion requires distinct, explicitly registered engine identities")
        for name, cohorts in (("original", original), ("added", added)):
            total = sum(len(self.cohorts[c].cases) for c in cohorts)
            if total != spec[f"expected_{name}_cases"]:
                raise ValueError(f"Frozen expansion {name} denominator changed: {total}")
        for family in spec["families"]:
            ids = [family["original"], *family["added"]]
            seen = set()
            for cohort_id in ids:
                cases = self.cohorts[cohort_id].cases.keys()
                if seen & cases:
                    raise ValueError(f"Duplicate case across expansion family {family['title']}")
                seen.update(cases)
            for subtotal in family.get("subtotals", []):
                if not subtotal["cohorts"] or len(set(subtotal["cohorts"])) != len(subtotal["cohorts"]) or not set(subtotal["cohorts"]) <= set(ids):
                    raise ValueError(f"Invalid expansion subtotal {subtotal['title']}")
        for engine in spec["engines"]:
            if any((c, spec["backend"], engine) not in self.outcomes for c in original):
                raise ValueError(f"Expansion engine has no unchanged published identity: {engine}")

    def validate_combination(self, ids):
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Combined summary requires distinct cohorts")
        first = self.cohorts[ids[0]].spec
        seen = set()
        for cohort_id in ids:
            cohort = self.cohorts[cohort_id]
            if any(cohort.spec[key] != first[key] for key in ("protocol", "metric")):
                raise ValueError(f"Incompatible cohort in combined summary: {cohort_id}")
            overlap = seen & cohort.cases.keys()
            if overlap:
                raise ValueError(f"Duplicate case across combined cohorts: {sorted(overlap)[:5]}")
            seen.update(cohort.cases)

    def combined_summary(self, cohort_ids, backend, engine, *, common_groups=False):
        """Summarize the frozen cases, combining group names only when explicitly shared.

        A missing outcome contributes to the denominator. Callers must inspect
        complete before publishing combined rates or comparing methods.
        """
        ids = list(cohort_ids)
        self.validate_combination(ids)
        rows = [self.summary(c, backend, engine) for c in ids]
        macro = None
        if common_groups and all(row.complete for row in rows) and all(self.cohorts[c].grouped for c in ids):
            counts, hits = Counter(), Counter()
            for cohort_id in ids:
                outcomes = self.outcomes[(cohort_id, backend, engine)]
                for case in self.cohorts[cohort_id].cases.values():
                    counts[case.group] += 1
                    hits[case.group] += int(outcomes[case.id].valid)
            macro = sum(hits[group] / counts[group] for group in counts) / len(counts)
        return Summary(engine, backend, sum(r.cases for r in rows), sum(r.near for r in rows),
                       sum(r.valid for r in rows), sum(r.preparation for r in rows), sum(r.docking for r in rows),
                       sum(r.evaluation for r in rows), sum(r.missing for r in rows), macro, sum(r.unavailable for r in rows))

    def combined_paired_interval(self, cohort_ids, backend, engine, reference, replicates=10000):
        """Bootstrap shared group keys across original and added cases in one family."""
        ids = list(cohort_ids)
        self.validate_combination(ids)
        counts, delta = Counter(), Counter()
        for cohort_id in ids:
            cohort = self.cohorts[cohort_id]
            left = self.outcomes.get((cohort_id, backend, engine), {})
            right = self.outcomes.get((cohort_id, backend, reference), {})
            if not cohort.grouped or len(left) != len(cohort.cases) or len(right) != len(cohort.cases):
                return None
            for case in cohort.cases.values():
                counts[case.group] += 1
                delta[case.group] += int(left[case.id].valid) - int(right[case.id].valid)
        return cluster_interval(counts, delta, replicates=replicates)

    def paired_interval(self, cohort_id, backend, engine, reference, replicates=10000):
        """Paired cluster bootstrap of the percentage-point difference in micro accuracy."""
        cohort = self.cohorts[cohort_id]
        left = self.outcomes.get((cohort_id, backend, engine), {})
        right = self.outcomes.get((cohort_id, backend, reference), {})
        if not cohort.grouped or len(left) != len(cohort.cases) or len(right) != len(cohort.cases):
            return None
        counts = Counter()
        delta = Counter()
        for case in cohort.cases.values():
            counts[case.group] += 1
            delta[case.group] += int(left[case.id].valid) - int(right[case.id].valid)
        return cluster_interval(counts, delta, replicates=replicates)


def cluster_interval(counts, delta, *, replicates=10000, seed=17, equal_groups=False):
    groups = sorted(counts)
    if len(groups) < 2 or replicates < 2:
        return None
    sizes = [counts[group] for group in groups]
    differences = [delta[group] for group in groups]
    rng = random.Random(seed)
    indices = range(len(groups))
    draws = []
    if equal_groups:
        effects = [100 * difference / size for difference, size in zip(differences, sizes)]
        estimate = sum(effects) / len(groups)
        for _ in range(replicates):
            sample = rng.choices(indices, k=len(groups))
            draws.append(sum(effects[i] for i in sample) / len(groups))
    else:
        estimate = 100 * sum(differences) / sum(sizes)
        for _ in range(replicates):
            sample = rng.choices(indices, k=len(groups))
            draws.append(100 * sum(differences[i] for i in sample) / sum(sizes[i] for i in sample))
    draws.sort()
    return estimate, draws[int(.025 * (replicates - 1))], draws[int(.975 * (replicates - 1))]


def read_research_outcomes(board, spec):
    """Read experimental receipt flags separately from released outcomes."""
    outcomes = defaultdict(dict)
    cohorts = spec["cohorts"]
    for row in read_rows(board.data_root, spec["path"]):
        cohort_id = row["panel"]
        case_id = row["case"]
        if cohort_id not in cohorts or case_id not in board.cohorts[cohort_id].cases:
            raise ValueError(f"Research result outside frozen roster {cohort_id}:{case_id}")
        engine = spec["engine_map"][row["variant"]]
        key = (engine, cohort_id)
        if case_id in outcomes[key]:
            raise ValueError(f"Duplicate research result {key}:{case_id}")
        rmsd = number(row["rmsd"])
        near = bit(row["geometry"])
        valid = bit(row["joint"])
        if near != (rmsd is not None and rmsd <= 2) or valid and not near:
            raise ValueError(f"Inconsistent research flags {key}:{case_id}")
        outcomes[key][case_id] = (near, valid)
    return outcomes


def research_summaries(board, spec, outcomes=None):
    outcomes = read_research_outcomes(board, spec) if outcomes is None else outcomes
    cohorts = spec["cohorts"]
    results = {}
    for engine in spec["engine_map"].values():
        summaries = []
        for cohort_id in cohorts:
            cases = board.cohorts[cohort_id].cases
            recorded = outcomes[engine, cohort_id]
            summaries.append(Summary(engine, "CPU", len(cases), sum(row[0] for row in recorded.values()),
                                     sum(row[1] for row in recorded.values()), 0, 0, 0,
                                     len(cases) - len(recorded), None))
        results[engine] = summaries
    return results


@dataclass(frozen=True)
class ResearchComparison:
    cohort: str
    cases: int
    reference_hits: int
    research_hits: int
    gained: int
    lost: int
    groups: int | None
    reference_macro: float | None
    research_macro: float | None
    micro_interval: tuple[float, float, float] | None
    macro_interval: tuple[float, float, float] | None


def paired_research_comparison(board, spec, outcomes=None, replicates=10000):
    """Pair every frozen case, including explicitly recorded unavailable input misses.

    The published reference must cover the full roster. Only missing research
    inputs declared in the frozen research receipt can be treated as misses
    for inference; an unexpectedly missing receipt invalidates the comparison.
    """
    outcomes = read_research_outcomes(board, spec) if outcomes is None else outcomes
    selector = spec["paired_selector"]
    reference = spec["reference"]
    rows = []
    for cohort_id in spec["cohorts"]:
        cases = board.cohorts[cohort_id].cases
        baseline = board.outcomes.get((cohort_id, "CPU", reference), {})
        candidate = outcomes.get((selector, cohort_id), {})
        declared_missing = set(spec["unavailable_inputs"].get(cohort_id, []))
        if set(cases) != set(baseline):
            raise ValueError(f"Incomplete paired published baseline: {cohort_id}")
        if set(cases) - set(candidate) != declared_missing or set(candidate) - set(cases):
            raise ValueError(f"Unexpected missing paired research outcomes: {cohort_id}")
        counts, old_groups, new_groups, delta = Counter(), Counter(), Counter(), Counter()
        old_hits = new_hits = gained = lost = 0
        for case in cases.values():
            old = int(baseline[case.id].valid)
            new = int(candidate.get(case.id, (False, False))[1])
            old_hits += old
            new_hits += new
            gained += int(new > old)
            lost += int(old > new)
            counts[case.group] += 1
            old_groups[case.group] += old
            new_groups[case.group] += new
            delta[case.group] += new - old
        grouped = board.cohorts[cohort_id].grouped
        old_macro = sum(old_groups[group] / counts[group] for group in counts) / len(counts) if grouped else None
        new_macro = sum(new_groups[group] / counts[group] for group in counts) / len(counts) if grouped else None
        micro_interval = cluster_interval(counts, delta, replicates=replicates) if grouped else None
        macro_interval = cluster_interval(counts, delta, replicates=replicates, equal_groups=True) if grouped else None
        rows.append(ResearchComparison(cohort_id, len(cases), old_hits, new_hits, gained, lost,
                                       len(counts) if grouped else None, old_macro, new_macro,
                                       micro_interval, macro_interval))
    return rows


def expanded_research_board(board, spec, original_outcomes=None):
    """Build a separate comparison view with the paired research configuration.

    Preserve the stable outcome source inventory. Explicitly unavailable
    original inputs count as known misses, while unreceived records are pending.
    """
    extension = spec["extension"]
    identity = extension["identity"]
    old = read_research_outcomes(board, spec) if original_outcomes is None else original_outcomes
    view = copy(board)
    view.outcomes = board.outcomes.copy()
    for cohort_id in spec["cohorts"]:
        rows = old.get((spec["paired_selector"], cohort_id), {})
        outcomes = {case: Outcome(near, valid, None, None, None, None, "original-research")
                    for case, (near, valid) in rows.items()}
        unavailable = set(spec["unavailable_inputs"].get(cohort_id, []))
        if unavailable & outcomes.keys() or unavailable - board.cohorts[cohort_id].cases.keys():
            raise ValueError(f"Invalid declared unavailable research inputs: {cohort_id}")
        outcomes.update({case: Outcome(False, False, "unavailable", None, None, None, "original-research-unavailable")
                         for case in unavailable})
        view.outcomes[(cohort_id, "CPU", identity)] = outcomes
    for source in extension["sources"]:
        for cohort_id in source["cohort_map"].values():
            key = (cohort_id, "CPU", identity)
            if key in view.outcomes:
                raise ValueError(f"Duplicate research extension source: {cohort_id}")
            view.outcomes[key] = {}
        if not (board.data_root / source["path"]).exists():
            continue
        for row in read_rows(board.data_root, source["path"]):
            if row["engine"] != extension["engine"] or row["batch"] != extension["batch"]:
                raise ValueError(f"Unexpected research engine or batch in {source['path']}")
            panel = row[source["cohort_column"]]
            if panel not in source["cohort_map"]:
                raise ValueError(f"Unregistered research extension panel: {panel}")
            cohort_id = source["cohort_map"][panel]
            cohort = board.cohorts[cohort_id]
            case = row["case"]
            if case not in cohort.cases:
                raise ValueError(f"Research extension outcome outside frozen roster: {cohort_id}:{case}")
            record = cohort.cases[case]
            if row.get("group") and row["group"] != record.group or row["site"] != record.site:
                raise ValueError(f"Research extension metadata differs from roster: {cohort_id}:{case}")
            outcomes = view.outcomes[(cohort_id, "CPU", identity)]
            if case in outcomes:
                raise ValueError(f"Duplicate research extension outcome: {cohort_id}:{case}")
            outcomes[case] = normalize(row, source, cohort)
    return view
