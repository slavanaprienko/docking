"""Verify and analyze the portable sealed timing tables using only Python and NumPy."""

from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import dataclass, replace
import gzip
from io import StringIO
import json
from pathlib import Path

import numpy as np

if __package__ == "build.export_time":
    from build.timing_stats import runtime
    from . import publication as p
elif __package__:
    from . import publication as p, runtime
else:
    import publication as p
    import runtime


FILES = {"timing.csv.gz", "repeats.csv.gz", "runtime.py", "publication.py", "supplement.py", "test_supplement.py"}


@dataclass(frozen=True)
class Tables:
    main: tuple
    repeat: tuple
    outcomes: dict
    no_pb: frozenset
    match: dict


def locate_public(release):
    for parent in (release, *release.resolve().parents):
        for candidate in (parent / "external07", parent / "benchmarks/results/external07"):
            if all((candidate / filename).is_file() for filename in p.PUBLIC_FILES):
                return candidate
    raise ValueError("Cannot locate the public external07 tables. Supply --public.")


def _outcome(row, archived=False):
    prefix = "archived_" if archived else ""
    status = row[prefix + "status"]
    bits = [row[prefix + name] for name in p.ENDPOINTS]
    p.require(p.STATUS.fullmatch(status) is not None and all(v in ("0", "1") for v in bits),
              "A release row contains malformed outcomes")
    return status, p.outcome_bits(map(int, bits), status)


def _timing_cases(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return runtime.read_cases(stream)


def _repeat_cases(rows):
    # The repeats were timing-only attempts. Supply temporary zero columns for the common timing parser.
    csv_text = StringIO(newline="")
    writer = csv.DictWriter(csv_text, fieldnames=p.RUNTIME_FIELDS, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(row, **dict.fromkeys(runtime.ENDPOINTS, "0")))
    csv_text.seek(0)
    return runtime.read_cases(csv_text)


def _check_timing(case, expected, index):
    name, order = expected
    p.require((case.name, case.ordinal) == (name, index) and set(case.observations) == set(p.ARMS),
              "Timing order or arm inventory differs from the registered schedule")
    a = case.observations
    p.require([arm for arm in sorted(a, key=lambda x: a[x].position)] == order,
              "A timing case has the wrong engine order")
    p.require(len({o.common_s for o in a.values()}) == 1 and a["fixed"].extra_s == a["refined"].extra_s == 0.,
              "Preparation costs differ across common inputs")
    p.require(all((o.modes > 0) == (o.status == "ok") for o in a.values()),
              "Availability differs from prediction mode count")


def load(release, public, *, size=p.CASE_COUNT, repeat_size=p.REPEAT_COUNT):
    """Verify release hashes, public controls, the order reversal and endpoint counts."""
    release, public = Path(release), Path(public)
    receipt = json.loads((release / "receipt.json").read_bytes())
    p.require(receipt["schema"] == 1 and (receipt["n_cases"], receipt["n_repeats"]) == (size, repeat_size),
              "Unexpected timing release schema or population size")
    p.require(set(receipt["files"]) == FILES and set(receipt["public_inputs"]) == set(p.PUBLIC_FILES),
              "Unexpected release or published file inventory")
    for directory, manifest in ((release, receipt["files"]), (public, receipt["public_inputs"])):
        for name, expected in manifest.items():
            p.require(p.valid_digest(expected) and p.sha(directory / name) == expected,
                      f"Checksum differs for {name}")

    roster = p.read_public(public, size=size)
    plan = p.schedule(roster)
    columns, rows = p.read_table(release / "timing.csv.gz")
    p.require(columns == list(p.TIMING_FIELDS) and len(rows) == size * len(p.ARMS),
              "Unexpected timing table columns or row count")
    main = _timing_cases(release / "timing.csv.gz")
    for i, (case, expected) in enumerate(zip(main, plan, strict=True), 1):
        _check_timing(case, expected, i)
        meta = roster[case.name]
        p.require((case.group, case.cluster) == (meta["group"], meta["cluster"]),
                  "Timing groups differ from the published roster")

    outcomes = {case.name: ({}, {}) for case in main}
    for row in rows:
        name, arm = row["case"], row["arm"]
        meta = roster[name]
        p.require(row["no_pb115"] == str(meta["no_pb115"]), "Receptor overlap stratum differs from public cohort")
        fresh, old = _outcome(row), _outcome(row, True)
        p.require(arm not in meta["controls"] or old == meta["controls"][arm],
                  "Archived baseline differs from a published control")
        if row["modes"] == "1":
            p.require(fresh[1][::2] == fresh[1][1::2], "A one-mode prediction has unequal rank endpoints")
        outcomes[name][0][arm], outcomes[name][1][arm] = fresh, old

    published = json.loads((public / "posex-receipt.json").read_bytes())
    p.require(receipt["archived"]["primary_prediction_seal_sha256"] == published["prediction_digests"]["primary"]
              and receipt["archived"]["primary_evaluation_sha256"] == published["reports"]["production"]["experiment"]
              and receipt["archived"]["reference_archive_sha256"] == published["reference_archive_sha256"],
              "Release reference or primary prediction provenance differs from the published study")
    counts = p.accuracy_counts(list(outcomes.values()))
    p.require(all(receipt["accuracy"][name] == value for name, value in counts.items()),
              "Release endpoints disagree with the reconciled evaluation counts")
    no_pb = frozenset(case for case, meta in roster.items() if meta["no_pb115"] == 1)
    p.require(len(no_pb) == receipt["n_no_pb115"], "Release overlap sensitivity denominator differs")

    columns, repeated = p.read_table(release / "repeats.csv.gz")
    p.require(columns == list(p.REPEAT_FIELDS) and len(repeated) == repeat_size * len(p.ARMS),
              "Unexpected reversed repeat columns or row count")
    repeat = _repeat_cases(repeated)
    for i, (case, (name, order)) in enumerate(zip(repeat, plan[:repeat_size], strict=True), 1):
        _check_timing(case, (name, order[::-1]), i)
        first = main[i - 1]
        p.require((case.group, case.cluster) == (first.group, first.cluster), "Repeat groups differ from main pass")
    comparable = {(case.name, arm): first.observations[arm].status == case.observations[arm].status == "ok"
                  for case, first in zip(repeat, main[:repeat_size], strict=True) for arm in p.ARMS}
    match = {}
    for row in repeated:
        key = row["case"], row["arm"]
        same, vina = row["same_ordered_poses"], row["same_vina_preparation"]
        p.require(same in (("0", "1") if comparable[key] else ("",)) and vina in ("0", "1"),
                  "Invalid repeat reproducibility indicators")
        match[key] = None if not same else int(same), int(vina)
    p.require(all(len({match[case.name, arm][1] for arm in p.ARMS}) == 1 for case in repeat),
              "Repeat preparation digest flags disagree within cases")
    return Tables(main, repeat, outcomes, no_pb, match), receipt


def _ratio_summary(before, after):
    a, b = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
    defined = (a > 0.) & (b > 0.)
    ratio = b[defined] / a[defined]
    error = 100 * np.abs(ratio - 1.)
    return dict(n_total=len(a), n_defined=len(ratio),
                median_repeat_over_initial=float(np.median(ratio)) if len(ratio) else None,
                median_absolute_percent_change=float(np.median(error)) if len(error) else None,
                p90_absolute_percent_change=float(np.quantile(error, .90)) if len(error) else None,
                median_signed_change_s=float(np.median(b - a)) if len(a) else None)


def _repeat_result(tables):
    initial = {case.name: case for case in tables.main}
    paired = [(initial[case.name], case) for case in tables.repeat]
    arms = {}
    for arm in p.ARMS:
        rows = [(a.observations[arm], b.observations[arm]) for a, b in paired]
        successful = [(a, b) for a, b in rows if a.status == b.status == "ok"]
        same = [tables.match[case.name, arm][0] for case in tables.repeat]
        arms[arm] = dict(
            statuses=dict(Counter(f"{a.status}_to_{b.status}" for a, b in rows)),
            identical_ordered_predictions=sum(v == 1 for v in same), comparable_prediction_pairs=len(successful),
            stats={scope: _repeat_timing(use) for scope, use in (("all", rows), ("both_success", successful))},
            successful_by_initial_position={str(i): _repeat_timing([(a, b) for a, b in successful if a.position == i])
                                            for i in (1, 2, 3)},
        )
    contrasts = {}
    for a, b in p.ENGINE_PAIRS:
        scopes = {}
        for scope in ("all", "all_four_success"):
            rows = [(x.observations[a], x.observations[b], y.observations[a], y.observations[b]) for x, y in paired]
            if scope == "all_four_success":
                rows = [row for row in rows if all(value.status == "ok" for value in row)]
            initial_ratio = np.array([j.wall_s / i.wall_s for i, j, _, _ in rows])
            repeat_ratio = np.array([j.wall_s / i.wall_s for _, _, i, j in rows])
            scopes[scope] = _ratio_summary(initial_ratio, repeat_ratio)
            scopes[scope].pop("median_signed_change_s")
            scopes[scope]["median_initial_ratio"] = float(np.median(initial_ratio)) if rows else None
            scopes[scope]["median_repeat_ratio"] = float(np.median(repeat_ratio)) if rows else None
            scopes[scope]["paired_faster_agreements"] = int(((initial_ratio > 1.) == (repeat_ratio > 1.)).sum())
        contrasts[f"{b}_over_{a}"] = scopes
    return dict(n_cases=len(paired), arms=arms, wall_ratio_repeats=contrasts,
                repeat_vina_preparation_digest_matches=sum(tables.match[case.name, "vina"][1]
                                                           for case in tables.repeat))


def _repeat_timing(rows):
    return dict(wall=_ratio_summary([a.wall_s for a, _ in rows], [b.wall_s for _, b in rows]),
                cpu=_ratio_summary([a.user_s + a.sys_s for a, _ in rows], [b.user_s + b.sys_s for _, b in rows]),
                wall_with_prep=_ratio_summary([a.wall_s + a.common_s + a.extra_s for a, _ in rows],
                                              [b.wall_s + b.common_s + b.extra_s for _, b in rows]))


def _subset(cases, tables, draws, seed):
    raw = runtime.summarize(cases, draws=draws, seed=seed)
    plus_prep = tuple(replace(case, observations={
        name: replace(arm, wall_s=arm.wall_s + arm.common_s + arm.extra_s)
        for name, arm in case.observations.items()
    }) for case in cases)
    inclusive = runtime.summarize(plus_prep, draws=draws, seed=seed)
    wall = {name: {scope: {key: value for key, value in stats["timing"].items() if "wall" in key}
                  for scope, stats in region.items()} for name, region in inclusive["paired"].items()}
    metrics = _accuracy(cases, tables.outcomes, draws, seed)
    return dict(runtime=raw, preparation_inclusive_wall=wall, accuracy=metrics,
                accuracy_counts=p.accuracy_counts([tables.outcomes[case.name] for case in cases]))


def _weights(cases, draws, seed):
    clusters = sorted({case.cluster for case in cases})
    indices = {name: k for k, name in enumerate(clusters)}
    if len(clusters) < 2:
        return indices, np.empty((0, len(clusters)), dtype=np.int64)
    picked = np.random.default_rng(seed).integers(len(clusters), size=(draws, len(clusters)))
    counts = np.zeros_like(picked)
    np.add.at(counts, (np.arange(draws)[:, None], picked), 1)
    return indices, counts


def _interval(totals, mass, weights):
    if not len(weights) or not mass.sum():
        return None
    n = weights @ mass
    valid = n > 0
    if not valid.any():
        return None
    return np.quantile(100. * (weights[valid] @ totals) / n[valid, None], [.025, .975], axis=0).T.tolist()


def _contrast(records, clusters, weights):
    n = len(clusters)
    outcomes = np.zeros((n, len(p.ENDPOINTS)))
    case_mass = np.zeros(n, dtype=np.int64)
    groups = {}
    wins = np.zeros(len(p.ENDPOINTS), dtype=np.int64)
    losses = wins.copy()
    for case, left, right in records:
        delta = np.asarray(left[1]) - np.asarray(right[1])
        i = clusters[case.cluster]
        case_mass[i] += 1
        outcomes[i] += delta
        groups.setdefault((i, case.group), []).append(delta)
        wins += delta > 0
        losses += delta < 0
    group_outcomes = np.zeros_like(outcomes)
    group_mass = np.zeros_like(case_mass)
    for (i, _), rows in groups.items():
        group_mass[i] += 1
        group_outcomes[i] += np.mean(rows, axis=0)
    n_cases, n_groups = len(records), len(groups)
    case_ci = _interval(outcomes, case_mass, weights)
    group_ci = _interval(group_outcomes, group_mass, weights)
    return dict(n=n_cases, reference_groups=n_groups, dependency_clusters=int(np.count_nonzero(case_mass)),
                endpoints={name: dict(wins=int(wins[j]), losses=int(losses[j]),
                                      case_delta_pp=float(100. * outcomes[:, j].sum() / n_cases) if n_cases else None,
                                      group_delta_pp=float(100. * group_outcomes[:, j].sum() / n_groups) if n_groups else None,
                                      case_ci95_pp=case_ci[j] if case_ci is not None else None,
                                      group_ci95_pp=group_ci[j] if group_ci is not None else None)
                           for j, name in enumerate(p.ENDPOINTS)})


def _accuracy(cases, outcomes, draws, seed):
    clusters, weights = _weights(cases, draws, seed)
    result = {}
    pairings = [(f"{arm}_fresh_vs_archived", arm, 1, arm) for arm in p.ARMS]
    pairings += [(f"{a}_fresh_vs_{b}", a, 0, b) for a, b in p.ENGINE_PAIRS]
    for name, left, index, right in pairings:
        records = [(c, outcomes[c.name][0][left], outcomes[c.name][index][right]) for c in cases]
        matched = [r for r in records if r[1][0] == r[2][0] == "ok"]
        result[name] = dict(all_intended=_contrast(records, clusters, weights),
                            common_success=_contrast(matched, clusters, weights))
    return result


def summarize(tables, *, draws=runtime.DEFAULT_DRAWS, seed=runtime.DEFAULT_SEED):
    p.require(type(draws) is int and draws > 0 and type(seed) is int and seed >= 0,
              "Choose positive draws and a nonnegative seed")
    no_pb = tuple(case for case in tables.main if case.name in tables.no_pb)
    return dict(draws=draws, seed=seed, repeats=_repeat_result(tables),
                all_matched=_subset(tables.main, tables, draws, seed),
                matched_no_pb115=_subset(no_pb, tables, draws, seed) if no_pb else None)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "summarize"))
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--public", type=Path)
    parser.add_argument("--draws", type=int, default=runtime.DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=runtime.DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        tables, _ = load(args.release, args.public or locate_public(args.release))
        if args.command == "summarize":
            result = summarize(tables, draws=args.draws, seed=args.seed)
        else:
            result = dict(main_cases=len(tables.main), repeat_cases=len(tables.repeat),
                          matched_no_pb115=len(tables.no_pb), archived_controls_checked=2 * len(tables.main))
    except (OSError, EOFError, csv.Error, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
