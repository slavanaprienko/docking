"""Summarize paired Headwaters training predictions. Do not export case IDs."""

from collections import Counter
from pathlib import Path
import argparse
import numpy as np

from research.rapids import compare, physical
from research.tributary.audit import require, roster
from research.tributary.diagnose import paired
from research.tributary.kit import Training, digest, load, sha, write
from . import funnel, witness

TASKS = ("cross", "redock")


def baseline(t, root):
    rows, header = compare.checked(t, root / "paired-pb", root / "paired-ring")
    proof = load(root / "paired-parity/manifest.json")
    if (
        proof["cases"] != len(t.ids)
        or proof["training"] != t.provenance()
        or set(header["metrics"]) != {"wick"}
    ):
        raise ValueError("Incomplete Jade replay")
    return rows, header


def rate(ids, groups, hits):
    bins = {}
    for i in ids:
        bins.setdefault(groups[i], []).append(hits[i])
    rates = [float(np.mean(bins[n])) for n in sorted(bins)]
    return sum(hits[i] for i in ids), float(np.mean(rates)), rates


def effect(ids, groups, base, hits):
    y = paired(ids, groups, base, hits)
    y["groups_tied"] = len({groups[i] for i in ids}) - y["groups_up"] - y["groups_down"]
    return y


def by_task(t, base, hits):
    groups = {i: r["group"] for i, r in t.data.rows.items()}
    report = {}
    for task in TASKS:
        ids = [i for i in t.ids if t.data.rows[i]["task"] == task]
        task_ids = set(ids)
        by_fold = []
        for k, (_, check) in enumerate(t.folds, 1):
            keys = [i for i in check if i in task_ids]
            n, val, _ = rate(keys, groups, hits)
            b, ref, _ = rate(keys, groups, base)
            by_fold.append(
                dict(
                    fold=k,
                    cases=len(keys),
                    groups=len({groups[i] for i in keys}),
                    hits=n,
                    group=val,
                    net=n - b,
                    delta=val - ref,
                )
            )
        n, val, rates = rate(ids, groups, hits)
        report[task] = dict(
            cases=len(ids),
            groups=len(rates),
            hits=n,
            group=val,
            interval=compare.interval(rates),
            folds=by_fold,
            versus_jade=effect(ids, groups, base, hits),
        )
    return report


def strict_hits(rows, method):
    close = {}
    for r in rows:
        v = r["evaluations"][method]
        close[r["id"]] = bool(v["hit"] and v["rmsd"] <= 1.0)
    return close


def profile(t, base, rows, method):
    hits = {r["id"]: r["evaluations"][method]["hit"] for r in rows}
    summary = by_task(t, base, hits)
    for task in TASKS:
        stat = physical.summarize(t, rows, method, task)
        require(
            stat["hits"] == summary[task]["hits"]
            and abs(stat["group"] - summary[task]["group"]) < 1e-12,
            "joint summary",
        )
        summary[task].update(stat)
    return summary, hits


def ledger(t, root, folders):
    controls, prior = baseline(t, root)
    base = {r["id"]: r["evaluations"]["wick"]["hit"] for r in controls}
    metrics = {}
    hits = {}
    metrics["jade"], hits["jade"] = profile(t, base, controls, "wick")
    require(
        metrics["jade"]["cross"]["hits"] == 1846
        and metrics["jade"]["redock"]["hits"] == 642,
        "published controls",
    )
    close = {"jade": strict_hits(controls, "wick")}
    evidence = {"jade": digest(prior)}
    for folder in folders:
        rows, h = compare.checked(t, root / (folder + "-pb"), root / folder)
        evidence[folder] = digest(h)
        for method in h["metrics"]:
            if method == "jade":
                require(
                    all(
                        a["evaluations"][method] == b["evaluations"]["wick"]
                        for a, b in zip(rows, controls, strict=True)
                    ),
                    "changed Jade",
                )
                continue
            require(method not in hits, "duplicate model")
            stats, hits[method] = profile(t, base, rows, method)
            require(
                all(
                    all(
                        stats[k][key] == v for key, v in h["metrics"][method][k].items()
                    )
                    for k in TASKS
                ),
                "inconsistent summary",
            )
            metrics[method] = stats
            close[method] = strict_hits(rows, method)
    for name, c in close.items():
        report = by_task(t, close["jade"], c)
        for task in TASKS:
            require(
                report[task]["hits"] == metrics[name][task]["within_1"], "strict hits"
            )
            metrics[name][task]["strict"] = {
                k: report[task][k] for k in ("group", "interval", "versus_jade")
            }
    counts = compare.group_counts(t, hits)
    strict = compare.group_counts(t, close)
    require(strict["columns"] == counts["columns"], "changed score order")
    counts["strict"] = {task: strict[task] for task in TASKS}
    # Record the fold of each anonymous group, in the same order as the counts.
    counts.pop("profiles")
    membership = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
    counts["folds"] = {}
    for task in TASKS:
        assigned = {}
        for key, r in t.data.rows.items():
            if r["task"] == task:
                group = r["group"]
                if assigned.setdefault(group, membership[key]) != membership[key]:
                    raise ValueError("Protein group spans multiple folds")
        counts["folds"][task] = [assigned[k] for k in sorted(assigned)]
    return dict(
        training=t.provenance(),
        measurements=evidence,
        source=sha(__file__),
        counts=counts,
        models=metrics,
        bootstrap=dict(group="protein", draws=10000, seed=17),
    )


def availability(t, root):
    rows, baseline_record = baseline(t, root)
    base = {r["id"]: r["evaluations"]["wick"]["hit"] for r in rows}
    raw = load(root / "funnel/diagnostic.json")
    scores = load(root / "funnel.private.json")
    diagnostic = load(root / "funnel.json")
    final = load(root / "prospect.json")
    refined = load(root / "prospect.private.json")
    identified = load(root / "witness.json")
    receipts = load(root / "witness.private.json")
    require(
        identified["data"] == t.provenance()
        and identified["raw"] == digest(diagnostic)
        and identified["refined"] == digest(final)
        and identified["judge"] == sha(physical.__file__)
        and identified["source"] == sha(witness.__file__)
        and identified["proof"] == digest(receipts)
        and identified["input"] == digest(load(root / "lists/manifest.json"))
        and identified["labels"] == digest(load(root / "lists/channel/manifest.json"))
        and identified["role"] == "training_label_oracle"
        and set(receipts) == set(t.ids),
        "unmatched shortlist witnesses",
    )
    records = roster(t, root / "lists", load(root / "lists/manifest.json"))
    for row in records:
        outcome = receipts[row["id"]]
        passed = set(outcome["verified"])
        require(
            not passed.intersection(outcome["failed"])
            and set(outcome["reused"]) <= passed
            and all(0 <= j < row["poses"] for j in passed)
            and outcome["success"]
            == {n: bool(passed.intersection(v)) for n, v in witness.lists(row).items()},
            "invalid candidate witness",
        )
    registered = load(root / "bearing.private.json")
    require([r["id"] for r in registered] == t.ids, "alignment assignments")
    bearings = {r["id"]: r for r in registered}
    groups = {i: t.data.rows[i]["group"] for i in t.ids}
    require(
        diagnostic["source"] == sha(funnel.__file__)
        and diagnostic["data"] == t.provenance() == final["data"]
        and diagnostic["diagnostic"] == digest(raw)
        and raw["rows_sha256"] == digest(raw["rows"])
        and diagnostic["score_hash"] == digest(scores)
        and final["scores"] == digest(refined)
        and final["baseline"] == digest(baseline_record)
        and raw["names"] == list(funnel.NAMES)
        and [r["id"] for r in raw["rows"]] == t.ids
        and final["role"] == diagnostic["role"] == "training_label_oracle"
        and final["source"] == sha(Path(__file__).with_name("prospect.py"))
        and final["judge"] == sha(physical.__file__),
        "unverified shortlist outcomes",
    )
    metrics = {}
    for task in TASKS:
        ids = [i for i in t.ids if t.data.rows[i]["task"] == task]
        orig = np.array([base[i] for i in ids])
        masked = np.array(
            [
                funnel.prefix_hits([scores[i][n]["hit"] for n in funnel.NAMES])
                for i in ids
            ]
        )
        r = {n: v for n, v in zip(funnel.NAMES, masked.T, strict=True)}

        def certified(label):
            return dict(zip(ids, r[label].tolist(), strict=True))

        def geometric(label):
            return {i: scores[i][label]["geometry"] for i in ids}

        comparison = {
            "conservative": effect(ids, groups, geometric("9"), certified("mode9")),
            "verified": effect(ids, groups, certified("9"), certified("mode9")),
            "optimistic": effect(ids, groups, certified("9"), geometric("mode9")),
        }
        hit = {k: {i: receipts[i]["success"][k] for i in ids} for k in witness.ORDER}
        outcomes = {}
        for name, flags in hit.items():
            number, group, _ = rate(ids, groups, flags)
            outcomes[name] = dict(cases=number, group=group)
        pairs = [
            ("raw_score", "raw_support"),
            ("raw_score", "raw_distinct"),
            ("raw_support", "raw_distinct"),
            ("moved_score", "moved_distinct"),
            ("moved_support", "moved_distinct"),
            ("raw_score", "moved_distinct"),
        ]
        pairs += [("raw_" + k, "moved_" + k) for k in witness.NAMES]
        comparisons = {
            a + "_to_" + b: effect(ids, groups, hit[a], hit[b]) for a, b in pairs
        }
        require(
            all(hit["moved_distinct"][i] == any(refined[i]["hits"]) for i in ids),
            "different refined lists",
        )
        misses = {}
        for label, hit in r.items():
            require(
                hit.sum() == diagnostic["metrics"][task]["certified"][label]["cases"],
                label,
            )
            misses[label] = int(hit[~orig].sum())
        more = {}
        by_error = {}
        for n in (1, 2, 3, 5, 9):
            y = np.array([any(refined[i]["hits"][:n]) for i in ids])
            require(
                y.sum() == final["metrics"][task][str(n)]["cases"]
                and (n != 1 or np.array_equal(y, orig)),
                "wrong refined baseline",
            )
            more[str(n)] = int(y[~orig].sum())
            by_error[str(n)] = dict(
                Counter(
                    bearings[i]["category"]
                    for i, hit in zip(ids, y, strict=True)
                    if hit and not base[i]
                )
            )
        rescued = [i for i in ids if not base[i] and any(refined[i]["hits"])]
        available = {i for i in ids if not base[i] and bearings[i]["available"]}
        hist = np.array(
            [
                (row["evaluations"]["wick"]["rmsd"] or 0.0)
                for row in rows
                if t.data.rows[row["id"]]["task"] == task and not base[row["id"]]
            ]
        )
        if any(row["evaluations"]["wick"]["rmsd"] is None for row in rows):
            raise ValueError("Unmeasured Jade distance")
        bins = np.bincount(np.searchsorted([2, 3, 4], hist, side="left"), minlength=4)
        miss_reasons = dict(
            zip(
                ("invalid_near", "above2_to3", "above3_to4", "above4"),
                bins.tolist(),
                strict=True,
            )
        )
        require(
            sum(miss_reasons.values()) == np.count_nonzero(~orig), "missing failures"
        )
        info = {r["id"]: r["representatives"] for r in raw["rows"]}
        metrics[task] = dict(
            cases=len(ids),
            jade_hits=int(orig.sum()),
            jade_misses=miss_reasons,
            raw_missed_opportunities=misses,
            refined_missed_opportunities=more,
            recovery_by_error=by_error,
            recovered_by_either=len(set(rescued) | available),
            raw_any_witness=len(available),
            shortlist_difference=comparison,
            matched_shortlists=outcomes,
            paired_shortlists=comparisons,
            mean_orientations=float(np.mean([info[i] for i in ids])),
            distinct_only=int(np.count_nonzero(r["mode9"] & ~r["9"])),
            ranked_only=int(np.count_nonzero(r["9"] & ~r["mode9"])),
        )
    alignment = load(root / "bearing.json")
    require(
        alignment["source"] == sha(Path(__file__).with_name("bearing.py"))
        and alignment["data"] == t.provenance()
        and alignment["baseline"] == digest(baseline_record)
        and alignment["funnel"] == digest(diagnostic)
        and alignment["records"] == digest(registered),
        "alignment diagnostics",
    )
    return dict(
        training=t.provenance(),
        alignment=alignment["aggregate"],
        registration=digest(alignment),
        raw=digest(diagnostic),
        refined=digest(final),
        matched=digest(identified),
        rank_bounds=diagnostic["metrics"],
        refined_checks=final["metrics"],
        metrics=metrics,
    )


def screens(t, root, folders):
    report = {}
    for folder in folders:
        sub = root / folder
        data = load(sub / "manifest.json")
        roster(t, sub, data)
        m = load(sub / "screen.json")
        c = load(sub / "channel/manifest.json")
        roster(t, sub / "channel", c)
        require(
            m["input"] == digest(data) == c["pool"]
            and m["labels"] == digest(c)
            and data["data"] == t.provenance() == c["data"]
            and set(data["names"]) == set(m["metrics"])
            and m["source"] == sha(Path(__file__).with_name("compare.py")),
            "changed distance screen",
        )
        report[folder] = dict(
            input=m["input"],
            labels=m["labels"],
            geometry={n: v["geometry"] for n, v in m["metrics"].items()},
        )
    return report


def speed(t, root):
    from . import clock, pose

    evidence = load(root / "run-times.json")
    raw = load(root / "run-times.private.json")
    sample = clock.panel(t)
    require(
        evidence["data"] == t.provenance()
        and evidence["source"] == sha(clock.__file__)
        and evidence["program"] == sha(pose.__file__)
        and evidence["pool"] == digest(sample)
        and evidence["predictions"]
        == {
            k: digest(load(root / k / "manifest.json"))
            for k in ("budgets", "chorus", "choose", "duel")
        }
        and evidence["observations"] == digest(raw)
        and evidence["threads"] == 1
        and evidence["matched_sdf"] == evidence["commands"] == len(raw),
        "unmatched speed panel",
    )
    summary = clock.summarize(raw, sample, pose.PROFILES)
    for arm, methods in summary.items():
        for name, row in methods.items():
            for key, x in row.items():
                np.testing.assert_allclose(
                    x, evidence["seconds"][arm][name][key], rtol=1.0e-10
                )
    return evidence


def run(kit, root, out, full, diagnostics):
    with Training(kit) as t:
        results = ledger(t, root, full)
        summary = availability(t, root)
        screen = screens(t, root, diagnostics)
        timing = speed(t, root)
        out.mkdir(exist_ok=False)
        write(out / "folds.json", results)
        write(out / "coverage.json", summary)
        write(out / "distances.json", screen)
        write(out / "timing.json", timing)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--full", nargs="+", required=True)
    p.add_argument("--diagnostics", nargs="+", required=True)
    run(**vars(p.parse_args()))
