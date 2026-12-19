"""Original PoseX paired cluster resampling with batched endpoint aggregation."""

import json
from pathlib import Path

import numpy as np

if __package__:
    from . import check
else:
    import check


DRAWS = 10_000
SEED = 6206


def _groups(rows):
    refs = {}
    dependency = sorted({row["dependency_cluster"] for row in rows})
    clusters = {label: i for i, label in enumerate(dependency)}
    case_ref, ref_cluster = [], []
    for row in rows:
        label = check.group(row)
        cluster = clusters[row["dependency_cluster"]]
        if label not in refs:
            refs[label] = len(ref_cluster)
            ref_cluster.append(cluster)
        index = refs[label]
        check.require(ref_cluster[index] == cluster, "Reference group crosses dependency clusters")
        case_ref.append(index)
    return (np.asarray(case_ref, dtype=np.intp), np.asarray(ref_cluster, dtype=np.intp), len(dependency))


def _bands(case_delta, ref_delta, case_counts, ref_counts, draws):
    n = len(case_counts)
    if n < 2:
        return None, None
    width = case_delta.shape[1] * case_delta.shape[2]
    sampled_case, sampled_group = np.empty((draws, width)), np.empty((draws, width))
    rng = np.random.default_rng(SEED)
    flat_case = case_delta.reshape(n, width)
    flat_ref = ref_delta.reshape(n, width)
    for start in range(0, draws, 256):
        size = min(256, draws - start)
        selected = rng.integers(n, size=(size, n))
        counts = np.zeros((size, n), dtype=np.float64)
        np.add.at(counts, (np.arange(size)[:, None], selected), 1.)
        sampled_case[start:start + size] = 100. * (counts @ flat_case) / (counts @ case_counts)[:, None]
        sampled_group[start:start + size] = 100. * (counts @ flat_ref) / (counts @ ref_counts)[:, None]
    shape = (2, *case_delta.shape[1:])
    return (np.quantile(sampled_case, [.025, .975], axis=0).reshape(shape),
            np.quantile(sampled_group, [.025, .975], axis=0).reshape(shape))


def paired(rows, comparisons, draws=DRAWS):
    """Reproduce whole-dependency-cluster CIs, with case and equal-reference-group effects."""
    if not comparisons:
        return {}
    arms = tuple(dict.fromkeys(arm for pair in comparisons for arm in pair))
    arm_index = {arm: i for i, arm in enumerate(arms)}
    a, b = (np.array([arm_index[pair[i]] for pair in comparisons]) for i in (0, 1))
    y = np.asarray([[[row["arms"][arm].get("metrics", {}).get(m, False) for m in check.ENDPOINTS]
                     for arm in arms] for row in rows], dtype=np.int8).reshape(len(rows), len(arms), len(check.ENDPOINTS))
    differences = y[:, a] - y[:, b]
    groups, clusters, n_clusters = _groups(rows)
    by_group = np.zeros((len(clusters), len(comparisons), len(check.ENDPOINTS)))
    np.add.at(by_group, groups, differences)
    group_size = np.bincount(groups, minlength=len(clusters))
    by_cluster_ref = np.zeros((n_clusters, len(comparisons), len(check.ENDPOINTS)))
    by_cluster_case = np.zeros_like(by_cluster_ref)
    np.add.at(by_cluster_ref, clusters, by_group / group_size[:, None, None])
    np.add.at(by_cluster_case, clusters, by_group)
    case_counts = np.bincount(clusters, weights=group_size, minlength=n_clusters)
    group_counts = np.bincount(clusters, minlength=n_clusters)
    case_bands, group_bands = _bands(by_cluster_case, by_cluster_ref, case_counts, group_counts, draws)
    case_effect = 100. * by_cluster_case.sum(axis=0) / len(rows) if rows else None
    group_effect = 100. * by_cluster_ref.sum(axis=0) / len(clusters) if len(clusters) else None
    gains, losses = (np.sum(values, axis=0) for values in (differences > 0, differences < 0))
    group_gains, group_losses = (np.sum(values, axis=0) for values in (by_group > 0, by_group < 0))

    def interval(effect, limits, i, j):
        return dict(delta_pp=float(effect[i, j]) if effect is not None else None,
                    ci95_pp=limits[:, i, j].tolist() if limits is not None else None)

    return {f"{left}_vs_{right}": {
        metric: dict(gains=int(gains[i, j]), losses=int(losses[i, j]),
                     reference_group_gains=int(group_gains[i, j]), reference_group_losses=int(group_losses[i, j]),
                     case_weighted=interval(case_effect, case_bands, i, j),
                     reference_group_weighted=interval(group_effect, group_bands, i, j))
        for j, metric in enumerate(check.ENDPOINTS)
    } for i, (left, right) in enumerate(comparisons)}


def verify_intervals(rows, expected, pairs):
    for name, measures in paired(rows, pairs).items():
        for metric, result in measures.items():
            for method in ("case_weighted", "reference_group_weighted"):
                target = expected[name][metric][method]["ci95_pp"]
                actual = result[method]["ci95_pp"]
                if target is None or actual is None:
                    check.require(target is actual, "Unexpected interval for a small sample")
                else:
                    np.testing.assert_allclose(actual, target, atol=1.e-10, rtol=0.,
                                               err_msg=f"{name} {metric} {method}")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    check.verify(folder, intervals=verify_intervals)
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    result = report["panels"]["cross"]["all"]["all_intended"]["paired"]["assisted_adjusted_vs_history_shift"]
    print(f"Reproduced paired 95% intervals using {DRAWS} cluster resamples")
    for metric in ("joint_first", "joint_nine"):
        arm = result[metric]["case_weighted"]
        low, high = arm["ci95_pp"]
        print(f"{metric} {arm['delta_pp']:+.2f} points ({low:+.2f}, {high:+.2f})")

    rows = check.load_csv(folder / "paired_cases.csv", report)
    matched = [row for row in rows if row["panel"] == "cross" and row["frozen_primary_common_vina"]]
    check.require(len(matched) == 612, "Matched cross-dock roster differs")
    external = paired(matched, [("cold_adjusted", "vina")])["cold_adjusted_vs_vina"]
    print("Fixed Dock without co-crystals vs Vina on the 612 matched cases")
    for metric, counts in (("joint_first", (144, 27)), ("joint_nine", (175, 17))):
        stats = external[metric]
        check.require((stats["gains"], stats["losses"]) == counts, "Paired differences changed")
        print(f"{metric}  {stats['gains']} gains and {stats['losses']} losses")
        for key in ("case_weighted", "reference_group_weighted"):
            arm = stats[key]
            low, high = arm["ci95_pp"]
            print(f"  {key} {arm['delta_pp']:+.2f} points ({low:+.2f}, {high:+.2f})")
