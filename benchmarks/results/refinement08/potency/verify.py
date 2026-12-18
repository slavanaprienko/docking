"""Verify the exported five-pocket potency arithmetic with Python's stdlib."""

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean, median


HERE = Path(__file__).resolve().parent
SOURCE_RESULT_SHA = "c40e9e5fb7f000e19543d89bdc4914a07fdc0f39d89f6f2954fe5139cc8dfce8"
SOURCE_SEAL_SHA = "eb4d1318a919d291569a839a471b8499d8732a2dbeebdd5a88161b678babf45e"
REPS = 10_000
SEED = 7120
POCKETS = ("CBP", "CTDS1", "MCL1", "T23O", "TYDP1")
CORE = ("replacement", "reference")
GEOMETRY = ("independent", "displaced", "wrong_pocket")
GAPS = ("gap", "within", "top_gap")
ROLES = {
    "replacement": "primary",
    "reference": "primary_reference",
    **dict.fromkeys(("independent", "displaced", "wrong_pocket", "fixed", "free", "cross_only",
                     "same_pocket", "single_mode", "both_contrasts", "contrast_E", "contrast_H", "raw_H"),
                    "structural_control"),
    **dict.fromkeys(("learned_energy", "learned_first", "native_energy", "native_first", "pose_preference",
                     "size_corrected"), "native_control"),
    **dict.fromkeys(("logP", "heavy", "negative_heavy"), "ligand_control"),
    "vina_e8": "secondary_comparator",
    **dict.fromkeys(("supplied", "obabel", "dimorphite", "propka", "repaired", "minimized", "obabel_propka"),
                    "exploratory_preparation"),
}
PAIRS = (
    (CORE[0], CORE[1]), *((CORE[0], k) for k in GEOMETRY),
    *((CORE[0], k) for k in ("fixed", "free", "cross_only", "same_pocket", "single_mode", "both_contrasts",
                            "vina_e8", "logP", "heavy")),
    ("reference", "vina_e8"), ("learned_first", "native_first"), ("learned_energy", "native_energy"),
    ("supplied", "learned_energy"), ("obabel", "supplied"), ("dimorphite", "supplied"),
    ("obabel", "learned_energy"), ("dimorphite", "learned_energy"), ("propka", "learned_energy"),
    ("repaired", "learned_energy"), ("minimized", "learned_energy"), ("minimized", "repaired"),
    ("obabel_propka", "obabel"), ("obabel_propka", "propka"),
)
POCKET_COLUMNS = ("pocket", "method", "role", "n", "covered", "failed", "distinct", "selected",
                  "selected_covered", "spearman", "top_five_lift",
                  *(f"{key}_{metric}" for key in GAPS for metric in ("pairs", "tied", "concordance")))
COMMON_COLUMNS = ("left", "right", "pocket", "n", "left_spearman", "right_spearman",
                  "left_top_five_lift", "right_top_five_lift")
BOOTSTRAP_COLUMNS = (*POCKETS, "draws")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for part in iter(lambda: stream.read(65536), b""):
            digest.update(part)
    return digest.hexdigest()


def finite(value):
    result = float(value)
    require(math.isfinite(result), "nonfinite numeric aggregate")
    return result


def _mean(values):
    seen = [value for value in values if value is not None]
    return fmean(seen) if seen else None


def _csv(folder, name, columns):
    with (folder / name).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        require(tuple(reader.fieldnames or ()) == columns, f"unexpected columns: {name}")
        for row in reader:
            require(None not in row and None not in row.values(), f"invalid field count: {name}")
            yield row


def read_pockets(folder):
    methods = {name: {} for name in ROLES}
    counts = {}
    for raw in _csv(folder, "pocket-metrics.csv", POCKET_COLUMNS):
        name, pocket = raw["method"], raw["pocket"]
        require(name in ROLES and pocket in POCKETS and raw["role"] == ROLES[name]
                and pocket not in methods[name], "duplicate or out-of-scope pocket method")
        row = {key: int(raw[key]) for key in ("n", "covered", "failed", "distinct", "selected", "selected_covered")}
        n, covered = row["n"], row["covered"]
        require(n >= 5 and 0 <= covered <= n and row["failed"] == n - covered and 1 <= row["distinct"] <= n
                and row["selected"] == 5 and row["selected_covered"] == min(covered, 5),
                "invalid sample or selection counts")
        row["spearman"] = finite(raw["spearman"])
        row["top_five_lift"] = finite(raw["top_five_lift"])
        require(abs(row["spearman"]) <= 1. + 1e-12
                and (row["distinct"] != 1 or row["spearman"] == 0), "invalid Spearman aggregate")
        for key in GAPS:
            pairs, tied = int(raw[f"{key}_pairs"]), int(raw[f"{key}_tied"])
            val = raw[f"{key}_concordance"]
            require(0 <= tied <= pairs <= n * (n - 1) // 2 and bool(val) == bool(pairs),
                    "invalid pair or tie counts")
            agree = finite(val) if val else None
            if pairs:
                successes = pairs * agree - tied / 2
                require(0 <= agree <= 1 and abs(successes - round(successes)) <= 1e-9
                        and -1e-9 <= successes <= pairs - tied + 1e-9, "invalid half-tie concordance")
            row[key] = dict(pairs=pairs, tied=tied, concordance=agree)
        require(row["within"]["pairs"] <= row["gap"]["pairs"]
                and row["top_gap"]["pairs"] <= min(row["gap"]["pairs"], 5 * (n - 5)),
                "invalid concordance subset")
        require(counts.setdefault(pocket, n) == n, "pocket sample counts differ by method")
        methods[name][pocket] = row
    require(all(set(rows) == set(POCKETS) for rows in methods.values()) and sum(counts.values()) == 430,
            "incorrect method, pocket or sample census")
    require(all(sum(row["covered"] for row in methods[name].values()) == 28 for name in ("repaired", "minimized")),
            "repair/minimization coverage differs from the completed study")
    return methods


def read_complete(folder, methods):
    result = {pair: {} for pair in PAIRS}
    for raw in _csv(folder, "paired-complete.csv", COMMON_COLUMNS):
        left, right, pocket = raw["left"], raw["right"], raw["pocket"]
        pair = left, right
        require(pair in result and pocket in POCKETS and pocket not in result[pair], "invalid complete-case identity")
        n = int(raw["n"])
        rho = [finite(raw[f"{side}_spearman"]) for side in ("left", "right")]
        lift = [finite(raw[f"{side}_top_five_lift"]) if raw[f"{side}_top_five_lift"] else None
                for side in ("left", "right")]
        a, b = (methods[name][pocket] for name in pair)
        require(2 <= n <= min(a["covered"], b["covered"]) and all(abs(x) <= 1 + 1e-12 for x in rho)
                and all((v is not None) == (n >= 5) for v in lift), "invalid complete-case metric")
        require(n >= max(0, a["covered"] + b["covered"] - a["n"]), "impossible coverage intersection")
        for full, score, top in zip((a, b), rho, lift):
            if n == full["n"]:
                require(isclose(score, full["spearman"]) and isclose(top, full["top_five_lift"]),
                        "complete and full cohort metrics disagree")
        result[pair][pocket] = dict(n=n, left=rho[0], right=rho[1], change=rho[0] - rho[1],
                                    left_lift=lift[0], right_lift=lift[1])
    for left, right in PAIRS:
        for pocket in POCKETS:
            a, b = methods[left][pocket], methods[right][pocket]
            require(max(0, a["covered"] + b["covered"] - a["n"]) < 2 or pocket in result[left, right],
                    "missing guaranteed complete-case intersection")
    return result


def counts(folder):
    result = {}
    for row in _csv(folder, "target-bootstrap.csv", BOOTSTRAP_COLUMNS):
        composition = tuple(int(row[k]) for k in POCKETS)
        times = int(row["draws"])
        require(composition not in result and min(composition) >= 0 and sum(composition) == len(POCKETS)
                and times > 0, "invalid bootstrap composition")
        result[composition] = times
    require(sum(result.values()) == REPS, "bootstrap replicate count differs")
    return result


def interval(scores, draws):
    require(len(scores) == len(POCKETS), "bootstrap requires one value per pocket")
    weighted = sorted((math.fsum(a * b for a, b in zip(composition, scores)) / len(scores), freq)
                      for composition, freq in draws.items())

    def at(index):
        cumulative = 0
        for value, freq in weighted:
            cumulative += freq
            if index < cumulative:
                return value
        raise ValueError("invalid bootstrap percentile index")

    def quantile(probability):
        position = (sum(draws.values()) - 1) * probability
        low = at(math.floor(position))
        return low + (at(math.ceil(position)) - low) * (position % 1)

    return [quantile(.025), quantile(.975)]


def aggregate(rows, draws):
    values = [rows[pocket] for pocket in POCKETS]
    scores = [item["spearman"] for item in values]
    result = {key: sum(row[key] for row in values) for key in ("n", "covered", "failed", "selected", "selected_covered")}
    result.update(constant_targets=sum(r["distinct"] == 1 for r in values),
                  spearman=fmean(scores), median_spearman=median(scores), target_ci=interval(scores, draws),
                  top_five_lift=_mean(r["top_five_lift"] for r in values))
    for key in GAPS:
        rows = [r[key] for r in values if r[key]["pairs"]]
        n = sum(r["pairs"] for r in rows)
        result[key] = dict(targets=len(rows), pairs=n,
                           macro=_mean(r["concordance"] for r in rows),
                           pooled=math.fsum(r["pairs"] * r["concordance"] for r in rows) / n if n else None)
    return result


def contrast(left, right, complete, draws):
    differences = [left[p]["spearman"] - right[p]["spearman"] for p in POCKETS]
    mean = fmean(differences)
    leave = {p: fmean(differences[j] for j in range(len(POCKETS)) if j != i)
             for i, p in enumerate(POCKETS)}
    ci = interval(differences, draws)
    signs = list(product((-1, 1), repeat=len(POCKETS)))
    extreme = sum(abs(fmean(s * v for s, v in zip(sign, differences))) >= abs(mean) - 1e-12
                  for sign in signs)
    return dict(mean=mean, median=median(differences), wins=sum(x > 1e-12 for x in differences),
                losses=sum(x < -1e-12 for x in differences), target_ci=ci, leave_one_out=leave,
                by_target=dict(zip(POCKETS, differences)), sign_flip=extreme / len(signs),
                large=mean >= .1 and ci[0] > 0 and min(leave.values()) > 0,
                common=dict(matched_rows=sum(v["n"] for v in complete.values()),
                            targets=len(complete), mean_change=_mean(item["change"] for item in complete.values()),
                            by_target=complete))


def summarize(folder):
    method_rows = read_pockets(folder)
    common = read_complete(folder, method_rows)
    bootstrap = counts(folder)
    methods = {name: aggregate(rows, bootstrap) for name, rows in method_rows.items()}
    contrasts = {left + " vs " + right: contrast(method_rows[left], method_rows[right],
                                                  common[left, right], bootstrap)
                 for left, right in PAIRS}
    primary = contrasts["replacement vs reference"]["large"]
    superior = all(contrasts[f"replacement vs {other}"]["mean"] > 0 for other in GEOMETRY)
    return dict(schema=1, n=430, pockets=len(POCKETS), replicates=REPS, target_seed=SEED,
                primary_method=CORE[0], primary_reference=CORE[1],
                primary_large=primary, controls_inferior=superior,
                structural_local_effect=primary and superior, summary=methods, comparisons=contrasts)


def isclose(got, expected):
    if isinstance(expected, bool) or expected is None:
        return got is expected
    if isinstance(expected, (int, float)):
        return type(got) in (int, float) and math.isclose(got, expected, abs_tol=2e-12, rel_tol=2e-12)
    return got == expected


def compare(actual, expected, label="summary"):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"{label}: field inventory differs")
        for key, value in expected.items():
            compare(actual[key], value, f"{label}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"{label}: length differs")
        for i, (left, right) in enumerate(zip(actual, expected)):
            compare(left, right, f"{label}[{i}]")
    else:
        require(isclose(actual, expected), f"{label}: value differs")


def verify(folder, check_seed=False):
    folder = Path(folder)
    provenance = json.loads((folder / "provenance.json").read_bytes())
    require(provenance["sources"]["aggregate_result_sha256"] == SOURCE_RESULT_SHA
            and provenance["sources"]["post_prediction_seal_sha256"] == SOURCE_SEAL_SHA,
            "source result or seal does not match the registered export")
    files = {"pocket-metrics.csv", "paired-complete.csv", "target-bootstrap.csv", "summary.json"}
    require(set(provenance["files"]) == files, "incorrect export file inventory")
    for name, digest in provenance["files"].items():
        require(sha(folder / name) == digest, f"digest mismatch for {name}")
    if check_seed:
        from collections import Counter
        import numpy as np

        rng = np.random.default_rng(SEED)
        recorded = Counter(tuple(np.bincount(row, minlength=len(POCKETS)).tolist())
                           for row in rng.integers(len(POCKETS), size=(REPS, len(POCKETS))))
        require(recorded == counts(folder), "bootstrap compositions differ from seeded draws")
    result = summarize(folder)
    compare(result, json.loads((folder / "summary.json").read_bytes()))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", nargs="?", default=HERE, type=Path)
    p.add_argument("--check-seed", action="store_true", help="regenerate NumPy's registered seeded draws")
    args = p.parse_args(argv)
    result = verify(args.directory, args.check_seed)
    delta = result["comparisons"]["replacement vs reference"]
    print(f"Verified {len(result['summary'])} methods, 5 pockets, 430 observations and {REPS:,} target draws.")
    print(f"Primary paired Spearman change {delta['mean']:.6f} (95% interval {delta['target_ci']}).")


if __name__ == "__main__":
    main()
