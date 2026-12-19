"""Verify the two aligned 0.9 pose arms against the published 0.7 and 0.8 tables."""

from argparse import ArgumentParser
from collections import Counter
import csv
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]
PRIOR = RESULTS / "refinement08" / "aligned"
BASE_RECEIPT = RESULTS / "external07" / "aligned-receipt.json"
BASE_TABLE = RESULTS / "external07" / "aligned.csv.gz"
ARMS = ("cold_adjusted", "assisted_adjusted")
PUBLISHED = tuple("published_" + method + suffix
                  for method in ("gnina", "surfdock", "alphafold3") for suffix in ("", "_relaxation"))
CONTROLS = ("choice_shift", "history_shift", "pool_ranker", "with_history", "guided_contacts", *PUBLISHED)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def analysis_module():
    """Load the existing public parser and paired cluster bootstrap by its exact path."""
    spec = spec_from_file_location("_aligned08_evidence", PRIOR / "analyze.py")
    if spec is None or spec.loader is None:
        raise ValueError("Missing the public 0.8 aligned analyzer")
    analyzer = module_from_spec(spec)
    sys.modules[spec.name] = analyzer
    spec.loader.exec_module(analyzer)
    return analyzer


prior = analysis_module()


def join_delta(panels, stream):
    for line, row, case, panel, group, cluster, arm, outcomes in prior._reader(stream, prior.DELTA_FIELDS):
        target = panels.get(panel, {}).get(case)
        if target is None or (group, cluster) != (target.group, target.cluster) or arm not in ARMS or arm in target.arms:
            raise ValueError(f"{line} does not match a unique published case, receptor, cluster and new arm")
        if not prior._STATUS.fullmatch(row["status"]) or (row["status"] != "ok" and any(outcomes)):
            raise ValueError(f"{line} gives a nonterminal status or credits a failed prediction")
        if row["status"] in {"pending", "running"} or row["status"].startswith("awaiting_"):
            raise ValueError(f"{line} gives an unfinished prediction")
        expected = tuple("1" if flag else "0" for flag in target.metadata)
        if (row["fixture"], row["no_pb115"]) != expected:
            raise ValueError(f"{line} disagrees with the 0.8 case subset flags")
        target.arms[arm], target.statuses[arm] = outcomes, row["status"]
    for cases in panels.values():
        for case, target in cases.items():
            if not set(ARMS) <= target.statuses.keys():
                raise ValueError(f"Missing a new outcome for {case}")


def summary(panels):
    output = {}
    for subset in prior.SUBSETS:
        output[subset] = {}
        for panel in prior.PANELS:
            cases = prior.select(panels[panel], subset)
            result = prior.summarize(cases, (*ARMS, *CONTROLS))
            output[subset][panel] = {
                "cases": len(cases), "reference_receptor_groups": result.n_groups,
                "dependency_clusters": result.n_clusters,
                "arms": {name: result.arm(name) for name in result.names},
                "paired": {f"{arm}_vs_{control}": result.contrast(arm, control)
                           for arm in ARMS for control in CONTROLS},
                "status_counts": {arm: dict(Counter(case.statuses[arm] for case in cases.values())) for arm in ARMS},
            }
    return output


def load(delta, receipt_path, base=BASE_TABLE):
    receipt = read_json(receipt_path)
    if receipt["schema"] != 1 or receipt["draws"] != prior.DEFAULT_DRAWS or receipt["seed"] != prior.DEFAULT_SEED:
        raise ValueError("Unexpected schema or resampling settings")
    sources = receipt["sources"]
    prior._verified(BASE_RECEIPT, sources["public_07_receipt_sha256"])
    prior._verified(PRIOR / "receipt.json", sources["public_08_receipt_sha256"])
    prior._verified(Path(prior.__file__), sources["public_08_analyzer_sha256"])
    prior._verified(base, sources["public_07_table_sha256"])
    prior._verified(PRIOR / "refinement-aligned.csv.gz", sources["public_08_delta_sha256"])
    prior._verified(delta, receipt["delta_sha256"])
    panels, old_receipt = prior.load(base, PRIOR / "refinement-aligned.csv.gz", PRIOR / "receipt.json")
    base_meta = read_json(BASE_RECEIPT)["sources"]
    if (receipt["matched"] != old_receipt["matched"] or receipt["measured"] != old_receipt["measured"] or
            receipt["environment"] != old_receipt["environment"] or receipt["environment"] != base_meta["local_plan"]["versions"]):
        raise ValueError("Aligned cohort or legacy environment differs from 0.7 or 0.8")
    prior.check(panels, old_receipt)
    with gzip.open(delta, "rt", encoding="utf-8", newline="") as stream:
        join_delta(panels, stream)
    return panels, receipt


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("check", help="Verify the joined outcomes and paired summaries")
    compare = commands.add_parser("compare", help="Compute a paired comparison on the aligned cases")
    for command in (verify, compare):
        command.add_argument("--base", type=Path, default=BASE_TABLE)
        command.add_argument("--delta", type=Path, default=HERE / "aligned-delta.csv.gz")
        command.add_argument("--receipt", type=Path, default=HERE / "receipt.json")
    compare.add_argument("candidate")
    compare.add_argument("reference")
    compare.add_argument("--panel", choices=prior.PANELS, default="cross")
    compare.add_argument("--subset", choices=prior.SUBSETS, default="matched")
    args = parser.parse_args(argv)
    try:
        panels, receipt = load(args.delta, args.receipt, args.base)
        if args.command == "check":
            actual = summary(panels)
            if not prior._same(receipt["summary"], actual):
                raise ValueError("Recomputed counts or paired confidence intervals differ")
            result = {"matched": receipt["matched"], "measured": receipt["measured"],
                      "new_outcomes": 2 * sum(receipt["matched"].values()),
                      "paired_comparisons": sum(len(row["paired"]) for subsets in actual.values() for row in subsets.values()),
                      "statuses": {panel: row["status_counts"] for panel, row in actual["matched"].items()}}
        else:
            result = prior.comparison(panels[args.panel], args.candidate, args.reference, subset=args.subset)
    except (OSError, TypeError, ValueError, KeyError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
