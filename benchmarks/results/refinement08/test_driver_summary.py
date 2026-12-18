"""Synthetic tests for the released driver summary."""

import csv
import gzip
from hashlib import sha256
import io
from pathlib import Path
import tempfile
import unittest

import driver_summary as d


def table(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = stream.getvalue().encode()
    if path.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def fixture():
    refinements, selections, pools = [], [], []
    for i in range(6):
        key = f"cross-{i}"
        group = "A" if i < 5 else "B"
        matched = i < 5
        available = i != 5
        full_hit = i < 4
        kept_hit = i < 3
        no_pb115 = i in (1, 3)
        status = "ok" if available else "shared_preparation_failed"
        shared = "ok" if available else "failed"
        core = {"case": key, "group": group, "cluster": group, "no_pb115": str(int(no_pb115))}
        pool = {**core, "matched": str(int(matched)), "pool_status": status,
                "pool_candidates": 300 if available else 0, "near_native_candidates": int(full_hit),
                "checked_near_native": int(full_hit), "audit_failures": 0, "unavailable_checks": 0,
                "joint26_status": "hit" if full_hit else "miss" if available else "unavailable_pool",
                "joint26_witness_id": "10" if full_hit else "",
                "joint26_witness_rmsd_A": "1.5" if full_hit else "",
                "joint26_witness_source": "synthetic" if full_hit else "",
                "joint26_witness_pb26_passes": "26" if full_hit else ""}
        for arm in d.REFINEMENT_ARMS:
            first = (arm == "choice_shift" and i == 0) or (arm == "choice" and i == 1)
            nine = (arm == "choice_shift" and i in (0, 1)) or (arm == "choice" and i == 1)
            outcome = dict(zip(d.ENDPOINTS, (str(int(first)), str(int(nine)))))
            refinements.append({**core, "panel": "cross", "arm": arm, "status": status, "common_status": shared,
                                "frozen_common_vina": str(int(matched)), "history_stratum": d.HISTORY[i % 4],
                                "geom_first": outcome["joint26_first"], "valid_first": outcome["joint26_first"],
                                "geom_top9": outcome["joint26_top9"], "valid_top9": outcome["joint26_top9"], **outcome})
            if arm in d.CONTROLS:
                pool[f"{arm}_status"] = status
                for label, bit in outcome.items():
                    pool[f"{arm}_{label}"] = bit
        pools.append(pool)
        selections.append({"case": key, "kept": 248 if available else 0, "near": int(kept_hit),
                           "status": "joint_pass" if kept_hit else "no_geometric_hit" if available
                           else "shared_preparation_failed", "witness": "10" if kept_hit else "",
                           "rmsd_A": "1.5" if kept_hit else "", "pose_sha256": "a" * 64 if kept_hit else ""})
    return refinements, selections, pools


class DriverSummaryTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.records = fixture()

    def write(self):
        return {name: table(self.root / name, rows) for name, rows in zip(d.HASHES, self.records, strict=True)}

    def evaluate(self):
        return d.summarize(self.root, self.write(), (6, 5, 2, 2))

    def test_partition_and_paired_change(self):
        cohorts = self.evaluate()["cohorts"]
        matched, all_cases = cohorts["matched"], cohorts["all"]
        self.assertEqual([matched["partition"][name]["count"] for name in d.PARTS], [1] * 5)
        self.assertEqual(all_cases["no_pool_hit_partition_status"], {"miss": 1, "unavailable_pool": 1})
        self.assertEqual(matched["history_counts"], dict(zip(d.HISTORY, (2, 1, 1, 1))))
        shift = matched["transitions"]["choice_to_choice_shift"]
        self.assertEqual((shift["joint26_first"]["gains"], shift["joint26_first"]["losses"]), (1, 1))
        self.assertEqual((shift["joint26_top9"]["gains"], shift["joint26_top9"]["losses"]), (1, 0))
        self.assertEqual(matched["adjustment_rescued_unshifted_top9_miss_without_pool_hit"], [])
        self.assertEqual(all_cases["partition"][d.PARTS[0]]["case_weighted"], 1 / 6)
        self.assertEqual(all_cases["partition"][d.PARTS[0]]["equal_group"], .1)

    def test_detect_rescue_without_pool_witness(self):
        for row in self.records[0]:
            if row["case"] == "cross-4" and row["arm"] == "choice_shift":
                row.update(joint26_top9="1", geom_top9="1", valid_top9="1")
        out = self.evaluate()["cohorts"]["matched"]
        self.assertEqual(out["adjustment_rescued_unshifted_top9_miss_without_pool_hit"], ["cross-4"])

    def test_digest_and_denominators(self):
        signatures = self.write()
        with self.assertRaisesRegex(ValueError, "denominators"):
            d.summarize(self.root, signatures, (6, 4, 2, 2))
        with (self.root / "selection.csv").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            d.summarize(self.root, signatures, (6, 5, 2, 2))

    def test_inconsistent_witness_and_controls(self):
        self.records[1][0]["witness"] = "300"
        with self.assertRaisesRegex(ValueError, "kept pose witness"):
            self.evaluate()
        self.records[1][0]["witness"] = "10"
        self.records[2][0]["raw_native_joint26_first"] = "1"
        with self.assertRaisesRegex(ValueError, "control mismatch"):
            self.evaluate()

    def test_missing_cases(self):
        self.records[1].pop()
        with self.assertRaisesRegex(ValueError, "rosters differ"):
            self.evaluate()


if __name__ == "__main__":
    unittest.main()
