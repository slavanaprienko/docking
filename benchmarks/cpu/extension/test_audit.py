"""Synthetic worker-shard integrity tests without running docking engines."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.cpu.extension import audit, run
from benchmarks.cpu.launch import METHODS, engine_command


def write_roster(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, ["target", "status", "cohort"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def worker(root, row, cpu, host, prepared, preparation="posex"):
    root.mkdir()
    key = row["target"]
    write_roster(root / "roster.csv", [row])
    source = root / "inputs" / key
    inputs = {}
    if prepared:
        source.mkdir(parents=True)
        for name in run.INPUTS:
            (source / name).write_text("synthetic input " + name)
            inputs[name] = run.digest(source / name)
    hashes = dict.fromkeys(audit.BINARY_NAMES, "a" * 64)
    hashes["vina"] = audit.VINA_SHA256
    configuration = dict(roster_sha256=run.digest(root / "roster.csv"), methods=list(METHODS),
                         timeout=run.TIMEOUT, seed=17, threads=1, release_commit=run.RELEASE,
                         bootstrap_sha256=None, binaries=hashes, inputs={key: inputs}, shards=1, shard_index=0,
                         hardware=dict(cpu_model="AMD EPYC test", host=host, kernel="test",
                                       architecture="x86_64", affinity=[cpu], lanes={str(cpu): ["0", "1"]}),
                         preparation=preparation)
    manifest = dict(configuration, id=hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest())
    run.atomic_json(root / "manifest.json", manifest)
    pdbqt = root / "pdbqt" / key
    atom = "ATOM      1  C   LIG A   1       1.000   2.000   3.000  1.00  0.00    0.000 C\n"
    if prepared:
        pdbqt.mkdir(parents=True)
        (pdbqt / "query.pdbqt").write_text("REMARK INDEX MAP 1 1\n" + atom)
        (pdbqt / "protein.pdbqt").write_text(atom)
        run.atomic_json(pdbqt / "preparation.json", dict(status=0, inputs={name: inputs[name] for name in
                       ("protein.pdb", "query.sdf")}, preparation=preparation, receptor_preparation="meeko",
                       outputs={name: run.digest(pdbqt / name) for name in ("protein.pdbqt", "query.pdbqt")}))
    for order, engine in enumerate(METHODS):
        directory = root / "runs" / key / engine
        directory.mkdir(parents=True)
        result = dict(target=key, engine=engine, cpu="AMD EPYC test", logical_cpu=cpu, physical_core=["0", "1"],
                      host=host, shard=0, engine_order=order, configuration=manifest["id"], timeout_seconds=run.TIMEOUT)
        if prepared:
            prediction = run.predicted_path(directory, engine)
            prediction.parent.mkdir(parents=True, exist_ok=True)
            prediction.write_text("MODEL 1\n" + atom + "ENDMDL\n")
            result.update(status=0, seconds=2., attempted=True, stage="engine",
                          prediction_sha256=run.digest(prediction),
                          command=list(map(str, engine_command(engine, "docking.refine", "python", root, source,
                                                              pdbqt, directory, [0, 0, 0], [20, 20, 20]))))
            if engine in ("vina", "qvina2"):
                result["preparation"] = preparation
        else:
            result.update(status=125, seconds=None, attempted=False, stage="preparation")
        run.atomic_json(directory / "result.json", result)
        run.atomic_json(directory / "score.json", dict(rmsd=1. if prepared else None,
                        geometry=prepared, joint=prepared, flags=dict.fromkeys(audit.FLAGS, True) if prepared else {}))
    return inputs


class AuditTests(unittest.TestCase):
    def test_complete_shards_and_hardware_receipts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            cohort = root / "cohort"
            cohort.mkdir()
            rows = [dict(target="example", status="included", cohort="human"),
                    dict(target="failure", status="preparation failed", cohort="nonhuman")]
            write_roster(cohort / "roster.csv", rows)
            first, second = root / "first-private-dir", root / "second-private-dir"
            files = worker(first, rows[0], 2, "private-host-a", True)
            worker(second, rows[1], 5, "private-host-b", False)
            frozen = {"roster.csv": run.digest(cohort / "roster.csv")}
            frozen.update({f"inputs/example/{name}": sha for name, sha in files.items()})
            run.atomic_json(cohort / "input-manifest.json", frozen)
            read, inputs = audit.frozen_inputs(cohort / "roster.csv", cohort / "input-manifest.json")
            full = {row["target"]: row for row in read}
            results = []
            for path in (first, second):
                keys, receipts, public = audit.audit_worker(path, full, inputs, "posex", None, None, None, True)
                self.assertEqual(len(keys), 1)
                self.assertTrue(public["roster_verified"])
                rendered = json.dumps(public)
                self.assertNotIn("private-host", rendered)
                self.assertNotIn("private-dir", rendered)
                results.extend(receipts)
            for group in audit.timing(results):
                self.assertEqual(group["cases"], 2)
                self.assertEqual(group["preparation_failures"], 1)
                self.assertEqual(group["common_success_seconds"]["count"], 1)

            # One changed receipt core must fail the audit, even when hashes
            # and candidate file contents still agree.
            receipt = first / "runs/example/vina/result.json"
            data = json.loads(receipt.read_text())
            data["logical_cpu"] = 5
            run.atomic_json(receipt, data)
            with self.assertRaisesRegex(ValueError, "CPU lane differs"):
                audit.audit_worker(first, full, inputs, "posex", None, None, None, True)

    def test_score_endpoint_is_recomputed(self):
        with self.assertRaisesRegex(ValueError, "physical endpoint"):
            audit.validate_score(dict(rmsd=1., geometry=True, joint=True, flags={}), 0)


if __name__ == "__main__":
    unittest.main()
