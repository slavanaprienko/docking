"""Exercise schedule and integrity checks without an installed control binary."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import tandem
from .paired import verify_pair


class Tandem(unittest.TestCase):
    def test_balanced_rotation(self):
        for n in range(1, 4):
            models = ["safeguard", "steered", "skiff"][:n]
            orders = tandem.schedule(models)
            for slot in range(n + 1):
                counts = Counter(orders[i % len(orders)][slot] for i in range(2772))
                self.assertEqual(set(counts), {"gnina", *models})
                self.assertEqual(len(set(counts.values())), 1)
            self.assertEqual(len(orders), len(set(orders)))
        for invalid in ([], ["other"], ["gnina"], ["skiff", "skiff"]):
            with self.assertRaises(ValueError):
                tandem.schedule(invalid)

    def test_clock_and_file_validation(self):
        row = dict(
            pose="digest",
            started="2026-01-01T00:00:01+00:00",
            cpu="1",
            seconds="5",
            cpu_seconds="4",
            status="0",
            error="",
        )
        second = dict(row, started="2026-01-01T00:00:07+00:00")
        sequence = ("gnina", "safeguard")

        def check(b):
            verify_pair({"gnina": row, "safeguard": b}, sequence, [0, 1])

        check(second)
        check(dict(second, error="timeout", pose="", status="-9"))
        for change in (
            dict(cpu=0),
            dict(started=row["started"]),
            dict(error="timeout"),
            dict(seconds="nan"),
            dict(cpu_seconds="-1"),
            dict(pose=""),
            dict(status=1),
        ):
            with self.assertRaises(ValueError):
                check(dict(second, **change))

    def test_control_preserves_the_first_sdf_block(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            folder = path / "gnina"
            (folder / "panel/first").mkdir(parents=True)
            (path / "box.json").write_text("[[1,2,3],[16,18,21]]")
            launcher = path / "invalid.py"
            launcher.write_text("raise AssertionError")
            with self.assertRaises(ValueError):
                tandem.command_builder(launcher)
            first = "A\nfirst\nM  END\n$$$$\n"
            content = first + first.replace("first", "second")

            def invoke(cmd, env, timeout):
                self.assertEqual(timeout, 300)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
                self.assertTrue(all(env[k] == "1" for k in tandem.THREAD_VARS))
                cmd.write_text(content)
                return {"status": 0}, b""

            def build(engine, tools, source, pdbqt, destination, center, size):
                self.assertEqual(engine, "ensemble")
                self.assertEqual(source, path)
                self.assertEqual((center, size), ([1, 2, 3], [16, 18, 21]))
                return destination / "out.sdf"

            def trial(key):
                return tandem.gnina(
                    ("panel", key, path),
                    launcher=launcher,
                    tools=path,
                    folder=folder,
                    libraries=[],
                )[2]

            with (
                patch.object(tandem, "command_builder", return_value=build),
                patch.object(tandem.measured, "launch", side_effect=invoke),
            ):
                self.assertIsNone(trial("good"))
                self.assertEqual((folder / "panel/first/good.sdf").read_text(), content)
                rec = json.loads((folder / "panel/good.json").read_bytes())
                self.assertEqual(rec["methods"]["first"]["selected"], [0, 1])
                expected = tandem.sha256(tandem.molecule(first).encode()).hexdigest()
                self.assertEqual(rec["methods"]["first"]["pose"], expected)
                for count, malformed in enumerate(
                    ("", first * 10, first.rstrip("$\n"))
                ):
                    content = malformed
                    self.assertEqual(trial(str(count)), "invalid-sdf")


if __name__ == "__main__":
    unittest.main()
