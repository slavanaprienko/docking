"""Synthetic provenance and export checks. No training or validation data needed."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from test_tributary import _rill, sample
from docking.tributary import eddy, sampling
from research.tributary.kit import digest


def fake_case(key, group):
    from research.tributary.training import Case

    return Case(
        key,
        1.0,
        group,
        "cross",
        np.zeros((3, 775)),
        np.zeros((3, 3)),
        np.array([1.0, 2.0, 3.0]),
        2,
        0,
    )


def fake_models(folder):
    from research.tributary.package import make_package as _make_package

    coefs = np.zeros(775)
    coefs[0] = -1.0
    forest = dict(roots=[0], feature=[-1], value=[0.125], left=[0], right=[0])
    return _make_package(
        folder,
        sampling.STANDARD,
        {"role": "train"},
        coefs,
        forest,
        np.zeros(eddy.WIDTH),
    )


@unittest.skipIf(_rill is None, "Build Rill for deployment tests")
class ExportTests(unittest.TestCase):
    def test_fold_membership_has_no_implicit_complement(self):
        from research.tributary.training import Dataset

        d = Dataset.__new__(Dataset)
        d.train = type("Train", (), {"folds": [(["fit"], ["check"])]})
        d.cases = {i: fake_case(i, i) for i in ("fit", "check", "purged")}
        fit, check = d.split(1)
        self.assertEqual([r.key for r in fit], ["fit"])
        self.assertEqual([r.key for r in check], ["check"])
        for n in (0, -1, 6):
            with self.assertRaises(ValueError):
                d.split(n)
        d.train.folds = [(["fit"], ["fit"])]
        with self.assertRaises(ValueError):
            d.split(1)

    def test_fit_target_invariant_to_translation_of_features(self):
        from research.tributary.flint import equations, solve_score

        a = fake_case("left", "left")
        a.x[0, 1] = 1.0
        a.x[1, 1] = 0.25
        left = solve_score(equations([a], 0.5), 0.03, [1])
        a.x[:, 1] += 8.0
        right = solve_score(equations([a], 0.5), 0.03, [1])
        self.assertGreater(left[1], 0)
        np.testing.assert_allclose(left, right, atol=1.0e-7)

    def test_first_pose_independent_of_requested_count(self):
        from docking.tributary.engine import Engine

        with TemporaryDirectory() as root:
            folder = Path(root) / "models"
            fp = fake_models(folder)
            for name in ("rill", "flint", "canopy"):
                e = Engine(name, folder)
                one = e.predict(*sample())
                many = e.predict(*sample(), count=4)
                self.assertEqual(one.decision["candidate"], fp)
                self.assertTrue(many.sdf.startswith(one.sdf))
                self.assertEqual(one.decision["poses"][0]["rank"], 1)
                if name != "rill":
                    self.assertAlmostEqual(
                        sum(one.decision["linear_terms"].values()),
                        one.decision["linear_score"],
                        places=6,
                    )

    def test_modified_recipe_or_coefficients_fail(self):
        from docking.tributary.engine import Engine

        with TemporaryDirectory() as root:
            folder = Path(root) / "models"
            fake_models(folder)
            path = folder / "flint.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                Engine("flint", folder)
            path = folder / "recipe.json"
            r = json.loads(path.read_text())
            r["search"]["rounds"] += 1
            path.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError, "digest"):
                Engine("rill", folder)
            del r["candidate"]
            r["provenance"]["role"] = "unexpected"
            r["candidate"] = digest(r)
            path.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError, "training"):
                Engine("rill", folder)

    def test_cli_refuses_overwrite(self):
        from docking.tributary.cli import main

        with TemporaryDirectory() as root:
            p = Path(root) / "exists.sdf"
            p.write_text("keep")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["a", "b", "c", str(p)], engine="rill")
            self.assertEqual(p.read_text(), "keep")

    def test_adaptive_search_does_not_modify_default(self):
        settings = dict(sampling.STANDARD, schedule="adaptive")
        self.assertEqual(sampling.budget(settings, 2), sampling.STANDARD)
        self.assertGreater(
            sampling.budget(settings, 11)["rounds"], sampling.STANDARD["rounds"]
        )
        self.assertEqual(settings, dict(sampling.STANDARD, schedule="adaptive"))


if __name__ == "__main__":
    unittest.main()
