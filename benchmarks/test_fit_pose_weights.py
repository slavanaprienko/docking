import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fit_pose_weights import RECEPTOR_TERMS, TERMS, fit, read_prior, refit_prior


def pair_case(name, term, bad_rmsd=2.0):
    good, bad = [0.] * len(TERMS), [0.] * len(TERMS)
    bad[TERMS.index(term)] = 2.
    return {"id": name, "accession": name, "features": [good, bad], "fixed_internal": [0., 0.],
            "rmsd": [1., bad_rmsd]}


class RefitTests(unittest.TestCase):
    def test_prior_formats_expand_defaults_and_reject_missing_or_duplicate_terms(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prior.fdweights"
            payload = "FDWEIGHTS1\n" + "".join(f"{name} 0.5\n" for name in reversed(RECEPTOR_TERMS))
            path.write_text(payload)
            prior = read_prior(path)
            np.testing.assert_array_equal(prior, [0.5] * len(RECEPTOR_TERMS) + [0.] * 5 + [1., 1., 0.])
            path.write_text(payload.replace("dispersion ", "steric "))
            with self.assertRaisesRegex(ValueError, "exactly once"):
                read_prior(path)

    def test_prior_fit_keeps_saturation_and_strain_and_weights_each_case_equally(self):
        prior = np.full(len(TERMS), 0.75)
        cases = [pair_case("a", "dispersion"), pair_case("b", "polar_burial")]
        data = {"terms": list(TERMS), "cases": cases}
        fitted, summary = refit_prior(data, prior)
        self.assertEqual(summary["pairs"], 2)
        self.assertEqual(summary["weighted_complexes"], 2)
        self.assertLess(summary["fitted_loss"], summary["prior_loss"])
        self.assertGreater(fitted[TERMS.index("dispersion")], prior[TERMS.index("dispersion")])
        np.testing.assert_array_equal(fitted[14:], prior[14:])
        repeated = copy.deepcopy(data)
        for key in ("features", "fixed_internal", "rmsd"):
            repeated["cases"][0][key].append(repeated["cases"][0][key][-1])
        duplicate_fitted, duplicate_summary = refit_prior(repeated, prior)
        self.assertEqual(duplicate_summary["pairs"], 3)
        np.testing.assert_allclose(duplicate_fitted, fitted)

    def test_refit_validates_offsets_terms_and_informative_pairs(self):
        prior = np.ones(len(TERMS))
        case = pair_case("one", "steric")
        with self.assertRaisesRegex(ValueError, "complete FDWEIGHTS4"):
            refit_prior({"terms": list(reversed(TERMS)), "cases": [case]}, prior)
        case["fixed_internal"][0] = 1
        with self.assertRaisesRegex(ValueError, "zero fixed_internal offsets for one"):
            refit_prior({"terms": TERMS, "cases": [case]}, prior)
        case["fixed_internal"][0] = 0
        case["rmsd"][1] = 1.9
        with self.assertRaisesRegex(ValueError, "both successful and unsuccessful poses"):
            refit_prior({"terms": TERMS, "cases": [case]}, prior)

    def test_default_fit_retains_its_original_pair_threshold(self):
        cases = [pair_case("a", "dispersion"), pair_case("b", "polar_burial", 2.5),
                 pair_case("c", "steric", 3.)]
        _, summary = fit({"terms": TERMS, "cases": cases})
        self.assertEqual(summary["weighted_complexes"], 2)
        self.assertEqual(summary["receptor_accessions"], 2)
        self.assertIn("legacy_loss", summary)


if __name__ == "__main__":
    unittest.main()
