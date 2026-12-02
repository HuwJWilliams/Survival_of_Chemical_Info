"""Checks for matching additional descriptors to molecule IDs."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fns.single_prediction_fns import matchAdditionalFeatureIDs


class AdditionalFeatureIDTests(unittest.TestCase):
    def test_matches_ids_in_base_order_and_excludes_unmatched(self):
        base = pd.DataFrame({"embedding": [1, 2, 3]}, index=["b", "a", "c"])
        additional = pd.DataFrame({"descriptor": [10, 20, 40]}, index=["a", "b", "d"])
        joined, report = matchAdditionalFeatureIDs(base, additional)
        self.assertEqual(joined.index.tolist(), ["b", "a"])
        self.assertEqual(joined.descriptor.tolist(), [20, 10])
        self.assertFalse(joined.isna().any().any())
        self.assertEqual(report["base_ids_without_additional_features"], ["c"])
        self.assertEqual(report["additional_ids_without_base_features"], ["d"])

    def test_preserves_missing_descriptor_values_for_cleaning(self):
        base = pd.DataFrame({"x": [1]}, index=["a"])
        additional = pd.DataFrame({"y": [float("nan")]}, index=["a"])
        joined, _ = matchAdditionalFeatureIDs(base, additional)
        self.assertTrue(pd.isna(joined.loc["a", "y"]))

    def test_rejects_ambiguous_or_empty_matches(self):
        valid = pd.DataFrame({"x": [1]}, index=["a"])
        for ids in (["a", "a"], [None]):
            invalid = pd.DataFrame({"y": range(len(ids))}, index=ids)
            with self.assertRaisesRegex(ValueError, "unique molecule IDs"):
                matchAdditionalFeatureIDs(valid, invalid)
            with self.assertRaisesRegex(ValueError, "unique molecule IDs"):
                matchAdditionalFeatureIDs(invalid, valid)
        with self.assertRaisesRegex(ValueError, "No matching"):
            matchAdditionalFeatureIDs(valid, pd.DataFrame({"y": [2]}, index=["b"]))


if __name__ == "__main__":
    unittest.main()
