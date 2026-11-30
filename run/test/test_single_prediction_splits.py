"""Check extra fine-tuning molecules never enter the external test split."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fns.single_prediction_fns import partitionFineTuningMolecules, splitWithExtraTraining


class FineTuningSplitTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({"feature": range(12), "target": range(12)})
        self.reference_ids = pd.Index(range(10))

    def test_extras_are_training_only_in_every_repeat(self):
        pool, extras = partitionFineTuningMolecules(self.data, self.reference_ids)
        for seed in (42, 43, 44):
            train, test = splitWithExtraTraining(pool, extras, seed)
            expected = pool.sample(frac=1, random_state=seed)
            pd.testing.assert_frame_equal(test, expected.iloc[8:])
            self.assertEqual(len(train), 10)
            self.assertTrue({10, 11}.issubset(train.index))
            self.assertFalse(set(train.index) & set(test.index))
            self.assertEqual(set(train.index) | set(test.index), set(self.data.index))

    def test_missing_or_duplicate_reference_rows_fail(self):
        with self.assertRaisesRegex(ValueError, "Baseline data is missing"):
            partitionFineTuningMolecules(self.data.iloc[1:], self.reference_ids)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            partitionFineTuningMolecules(self.data, pd.Index([0, 0]))

    def test_no_extra_ids_uses_normal_split(self):
        pool, extras = partitionFineTuningMolecules(self.data, self.data.index)
        self.assertTrue(extras.empty)
        train, test = splitWithExtraTraining(pool, extras, 42)
        shuffled = self.data.sample(frac=1, random_state=42)
        pd.testing.assert_frame_equal(train, shuffled.iloc[:9])
        pd.testing.assert_frame_equal(test, shuffled.iloc[9:])

    def test_default_split_is_unchanged(self):
        train, test = splitWithExtraTraining(self.data, self.data.iloc[:0], 42)
        shuffled = self.data.sample(frac=1, random_state=42)
        pd.testing.assert_frame_equal(train, shuffled.iloc[:9])
        pd.testing.assert_frame_equal(test, shuffled.iloc[9:])


if __name__ == "__main__":
    unittest.main()
