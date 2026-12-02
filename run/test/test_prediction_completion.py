import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fns.prediction_completion import completedPredictionRun


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        records = [{"repeat": i, "seed": 41 + i, "r2": 0.5} for i in range(1, 4)]
        self.data = {"n_repeats": 3, "base_seed": 42,
                     "internal": {"individual": records, "mean": {"r2": 0.5}},
                     "external": {"individual": records, "mean": {"r2": 0.5}}}
        self.summary = self.root / "rf_performance.json"
        self.summary.write_text(json.dumps(self.data))
        paths = ["last_20pct_pred.csv.gz", "last_20pct_pred_all_repeats.csv.gz"]
        for i in range(1, 4):
            prefix = f"repeats/repeat_{i:03d}/"
            paths.extend(prefix + name for name in (
                "external_preds.csv.gz", "training_data/BP_random_forest.pkl.gz",
                "training_data/split_train_ids.csv", "training_data/split_validation_ids.csv"))
        for name in paths:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"saved")

    def complete(self, repeats=3, seed=42):
        return completedPredictionRun(self.root, "random_forest", "BP", repeats, seed)

    def test_complete_legacy_and_larger_request(self):
        self.assertTrue(self.complete())
        self.assertTrue(self.complete(repeats=1))
        self.assertFalse(self.complete(repeats=4))
        self.assertFalse(self.complete(seed=43))

    def test_missing_repeat_output(self):
        (self.root / "repeats/repeat_003/external_preds.csv.gz").unlink()
        self.assertFalse(self.complete())

    def test_incomplete_current_summary_does_not_use_legacy(self):
        (self.root / "random_forest_performance.json").write_text("{}")
        self.assertFalse(self.complete())

    def test_missing_record_and_corrupt_summary(self):
        self.data["external"]["individual"] = self.data["external"]["individual"][:2]
        self.summary.write_text(json.dumps(self.data))
        self.assertFalse(self.complete())
        self.summary.write_text("{")
        self.assertFalse(self.complete())


if __name__ == "__main__":
    unittest.main()
