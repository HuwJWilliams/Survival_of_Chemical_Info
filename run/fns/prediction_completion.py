"""Recognise complete saved prediction runs without loading feature data."""

import json
from pathlib import Path


def completedPredictionRun(out_dir, model_name, target_column, repeats, base_seed):
    """Require at least three repeats, matching seeds, metrics and saved outputs."""
    out_dir = Path(out_dir)
    minimum = max(3, repeats)
    candidates = [out_dir / f"{model_name}_performance.json"]
    if model_name == "random_forest":
        candidates.append(out_dir / "rf_performance.json")
    # A current summary takes precedence over an older legacy summary.
    summary = next((path for path in candidates if path.is_file()), None)
    if summary is None:
        return False
    try:
        data = json.loads(summary.read_text(encoding="utf-8"))
        count = data["n_repeats"]
        if not isinstance(count, int) or count < minimum or data["base_seed"] != base_seed:
            return False
        if data.get("model_name", model_name) != model_name:
            return False
        expected = {(i, base_seed + i - 1) for i in range(1, count + 1)}
        for split in ("external", "internal"):
            block = data[split]
            records = block["individual"]
            if not block["mean"] or len(records) != count:
                return False
            if {(r["repeat"], r["seed"]) for r in records} != expected:
                return False
            if any(not (set(r) - {"repeat", "seed"}) for r in records):
                return False
        required = [out_dir / "last_20pct_pred.csv.gz",
                    out_dir / "last_20pct_pred_all_repeats.csv.gz"]
        for i in range(1, count + 1):
            repeat_dir = out_dir / "repeats" / f"repeat_{i:03d}"
            required.extend([
                repeat_dir / "external_preds.csv.gz",
                repeat_dir / "training_data" / f"{target_column}_{model_name}.pkl.gz",
                repeat_dir / "training_data" / "split_train_ids.csv",
                repeat_dir / "training_data" / "split_validation_ids.csv",
            ])
        return all(path.is_file() and path.stat().st_size > 0 for path in required)
    except (OSError, ValueError, KeyError, TypeError):
        return False
