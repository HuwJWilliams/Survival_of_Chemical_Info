"""Compare saved ablation inputs and outputs without loading models or retraining."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def fingerprint(path):
    opener = gzip.open if path.suffix == ".gz" else open
    digest = hashlib.sha256()
    with opener(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_names(repeat):
    training = repeat / "training_data" / "training_features.csv.gz"
    if training.exists():
        with gzip.open(training, "rt", newline="") as handle:
            return tuple(next(csv.reader(handle))[1:])
    importance = sorted(repeat.glob("*_feature_importance.csv"))
    if importance:
        with importance[0].open(newline="") as handle:
            return tuple(sorted(row["Feature"] for row in csv.DictReader(handle)))
    return None


def audit(rf_dir):
    print(f"\n{rf_dir}")
    duplicates = defaultdict(lambda: defaultdict(list))
    runs = [rf_dir, *sorted((rf_dir / "additional_features").glob("mordred*"))]
    for run in runs:
        label = "baseline" if run == rf_dir else run.name
        performance = run / ("rf_performance.json" if run == rf_dir else "random_forest_performance.json")
        if run == rf_dir and not performance.exists():
            performance = run / "random_forest_performance.json"
        if not performance.exists():
            print(f"  {label}: no performance JSON found")
            continue
        data = json.loads(performance.read_text(encoding="utf-8"))
        print(f"  {label}: n_repeats={data.get('n_repeats', 'unknown')}, "
              f"base_seed={data.get('base_seed', 'unknown')}")
        for record in data.get("external", {}).get("individual", []):
            print(f"    recorded repeat={record.get('repeat')}, seed={record.get('seed')}, "
                  f"r_pearson={record.get('r_pearson')}, rmse={record.get('rmse')}")
        means = data.get("external", {}).get("mean")
        print(f"  {label}: external mean = {means}")
        if means:
            duplicates["external means"][json.dumps(means, sort_keys=True)].append(label)
        config = run / "additional_features_config.json"
        if config.exists():
            print(f"    config: {config.read_text(encoding='utf-8').strip()}")
        for repeat in sorted((run / "repeats").glob("repeat_*")):
            names = feature_names(repeat)
            if names is not None:
                added = sum(name.startswith("add_mordred_") for name in names)
                print(f"    {repeat.name}: {len(names)} features, {added} added Mordred features")
                duplicates[f"{repeat.name} feature names"][names].append(label)
            for category, relative in (
                ("training values", "training_data/training_features.csv.gz"),
                ("external predictions", "external_preds.csv.gz"),
                ("train IDs", "training_data/split_train_ids.csv"),
                ("test IDs", "training_data/split_validation_ids.csv"),
                ("hyperparameters", "training_data/best_params.json"),
            ):
                path = repeat / relative
                if path.exists():
                    duplicates[f"{repeat.name} {category}"][fingerprint(path)].append(label)
    for category, groups in duplicates.items():
        for labels in groups.values():
            if len(labels) > 1:
                print(f"  IDENTICAL {category}: {' | '.join(labels)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rf_dir", type=Path, help="One property's feature-set/random_forest directory")
    args = parser.parse_args()
    if not args.rf_dir.is_dir():
        parser.error(f"Directory does not exist: {args.rf_dir}")
    audit(args.rf_dir)


if __name__ == "__main__":
    main()
