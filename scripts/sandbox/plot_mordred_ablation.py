"""Compare full Mordred RF performance with descriptor-group ablations.

Run: python scripts/sandbox/plot_mordred_ablation.py
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(path, split):
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return {
        key: value for key, value in data.get(split, {}).get("mean", {}).items()
        if isinstance(value, (int, float)) and math.isfinite(value)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path(__file__).resolve().parents[2] / "results",
        help="Results directory (default: project results/)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "mordred_ablation_plots")
    parser.add_argument("--split", choices=("external", "internal"), default="external")
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        parser.error(f"Results directory does not exist: {args.results_dir}")
    made = 0
    for full_path in sorted(args.results_dir.glob("*_predictions/mordred/random_forest/random_forest_performance.json")):
        rf_dir = full_path.parent
        ablations = sorted(rf_dir.glob("additional_features/mordred__exclude-groups-*/random_forest_performance.json"))
        if not ablations:
            print(f"Skipping {rf_dir}: no group ablations")
            continue
        runs = [("Full Mordred", full_path)] + [
            (path.parent.name.removeprefix("mordred__exclude-groups-"), path) for path in ablations
        ]
        metrics = [(label, load_metrics(path, args.split)) for label, path in runs]
        names = sorted(set().union(*(values.keys() for _, values in metrics)))
        if not names:
            print(f"Skipping {rf_dir}: no {args.split} mean metrics")
            continue
        endpoint = rf_dir.parents[1].name.removesuffix("_predictions")
        destination = args.output_dir / endpoint
        destination.mkdir(parents=True, exist_ok=True)
        labels = [label for label, _ in metrics]
        for metric in names:
            values = [data.get(metric, float("nan")) for _, data in metrics]
            fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.7), 5))
            ax.bar(range(len(labels)), values, color=["#252f6b"] + ["#5aa6a0"] * (len(labels) - 1))
            ax.axhline(values[0], color="#252f6b", linestyle="--", linewidth=1)
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            ax.set_ylabel(metric)
            ax.set_title(f"{endpoint}: {args.split} {metric} (mean across repeats)")
            ax.grid(axis="y", alpha=0.2)
            fig.tight_layout()
            fig.savefig(destination / f"{args.split}_{metric}.png", dpi=180)
            plt.close(fig)
            made += 1
        print(f"{endpoint}: plotted {len(ablations)} ablations, {len(names)} metrics")
    print(f"Saved {made} plots under {args.output_dir}")


if __name__ == "__main__":
    main()
