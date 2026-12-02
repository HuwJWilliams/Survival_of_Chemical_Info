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
        key: value
        for key, value in data.get(split, {}).get("mean", {}).items()
        if isinstance(value, (int, float)) and math.isfinite(value)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results",
        help="Results directory (default: project results/)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "mordred_ablation_plots",
    )
    parser.add_argument("--split", choices=("external", "internal"), default="external")
    parser.add_argument(
        "--metric", default="r_pearson", help="Performance metric to plot (default: r2)"
    )
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        parser.error(f"Results directory does not exist: {args.results_dir}")
    by_property = {}
    ablation_names = set()
    full_paths = sorted(
        args.results_dir.glob("*_predictions/molformer-dc/random_forest/rf_performance.json")
    )
    if not full_paths:
        parser.exit(
            1, f"No full Mordred RF performance files found under {args.results_dir}\n"
        )
    for full_path in full_paths:
        rf_dir = full_path.parent
        ablations = sorted(
            rf_dir.glob(
                #"additional_features/mordred__exclude-groups-*/random_forest_performance.json"
                "additional_features/mordred__groups-*/random_forest_performance.json"
            )
        )
        if not ablations:
            print(f"Skipping {rf_dir}: no group ablations")
            continue
        runs = [("Full Mordred", full_path)] + [
            (path.parent.name.removeprefix("mordred__exclude-groups-"), path)
            for path in ablations
        ]
        endpoint = rf_dir.parents[1].name.removesuffix("_predictions")
        by_property[endpoint] = {}
        for label, path in runs:
            value = load_metrics(path, args.split).get(args.metric)
            if value is not None:
                by_property[endpoint][label] = value
                if label != "Full Mordred":
                    ablation_names.add(label)
        if "Full Mordred" not in by_property[endpoint]:
            print(
                f"Skipping {endpoint}: missing {args.split} {args.metric} for full Mordred"
            )
            del by_property[endpoint]
    if not by_property:
        parser.exit(1, f"No comparable {args.split} {args.metric} results found\n")
    properties = sorted(by_property)
    labels = ["Full Mordred", *sorted(ablation_names)]
    width = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(max(12, len(properties) * 1.5), 7))
    for index, label in enumerate(labels):
        positions = [i - 0.4 + width * (index + 0.5) for i in range(len(properties))]
        heights = [by_property[prop].get(label, float("nan")) for prop in properties]
        ax.bar(positions, heights, width=width, label=label)
    ax.set_xticks(range(len(properties)), properties, rotation=45, ha="right")
    ax.set_ylabel(args.metric)
    ax.set_title(
        f"Mordred group ablation: {args.split} {args.metric} (mean across repeats)"
    )
    ax.legend(title="Removed group", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.split}_{args.metric}_by_property.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved grouped plot for {len(properties)} properties to {output}")

    difference_labels = sorted(ablation_names)
    if difference_labels:
        width = 0.8 / len(difference_labels)
        fig, ax = plt.subplots(figsize=(max(12, len(properties) * 1.5), 7))
        for index, label in enumerate(difference_labels):
            positions = [
                i - 0.4 + width * (index + 0.5)
                for i in range(len(properties))
            ]
            differences = [
                by_property[prop]["Full Mordred"] - by_property[prop][label]
                if label in by_property[prop] else float("nan")
                for prop in properties
            ]
            ax.bar(positions, differences, width=width, label=label)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(properties)), properties, rotation=45, ha="right")
        ax.set_ylabel(f"Full Mordred − excluded group ({args.metric})")
        ax.set_title(f"Effect of removing Mordred groups: {args.split} {args.metric}")
        ax.legend(title="Removed group", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        difference_output = args.output_dir / f"{args.split}_{args.metric}_difference_by_property.png"
        fig.savefig(difference_output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved difference plot to {difference_output}")


if __name__ == "__main__":
    main()
