"""Compare Mordred or MolFormer RF performance with descriptor-group experiments.

Run: python scripts/sandbox/plot_mordred_ablation.py
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# Ablation properties are named after result folders, not just configuration keys.
EXCLUDED_PROPERTIES = {
    "PKA_P1B",
    "PKA_P1A",
    "pka_paper1_basic",
    "pka_paper1_acidic",
}


def load_metrics(path, split):
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return {
        key: value
        for key, value in data.get(split, {}).get("mean", {}).items()
        if isinstance(value, (int, float)) and math.isfinite(value)
    }


def read_metric(path, split, metric):
    """Return a plottable value or a reason why it is unavailable."""
    if not path.is_file():
        return None, "missing performance file"
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        return None, f"cannot read performance file: {exc}"
    if not isinstance(data, dict) or not isinstance(data.get(split), dict):
        return None, f"missing or invalid {split} split"
    means = data[split].get("mean")
    if not isinstance(means, dict):
        return None, "missing or invalid mean metrics"
    if metric not in means:
        return None, "missing metric"
    value = means[metric]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"non-numeric metric: {value!r}"
    if not math.isfinite(value):
        return None, f"non-finite metric: {value}"
    return value, None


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
        "--feature-set",
        choices=(
            "mordred",
            "molformer",
            "molformer-dc",
            "molformer-ibm",
            "ft-scaffold-molformer-dc",
        ),
        default="mordred",
        help="Base feature directory; molformer aliases molformer-dc",
    )
    parser.add_argument(
        "--mode",
        choices=("add", "remove"),
        default=None,
        help="Default: remove for Mordred, add for MolFormer",
    )
    parser.add_argument(
        "--metric",
        default="r_pearson",
        help="Performance metric to plot (default: r_pearson)",
    )
    parser.add_argument(
        "--n-shown",
        type=int,
        default=5,
        help="Colour the top N performing groups per property and include them in the "
        "legend; others remain grey (default: 5; 0 highlights none).",
    )
    args = parser.parse_args()
    if args.n_shown < 0:
        parser.error("--n-shown must be non-negative")
    feature_set = (
        "molformer-dc" if args.feature_set == "molformer" else args.feature_set
    )
    mode = args.mode or ("remove" if feature_set == "mordred" else "add")
    group_prefix = (
        "mordred__exclude-groups-" if mode == "remove" else "mordred__groups-"
    )
    group_label = "Removed group" if mode == "remove" else "Added group"
    baseline_label = "Full Mordred" if feature_set == "mordred" else feature_set
    output_prefix = f"{feature_set}_{mode}_{args.split}_{args.metric}"
    if not args.results_dir.is_dir():
        parser.error(f"Results directory does not exist: {args.results_dir}")
    by_property = {}
    ablation_names = set()
    rf_dirs = sorted(
        rf_dir
        for rf_dir in args.results_dir.glob(f"*_predictions/{feature_set}/random_forest")
        if rf_dir.parents[1].name.removesuffix("_predictions") not in EXCLUDED_PROPERTIES
    )
    if not rf_dirs:
        parser.exit(
            1,
            f"No {feature_set} RF result directories found under {args.results_dir}\n",
        )
    # Infer expected groups from directories, including unfinished runs.
    expected_groups = sorted(
        {
            path.name.removeprefix(group_prefix)
            for rf_dir in rf_dirs
            for path in (rf_dir / "additional_features").glob(f"{group_prefix}*")
            if path.is_dir()
        }
    )
    missing = []
    for rf_dir in rf_dirs:
        baseline_dir = rf_dir
        full_path = baseline_dir / "rf_performance.json"
        if not full_path.is_file():
            full_path = baseline_dir / "random_forest_performance.json"
        runs = [(baseline_label, full_path)] + [
            (
                group,
                rf_dir
                / "additional_features"
                / f"{group_prefix}{group}"
                / "random_forest_performance.json",
            )
            for group in expected_groups
        ]
        endpoint = rf_dir.parents[1].name.removesuffix("_predictions")
        by_property[endpoint] = {}
        for label, path in runs:
            value, reason = read_metric(path, args.split, args.metric)
            if reason:
                missing.append(
                    {
                        "property": endpoint,
                        "group": label,
                        "split": args.split,
                        "metric": args.metric,
                        "reason": reason,
                        "path": str(path),
                    }
                )
                print(
                    f"Missing {endpoint} / {label} / {args.split} {args.metric}: "
                    f"{reason} ({path})"
                )
            if value is not None:
                by_property[endpoint][label] = value
                if label != baseline_label:
                    ablation_names.add(label)
        if baseline_label not in by_property[endpoint]:
            print(
                f"Skipping {endpoint}: missing {args.split} {args.metric} for {baseline_label}"
            )
            del by_property[endpoint]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / f"{output_prefix}_missing_metrics.csv"
    with report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("property", "group", "split", "metric", "reason", "path"),
        )
        writer.writeheader()
        writer.writerows(missing)
    print(f"Found {len(missing)} unavailable metric values; report saved to {report}")
    if not expected_groups:
        print(
            "No group ablation directories found; expected groups cannot be inferred."
        )
    if not by_property:
        parser.exit(1, f"No comparable {args.split} {args.metric} results found\n")
    properties = sorted(by_property)
    labels = [baseline_label, *sorted(ablation_names)]
    lower_is_better = args.metric.lower() in {
        "rmse",
        "mse",
        "mae",
        "mape",
        "medae",
        "msle",
        "rmsle",
        "mean_squared_error",
        "root_mean_squared_error",
        "mean_absolute_error",
        "median_absolute_error",
        "mean_absolute_percentage_error",
        "mean_squared_log_error",
    }
    ranked_groups = {
        prop: sorted(
            (label for label in by_property[prop] if label != baseline_label),
            key=lambda label: (
                by_property[prop][label] * (1 if lower_is_better else -1),
                label,
            ),
        )
        for prop in properties
    }
    highlighted = {
        prop: set(groups[: args.n_shown]) for prop, groups in ranked_groups.items()
    }
    top_five_counts = {
        label: sum(label in groups[:5] for groups in ranked_groups.values())
        for label in ablation_names
    }
    key_groups = sorted(set().union(*highlighted.values()))
    palette = plt.get_cmap("tab20")
    # tab20 contains two grey entries; reserve grey for unhighlighted bars.
    highlight_colors = [
        palette(index) for index in range(palette.N) if index not in (14, 15)
    ]
    group_colors = {
        group: highlight_colors[index % len(highlight_colors)]
        for index, group in enumerate(key_groups)
    }

    def bar_style(label):
        if label == baseline_label:
            return {"color": "#333333", "label": label}
        return {
            "color": [
                group_colors[label] if label in highlighted[prop] else "#bdbdbd"
                for prop in properties
            ],
            "label": "_nolegend_",
        }

    # Explicit handles keep legend colours correct even when a group's first bar is grey.
    group_handles = [
        Patch(
            facecolor=group_colors[label], label=f"{label} ({top_five_counts[label]})"
        )
        for label in key_groups
    ]

    width = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(max(12, len(properties) * 1.5), 7))
    for index, label in enumerate(labels):
        positions = [i - 0.4 + width * (index + 0.5) for i in range(len(properties))]
        heights = [by_property[prop].get(label, float("nan")) for prop in properties]
        ax.bar(positions, heights, width=width, **bar_style(label))
    ax.set_xticks(range(len(properties)), properties, rotation=45, ha="right")
    ax.set_ylabel(args.metric)
    ax.set_title(
        f"{feature_set}, {mode} Mordred groups: {args.split} {args.metric} (mean across repeats)"
    )
    ax.legend(
        handles=[Patch(facecolor="#333333", label=baseline_label), *group_handles],
        title=group_label,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{output_prefix}_by_property.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved grouped plot for {len(properties)} properties to {output}")

    difference_labels = sorted(ablation_names)
    if difference_labels:
        width = 0.8 / len(difference_labels)
        fig, ax = plt.subplots(figsize=(max(12, len(properties) * 1.5), 7))
        for index, label in enumerate(difference_labels):
            positions = [
                i - 0.4 + width * (index + 0.5) for i in range(len(properties))
            ]
            differences = [
                (
                    (by_property[prop][baseline_label] - by_property[prop][label])
                    * (1 if mode == "remove" else -1)
                    if label in by_property[prop]
                    else float("nan")
                )
                for prop in properties
            ]
            ax.bar(positions, differences, width=width, **bar_style(label))
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(properties)), properties, rotation=45, ha="right")
        ax.set_ylabel(
            f"Baseline minus excluded-group model ({args.metric})"
            if mode == "remove"
            else f"Added-group model minus baseline ({args.metric})"
        )
        ax.set_title(
            f"{feature_set}: {mode} Mordred groups, {args.split} {args.metric}"
        )
        if group_handles:
            ax.legend(
                handles=group_handles,
                title=group_label,
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
            )
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        difference_output = (
            args.output_dir / f"{output_prefix}_difference_by_property.png"
        )
        fig.savefig(difference_output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved difference plot to {difference_output}")


if __name__ == "__main__":
    main()
