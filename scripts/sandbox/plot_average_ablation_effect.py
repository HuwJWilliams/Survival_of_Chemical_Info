"""Boxplots of paired descriptor-group effects across properties."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

from plot_mordred_ablation import load_metrics
import matplotlib.pyplot as plt


def performance_path(folder, baseline=False):
    names = ("rf_performance.json", "random_forest_performance.json") if baseline else (
        "random_forest_performance.json", "rf_performance.json"
    )
    for name in names:
        path = folder / name
        if path.is_file():
            return path
    return None


def collect_effects(results_dir, feature_set, mode, split, metric):
    rows = []
    prefix = "mordred__groups-" if mode == "add" else "mordred__exclude-groups-"
    for rf_dir in sorted(results_dir.glob(f"*_predictions/{feature_set}/random_forest")):
        baseline_dir = rf_dir
        if mode == "remove" and feature_set != "mordred":
            baseline_dir = rf_dir / "additional_features" / "mordred"
        baseline_path = performance_path(baseline_dir, baseline=True)
        if baseline_path is None:
            print(f"Skipping {mode}: missing baseline in {baseline_dir}")
            continue
        baseline = load_metrics(baseline_path, split).get(metric)
        if baseline is None:
            print(f"Skipping {baseline_path}: missing {split} {metric}")
            continue
        for folder in sorted((rf_dir / "additional_features").glob(f"{prefix}*")):
            group = folder.name.removeprefix(prefix)
            config_path = folder / "additional_features_config.json"
            if config_path.is_file():
                config = json.loads(config_path.read_text(encoding="utf-8"))
                key = "feature_group" if mode == "add" else "exclude_feature_group"
                groups = config.get(key, [])
                groups = [groups] if isinstance(groups, str) else groups
                opposite = "exclude_feature_group" if mode == "add" else "feature_group"
                if (config.get("feature_set") != "mordred" or len(groups) != 1
                        or config.get(opposite) or config.get("individual_features")):
                    print(f"Skipping {folder}: not a single-group {mode} experiment")
                    continue
                group = groups[0]
            elif "__" in group or "-" in group:
                print(f"Skipping {folder}: ambiguous group without configuration")
                continue
            path = performance_path(folder)
            value = load_metrics(path, split).get(metric) if path else None
            if value is not None:
                rows.append({
                    "property": rf_dir.parents[1].name.removesuffix("_predictions"),
                    "mode": mode, "group": group, "baseline": baseline,
                    "ablation": value, "delta": value - baseline,
                    "baseline_path": str(baseline_path), "ablation_path": str(path),
                })
    return rows


def plot_effects(rows, output_dir, split, metric, feature_set):
    summaries = []
    modes = [m for m in ("add", "remove") if any(r["mode"] == m for r in rows)]
    max_groups = max(len({r["group"] for r in rows if r["mode"] == m}) for m in modes)
    fig, axes = plt.subplots(1, len(modes), squeeze=False,
                             figsize=(8 * len(modes), max(5, max_groups * 0.36 + 2)))
    for ax, mode in zip(axes[0], modes):
        grouped = {}
        for row in rows:
            if row["mode"] == mode:
                grouped.setdefault(row["group"], []).append(row["delta"])
        groups = sorted(grouped, key=lambda g: median(grouped[g]))
        ax.boxplot(
            [grouped[g] for g in groups],
            positions=list(range(len(groups))),
            vert=False, patch_artist=True, widths=0.6,
            boxprops={"facecolor": "#bdd7ee"},
            medianprops={"color": "#17365d", "linewidth": 1.5},
        )
        for group in groups:
            values = grouped[group]
            summaries.append({"mode": mode, "group": group, "n_properties": len(values),
                              "mean_delta": mean(values),
                              "median_delta": median(values),
                              "sd_across_properties": stdev(values) if len(values) > 1 else ""})
        ax.set_yticks(range(len(groups)), [f"{g} (n={len(grouped[g])})" for g in groups])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(f"Change in {metric}: ablation minus baseline")
        baseline_label = "base model" if mode == "add" else "model with full Mordred"
        ax.set_title(f"{'Adding' if mode == 'add' else 'Removing'} one group\nBaseline: {baseline_label}")
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle(f"{feature_set}: {split} effects across properties\n"
                 "Boxes: interquartile range; line: median; whiskers: 1.5 IQR")
    fig.tight_layout()
    stem = output_dir / f"{feature_set}_{split}_{metric}_group_effect_boxplot"
    fig.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    for suffix, records in (("_summary.csv", summaries), ("_by_property.csv", rows)):
        with Path(str(stem) + suffix).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(f"Saved {stem.with_suffix('.png')} and summary/per-property CSVs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "results")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).parent / "mordred_ablation_plots")
    parser.add_argument("--feature-set", default="molformer-dc")
    parser.add_argument("--mode", choices=("add", "remove", "both"), default="both")
    parser.add_argument("--split", choices=("external", "internal"), default="external")
    parser.add_argument("--metric", default="r_pearson")
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        parser.error(f"Results directory does not exist: {args.results_dir}")
    modes = ("add", "remove") if args.mode == "both" else (args.mode,)
    rows = [row for mode in modes for row in collect_effects(
        args.results_dir, args.feature_set, mode, args.split, args.metric)]
    if not rows:
        parser.exit(1, "No matched baseline/ablation metrics found.\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_effects(rows, args.output_dir, args.split, args.metric, args.feature_set)


if __name__ == "__main__":
    main()
