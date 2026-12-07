"""Boxplots, scatter plots, and heatmaps of paired descriptor-group effects."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

from plot_mordred_ablation import EXCLUDED_PROPERTIES, load_metrics
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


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
        if rf_dir.parents[1].name.removesuffix("_predictions") in EXCLUDED_PROPERTIES:
            continue
        baseline_dir = rf_dir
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
        ax.set_yticks(range(len(groups)), groups)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(f"Change in {metric}: ablation minus baseline")
        ax.grid(axis="x", alpha=0.2)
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
    plot_property_effects(rows, output_dir, split, metric, feature_set)
    plot_effect_heatmaps(rows, output_dir, split, metric, feature_set)


def plot_property_effects(rows, output_dir, split, metric, feature_set):
    """Show each property's paired effect using the boxplot's group ordering."""
    properties = sorted({row["property"] for row in rows})
    modes = [mode for mode in ("add", "remove") if any(r["mode"] == mode for r in rows)]
    max_groups = max(len({r["group"] for r in rows if r["mode"] == mode})
                     for mode in modes)
    palette = plt.get_cmap("tab20" if len(properties) <= 20 else "turbo")
    colors = {prop: palette(index if len(properties) <= 20
                            else index / max(1, len(properties) - 1))
              for index, prop in enumerate(properties)}
    # Small, fixed vertical offsets make coincident values visible without changing x.
    offsets = {prop: 0.4 * (index / max(1, len(properties) - 1) - 0.5)
               if len(properties) > 1 else 0
               for index, prop in enumerate(properties)}
    fig, axes = plt.subplots(1, len(modes), squeeze=False,
                             figsize=(8 * len(modes), max(5, max_groups * 0.36 + 2)))
    for ax, mode in zip(axes[0], modes):
        mode_rows = [row for row in rows if row["mode"] == mode]
        grouped = {}
        for row in mode_rows:
            grouped.setdefault(row["group"], []).append(row["delta"])
        groups = sorted(grouped, key=lambda group: median(grouped[group]))
        positions = {group: index for index, group in enumerate(groups)}
        for prop in properties:
            points = [row for row in mode_rows if row["property"] == prop]
            ax.scatter([row["delta"] for row in points],
                       [positions[row["group"]] + offsets[prop] for row in points],
                       color=colors[prop], s=30, alpha=0.85, zorder=3)
        ax.set_yticks(range(len(groups)), groups)
        ax.set_ylim(-0.5, len(groups) - 0.5)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(f"Change in {metric}: ablation minus baseline")
        ax.grid(axis="x", alpha=0.2)
    handles = [Line2D([], [], marker="o", linestyle="none", color=colors[prop],
                      label=prop, alpha=0.85) for prop in properties]
    axes[0, -1].legend(handles=handles, title="Property", bbox_to_anchor=(1.02, 1),
                       loc="upper left")
    fig.tight_layout()
    output = output_dir / f"{feature_set}_{split}_{metric}_group_effect_scatter.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved property scatter plot to {output}")


def plot_effect_heatmaps(rows, output_dir, split, metric, feature_set):
    """Sort both axes by descending mean ablation-minus-baseline effect."""
    # Share a symmetric scale across modes, including when every delta is zero.
    limit = max(abs(row["delta"]) for row in rows) or 1.0
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#bdbdbd")
    for mode in ("add", "remove"):
        mode_rows = [row for row in rows if row["mode"] == mode]
        if not mode_rows:
            continue
        cells = {}
        for row in mode_rows:
            cells.setdefault((row["property"], row["group"]), []).append(row["delta"])
        # Average duplicate property/group records before averaging across properties.
        values = {key: mean(deltas) for key, deltas in cells.items()}
        grouped = {}
        by_property = {}
        for (prop, group), value in values.items():
            grouped.setdefault(group, []).append(value)
            by_property.setdefault(prop, []).append(value)
        groups = sorted(grouped, key=lambda group: (-mean(grouped[group]), group))
        properties = sorted(by_property, key=lambda prop: (-mean(by_property[prop]), prop))
        matrix = [[values.get((prop, group), float("nan")) for group in groups]
                  for prop in properties]
        fig, ax = plt.subplots(figsize=(max(10, len(groups) * 0.45 + 3),
                                        max(5, len(properties) * 0.4 + 2)))
        heatmap = ax.imshow(matrix, aspect="auto", interpolation="nearest",
                            cmap=cmap, vmin=-limit, vmax=limit)
        for row_index, prop in enumerate(properties):
            ranked_columns = sorted(
                (index for index, group in enumerate(groups) if (prop, group) in values),
                key=lambda index: (-values[prop, groups[index]], groups[index]),
            )[:5]
            for rank, column_index in enumerate(ranked_columns, start=1):
                value = values[prop, groups[column_index]]
                red, green, blue, _ = cmap(heatmap.norm(value))
                brightness = 0.299 * red + 0.587 * green + 0.114 * blue
                ax.text(column_index, row_index, str(rank), ha="center", va="center",
                        color="black" if brightness > 0.5 else "white",
                        fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(groups)), groups, rotation=90)
        ax.set_yticks(range(len(properties)), properties)
        ax.set_xlabel("Descriptor group (descending mean difference)")
        ax.set_ylabel("Property (descending mean difference)")
        fig.colorbar(heatmap, ax=ax, label=f"Change in {metric}: ablation minus baseline")
        if len(values) < len(groups) * len(properties):
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(facecolor="#bdbdbd", label="Missing result")],
                      loc="upper left", bbox_to_anchor=(0, 1.08), frameon=False)
        fig.tight_layout()
        output = output_dir / f"{feature_set}_{mode}_{split}_{metric}_group_effect_heatmap.png"
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved effect heatmap to {output}")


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
