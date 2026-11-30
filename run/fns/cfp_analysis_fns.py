"""
Functions for Cross-Feature Prediction (CFP) Analysis
"""

# %% ===== Python Imports =====
import sys
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# %% ===== Project Imports & Pathing Setup =====
RUN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN_DIR / "config"))

from config import PATHING_JSON_PATH, SRC_DIR, CFP_ANALYSIS_METRICS

sys.path.insert(0, str(SRC_DIR / "pathing"))
from get_paths import getPaths

FULL_PATHING = getPaths(PATHING_JSON_PATH)

sys.path.insert(0, str(SRC_DIR / "visualisation"))
from vis import Visualise

sys.path.insert(0, str(SRC_DIR / "datasets"))
from group_descriptors import getGroups
from analyse_datasets import getLowVarianceColumns

v = Visualise(save_all=False)


# %% ===== Function Definitions =====
def resolveCFPDir(prediction_output_dirs: dict, result_dir: str, property_dataset: str):
    result_block = prediction_output_dirs[result_dir]

    is_nested = any(isinstance(v, dict) for v in result_block.values())

    if is_nested:
        if property_dataset not in result_block:
            raise KeyError(
                f"Property '{property_dataset}' not found under "
                f"prediction_output_dirs['{result_dir}']"
            )
        return result_block[property_dataset]

    return result_block


def listCFPExperiments(result_block: dict):
    is_nested = any(isinstance(v, dict) for v in result_block.values())

    if is_nested:
        return sorted(
            {
                exp
                for dataset_block in result_block.values()
                for exp in dataset_block.keys()
            }
        )

    return sorted(result_block.keys())


# cfp = listCFPExperiments(
#     FULL_PATHING["prediction_output_dirs"]["cross_feature_predictions"]
# )
# lcfp = listCFPExperiments(
#     FULL_PATHING["prediction_output_dirs"]["lipinski_cross_feature_predictions"]
# )
# unique_exp_names = sorted(set(cfp + lcfp))


def formatFeatureName(name: str) -> str:
    feature_name_map = {
        "rdkit": "RDKit",
        "mordred": "Mordred",
        "maccs": "MACCS",
        "morgan": "Morgan",
        "chemberta": "ChemBERTa",
        "chemberta-dc": "ChemBERTa-DC",
        "molformer-ibm": "MolFormer-IBM",
        "molformer-dc": "MolFormer-DC",
        "selformer": "SELFormer",
        "ft-scaffold-molformer-ibm": "Scaffold FT MolFormer-IBM",
        "ft-scaffold-molformer-dc": "Scaffold FT MolFormer-DC",
        "ft-scaffold-selformer": "Scaffold FT SELFormer",
        "ft-random-molformer-ibm": "Random FT MolFormer-IBM",
        "ft-random-molformer-dc": "Random FT MolFormer-DC",
        "ft-random-selformer": "Random FT SELFormer",
    }
    key = str(name).strip().lower()
    return feature_name_map.get(key, key.replace("-", " ").replace("_", " ").title())


def formatMetricName(name: str) -> str:
    metric_name = str(name).strip()
    prefix = ""
    if metric_name.startswith("avg_"):
        prefix = "Average "
        metric_name = metric_name[4:]
    metric_name = metric_name.replace("_", " ")
    metric_name_map = {
        "auc": "AUC",
        "auc ovr": "AUC OVR",
        "mcc": "MCC",
        "rmse": "RMSE",
        "r2": "R2",
        "ppv": "PPV",
        "npv": "NPV",
    }
    formatted = metric_name_map.get(metric_name.lower(), metric_name)
    return f"{prefix}{formatted}"


def formatCFPTitle(exp_name: str, metric: str) -> str:
    exp_parts = exp_name.split("_")
    pred = exp_parts[1] if len(exp_parts) > 1 else "unknown"
    tr = exp_parts[3] if len(exp_parts) > 3 else "unknown"
    return (
        f"{formatFeatureName(pred)} Predicted, "
        f"{formatFeatureName(tr)} Trained ({formatMetricName(metric)})"
    )


def plotGroupRadar(
    group_perf_by_task: dict[str, pd.DataFrame],
    plot_dir: str | Path,
    exp_name: str,
    task_type: str = "regression",
    dpi: int = 1200,
):
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    palette = sns.color_palette("tab10")
    c1, c2 = (
        (palette[0], palette[3])
        if task_type == "regression"
        else (palette[1], palette[4])
    )

    group_perf_df = group_perf_by_task.get(task_type)

    if group_perf_df is None:
        print(f"Skipping {task_type} radar: no grouped performance table.")
        return

    for val in CFP_ANALYSIS_METRICS[task_type]["radar_metrics"]:
        if val not in group_perf_df.columns:
            print(f"Skipping radar metric '{val}': column not found.")
            continue

        radar_df = group_perf_df[[val]].copy()
        radar_df[val] = pd.to_numeric(radar_df[val], errors="coerce")
        radar_df = radar_df.replace([float("inf"), float("-inf")], pd.NA)
        radar_df = radar_df.dropna(subset=[val])

        if radar_df.empty:
            print(f"Skipping radar metric '{val}': no finite values.")
            continue

        gr_title = formatCFPTitle(exp_name, val)

        v.plotGroupRadar(
            radar_df,
            title=gr_title,
            save_plot=True,
            save_path=plot_dir,
            save_fname=f"{exp_name}_group_radar_{task_type}_{val}",
            dpi=dpi,
            c1=c1,
            c2=c2,
        )

    return


def getTaskGroupPerf(
    df: pd.DataFrame,
    group_map: dict[str, list[str]],
    excl_cols: list[str],
    save_dir: str | Path,
):
    """Recalculate task summaries from current results and overwrite saved CSVs."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    group_perf_by_task = {}

    for task_name, task_cfg in CFP_ANALYSIS_METRICS.items():
        metrics = [
            metric for metric in task_cfg["group_metrics"] if metric in df.columns
        ]
        output_path = save_dir / f"{task_name}_group_perf.csv"
        # Clear stale summaries even when the current selection has no usable rows.
        pd.DataFrame(columns=[f"avg_{metric}" for metric in metrics]).to_csv(
            output_path
        )

        if not metrics:
            print(f"Skipping grouped performance for {task_name}: no metric columns.")
            continue

        if "task_type" in df.columns:
            task_df = df.loc[df["task_type"] == task_name].copy()
        else:
            task_df = df.copy()

        if task_df.empty:
            print(f"Skipping grouped performance for {task_name}: no rows.")
            continue

        task_df[metrics] = task_df[metrics].apply(pd.to_numeric, errors="coerce")
        task_df[metrics] = task_df[metrics].replace(
            [float("inf"), float("-inf")], float("nan")
        )
        valid_group_map = {
            group: [
                desc
                for desc in descs
                if desc in task_df.index and desc not in excl_cols
            ]
            for group, descs in group_map.items()
        }
        for group, members in valid_group_map.items():
            if not members:
                present = [desc for desc in group_map[group] if desc in task_df.index]
                reason = "all members excluded" if present else "no matching task rows"
                print(f"Omitting {task_name} group '{group}': {reason}.")
        valid_group_map = {
            group: descs for group, descs in valid_group_map.items() if descs
        }

        if not valid_group_map:
            print(
                f"Skipping grouped performance for {task_name}: "
                "no descriptor groups matched task rows."
            )
            continue

        gp_df = v.computeGroupPerf(
            data=task_df,
            descriptor_groups=valid_group_map,
            metrics=metrics,
            exclude=excl_cols,
        )

        if gp_df.empty:
            print(f"Skipping grouped performance for {task_name}: empty result.")
            continue

        gp_df.to_csv(output_path)
        print(f"Recalculated grouped performance: {output_path}")
        group_perf_by_task[task_name] = gp_df

    return group_perf_by_task


def plotGroupMemberBars(
    df: pd.DataFrame,
    group_name: str,
    group_members: list[str],
    exp_name: str,
    group_map: dict[str, list[str]],
    plot_dir: str | Path,
):
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    exp_parts = exp_name.split("_")
    pred = exp_parts[1] if len(exp_parts) > 1 else "unknown"

    title = f"{formatCFPTitle(exp_name, group_name)}"

    for task_name, task_cfg in CFP_ANALYSIS_METRICS.items():
        print(f"Task: {task_name}")

        if "task_type" not in df.columns:
            print("Skipping: dataframe does not contain a 'task_type' column.")
            continue

        task_df = df.loc[df["task_type"] == task_name].copy()

        if task_df.empty:
            print(f"Skipping task '{task_name}': no rows found.")
            continue

        metric_col = task_cfg["metric"]

        if metric_col not in task_df.columns:
            print(f"Skipping task '{task_name}': metric '{metric_col}' not found.")
            continue

        present_members = [m for m in group_members if m in task_df.index]
        print(f"Present members:\n{present_members}")

        if not present_members:
            print(
                f"Skipping group '{group_name}': no members found in dataframe index."
            )
            continue

        finite_vals = (
            pd.to_numeric(task_df.loc[present_members, metric_col], errors="coerce")
            .replace([float("inf"), float("-inf")], pd.NA)
            .dropna()
        )

        if finite_vals.empty:
            print(
                f"Skipping group '{group_name}' for metric '{metric_col}': "
                "no finite values."
            )
            continue

        try:
            v.plotMemberBar(
                perf_df=task_df,
                group_map=group_map,
                group_name=group_name,
                value_col=metric_col,
                title=title,
                save_plot=True,
                save_path=plot_dir,
                save_fname=(
                    f"{exp_name}_{group_name}_{pred}_bar_"
                    f"{task_cfg['member_suffix']}"
                ),
                error_col=f"{metric_col}_std",
            )

        except ValueError as e:
            print(
                f"Skipping group '{group_name}' for metric '{metric_col}' "
                f"due to plotting error: {e}"
            )


def plotFullTaskBar(
    df: pd.DataFrame,
    plot_dir: str | Path,
    exp_name: str,
    dpi: int = 1200,
    show_std: bool = True,
):
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    for task_name, task_cfg in CFP_ANALYSIS_METRICS.items():
        print(f"Task: {task_name}")

        if "task_type" not in df.columns:
            print("Skipping: dataframe does not contain a 'task_type' column.")
            continue

        task_df = df.loc[df["task_type"] == task_name].copy()

        if task_df.empty:
            print(f"Skipping task '{task_name}': no rows found.")
            continue

        metric_col = task_cfg["metric"]

        if metric_col not in task_df.columns:
            print(f"Skipping task '{task_name}': metric '{metric_col}' not found.")
            continue

        task_df[metric_col] = pd.to_numeric(task_df[metric_col], errors="coerce")
        task_df = task_df.replace([float("inf"), float("-inf")], pd.NA)
        task_df = task_df.dropna(subset=[metric_col])

        if task_df.empty:
            print(f"Skipping task '{task_name}': no finite values for {metric_col}.")
            continue

        task_df = task_df.sort_values(metric_col, ascending=False)

        # Optional error bars from the across-resample standard deviation
        yerr = None
        if show_std:
            std_col = f"{metric_col}_std"
            if std_col in task_df.columns:
                std_vals = pd.to_numeric(task_df[std_col], errors="coerce")
                if std_vals.notna().any():  # all NaN when n_resamples == 1
                    yerr = std_vals.fillna(0).to_numpy()
                else:
                    print(f"'{std_col}' is all NaN; plotting without error bars.")
            else:
                print(f"No '{std_col}' column found; plotting without error bars.")

        title = formatCFPTitle(exp_name, metric_col)

        plt.figure(figsize=(12, 6))
        plt.bar(
            task_df.index.astype(str),
            task_df[metric_col],
            yerr=yerr,
            capsize=2 if yerr is not None else 0,
            error_kw={"elinewidth": 0.8, "ecolor": "black"},
        )
        plt.xlabel("Feature")
        plt.ylabel(f"{metric_col} (± SD)" if yerr is not None else metric_col)
        plt.title(title)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        suffix = "_std" if yerr is not None else ""
        save_path = (
            plot_dir / f"{exp_name}_full_task_bar_{task_name}_{metric_col}{suffix}.png"
        )
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close()

        print(f"Saved full task bar to: {save_path}")


def plotGroupTaskFractionBars(
    summary_df: pd.DataFrame,
    plot_dir: str | Path,
    exp_name: str,
    threshold: float = 0.7,
    dpi: int = 1200,
):
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    threshold_label = str(threshold).replace(".", "p")

    for task_name, task_df in summary_df.groupby("task"):
        if task_df.empty:
            continue

        metric = task_df["metric"].iloc[0]
        plot_df = task_df.sort_values(
            ["n_group_low", "n_group_task_descriptors"],
            ascending=[False, False],
        )

        y_pos = range(len(plot_df))
        fig_height = max(4, 0.4 * len(plot_df) + 1.5)
        fig, ax = plt.subplots(figsize=(10, fig_height))

        ax.barh(
            y_pos,
            plot_df["n_group_low"],
            color="#b94a48",
            label=f"{metric} <= {threshold}",
        )
        ax.barh(
            y_pos,
            plot_df["n_group_high"],
            left=plot_df["n_group_low"],
            color="#4f8a8b",
            label=f"{metric} > {threshold}",
        )

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(plot_df["descriptor_group"])
        ax.invert_yaxis()
        ax.set_xlabel("Number of descriptors")
        ax.set_ylabel("Feature group")
        ax.set_title(formatCFPTitle(exp_name, metric))
        ax.legend(loc="lower right")

        for i, (_, row) in enumerate(plot_df.iterrows()):
            total = int(row["n_group_task_descriptors"])
            low = int(row["n_group_low"])
            if total > 0:
                ax.text(total + 0.1, i, f"{low}/{total}", va="center", fontsize=8)

        max_total = plot_df["n_group_task_descriptors"].max()
        ax.set_xlim(0, max_total * 1.15 if max_total else 1)
        plt.tight_layout()

        save_path = (
            plot_dir
            / f"{exp_name}_group_task_fraction_{task_name}_lt{threshold_label}.png"
        )
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved group-task fraction bar plot to: {save_path}")


def plotGroupTaskFractionSummary(
    df: pd.DataFrame,
    group_map: dict[str, list[str]],
    exp_name: str,
    plot_dir: str | Path,
    threshold: float = 0.7,
    excl_cols: list[str] | None = None,
    dpi: int = 1200,
):
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    excl_cols = set(excl_cols or [])
    rows = []

    for task_name, task_cfg in CFP_ANALYSIS_METRICS.items():
        metric = task_cfg["metric"]

        if "task_type" not in df.columns:
            print("Skipping group task fraction summary: no task_type column.")
            continue

        task_df = df.loc[df["task_type"] == task_name].copy()

        if task_df.empty:
            print(f"Skipping group task fraction summary for {task_name}: no rows.")
            continue

        if metric not in task_df.columns:
            print(f"Skipping group task fraction summary for {task_name}: no {metric}.")
            continue

        values = pd.to_numeric(task_df[metric], errors="coerce")
        values = values.replace([float("inf"), float("-inf")], pd.NA)
        values = values.groupby(values.index).mean()

        valid_descriptors = [
            idx
            for idx, val in values.items()
            if str(idx) not in excl_cols and pd.notna(val)
        ]

        total_task_descriptors = len(valid_descriptors)

        if total_task_descriptors == 0:
            print(
                f"Skipping group task fraction summary for {task_name}: "
                "no valid descriptors."
            )
            continue

        valid_descriptor_index = pd.Index(valid_descriptors)

        for group_name, group_members in group_map.items():
            present_members = [
                desc for desc in group_members if desc in valid_descriptor_index
            ]

            if not present_members:
                continue

            member_values = values.reindex(present_members)

            n_group_task = len(present_members)
            n_low = int((member_values <= threshold).sum())
            n_high = n_group_task - n_low

            rows.append(
                {
                    "task": task_name,
                    "task_type": task_name,
                    "metric": metric,
                    "descriptor_group": group_name,
                    "n_total_task_descriptors": total_task_descriptors,
                    "n_group_task_descriptors": n_group_task,
                    "n_group_low": n_low,
                    "n_group_high": n_high,
                    "fraction_group_total": n_group_task / total_task_descriptors,
                    "fraction_group_low": n_low / total_task_descriptors,
                    "fraction_group_high": n_high / total_task_descriptors,
                    "low_threshold": threshold,
                }
            )

    summary_df = pd.DataFrame(rows)

    if summary_df.empty:
        print("No group-task fraction summary data generated.")
        return summary_df

    summary_df = summary_df.sort_values(
        ["task", "fraction_group_total"],
        ascending=[True, False],
    )

    threshold_label = str(threshold).replace(".", "p")
    summary_path = (
        plot_dir / f"{exp_name}_group_fraction_lt{threshold_label}_summary.csv"
    )
    summary_df.to_csv(summary_path, index=False)

    print(f"Saved group-task fraction summary to: {summary_path}")

    plotGroupTaskFractionBars(
        summary_df=summary_df,
        plot_dir=plot_dir,
        exp_name=exp_name,
        threshold=threshold,
        dpi=dpi,
    )

    return summary_df


def resolveCFPPerformancePath(exp_dir, experiment, model_name=None):
    """Prefer isolated model results, with fallback to legacy shared tables."""
    exp_dir = Path(exp_dir)
    if model_name is not None:
        model_path = exp_dir / model_name / f"{experiment}.csv"
        if model_path.exists():
            return model_path
    elif any(exp_dir.glob(f"*/{experiment}.csv")):
        raise ValueError("Select model-specific results with --model-name")
    legacy_path = exp_dir / f"{experiment}.csv"
    if not legacy_path.exists():
        raise FileNotFoundError(
            f"No results found for {experiment}, model={model_name}, in {exp_dir}"
        )
    return legacy_path


def selectModelPerformance(
    performance_df: pd.DataFrame,
    model_name: str | None = None,
    performance_path: str | Path | None = None,
) -> pd.DataFrame:
    """Filter shared tables, or accept unlabelled tables in a model directory."""
    if "model" not in performance_df.columns:
        if model_name is not None:
            if (
                performance_path is None
                or Path(performance_path).parent.name != model_name
            ):
                raise ValueError(
                    "Performance table has no model column to filter; "
                    f"unlabelled results must be in a '{model_name}' subdirectory "
                    "when selecting that model"
                )
        return performance_df

    if model_name is None:
        models = performance_df["model"].dropna().unique()
        if len(models) > 1:
            raise ValueError(
                f"Performance table contains multiple models {models.tolist()}; "
                "select one with --model-name"
            )
        return performance_df

    selected = performance_df.loc[performance_df["model"] == model_name]
    if selected.empty:
        raise ValueError(f"No results found for model '{model_name}'")
    return selected


def averageExperimentPerformance(
    exp_list: list[str],
    cfp_dir: dict[str, str | Path],
    model_name: str | None = None,
):
    """
    Average performance tables across multiple CFP experiments.

    Assumes experiment names follow:
        ..._{pred}_..._{train}_...

    Saves:
        pred_{pred}_tr_avg/pred_{pred}_tr_avg.csv
        pred_{pred}_tr_avg/averaged_feature_sets.txt
    """

    if not exp_list:
        raise ValueError("No experiments provided for averaging.")

    exp_parts = [exp.split("_") for exp in exp_list]

    preds = [parts[1] if len(parts) > 1 else "unknown" for parts in exp_parts]
    trains = [parts[3] if len(parts) > 3 else "unknown" for parts in exp_parts]

    unique_preds = sorted(set(preds))

    if len(unique_preds) != 1:
        raise ValueError(
            "Cannot average experiments with different prediction targets. "
            f"Found predicted feature sets: {unique_preds}"
        )

    pred = unique_preds[0]
    avg_exp_name = f"pred_{pred}_tr_avg"
    if model_name is not None:
        avg_exp_name = f"{avg_exp_name}_{model_name}"

    first_exp_dir = Path(cfp_dir[exp_list[0]])
    avg_dir = first_exp_dir.parent / avg_exp_name
    avg_dir.mkdir(parents=True, exist_ok=True)

    dfs = []

    for exp in exp_list:
        exp_dir = Path(cfp_dir[exp])
        exp_path = resolveCFPPerformancePath(exp_dir, exp, model_name)

        if not exp_path.exists():
            raise FileNotFoundError(f"Could not find experiment file: {exp_path}")

        exp_df = selectModelPerformance(
            pd.read_csv(exp_path, index_col=0),
            model_name=model_name,
            performance_path=exp_path,
        )
        dfs.append(exp_df)

    combined_df = pd.concat(
        dfs,
        keys=exp_list,
        names=["experiment", "descriptor"],
    )

    numeric_cols = combined_df.select_dtypes(include="number").columns.tolist()
    non_numeric_cols = [col for col in combined_df.columns if col not in numeric_cols]

    avg_numeric_df = combined_df.groupby(level="descriptor")[numeric_cols].mean()

    def _first_non_null(series: pd.Series):
        series = series.dropna()
        return series.iloc[0] if not series.empty else pd.NA

    if non_numeric_cols:
        avg_non_numeric_df = combined_df.groupby(level="descriptor")[
            non_numeric_cols
        ].agg(_first_non_null)
        avg_df = avg_numeric_df.join(avg_non_numeric_df)
    else:
        avg_df = avg_numeric_df

    # Restore column order as much as possible
    original_cols = dfs[0].columns.tolist()
    ordered_cols = [col for col in original_cols if col in avg_df.columns]
    avg_df = avg_df[ordered_cols]

    avg_csv_path = avg_dir / f"{avg_exp_name}.csv"
    avg_df.to_csv(avg_csv_path)

    txt_path = avg_dir / "averaged_feature_sets.txt"

    with open(txt_path, "w") as f:
        f.write(f"Averaged experiment name: {avg_exp_name}\n")
        f.write(f"Predicted feature set: {pred}\n\n")

        f.write("Training feature sets averaged:\n")
        for train in trains:
            f.write(f"- {train}\n")

        f.write("\nExperiments averaged:\n")
        for exp in exp_list:
            f.write(f"- {exp}\n")

    print(f"Saved averaged performance table to: {avg_csv_path}")
    print(f"Saved averaged feature-set list to: {txt_path}")

    return avg_df, avg_dir, avg_exp_name, pred, trains


def runCFPAnalysisForPerformanceDF(
    exp_perf_df: pd.DataFrame,
    pred_ft_df: pd.DataFrame,
    pred: str,
    exp_name: str,
    exp_dir: str | Path,
    args,
):
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Getting target columns with low variance or non-numeric values
    low_var_cols = getLowVarianceColumns(
        pred_ft_df,
        threshold=args.var_threshold,
    )

    non_numeric_cols = pred_ft_df.select_dtypes(exclude="number").columns.tolist()

    excl_cols = low_var_cols.copy() if args.exclude_low_var else []

    excl_cols.extend(col for col in non_numeric_cols if col not in excl_cols)

    if args.skip_cols:
        excl_cols.extend(col for col in args.skip_cols if col not in excl_cols)

    with open(exp_dir / "low_variance_columns.txt", "w") as f:
        for col in low_var_cols:
            f.write(f"{col}\n")

    with open(exp_dir / "excluded_columns.txt", "w") as f:
        for col in excl_cols:
            f.write(f"{col}\n")

    group_map = getGroups(pred)

    group_perf_by_task = getTaskGroupPerf(
        df=exp_perf_df,
        group_map=group_map,
        excl_cols=excl_cols,
        save_dir=exp_dir,
    )

    plotGroupRadar(
        group_perf_by_task=group_perf_by_task,
        plot_dir=exp_dir,
        exp_name=exp_name,
        task_type=args.radar_task,
        dpi=args.dpi,
    )

    if not args.skip_group_member_bars:
        for group_name, group_members in group_map.items():
            plotGroupMemberBars(
                df=exp_perf_df,
                group_members=group_members,
                group_name=group_name,
                group_map=group_map,
                plot_dir=exp_dir,
                exp_name=exp_name,
            )

    plotFullTaskBar(
        df=exp_perf_df,
        plot_dir=exp_dir,
        exp_name=exp_name,
        dpi=args.dpi,
    )

    plotGroupTaskFractionSummary(
        df=exp_perf_df,
        group_map=group_map,
        exp_name=exp_name,
        plot_dir=exp_dir,
        threshold=0.7,
        excl_cols=excl_cols,
        dpi=args.dpi,
    )

    return excl_cols
