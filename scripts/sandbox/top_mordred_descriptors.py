"""Rank saved single-property RF importances, without fitting new models.

Usage: python scripts/sandbox/top_mordred_descriptors.py --results-dir RESULTS
Scans Mordred *_feature_importance.csv files (or averaged feature_importance_df.csv).
Different model/experiment directories remain separate. Repeat files take priority
over an averaged file in the same experiment. Missing descriptors are not assigned
zero importance: only descriptors present in every repeat are ranked.
"""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


GROUPS = {
    "Autocorrelation": r"(?:AATS|ATS|AATSC|ATSC|MATS|GATS)\d+[a-z]+",
    "MoRSE": r"Mor\d+[a-z]*",
    "BCUT": r"BCUT.*",
    "PBF": r"PBF",
}


def descriptor_group(feature):
    name = feature.removesuffix("_mordred")
    for group, pattern in GROUPS.items():
        if re.fullmatch(pattern, name):
            return group
    return None


def rank_files(files, experiment, top_n):
    values = defaultdict(list)
    for path in files:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"Feature", "Importance"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Expected Feature and Importance columns: {path}")
            seen = set()
            for row in reader:
                feature = row["Feature"]
                if not descriptor_group(feature):
                    continue
                if feature in seen:
                    raise ValueError(f"Duplicate descriptor {feature}: {path}")
                seen.add(feature)
                value = float(row["Importance"])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid importance for {feature}: {path}")
                values[feature].append(value)
    complete = {name: scores for name, scores in values.items() if len(scores) == len(files)}
    excluded = len(values) - len(complete)
    print(f"{experiment}: {len(files)} input files; {len(complete)} matching descriptors; "
          f"{excluded} omitted because absent in some files")
    rows = []
    for scope in [*GROUPS, "All_four_groups"]:
        names = [name for name in complete
                 if scope == "All_four_groups" or descriptor_group(name) == scope]
        names.sort(key=lambda name: (-mean(complete[name]), name))
        if not names:
            print(f"  {scope}: no matching descriptors in saved model importances")
        for rank, name in enumerate(names[:top_n], 1):
            scores = complete[name]
            rows.append(dict(experiment=experiment, scope=scope, rank=rank,
                             group=descriptor_group(name), descriptor=name,
                             mean_importance=mean(scores),
                             std_importance=stdev(scores) if len(scores) > 1 else "",
                             n_files=len(scores)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).parent / "mordred_descriptor_rankings")
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()
    if not args.results_dir.is_dir() or args.top_n < 1:
        parser.error("Provide an existing results directory and positive --top-n")
    experiments = defaultdict(list)
    averaged = {}
    for path in sorted(args.results_dir.rglob("*.csv")):
        if "mordred" not in str(path).lower():
            continue
        if path.name != "feature_importance_df.csv" and not path.name.endswith("_feature_importance.csv"):
            continue
        parent = path.parent
        if parent.name.startswith("repeat_") and parent.parent.name == "repeats":
            parent = parent.parent.parent
        if path.name == "feature_importance_df.csv":
            averaged[parent] = path
        else:
            experiments[parent].append(path)
    for parent, path in averaged.items():
        if parent not in experiments:
            experiments[parent] = [path]
    if not experiments:
        parser.exit(1, f"No Mordred feature-importance CSVs found under {args.results_dir}\n")
    rows, sources = [], {}
    for parent, files in sorted(experiments.items()):
        experiment = str(parent.relative_to(args.results_dir))
        sources[experiment] = [str(path.resolve()) for path in files]
        rows.extend(rank_files(files, experiment, args.top_n))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "top_descriptors.csv"
    fields = ["experiment", "scope", "rank", "group", "descriptor", "mean_importance",
              "std_importance", "n_files"]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    import json
    (args.output_dir / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} ranking rows to {output}")


if __name__ == "__main__":
    main()
