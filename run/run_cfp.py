"""
Script to train a configured model on one feature set to predict another
(e.g., train on ChemBERTa embeddings to predict RDKit descriptors)
"""

# %% ===== Python Imports =====
import argparse
import pandas as pd
from pathlib import Path
import sys
from glob import glob
import json
import numpy as np
from fns.cfp_selection_fns import selectReferenceIDs

# %% ===== Project Imports & Pathing Setup =====
RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_DIR / "config"))

from config import (
    SRC_DIR,
    SUPPORTED_FEATURE_SETS,
    PATHING_JSON_PATH,
    SUPPORTED_TARGET_SETS,
)

sys.path.insert(0, str(SRC_DIR / "models"))
from transfer_model import TL

sys.path.insert(0, str(SRC_DIR / "pathing"))
from get_paths import getPaths

FULL_PATHING = getPaths(PATHING_JSON_PATH)

sys.path.insert(0, str(SRC_DIR / "datasets"))
from feature_cleaning import cleanFeatureDF

FULL_PATHING = getPaths(PATHING_JSON_PATH)

# %% ===== Argument Parsing =====
parser = argparse.ArgumentParser(description="Generating cross-feature predictions")

parser.add_argument(
    "--train",
    required=True,
    choices=SUPPORTED_FEATURE_SETS,
    help="Features to train models on. Choices are:\n" f"{SUPPORTED_FEATURE_SETS}",
)

parser.add_argument(
    "--target",
    required=True,
    choices=SUPPORTED_FEATURE_SETS,
    help="Features to predict with models. Choices are:\n" f"{SUPPORTED_FEATURE_SETS}",
)

parser.add_argument("--property", default="all", choices=SUPPORTED_TARGET_SETS)

parser.add_argument(
    "--save-dir",
    default="cross_feature_predictions",
    help="Directory to save the results to",
)

parser.add_argument(
    "--model-name",
    type=str,
    default="random_forest",
    help="Model to train using the configured hyperparameters",
)

parser.add_argument(
    "--n-resamples", type=int, default=1, help="Number of resamples in the outer loop"
)

parser.add_argument(
    "--random-seed",
    type=int,
    default=None,
    help="Seed for reproducible splits and model fitting",
)

parser.add_argument(
    "--test-size",
    type=float,
    default=0.3,
    help="Fraction of the training set (0.3 = 30 %)",
)

parser.add_argument(
    "--skip-existing",
    action="store_true",
    help="Flag to skip already processed features",
)

parser.add_argument(
    "--reverse",
    action="store_true",
    help="Process target features in reverse column order (bottom up). "
    "Concurrent runs must use separate output directories to avoid overwriting results.",
)

parser.add_argument(
    "--save-models", action="store_true", help="Flag to save trained models"
)

parser.add_argument(
    "--shuffle-data",
    action="store_true",
    help="Flag to shuffle the data prior to training",
)

parser.add_argument(
    "--save-feat-imp", action="store_true", help="Flag to save feature importance data"
)

parser.add_argument(
    "--lipinski-mols",
    action="store_true",
    help="Flag to do cross-feature predictions on Lipinksi-fitting molecules only \
        (if created using join_all_target_molecule_datasets.py, otherwise it will crash)",
)

parser.add_argument(
    "--minimum-targs",
    type=int,
    default=1000,
    help="Minimum number of samples to train models",
)

parser.add_argument(
    "--target-n-jobs",
    type=int,
    default=10,
    help="Number of targets trained in parallel (one core each)",
)

parser.add_argument(
    "--recheck-task-type",
    action="store_true",
    help="With --skip-existing, re-run targets whose detected task type has changed "
    "(slower on resumed runs)",
)

parser.add_argument(
    "--trimmed-data-size", default=None, type=int, help="Final size of data"
)
reference_group = parser.add_mutually_exclusive_group()
reference_group.add_argument(
    "--reference-ids", type=Path,
    help="CSV with an ID column defining the molecule pool before size trimming. "
    "Every ID must exist in both input features and targets.",
)
reference_group.add_argument(
    "--reference-feature-set", choices=SUPPORTED_FEATURE_SETS,
    help="Recreate selection using this input feature set and the current target "
    "(e.g. maccs), then apply those selected IDs to the actual training features.",
)

args = parser.parse_args()
if args.trimmed_data_size is not None and args.trimmed_data_size < 1:
    parser.error("--trimmed-data-size must be positive")
train = args.train.lower()
target = args.target.lower()
identifier = f"pred_{target}_tr_{train}"

if args.lipinski_mols and args.property != "all":
    raise ValueError("--lipinski-mols cannot be used with a property-specific dataset.")
property_dataset = args.property.lower()
mols = "fit_lipinski" if args.lipinski_mols else property_dataset

full_feats = FULL_PATHING["full_features"][mols]

save_dir = args.save_dir
save_path = FULL_PATHING["prediction_output_dirs"][save_dir][property_dataset][
    identifier
]

model_name = args.model_name
save_path = save_path / model_name

# Loading relevant hyperparameters and saving to result path
hyperparameter_path = RUN_DIR / "model_hyperparameters.json"
with open(hyperparameter_path, "r") as f:
    hyperparameter_config = json.load(f)
if model_name not in hyperparameter_config:
    raise ValueError(f"No hyperparameters configured for model '{model_name}'")
hyper_params = hyperparameter_config[model_name]

save_path.mkdir(parents=True, exist_ok=True)
with open(save_path / f"{model_name}_hyperparameters.json", "w") as f:
    json.dump(hyper_params, f, indent=4)


# %% ===== Helper Functions =====
def getFeatureFiles(feature_path: str | Path) -> list[Path]:
    feature_path = Path(feature_path)

    if "*" not in str(feature_path):
        if not feature_path.exists():
            raise FileNotFoundError(f"Feature file not found: {feature_path}")
        return [feature_path]

    feature_files = [Path(file) for file in sorted(glob(str(feature_path)))]

    # Some older generated files are unbatched, e.g. name.csv instead of name_1.csv.
    if not feature_files and str(feature_path).endswith("_*.csv"):
        unbatched_path = Path(str(feature_path).replace("_*.csv", ".csv"))
        if unbatched_path.exists():
            feature_files = [unbatched_path]

    if not feature_files:
        raise FileNotFoundError(f"No feature files matched: {feature_path}")

    return feature_files


def loadAndCleanData(
    name: str,
    full_feats: dict,
    correlation_threshold: float | None = None,
) -> pd.DataFrame:
    if name not in full_feats:
        raise KeyError(f"{name} not found in full_features[{mols}]")

    feature_files = getFeatureFiles(full_feats[name])
    df = pd.concat(
        [pd.read_csv(file, index_col="ID", low_memory=False) for file in feature_files],
        axis=0,
    )

    df, clean_report = cleanFeatureDF(
        df,
        max_nan_fraction=0.10,
        drop_constant_cols=True,
        median_impute=False,
        correlation_threshold=correlation_threshold,
    )

    print(f"\nFeature cleaning report for {name}:")
    print(clean_report)
    print(f"Final shape: {df.shape}")

    return df


# %% ===== Running Cross-Feature Prediction Experiments =====
train_df = loadAndCleanData(train, full_feats=full_feats, correlation_threshold=None)

target_df = loadAndCleanData(target, full_feats=full_feats, correlation_threshold=None)

if args.reverse:
    target_df = target_df.iloc[:, ::-1]

if args.reference_ids is not None:
    train_ids, target_ids = selectReferenceIDs(
        train_df.index, target_df.index, args.reference_ids
    )
    train_df = train_df.loc[train_ids].copy()
    target_df = target_df.loc[target_ids].copy()
    # Use identical index labels even if CSV inference gave different ID types.
    target_df.index = train_df.index.copy()
    print(f"Reference molecule pool: {len(train_df)} ({args.reference_ids})")

common_idx = train_df.index.intersection(target_df.index)
if args.reference_feature_set is not None:
    reference_df = (
        train_df if args.reference_feature_set == train else
        loadAndCleanData(args.reference_feature_set, full_feats=full_feats,
                         correlation_threshold=None)
    )
    if not reference_df.index.is_unique or not target_df.index.is_unique:
        raise ValueError("Reference and target molecule IDs must be unique")
    # Reproduce the reference experiment's pool and ordering BEFORE sampling.
    # Intersecting with the actual training features here would change the sample.
    common_idx = reference_df.index.intersection(target_df.index)
    print(f"Reference selection: {args.reference_feature_set} -> {target}; "
          f"pool size: {len(common_idx)}")

if args.trimmed_data_size is not None:
    # Shuffle the shared IDs, then keep the first N, so both frames get the same rows
    rng = np.random.default_rng(42)
    shuffled_idx = rng.permutation(common_idx.to_numpy())
    common_idx = pd.Index(shuffled_idx[: args.trimmed_data_size], name=common_idx.name)
if args.reference_feature_set is not None:
    if not train_df.index.is_unique:
        raise ValueError("Input molecule IDs must be unique")
    missing_ids = common_idx.difference(train_df.index)
    if len(missing_ids):
        raise ValueError(
            f"{len(missing_ids)} selected reference molecules are missing from "
            f"{train}. Cannot reproduce the same molecule selection."
        )
    if common_idx.empty:
        raise ValueError("Reference selection contains no shared molecules")
train_df, target_df = train_df.loc[common_idx], target_df.loc[common_idx]
pd.DataFrame({"ID": common_idx}).to_csv(save_path / "selected_ids.csv", index=False)


print(
    f"[Multi-Target {model_name}] mols={mols}, train={train}, test={target}, id={identifier}"
)
print(f"Train shape: {train_df.shape}, Test shape: {target_df.shape}")
print(f"Save path: {save_path}")
print(f"Target order: {'bottom up' if args.reverse else 'top down'}")

model = TL(
    log_to_file=False,
    log_identifier=identifier,
)

model.trainMultiTargetModels(
    features_df=train_df,
    targets_df=target_df,
    model_name=model_name,
    hyper_params=hyper_params,
    output_csv=f"{identifier}.csv",
    existing_performance_csv=save_path / f"{identifier}.csv",
    n_resamples=args.n_resamples,
    random_seed=args.random_seed,
    test_size=args.test_size,
    save_path=save_path,
    skip_existing=args.skip_existing,
    save_models=args.save_models,
    save_feat_imp=args.save_feat_imp,
    min_training_samples=args.minimum_targs,
    inner_n_jobs=1,
    outer_n_jobs=1,
    target_n_jobs=args.target_n_jobs,
    recheck_task_type=args.recheck_task_type,
)
