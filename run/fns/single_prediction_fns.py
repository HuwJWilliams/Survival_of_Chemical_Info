"""Train/test splitting for single-property predictions."""

import pandas as pd


def matchAdditionalFeatureIDs(base, additional):
    """Join unique shared molecule IDs in base order, without filling absent rows."""
    for label, frame in (("Base features", base), ("Additional features", additional)):
        if frame.index.hasnans or not frame.index.is_unique:
            raise ValueError(f"{label} must have non-missing, unique molecule IDs")
    shared = base.index[base.index.isin(additional.index)]
    if len(shared) == 0:
        raise ValueError("No matching molecule IDs between base and additional features")
    report = {
        "base_rows": len(base),
        "additional_rows": len(additional),
        "matched_rows": len(shared),
        "base_ids_without_additional_features": base.index[
            ~base.index.isin(additional.index)
        ].tolist(),
        "additional_ids_without_base_features": additional.index[
            ~additional.index.isin(base.index)
        ].tolist(),
    }
    return base.loc[shared].join(additional.loc[shared], validate="one_to_one"), report


def partitionFineTuningMolecules(data, reference_ids):
    """Set aside baseline rows absent from a complete fine-tuned embedding set."""
    if not data.index.is_unique or not reference_ids.is_unique:
        raise ValueError("Baseline and fine-tuned molecule IDs must be unique")
    missing = reference_ids.difference(data.index)
    if len(missing):
        raise ValueError(f"Baseline data is missing {len(missing)} fine-tuned reference IDs")
    extra_ids = data.index[~data.index.isin(reference_ids)]
    return data.loc[reference_ids].copy(), data.loc[extra_ids].copy()


def splitWithExtraTraining(data, extra_training_data, seed):
    """Split the remaining pool 80/20, then append extras only to training."""
    if len(data.index.intersection(extra_training_data.index)):
        raise ValueError("Extra training molecules overlap the split pool")
    shuffled = data.sample(frac=1.0, random_state=seed)
    cut = int(0.8 * len(shuffled))
    if cut == 0 or cut == len(shuffled):
        raise ValueError("Not enough molecules for an 80/20 train/test split")
    return (
        pd.concat([shuffled.iloc[:cut], extra_training_data]),
        shuffled.iloc[cut:].copy(),
    )
