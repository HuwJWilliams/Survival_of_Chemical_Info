"""Reference molecule selection for cross-feature prediction."""

import csv


def selectReferenceIDs(train_ids, target_ids, reference_path):
    """Return shared IDs in CSV order, requiring every reference ID in both inputs."""
    with open(reference_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "ID" not in reader.fieldnames:
            raise ValueError("Reference CSV must contain an ID column")
        reference_ids = [row["ID"] for row in reader]
    if not reference_ids or any(value is None or not value.strip() for value in reference_ids):
        raise ValueError("Reference CSV must contain non-empty molecule IDs")
    if len(set(reference_ids)) != len(reference_ids):
        raise ValueError("Reference molecule IDs must be unique")

    train_ids, target_ids = list(train_ids), list(target_ids)
    train_map = {str(value): value for value in train_ids}
    target_map = {str(value): value for value in target_ids}
    if len(train_map) != len(train_ids) or len(target_map) != len(target_ids):
        raise ValueError("Input and target molecule IDs must be unique")
    missing_train = [value for value in reference_ids if value not in train_map]
    missing_target = [value for value in reference_ids if value not in target_map]
    if missing_train or missing_target:
        raise ValueError(
            f"Reference IDs missing from input features: {len(missing_train)}; "
            f"from targets: {len(missing_target)}. Both must contain every reference ID."
        )
    return (
        [train_map[value] for value in reference_ids],
        [target_map[value] for value in reference_ids],
    )
