from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..entity.customer import FIELDS, FEATURES
from ..utils.utils import save_object


def read_validated_data(settings, schema):
    path = Path(settings["data_file_dir"])
    status = Path(settings["status_file"])
    status.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = pd.read_csv(path)
        expected = schema["COLUMNS"]
        if set(data.columns) != set(expected):
            raise ValueError("CSV columns differ from schema.yaml.")
        if data.empty or data.isna().any().any():
            raise ValueError("The dataset is empty or contains missing values.")
        if data["CustomerId"].duplicated().any():
            raise ValueError("CustomerId must be unique before splitting customers.")
        for name, dtype in expected.items():
            if dtype == "int64" and not pd.api.types.is_integer_dtype(data[name]):
                raise ValueError(f"{name} must contain integers.")
            if dtype == "float64" and not pd.api.types.is_numeric_dtype(data[name]):
                raise ValueError(f"{name} must contain numbers.")
            if dtype == "object" and not pd.api.types.is_string_dtype(data[name]):
                raise ValueError(f"{name} must contain text.")
        for field in FIELDS:
            column = data[field.name]
            if field.kind == "category":
                if not column.isin(field.choices).all():
                    raise ValueError(f"Unsupported category in {field.name}.")
            elif not np.isfinite(column).all() or (column < field.minimum).any():
                raise ValueError(f"Invalid numeric values in {field.name}.")
            elif field.kind == "flag" and not column.isin([0, 1]).all():
                raise ValueError(f"{field.name} must be binary.")
        if set(data[schema["TARGET_COLUMN"]].unique()) != {0, 1}:
            raise ValueError("The churn target must contain both binary classes.")
    except Exception:
        status.write_text("FAILED\n")
        raise
    status.write_text(f"PASSED: {len(data)} rows\n")
    return data


def transform_data(data, target, split, run_dir):
    test_fraction = split["test_fraction"]
    validation_fraction = split["validation_fraction"]
    if (
        min(test_fraction, validation_fraction) <= 0
        or test_fraction + validation_fraction >= 1
    ):
        raise ValueError(
            "Test and validation fractions must leave a nonempty training split."
        )
    development, test = train_test_split(
        data, test_size=test_fraction, stratify=data[target], random_state=split["seed"]
    )
    train, validation = train_test_split(
        development,
        test_size=validation_fraction / (1 - test_fraction),
        stratify=development[target],
        random_state=split["seed"],
    )
    numeric = [field.name for field in FIELDS if field.kind != "category"]
    categories = [field for field in FIELDS if field.kind == "category"]
    encoder = OneHotEncoder(
        categories=[list(f.choices) for f in categories], sparse_output=False
    )
    transform = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("categorical", encoder, [f.name for f in categories]),
        ]
    )
    transform.fit(train[FEATURES])
    arrays = {}
    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        arrays[f"x_{name}"] = transform.transform(frame[FEATURES]).astype("float32")
        arrays[f"y_{name}"] = frame[target].to_numpy(dtype="int32")
    save_object(run_dir / "preprocessor.pkl", transform)
    np.savez_compressed(run_dir / "splits.npz", **arrays)
    return arrays
