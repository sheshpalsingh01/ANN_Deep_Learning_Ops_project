"""The ten raw features shared by transformation, the API and the form."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    kind: str
    example: object
    minimum: int = 0
    choices: tuple = ()


PROFILE = (
    Field("Geography", "Geography", "category", "France", choices=("France", "Germany", "Spain")),
    Field("Gender", "Gender", "category", "Female", choices=("Female", "Male")),
    Field("Age", "Age", "integer", 40, minimum=1),
    Field("CreditScore", "Credit score", "integer", 650),
)
ACCOUNT = (
    Field("Tenure", "Tenure (years)", "integer", 3),
    Field("NumOfProducts", "Number of products", "integer", 2, minimum=1),
    Field("Balance", "Account balance", "number", 60000),
    Field("EstimatedSalary", "Estimated salary", "number", 75000),
    Field("HasCrCard", "Credit card", "flag", 1),
    Field("IsActiveMember", "Active member", "flag", 1),
)
FIELDS = PROFILE + ACCOUNT
FEATURES = [field.name for field in FIELDS]


def parse_customer(values):
    if not isinstance(values, dict):
        raise ValueError("Provide one customer as a JSON object.")
    unknown = set(values).difference(FEATURES)
    if unknown:
        raise ValueError("Unexpected fields: " + ", ".join(sorted(unknown)))
    customer = {}
    for field in FIELDS:
        value = values.get(field.name)
        if value is None or value == "":
            raise ValueError(f"Enter a value for {field.label.lower()}.")
        if field.kind == "category":
            if value not in field.choices:
                raise ValueError(f"Choose a supported value for {field.label.lower()}.")
        else:
            if isinstance(value, bool) and field.kind != "flag":
                raise ValueError(f"{field.label} must be a number.")
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{field.label} must be a number.") from None
            if not isfinite(value) or value < field.minimum or value > 3.4e38:
                raise ValueError(f"{field.label} is outside the supported range.")
            if field.kind in ("integer", "flag"):
                if not value.is_integer():
                    raise ValueError(f"{field.label} must be a whole number.")
                value = int(value)
            if field.kind == "flag" and value not in (0, 1):
                raise ValueError(f"{field.label} must be 0 or 1.")
        customer[field.name] = value
    return customer


def prediction_result(score, report):
    if not isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError("The model returned an invalid probability.")
    threshold = report["threshold"]
    return {
        "churn_probability": score, "predicted_class": int(score >= threshold),
        "threshold": threshold, "model_version": report["version"],
    }
