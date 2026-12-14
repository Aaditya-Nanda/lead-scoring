"""Turn raw enquiry fields into model features.

Used by BOTH training and the API, so the model always sees features built
in exactly the same way (avoids "training/serving skew").
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.schema import COURSES, LOCATIONS, SOURCES

FOLLOW_UP_BUCKETS = ["0", "1", "2-3", "4-5", "6+"]

CATEGORICAL = ["course", "source", "location", "follow_up_bucket"]
NUMERIC = ["log_response_time"]
BINARY = ["attended_demo", "asked_about_fees"]

# Each model feature maps back to ONE raw field. Reasons are grouped by raw field.
FEATURE_TO_FIELD = {
    "course": "course",
    "source": "source",
    "location": "location",
    "follow_up_bucket": "num_follow_ups",
    "log_response_time": "response_time_hours",
    "attended_demo": "attended_demo",
    "asked_about_fees": "asked_about_fees",
}


def follow_up_bucket(n: int) -> str:
    # Bucketed (not a straight number) because the join rate goes UP for a few
    # follow-ups and then DOWN for many -- a linear model can't learn that curve
    # from a raw number, but it can from buckets.
    if n == 0:
        return "0"
    if n == 1:
        return "1"
    if n <= 3:
        return "2-3"
    if n <= 5:
        return "4-5"
    return "6+"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["course"] = df["course"]
    out["source"] = df["source"]
    out["location"] = df["location"]
    out["follow_up_bucket"] = df["num_follow_ups"].astype(int).map(follow_up_bucket)
    # log because going from 1h -> 5h matters much more than 50h -> 54h
    out["log_response_time"] = np.log1p(df["response_time_hours"].astype(float))
    out["attended_demo"] = df["attended_demo"].astype(bool).astype(int)
    out["asked_about_fees"] = df["asked_about_fees"].astype(bool).astype(int)
    return out


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(
                    categories=[COURSES, SOURCES, LOCATIONS, FOLLOW_UP_BUCKETS],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL,
            ),
            ("num", StandardScaler(), NUMERIC),
            ("bin", "passthrough", BINARY),
        ]
    )


def transformed_feature_groups(preprocessor: ColumnTransformer) -> list[str]:
    """For each output column of the preprocessor, the model feature it came from."""
    groups: list[str] = []
    cat = preprocessor.named_transformers_["cat"]
    for feat, cats in zip(CATEGORICAL, cat.categories_):
        groups.extend([feat] * len(cats))
    groups.extend(NUMERIC)
    groups.extend(BINARY)
    return groups
