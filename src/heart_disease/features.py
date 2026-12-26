"""Feature engineering and preprocessing, built as one sklearn Pipeline.

Imputation values, scaling and encoding are learned when the pipeline is fitted. Inside
cross-validation that means from the training folds only, so nothing leaks from the rows
being scored. The API uses the same fitted object, so serving cannot differ from training.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from heart_disease import config


def add_hr_pct_predicted(X: pd.DataFrame) -> pd.DataFrame:
    """Add maximum heart rate as a fraction of the usual age estimate, 220 - age.

    A maximum of 150 is ordinary at 70 but low at 30. The ratio removes that age effect.
    """
    return X.assign(**{config.ENGINEERED_FEATURE: X["thalach"] / (220 - X["age"])})


def build_preprocessor(use_engineered: bool = True) -> ColumnTransformer:
    """Impute every column, scale the numeric ones and one-hot encode the categorical ones."""
    numeric = [*config.NUMERIC_FEATURES]
    if use_engineered:
        numeric.append(config.ENGINEERED_FEATURE)
    # Codes come from the schema, not the data. restecg = 1 has only 4 rows, so a fold may
    # contain none, and an encoder that learned its codes from that fold would fail later.
    categories = [
        [float(code) for code in feature.categories]
        for feature in config.FEATURES
        if feature.kind == "categorical"
    ]
    return ColumnTransformer(
        [
            # The median is not pulled by outliers such as one cholesterol value of 564.
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(categories=categories, sparse_output=False),
                ),
                config.CATEGORICAL_FEATURES,
            ),
            # Already 0/1, so nothing to encode or scale.
            ("binary", SimpleImputer(strategy="most_frequent"), config.BINARY_FEATURES),
        ]
    )


def build_pipeline(model, use_engineered: bool = True) -> Pipeline:
    """Chain [engineer,] preprocess and model into one object."""
    steps = [("preprocess", build_preprocessor(use_engineered)), ("model", model)]
    if use_engineered:
        # A named module-level function can be saved and loaded again; a lambda cannot.
        steps.insert(0, ("engineer", FunctionTransformer(add_hr_pct_predicted)))
    return Pipeline(steps)
