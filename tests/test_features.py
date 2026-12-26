import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from heart_disease import config
from heart_disease.features import add_hr_pct_predicted, build_pipeline, build_preprocessor


@pytest.fixture
def X(synthetic_data):
    return synthetic_data[config.FEATURE_NAMES]


def test_engineered_feature_value(X):
    row = X.head(1).assign(age=70.0, thalach=120.0)
    result = add_hr_pct_predicted(row)
    assert result[config.ENGINEERED_FEATURE].item() == pytest.approx(120 / 150)
    assert config.ENGINEERED_FEATURE not in row  # the input is not changed


@pytest.mark.parametrize("use_engineered", [True, False])
def test_pipeline_steps_and_width(X, synthetic_data, use_engineered):
    pipeline = build_pipeline(LogisticRegression(), use_engineered)
    pipeline.fit(X, synthetic_data[config.TARGET])
    expected = ["preprocess", "model"]
    assert list(pipeline.named_steps) == (["engineer"] if use_engineered else []) + expected
    # 6 numeric, 4 + 3 + 3 + 3 one-hot columns and 3 binary, plus the engineered one.
    assert pipeline[:-1].transform(X).shape == (len(X), 22 + use_engineered)


def test_preprocessing_is_learned_from_the_fitted_rows_only(X):
    train_rows, other_rows = X.iloc[:100], X.iloc[100:].assign(chol=700.0)
    preprocessor = build_preprocessor(use_engineered=False).fit(train_rows)
    preprocessor.transform(other_rows)
    numeric = preprocessor.named_transformers_["numeric"]
    position = config.NUMERIC_FEATURES.index("chol")
    imputer, scaler = numeric.named_steps.values()
    assert imputer.statistics_[position] == train_rows["chol"].median()
    assert scaler.mean_[position] == pytest.approx(train_rows["chol"].mean())


def test_missing_values_are_filled(X):
    preprocessor = build_preprocessor(use_engineered=False).fit(X)
    row = X.head(1).assign(ca=np.nan, thal=np.nan)
    filled = X.head(1).assign(ca=X["ca"].median(), thal=X["thal"].mode()[0])
    np.testing.assert_allclose(preprocessor.transform(row), preprocessor.transform(filled))


def test_code_absent_from_the_training_fold_is_still_encoded(X):
    fold = X[X["restecg"] != 1]
    preprocessor = build_preprocessor(use_engineered=False).fit(fold)
    names = list(preprocessor.get_feature_names_out())
    encoded = preprocessor.transform(X[X["restecg"] == 1])
    assert (encoded[:, names.index("categorical__restecg_1.0")] == 1).all()


def test_pipeline_survives_saving_and_loading(X, synthetic_data, tmp_path):
    pipeline = build_pipeline(LogisticRegression()).fit(X, synthetic_data[config.TARGET])
    joblib.dump(pipeline, tmp_path / "pipeline.joblib")
    loaded = joblib.load(tmp_path / "pipeline.joblib")
    np.testing.assert_array_equal(loaded.predict_proba(X), pipeline.predict_proba(X))
