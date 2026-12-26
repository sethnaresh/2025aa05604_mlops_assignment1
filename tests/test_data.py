import hashlib

import pandas as pd
import pytest

from heart_disease import config, data

# Three rows in the raw format. The second has a missing ca, the third a missing thal.
RAW_TEXT = (
    "63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0\n"
    "67.0,1.0,4.0,160.0,286.0,0.0,2.0,108.0,1.0,1.5,2.0,?,3.0,2\n"
    "41.0,0.0,2.0,130.0,204.0,0.0,2.0,172.0,0.0,1.4,1.0,0.0,?,1\n"
)


@pytest.fixture
def raw_file(tmp_path):
    path = tmp_path / "source.data"
    path.write_text(RAW_TEXT, newline="\n")
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_download_saves_a_verified_file(raw_file, tmp_path):
    dest = tmp_path / "raw" / "copy.data"
    assert data.download_raw(raw_file.as_uri(), dest, sha256(raw_file)) == dest
    assert dest.read_bytes() == raw_file.read_bytes()


def test_download_rejects_wrong_checksum_and_leaves_no_file(raw_file, tmp_path):
    dest = tmp_path / "raw" / "copy.data"
    with pytest.raises(ValueError, match="checksum mismatch"):
        data.download_raw(raw_file.as_uri(), dest, "0" * 64)
    assert list(dest.parent.iterdir()) == []


def test_download_is_skipped_when_a_valid_file_exists(raw_file, tmp_path):
    # This URL does not exist, so any attempt to download would fail.
    missing_url = (tmp_path / "nothing-here").as_uri()
    assert data.download_raw(missing_url, raw_file, sha256(raw_file)) == raw_file


def test_download_replaces_a_corrupt_file(raw_file, tmp_path):
    dest = tmp_path / "copy.data"
    dest.write_text("truncated")
    data.download_raw(raw_file.as_uri(), dest, sha256(raw_file))
    assert dest.read_bytes() == raw_file.read_bytes()


def test_question_marks_become_missing_values(raw_file):
    raw = data.load_raw(raw_file)
    assert list(raw.columns) == config.RAW_COLUMNS
    assert raw["ca"].isna().tolist() == [False, True, False]
    assert raw["thal"].isna().tolist() == [False, False, True]
    assert (raw.dtypes == "float64").all()


def test_clean_binarises_target_and_keeps_missing_values(raw_file):
    cleaned = data.clean(data.load_raw(raw_file))
    assert list(cleaned.columns) == [*config.FEATURE_NAMES, config.TARGET]
    assert cleaned[config.TARGET].tolist() == [0, 1, 1]  # severity 0, 2, 1
    assert cleaned.isna().sum().sum() == 2


def test_clean_drops_exact_duplicates(raw_file):
    raw = data.load_raw(raw_file)
    assert len(data.clean(pd.concat([raw, raw.iloc[[0]]]))) == 3


def test_clean_rejects_a_missing_diagnosis(raw_file):
    raw = data.load_raw(raw_file)
    raw.loc[0, config.RAW_TARGET] = None
    with pytest.raises(ValueError, match="num"):
        data.clean(raw)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("age", 150),  # above the range
        ("chol", 0),  # below the range; other UCI sites use 0 for "unknown"
        ("cp", 5),  # not a valid code
        ("ca", 1.5),  # a count must be whole
        ("trestbps", None),  # missing where that is not allowed
        ("target", 2),
    ],
)
def test_validate_rejects_bad_values_and_names_the_column(synthetic_data, column, value):
    synthetic_data[column] = synthetic_data[column].astype("float64")
    synthetic_data.loc[0, column] = value
    with pytest.raises(ValueError, match=column):
        data.validate(synthetic_data)


def test_validate_rejects_a_missing_column(synthetic_data):
    with pytest.raises(ValueError, match="chol"):
        data.validate(synthetic_data.drop(columns="chol"))


def test_validate_accepts_missing_ca_and_thal(synthetic_data):
    synthetic_data.loc[0, ["ca", "thal"]] = None
    data.validate(synthetic_data)


def test_committed_csv_matches_the_documented_dataset():
    df = data.load_clean()
    assert df.shape == (303, 14)
    assert df[config.TARGET].value_counts().to_dict() == {0: 164, 1: 139}
    missing = df.isna().sum()
    assert missing[missing > 0].to_dict() == {"ca": 4, "thal": 2}


def test_split_is_stratified_and_repeatable():
    df = data.load_clean()
    X_train, X_test, y_train, y_test = data.split(df)
    assert (len(X_train), len(X_test)) == (242, 61)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert config.TARGET not in X_train
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.01)
    again = data.split(df)
    pd.testing.assert_frame_equal(X_test, again[1])
