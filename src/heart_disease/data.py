"""Download, verify, clean, validate and split the UCI Cleveland heart disease data.

python -m heart_disease.data                    download, verify, clean, write the CSV
python -m heart_disease.data --skip-download    clean the raw file already present
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from heart_disease import config

DOWNLOAD_TIMEOUT_SECONDS = 30


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_raw(
    url: str = config.DATA_URL,
    dest: Path = config.RAW_DATA_PATH,
    expected_sha256: str = config.RAW_DATA_SHA256,
) -> Path:
    """Download the raw file, unless a copy with the right checksum already exists."""
    dest = Path(dest)
    if dest.is_file() and file_sha256(dest) == expected_sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Whatever is at dest is missing or wrong, so it must not survive a failed download.
    dest.unlink(missing_ok=True)

    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        content = response.read()
    # Write under a temporary name and rename only after the check. An interrupted or
    # altered download can then never be mistaken for the real file.
    partial = dest.with_name(dest.name + ".part")
    try:
        partial.write_bytes(content)
        actual = file_sha256(partial)
        if actual != expected_sha256:
            raise ValueError(
                f"checksum mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


def load_raw(path: Path = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw file. It has no header row and marks missing values with "?"."""
    return pd.read_csv(
        path, header=None, names=config.RAW_COLUMNS, na_values=config.MISSING_MARKER
    ).astype("float64")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates and turn the 0-4 severity into a 0/1 target.

    Missing values are kept on purpose. Filling them here would use statistics from rows
    that later land in the test split. The model pipeline fills them instead.
    """
    data = raw.drop_duplicates().reset_index(drop=True)
    if data[config.RAW_TARGET].isna().any():
        # NaN > 0 is False, so an unknown diagnosis would silently become "no disease".
        raise ValueError(f"{config.RAW_TARGET}: missing values are not allowed")
    cleaned = data[config.FEATURE_NAMES].copy()
    cleaned[config.TARGET] = (data[config.RAW_TARGET] > 0).astype("int64")
    return cleaned


def feature_problems(df: pd.DataFrame) -> list[str]:
    """Compare feature values with the schema. Returns one message per problem."""
    problems = []
    for feature in config.FEATURES:
        column = df[feature.name]
        present = column.dropna()
        if not feature.nullable and len(present) < len(column):
            problems.append(f"{feature.name}: missing values are not allowed")
        if feature.kind == "numeric":
            bad = present[~present.between(feature.low, feature.high)]
            allowed = f"between {feature.low} and {feature.high}"
            if feature.name == "ca" and bad.empty:
                bad = present[present % 1 != 0]  # a count of vessels
                allowed = "a whole number"
        else:
            bad = present[~present.isin(feature.categories)]
            allowed = f"one of {list(feature.categories)}"
        if not bad.empty:
            values = bad.unique()[:5].tolist()
            problems.append(f"{feature.name}: invalid values {values}, must be {allowed}")
    return problems


def validate(df: pd.DataFrame) -> None:
    """Raise ValueError, naming the column and the problem, if df breaks the schema."""
    expected = [*config.FEATURE_NAMES, config.TARGET]
    if list(df.columns) != expected:
        missing = [name for name in expected if name not in df.columns]
        extra = [name for name in df.columns if name not in expected]
        raise ValueError(f"wrong columns or order: missing {missing}, unexpected {extra}")
    if df.empty:
        raise ValueError("the dataset has no rows")
    problems = feature_problems(df)
    if not df[config.TARGET].isin([0, 1]).all():
        problems.append(f"{config.TARGET}: must be 0 or 1 in every row")
    if problems:
        raise ValueError("; ".join(problems))


def load_clean(path: Path = config.CLEAN_DATA_PATH) -> pd.DataFrame:
    """Read and validate the cleaned CSV."""
    df = pd.read_csv(path)
    validate(df)
    return df.astype({**dict.fromkeys(config.FEATURE_NAMES, "float64"), config.TARGET: "int64"})


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return X_train, X_test, y_train, y_test with the same class balance in both parts."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[config.FEATURE_NAMES],
        df[config.TARGET],
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],
        random_state=config.RANDOM_SEED,
    )
    return X_train, X_test, y_train, y_test


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and clean the heart disease data.")
    parser.add_argument(
        "--skip-download", action="store_true", help="use the raw file already present"
    )
    args = parser.parse_args()
    try:
        if not args.skip_download:
            download_raw()
            print(f"raw file verified: {config.RAW_DATA_PATH}")
        raw = load_raw()
        cleaned = clean(raw)
        validate(cleaned)
        config.CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        # A fixed line ending gives the file the same checksum on every system.
        cleaned.to_csv(config.CLEAN_DATA_PATH, index=False, lineterminator="\n")
    except (OSError, ValueError) as error:  # URLError is an OSError
        print(f"error: {error}", file=sys.stderr)
        return 1

    missing = cleaned.isna().sum()
    print(f"rows: {len(raw)} raw, {len(cleaned)} after removing duplicates")
    print(f"missing values kept: {missing[missing > 0].to_dict()}")
    print(f"target counts: {cleaned[config.TARGET].value_counts().sort_index().to_dict()}")
    print(f"wrote {config.CLEAN_DATA_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
