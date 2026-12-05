from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT_DIR.parent
    / "Credit Card fraurd findings"
    / "creditcard.csv"
)

RESULTS_DIR = ROOT_DIR / "results"

EXPECTED_SHA256 = (
    "76274B691B16A6C49D3F159C883398E03"
    "CCD6D1EE12D9D8EE38F4B4B98551A89"
).lower()

EXPECTED_COLUMNS = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount",
    "Class",
]


# --------------------------------------------------
# File integrity
# --------------------------------------------------

def calculate_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# Class distribution
# --------------------------------------------------

def get_class_distribution(df: pd.DataFrame) -> dict:
    counts = df["Class"].value_counts().sort_index()
    total = len(df)

    return {
        "total_transactions": total,
        "legitimate_transactions": int(counts.get(0, 0)),
        "fraudulent_transactions": int(counts.get(1, 0)),
        "legitimate_percentage": float(
            counts.get(0, 0) / total * 100
        ),
        "fraudulent_percentage": float(
            counts.get(1, 0) / total * 100
        ),
    }


# --------------------------------------------------
# Dataset audit
# --------------------------------------------------

def audit_dataset() -> dict:

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)

    checksum = calculate_sha256(DATASET_PATH)

    print("\n=== FILE INTEGRITY ===")
    print(f"File: {DATASET_PATH.name}")
    print(f"Size: {DATASET_PATH.stat().st_size:,} bytes")
    print(f"SHA-256: {checksum}")
    print(f"Checksum match: {checksum == EXPECTED_SHA256}")

    if checksum != EXPECTED_SHA256:
        raise ValueError("Dataset checksum does not match.")

    print("\n=== DATASET STRUCTURE ===")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Expected schema: {list(df.columns) == EXPECTED_COLUMNS}")

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError("Unexpected dataset schema.")

    if not all(
        pd.api.types.is_numeric_dtype(df[column])
        for column in df.columns
    ):
        raise ValueError("Non-numerical columns detected.")

    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    infinite_values = int(
        np.isinf(df.to_numpy(dtype=float)).sum()
    )

    print("\n=== DATA QUALITY ===")
    print(f"Missing values: {missing_values:,}")
    print(f"Infinite values: {infinite_values:,}")
    print(f"Duplicate rows: {duplicate_rows:,}")
    print(f"Class labels: {sorted(df['Class'].unique())}")

    if missing_values or infinite_values:
        raise ValueError("Missing or infinite values detected.")

    if set(df["Class"].unique()) != {0, 1}:
        raise ValueError("Unexpected class labels.")

    if (df["Amount"] < 0).any():
        raise ValueError("Negative transaction amounts detected.")

    if (df["Time"] < 0).any():
        raise ValueError("Negative transaction times detected.")

    original_distribution = get_class_distribution(df)

    # Create a cleaned dataframe in memory.
    # The original CSV is never modified.
    cleaned_df = df.drop_duplicates().copy()

    cleaned_distribution = get_class_distribution(cleaned_df)

    print("\n=== ORIGINAL CLASS DISTRIBUTION ===")

    for key, value in original_distribution.items():
        print(f"{key}: {value}")

    print("\n=== CLEANED CLASS DISTRIBUTION ===")

    for key, value in cleaned_distribution.items():
        print(f"{key}: {value}")

    print("\n=== TRANSACTION AMOUNT STATISTICS ===")
    print(df["Amount"].describe())

    print("\n=== TRANSACTION TIME STATISTICS ===")
    print(df["Time"].describe())

    majority_baseline = (
        cleaned_distribution["legitimate_percentage"] / 100
    )

    print("\n=== MAJORITY CLASS BASELINE ===")
    print(f"Accuracy: {majority_baseline:.6f}")
    print("Fraud recall: 0.0")

    report = {
        "file": {
            "name": DATASET_PATH.name,
            "size_bytes": DATASET_PATH.stat().st_size,
            "sha256": checksum,
            "checksum_verified": True,
        },
        "schema": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "data_types": {
                column: str(dtype)
                for column, dtype in df.dtypes.items()
            },
        },
        "data_quality": {
            "missing_values": missing_values,
            "infinite_values": infinite_values,
            "duplicate_rows": duplicate_rows,
        },
        "original_distribution": original_distribution,
        "cleaned_distribution": cleaned_distribution,
        "amount_statistics": {
            key: float(value)
            for key, value in df["Amount"].describe().items()
        },
        "time_statistics": {
            key: float(value)
            for key, value in df["Time"].describe().items()
        },
        "majority_class_baseline": {
            "accuracy": majority_baseline,
            "fraud_recall": 0.0,
        },
    }

    return report


# --------------------------------------------------
# Entry point
# --------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report = audit_dataset()

    output_path = RESULTS_DIR / "dataset_audit.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n=== AUDIT COMPLETE ===")
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
