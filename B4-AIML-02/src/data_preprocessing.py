
"""
ChurnShield - Data Preprocessing Module
Handles loading, cleaning, and preprocessing
telecom customer data for churn prediction.
"""

import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_ROOT / "dataset" / "raw" /
    "Telco-Customer-Churn.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"


def load_data():
    """Load the raw customer churn dataset."""
    df = pd.read_csv(RAW_DATA_PATH)
    return df


def clean_data(df):
    """Clean missing values and duplicate records."""

    df = df.copy()

    # Remove duplicate records
    df.drop_duplicates(inplace=True)

    # Convert TotalCharges into numeric format
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Fill missing numerical values
    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns

    for column in numeric_columns:
        df[column] = df[column].fillna(
            df[column].median()
        )

    # Fill missing categorical values
    categorical_columns = df.select_dtypes(
        include=["object"]
    ).columns

    for column in categorical_columns:
        if df[column].isnull().any():
            df[column] = df[column].fillna(
                df[column].mode()[0]
            )

    # Remove customer ID because it is not a
    # useful predictive feature
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    return df


def save_processed_data(df):
    """Save the cleaned dataset."""

    PROCESSED_DIR.mkdir(
        parents=True, exist_ok=True
    )

    output_path = (
        PROCESSED_DIR / "cleaned_churn.csv"
    )

    df.to_csv(output_path, index=False)

    print("Processed dataset saved successfully!")
    print("Location:", output_path)


def main():
    df = load_data()

    print("Original dataset shape:", df.shape)

    cleaned_df = clean_data(df)

    print("Cleaned dataset shape:", cleaned_df.shape)

    save_processed_data(cleaned_df)


if __name__ == "__main__":
    main()
