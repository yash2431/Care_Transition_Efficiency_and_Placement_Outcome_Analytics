import pandas as pd
import numpy as np
from pathlib import Path


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "HHS_Unaccompanied_Alien_Children_Program.csv"
)

PROCESSED_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "cleaned_data.csv"


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------
def load_data():

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_FILE}"
        )

    df = pd.read_csv(RAW_FILE)

    print("\nOriginal Dataset Loaded Successfully")
    print("Shape:", df.shape)

    return df


# --------------------------------------------------
# 3. Remove completely empty rows
# --------------------------------------------------
def remove_empty_rows(df):

    initial_rows = len(df)

    df = df.dropna(how="all").copy()

    removed_rows = initial_rows - len(df)

    print("\nEmpty Rows Removed:", removed_rows)

    return df


# --------------------------------------------------
# 4. Rename columns
# --------------------------------------------------
def rename_columns(df):

    column_mapping = {
        "Date": "date",

        "Children apprehended and placed in CBP custody*":
            "children_apprehended",

        "Children in CBP custody":
            "cbp_custody",

        "Children transferred out of CBP custody":
            "children_transferred",

        "Children in HHS Care":
            "hhs_care",

        "Children discharged from HHS Care":
            "children_discharged"
    }

    missing_columns = set(column_mapping) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    df = df.rename(columns=column_mapping)

    return df


# --------------------------------------------------
# 5. Convert date column
# --------------------------------------------------
def convert_date(df):

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    invalid_dates = df["date"].isna().sum()

    if invalid_dates > 0:
        raise ValueError(
            f"Found {invalid_dates} invalid dates."
        )

    return df


# --------------------------------------------------
# 6. Convert numeric columns
# --------------------------------------------------
def convert_numeric_columns(df):

    numeric_columns = [
        "children_apprehended",
        "cbp_custody",
        "children_transferred",
        "hhs_care",
        "children_discharged"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip(),
            errors="coerce"
        )

        if df[column].isna().any():
            raise ValueError(
                f"Missing or invalid numeric values in {column}"
            )

        if not np.isfinite(df[column]).all():
            raise ValueError(
                f"Non-finite values found in {column}"
            )

        if (df[column] < 0).any():
            raise ValueError(
                f"Negative values found in {column}"
            )

        if not df[column].mod(1).eq(0).all():
            raise ValueError(
                f"Non-integer counts found in {column}"
            )

        df[column] = df[column].astype("int64")

    return df


# --------------------------------------------------
# 7. Handle duplicate dates
# --------------------------------------------------
def check_duplicate_dates(df):

    duplicates = df["date"].duplicated().sum()

    print("\nDuplicate Dates:", duplicates)

    if duplicates > 0:
        raise ValueError(
            "Duplicate reporting dates found. "
            "Review them before proceeding."
        )

    return df


# --------------------------------------------------
# 8. Sort data chronologically
# --------------------------------------------------
def sort_data(df):

    df = df.sort_values(
        by="date",
        ascending=True
    ).reset_index(drop=True)

    return df


# --------------------------------------------------
# 9. Display cleaned dataset information
# --------------------------------------------------
def display_information(df):

    print("\n========== CLEANED DATASET ==========")

    print("\nShape:")
    print(df.shape)

    print("\nFirst Five Records:")
    print(df.head())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDate Range:")
    print(df["date"].min(), "to", df["date"].max())

    print("\nStatistical Summary:")
    print(df.describe())


# --------------------------------------------------
# 10. Save cleaned dataset
# --------------------------------------------------
def save_data(df):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d"
    )

    print("\nCleaned dataset saved successfully!")
    print("Location:", OUTPUT_FILE)


# --------------------------------------------------
# 11. Main execution function
# --------------------------------------------------
def preprocess_data():

    print("\nStarting Data Preprocessing...")

    df = load_data()

    df = remove_empty_rows(df)

    df = rename_columns(df)

    df = convert_date(df)

    df = convert_numeric_columns(df)

    df = check_duplicate_dates(df)

    df = sort_data(df)

    display_information(df)

    save_data(df)

    print("\nData Preprocessing Completed Successfully!")


# --------------------------------------------------
# 12. Execute the program
# --------------------------------------------------
if __name__ == "__main__":

    preprocess_data()
