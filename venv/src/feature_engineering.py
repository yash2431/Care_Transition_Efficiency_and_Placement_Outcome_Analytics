import os
import pandas as pd
import numpy as np


# --------------------------------------------------
# File paths
# --------------------------------------------------
INPUT_FILE = "data/processed/metrics_data.csv"
OUTPUT_FILE = "data/processed/engineered_features.csv"


# --------------------------------------------------
# Load KPI dataset
# --------------------------------------------------
def load_data():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Metrics dataset not found: {INPUT_FILE}. "
            "Run metrics.py first."
        )

    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    return df


# --------------------------------------------------
# Create date-based features
# --------------------------------------------------
def create_date_features(df):

    df = df.copy()

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    # Number of calendar days since previous observation
    df["reporting_gap_days"] = (
        df["date"].diff().dt.days
    )

    return df


# --------------------------------------------------
# Create lag features
# --------------------------------------------------
def create_lag_features(df):

    df = df.copy()

    columns_to_lag = [
        "children_apprehended",
        "cbp_custody",
        "children_transferred",
        "hhs_care",
        "children_discharged",
        "total_custody",
        "transfer_efficiency_ratio",
        "discharge_effectiveness_index",
        "pipeline_throughput_rate"
    ]

    for column in columns_to_lag:

        df[f"{column}_lag_1"] = df[column].shift(1)
        df[f"{column}_lag_2"] = df[column].shift(2)
        df[f"{column}_lag_3"] = df[column].shift(3)

    return df


# --------------------------------------------------
# Create rolling statistical features
# --------------------------------------------------
def create_rolling_features(df):

    df = df.copy()

    columns_to_roll = [
        "children_apprehended",
        "children_transferred",
        "children_discharged",
        "cbp_custody",
        "hhs_care",
        "total_custody",
        "discharge_effectiveness_index"
    ]

    for column in columns_to_roll:

        df[f"{column}_rolling_mean_3"] = (
            df[column]
            .rolling(window=3, min_periods=2)
            .mean()
        )

        df[f"{column}_rolling_mean_7"] = (
            df[column]
            .rolling(window=7, min_periods=3)
            .mean()
        )

        df[f"{column}_rolling_std_7"] = (
            df[column]
            .rolling(window=7, min_periods=3)
            .std()
        )

    return df


# --------------------------------------------------
# Create change-based features
# --------------------------------------------------
def create_change_features(df):

    df = df.copy()

    change_columns = [
        "cbp_custody",
        "children_transferred",
        "hhs_care",
        "children_discharged",
        "total_custody"
    ]

    for column in change_columns:

        df[f"{column}_change"] = df[column].diff()

    # Change in total custody per elapsed calendar day
    gap = df["reporting_gap_days"].replace(0, np.nan)

    df["custody_change_per_day"] = (
        df["total_custody_change"] / gap
    )

    return df


# --------------------------------------------------
# Complete feature engineering pipeline
# --------------------------------------------------
def engineer_features(df):

    df = create_date_features(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_change_features(df)

    return df


# --------------------------------------------------
# Main execution
# --------------------------------------------------
def main():

    print("\nLoading KPI dataset...")
    df = load_data()

    print("Creating date features...")
    print("Creating lag features...")
    print("Creating rolling statistical features...")
    print("Creating change-based features...")

    df = engineer_features(df)

    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nFeature engineering completed successfully.")
    print(f"Records processed: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Output saved: {OUTPUT_FILE}")

    print("\nNew feature preview:")
    print(df.tail().to_string(index=False))


if __name__ == "__main__":
    main()
