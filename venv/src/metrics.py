import os
import pandas as pd
import numpy as np


# --------------------------------------------------
# File paths
# --------------------------------------------------
INPUT_FILE = "data/processed/cleaned_data.csv"
OUTPUT_FILE = "data/processed/metrics_data.csv"
REPORT_FILE = "outputs/reports/kpi_metrics.csv"


# --------------------------------------------------
# Load cleaned data
# --------------------------------------------------
def load_data():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_FILE}. "
            "Run data_preprocessing.py first."
        )

    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    return df


# --------------------------------------------------
# Calculate project KPIs
# --------------------------------------------------
def calculate_kpis(df):

    df = df.copy()

    # Combined operational custody/backlog
    df["total_custody"] = (
        df["cbp_custody"] + df["hhs_care"]
    )

    # 1. Transfer Efficiency Ratio
    df["transfer_efficiency_ratio"] = np.where(
        df["children_apprehended"] > 0,
        (
            df["children_transferred"]
            / df["children_apprehended"]
        ) * 100,
        np.nan
    )

    # 2. Discharge Effectiveness Index
    df["discharge_effectiveness_index"] = np.where(
        df["hhs_care"] > 0,
        (
            df["children_discharged"]
            / df["hhs_care"]
        ) * 100,
        np.nan
    )

    # 3. Pipeline Throughput Rate
    df["pipeline_throughput_rate"] = np.where(
        df["total_custody"] > 0,
        (
            (
                df["children_transferred"]
                + df["children_discharged"]
            )
            / df["total_custody"]
        ) * 100,
        np.nan
    )

    # 4. Backlog Accumulation Rate
    previous_custody = df["total_custody"].shift(1)

    df["backlog_accumulation_rate"] = np.where(
        previous_custody > 0,
        (
            (df["total_custody"] - previous_custody)
            / previous_custody
        ) * 100,
        np.nan
    )

    # 5. Outcome Stability Score
    # Uses the standard deviation of the previous
    # seven observed discharge-index values.
    rolling_discharge_std = (
        df["discharge_effectiveness_index"]
        .rolling(window=7, min_periods=3)
        .std()
    )

    df["outcome_stability_score"] = (
        100 - rolling_discharge_std
    ).clip(lower=0, upper=100)

    return df


# --------------------------------------------------
# Generate KPI summary
# --------------------------------------------------
def generate_kpi_summary(df):

    kpi_columns = [
        "transfer_efficiency_ratio",
        "discharge_effectiveness_index",
        "pipeline_throughput_rate",
        "backlog_accumulation_rate",
        "outcome_stability_score"
    ]

    summary = df[kpi_columns].agg(
        ["count", "mean", "median", "std", "min", "max"]
    ).T

    summary.index.name = "KPI"
    return summary


# --------------------------------------------------
# Main execution
# --------------------------------------------------
def main():

    print("\nLoading cleaned dataset...")
    df = load_data()

    print("Calculating five project KPIs...")
    df = calculate_kpis(df)

    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("outputs/reports", exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    summary = generate_kpi_summary(df)
    summary.to_csv(REPORT_FILE)

    print("\nKPI calculation completed successfully.")
    print(f"Records processed: {len(df)}")
    print(f"Metrics dataset saved: {OUTPUT_FILE}")
    print(f"KPI summary saved: {REPORT_FILE}")

    print("\nKPI Summary:")
    print(summary.round(2))


if __name__ == "__main__":
    main()
