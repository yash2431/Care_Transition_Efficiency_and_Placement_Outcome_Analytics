import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ==================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==================================================
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned_data.csv"
)

CHART_DIR = BASE_DIR / "outputs" / "charts"

REPORT_DIR = BASE_DIR / "outputs" / "reports"

CHART_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ==================================================
# 2. LOAD CLEANED DATASET
# ==================================================
def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    df["date"] = pd.to_datetime(df["date"])

    print("\nDataset Loaded Successfully!")

    return df


# ==================================================
# 3. DATASET OVERVIEW
# ==================================================
def dataset_overview(df):

    print("\n========== DATASET OVERVIEW ==========")

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nFirst Five Records:")
    print(df.head())

    print("\nLast Five Records:")
    print(df.tail())

    print("\nDataset Information:")
    df.info()


# ==================================================
# 4. DESCRIPTIVE STATISTICS
# ==================================================
def descriptive_statistics(df):

    print("\n========== DESCRIPTIVE STATISTICS ==========")

    numeric_df = df.select_dtypes(
        include=np.number
    )

    statistics = numeric_df.describe().T

    statistics["median"] = numeric_df.median()

    print(statistics.round(2))

    statistics.to_csv(
        REPORT_DIR / "descriptive_statistics.csv"
    )

    return statistics


# ==================================================
# 5. MISSING VALUE ANALYSIS
# ==================================================
def missing_value_analysis(df):

    print("\n========== MISSING VALUE ANALYSIS ==========")

    missing = df.isnull().sum()

    missing_percentage = (
        df.isnull().mean() * 100
    )

    missing_report = pd.DataFrame({
        "Missing Values": missing,
        "Missing Percentage": missing_percentage
    })

    print(missing_report)

    missing_report.to_csv(
        REPORT_DIR / "missing_value_report.csv"
    )

    plt.figure(figsize=(10, 5))

    sns.heatmap(
        df.isnull(),
        cbar=False,
        cmap="viridis"
    )

    plt.title("Missing Value Analysis")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "missing_values.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 6. DISTRIBUTION ANALYSIS
# ==================================================
def distribution_analysis(df):

    print("\n========== DISTRIBUTION ANALYSIS ==========")

    columns = [
        "children_apprehended",
        "cbp_custody",
        "children_transferred",
        "hhs_care",
        "children_discharged"
    ]

    for column in columns:

        plt.figure(figsize=(9, 5))

        sns.histplot(
            data=df,
            x=column,
            kde=True,
            bins=30
        )

        plt.title(
            f"Distribution of {column.replace('_', ' ').title()}"
        )

        plt.xlabel(column.replace("_", " ").title())

        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            CHART_DIR / f"{column}_distribution.png",
            dpi=300
        )

        plt.close()


# ==================================================
# 7. TIME-SERIES ANALYSIS
# ==================================================
def time_series_analysis(df):

    print("\n========== TIME SERIES ANALYSIS ==========")

    columns = [
        "children_apprehended",
        "cbp_custody",
        "children_transferred",
        "hhs_care",
        "children_discharged"
    ]

    for column in columns:

        plt.figure(figsize=(13, 5))

        plt.plot(
            df["date"],
            df[column],
            label=column.replace("_", " ").title()
        )

        plt.title(
            f"{column.replace('_', ' ').title()} Over Time"
        )

        plt.xlabel("Date")

        plt.ylabel("Number of Children")

        plt.legend()

        plt.xticks(rotation=45)

        plt.tight_layout()

        plt.savefig(
            CHART_DIR / f"{column}_time_series.png",
            dpi=300
        )

        plt.close()


# ==================================================
# 8. MONTHLY TREND ANALYSIS
# ==================================================
def monthly_trend_analysis(df):

    print("\n========== MONTHLY TREND ANALYSIS ==========")

    data = df.set_index("date")

    # Sum daily flow observations within each month.
    monthly_flows = data[
        [
            "children_apprehended",
            "children_transferred",
            "children_discharged"
        ]
    ].resample("ME").sum(min_count=1)

    # Average observed custody populations within each month.
    monthly_stock = data[
        [
            "cbp_custody",
            "hhs_care"
        ]
    ].resample("ME").mean()

    monthly = monthly_flows.join(monthly_stock)

    monthly.index.name = "month"

    print(monthly.round(2))

    monthly.to_csv(
        REPORT_DIR / "monthly_trends.csv"
    )

    # Monthly inflow and outflow comparison

    plt.figure(figsize=(13, 6))

    plt.plot(
        monthly.index,
        monthly["children_apprehended"],
        marker="o",
        label="Children Apprehended"
    )

    plt.plot(
        monthly.index,
        monthly["children_transferred"],
        marker="o",
        label="Children Transferred"
    )

    plt.plot(
        monthly.index,
        monthly["children_discharged"],
        marker="o",
        label="Children Discharged"
    )

    plt.title("Monthly Inflow and Outflow Trends")

    plt.xlabel("Month")

    plt.ylabel("Sum of Reported Daily Flows")

    plt.legend()

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "monthly_flow_trends.png",
        dpi=300
    )

    plt.close()

    # Monthly average custody populations

    plt.figure(figsize=(13, 6))

    plt.plot(
        monthly.index,
        monthly["cbp_custody"],
        marker="o",
        label="Average CBP Custody"
    )

    plt.plot(
        monthly.index,
        monthly["hhs_care"],
        marker="o",
        label="Average HHS Care"
    )

    plt.title("Monthly Average Custody Population")

    plt.xlabel("Month")

    plt.ylabel("Average Reported Population")

    plt.legend()

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "monthly_custody_trends.png",
        dpi=300
    )

    plt.close()

    return monthly


# ==================================================
# 9. WEEKDAY ANALYSIS
# ==================================================
def weekday_analysis(df):

    print("\n========== WEEKDAY ANALYSIS ==========")

    data = df.copy()

    data["weekday"] = data["date"].dt.day_name()

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    columns = [
        "children_apprehended",
        "children_transferred",
        "children_discharged"
    ]

    weekday_data = (
        data.groupby("weekday")[columns]
        .mean()
        .reindex(weekday_order)
    )

    print(weekday_data.round(2))

    weekday_data.to_csv(
        REPORT_DIR / "weekday_analysis.csv"
    )

    weekday_data.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Average Daily Flow by Weekday")

    plt.xlabel("Weekday")

    plt.ylabel("Average Reported Count")

    plt.xticks(rotation=45)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "weekday_analysis.png",
        dpi=300
    )

    plt.close()

    return weekday_data


# ==================================================
# 10. CORRELATION ANALYSIS
# ==================================================
def correlation_analysis(df):

    print("\n========== CORRELATION ANALYSIS ==========")

    numeric_df = df.select_dtypes(
        include=np.number
    )

    correlation = numeric_df.corr()

    print(correlation.round(2))

    correlation.to_csv(
        REPORT_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Correlation Between Variables")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close()

    return correlation


# ==================================================
# 11. INFLOW VS OUTFLOW ANALYSIS
# ==================================================
def inflow_outflow_analysis(df):

    print("\n========== INFLOW VS OUTFLOW ANALYSIS ==========")

    # These are sums of reported daily flow counts.
    inflow = df["children_apprehended"].sum()

    transfer_outflow = df["children_transferred"].sum()

    discharge_outflow = df["children_discharged"].sum()

    total_exits = (
        transfer_outflow + discharge_outflow
    )

    print("Total Reported Apprehensions:", inflow)

    print("Total Reported Transfers:", transfer_outflow)

    print("Total Reported Discharges:", discharge_outflow)

    print("Combined Reported Exits:", total_exits)

    summary = pd.DataFrame({
        "Flow": [
            "Apprehensions",
            "CBP Transfers",
            "HHS Discharges"
        ],
        "Total": [
            inflow,
            transfer_outflow,
            discharge_outflow
        ]
    })

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=summary,
        x="Flow",
        y="Total"
    )

    plt.title("Overall Reported Inflow and Outflow")

    plt.xlabel("Flow Category")

    plt.ylabel("Sum of Reported Counts")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "inflow_outflow.png",
        dpi=300
    )

    plt.close()


# ==================================================
# 12. REPORT DATA GAPS
# ==================================================
def reporting_gap_analysis(df):

    print("\n========== REPORTING GAP ANALYSIS ==========")

    dates = df["date"].sort_values()

    gaps = dates.diff().dt.days

    print("\nReporting interval distribution:")

    print(gaps.value_counts().sort_index())

    print("\nTotal missing calendar dates between observations:")

    print(
        max(
            0,
            (dates.max() - dates.min()).days + 1 - len(dates)
        )
    )

    gap_report = pd.DataFrame({
        "reporting_interval_days": gaps
    })

    gap_report.to_csv(
        REPORT_DIR / "reporting_gaps.csv",
        index=False
    )


# ==================================================
# 13. GENERATE EDA SUMMARY
# ==================================================
def generate_eda_summary(df):

    report_path = REPORT_DIR / "eda_summary.txt"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("CARE TRANSITION ANALYTICS - EDA SUMMARY\n")

        file.write("=" * 50 + "\n\n")

        file.write(f"Total observations: {len(df)}\n")

        file.write(f"Total columns: {len(df.columns)}\n")

        file.write(f"Start date: {df['date'].min()}\n")

        file.write(f"End date: {df['date'].max()}\n")

        file.write(
            f"Duplicate dates: {df['date'].duplicated().sum()}\n"
        )

        file.write(
            f"Missing values: {df.isnull().sum().sum()}\n\n"
        )

        file.write("DESCRIPTIVE STATISTICS\n")

        file.write(
            df.select_dtypes(include=np.number)
            .describe()
            .to_string()
        )

        file.write("\n\nEDA analysis completed.\n")

    print("\nEDA Summary Saved:", report_path)


# ==================================================
# 14. MAIN EXECUTION
# ==================================================
def perform_eda():

    print("\n========================================")

    print("CARE TRANSITION ANALYTICS - EDA")

    print("========================================")

    df = load_data()

    dataset_overview(df)

    descriptive_statistics(df)

    missing_value_analysis(df)

    distribution_analysis(df)

    time_series_analysis(df)

    monthly_trend_analysis(df)

    weekday_analysis(df)

    correlation_analysis(df)

    inflow_outflow_analysis(df)

    reporting_gap_analysis(df)

    generate_eda_summary(df)

    print("\n========================================")

    print("EDA COMPLETED SUCCESSFULLY!")

    print("Charts saved in:", CHART_DIR)

    print("Reports saved in:", REPORT_DIR)

    print("========================================")


if __name__ == "__main__":

    perform_eda()
