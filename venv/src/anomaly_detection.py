import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "data/processed/engineered_features.csv"

OUTPUT_FILE = "data/processed/anomaly_detection_results.csv"

CHART_DIR = "outputs/charts"
REPORT_DIR = "outputs/reports"

RANDOM_STATE = 42

# Expected proportion of observations to flag as unusual.
# This is a modelling setting, not a measured real-world rate.
CONTAMINATION = 0.03


# Operational variables and calculated KPIs
FEATURE_COLUMNS = [
    "children_apprehended",
    "cbp_custody",
    "children_transferred",
    "hhs_care",
    "children_discharged",
    "transfer_efficiency_ratio",
    "discharge_effectiveness_index",
    "pipeline_throughput_rate",
    "backlog_accumulation_rate",
    "outcome_stability_score",
]


# --------------------------------------------------
# CREATE OUTPUT DIRECTORIES
# --------------------------------------------------
def create_directories():
    os.makedirs(CHART_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
def load_data():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}\n"
            "Run feature engineering first:\n"
            "python -m src.feature_engineering"
        )

    df = pd.read_csv(INPUT_FILE)

    if "date" not in df.columns:
        raise ValueError("The input dataset must contain a 'date' column.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(subset=["date"]).copy()
    df = df.sort_values("date").reset_index(drop=True)

    # Check that all expected anomaly features exist.
    missing_columns = [
        column for column in FEATURE_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "The following required columns are missing:\n"
            + ", ".join(missing_columns)
            + "\nCheck metrics.py and feature_engineering.py."
        )

    # Convert selected columns to numeric values.
    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Replace infinity with missing values.
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove features that contain no usable observations.
    empty_columns = [
        column for column in FEATURE_COLUMNS
        if df[column].notna().sum() == 0
    ]

    if empty_columns:
        raise ValueError(
            "These features contain no usable numeric values: "
            + ", ".join(empty_columns)
        )

    if len(df) < 20:
        raise ValueError(
            "At least 20 valid dated observations are required."
        )

    return df


# --------------------------------------------------
# BUILD ANOMALY DETECTION MODEL
# --------------------------------------------------
def build_model():
    model = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=300,
                    contamination=CONTAMINATION,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )

    return model


# --------------------------------------------------
# DETECT ANOMALIES
# --------------------------------------------------
def detect_anomalies(df):
    X = df[FEATURE_COLUMNS].copy()

    model = build_model()

    # Fit the model on historical observations.
    model.fit(X)

    # Isolation Forest returns:
    #  1 = Normal
    # -1 = Anomaly

    predictions = model.predict(X)

    # Lower decision function values are more unusual.
    # Negating it makes higher scores more anomalous.
    anomaly_scores = -model.decision_function(X)

    results = df.copy()

    results["anomaly_flag"] = predictions

    results["anomaly_status"] = np.where(
        predictions == -1,
        "Anomaly",
        "Normal"
    )

    results["anomaly_score"] = anomaly_scores

    results["anomaly_score"] = results[
        "anomaly_score"
    ].round(6)

    return results, model


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------
def save_results(results):
    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    anomaly_records = results[
        results["anomaly_flag"] == -1
    ].copy()

    anomaly_records = anomaly_records.sort_values(
        "anomaly_score",
        ascending=False
    )

    anomaly_records.to_csv(
        os.path.join(
            REPORT_DIR,
            "anomaly_records.csv"
        ),
        index=False
    )

    return anomaly_records


# --------------------------------------------------
# ANOMALY TIMELINE
# --------------------------------------------------
def plot_anomaly_timeline(results):
    plt.figure(figsize=(15, 6))

    normal = results[
        results["anomaly_flag"] == 1
    ]

    anomalies = results[
        results["anomaly_flag"] == -1
    ]

    plt.plot(
        results["date"],
        results["children_discharged"],
        label="Children Discharged",
        alpha=0.65
    )

    plt.scatter(
        normal["date"],
        normal["children_discharged"],
        label="Normal Observations",
        alpha=0.45,
        s=18
    )

    plt.scatter(
        anomalies["date"],
        anomalies["children_discharged"],
        label="Detected Anomalies",
        marker="x",
        s=65
    )

    plt.title("Anomaly Detection - Children Discharged")

    plt.xlabel("Date")
    plt.ylabel("Children Discharged")

    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            CHART_DIR,
            "anomaly_timeline.png"
        ),
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# ANOMALY SCORE DISTRIBUTION
# --------------------------------------------------
def plot_anomaly_scores(results):
    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=results,
        x="anomaly_score",
        hue="anomaly_status",
        bins=30,
        kde=True
    )

    plt.title("Distribution of Anomaly Scores")
    plt.xlabel("Anomaly Score")
    plt.ylabel("Number of Observations")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            CHART_DIR,
            "anomaly_score_distribution.png"
        ),
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# KPI ANOMALY PROFILE
# --------------------------------------------------
def plot_anomaly_profile(results):
    anomaly_data = results[
        results["anomaly_flag"] == -1
    ]

    if anomaly_data.empty:
        return

    profile = anomaly_data[FEATURE_COLUMNS].median()

    plt.figure(figsize=(13, 6))

    sns.barplot(
        x=profile.index,
        y=profile.values
    )

    plt.title("Median Feature Values in Detected Anomalies")
    plt.xlabel("Operational Variables and KPIs")
    plt.ylabel("Median Value")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            CHART_DIR,
            "anomaly_feature_profile.png"
        ),
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# GENERATE SUMMARY REPORT
# --------------------------------------------------
def generate_summary(results, anomaly_records):
    total_observations = len(results)

    anomaly_count = len(anomaly_records)

    normal_count = total_observations - anomaly_count

    anomaly_percentage = (
        anomaly_count / total_observations
    ) * 100

    summary = f"""
CARE TRANSITION ANALYTICS
ANOMALY DETECTION SUMMARY
----------------------------------------

Total observations: {total_observations}

Normal observations: {normal_count}

Detected anomalies: {anomaly_count}

Anomaly percentage: {anomaly_percentage:.2f}%

Algorithm: Isolation Forest

Contamination setting: {CONTAMINATION}

Features analyzed:
{chr(10).join(FEATURE_COLUMNS)}

----------------------------------------
INTERPRETATION

Anomaly observations represent records whose
combined operational values and KPI patterns
differ from the patterns learned by the model.

An anomaly does not automatically indicate
an operational failure, a delayed placement,
or an incorrect record.

Each flagged observation requires contextual
review before drawing operational conclusions.

----------------------------------------
"""

    report_path = os.path.join(
        REPORT_DIR,
        "anomaly_summary.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(summary)

    print(summary)


# --------------------------------------------------
# MAIN
# --------------------------------------------------
def main():
    warnings.filterwarnings(
        "ignore",
        category=UserWarning
    )

    create_directories()

    print("\nLoading engineered dataset...")

    df = load_data()

    print("Dataset loaded successfully.")
    print("Observations:", len(df))

    print("\nRunning Isolation Forest...")

    results, model = detect_anomalies(df)

    print("Anomaly detection completed.")

    anomaly_records = save_results(results)

    print("\nGenerating visualizations...")

    plot_anomaly_timeline(results)
    plot_anomaly_scores(results)
    plot_anomaly_profile(results)

    print("\nGenerating summary report...")

    generate_summary(
        results,
        anomaly_records
    )

    print("\nTop detected anomalies:")

    if not anomaly_records.empty:
        display_columns = [
            "date",
            "children_apprehended",
            "cbp_custody",
            "children_transferred",
            "hhs_care",
            "children_discharged",
            "anomaly_score"
        ]

        print(
            anomaly_records[
                display_columns
            ].head(10).to_string(index=False)
        )
    else:
        print("No anomalies detected.")

    print("\n----------------------------------------")
    print("ANOMALY DETECTION COMPLETED")
    print("----------------------------------------")

    print("Main output:", OUTPUT_FILE)

    print(
        "Anomaly records:",
        "outputs/reports/anomaly_records.csv"
    )

    print(
        "Summary:",
        "outputs/reports/anomaly_summary.txt"
    )


if __name__ == "__main__":
    main()
