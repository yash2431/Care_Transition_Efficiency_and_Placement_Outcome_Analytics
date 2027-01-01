import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
INPUT_FILE = "data/processed/engineered_features.csv"

MODEL_DIR = "models"
REPORT_DIR = "outputs/reports"

MODEL_FILE = os.path.join(
    MODEL_DIR, "best_model.pkl"
)

SUMMARY_FILE = os.path.join(
    REPORT_DIR, "walk_forward_evaluation.csv"
)

FOLD_FILE = os.path.join(
    REPORT_DIR, "walk_forward_fold_results.csv"
)

PREDICTION_FILE = os.path.join(
    REPORT_DIR, "walk_forward_predictions.csv"
)

TARGET = "children_discharged"

N_SPLITS = 5


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
def load_data():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            "Engineered dataset not found. "
            "Run python -m src.feature_engineering first."
        )

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    df = df.sort_values("date").reset_index(drop=True)

    return df


# --------------------------------------------------
# SELECT LAG FEATURES
# --------------------------------------------------
def select_features(df):

    feature_columns = sorted([
        column
        for column in df.columns
        if column.endswith(
            ("_lag_1", "_lag_2", "_lag_3")
        )
    ])

    if not feature_columns:
        raise ValueError("No lag features found.")

    if "children_discharged_lag_1" not in feature_columns:
        raise ValueError(
            "children_discharged_lag_1 is required."
        )

    return feature_columns


# --------------------------------------------------
# PREPARE DATA
# --------------------------------------------------
def prepare_data(df, feature_columns):

    required = feature_columns + [TARGET]

    data = df[
        ["date"] + required
    ].copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.dropna(
        subset=required
    ).reset_index(drop=True)

    X = data[feature_columns].astype(float)
    y = data[TARGET].astype(float)

    if len(data) < 50:
        raise ValueError(
            "Not enough usable observations for validation."
        )

    return data, X, y


# --------------------------------------------------
# MODEL FACTORY
# --------------------------------------------------
def create_models():

    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=2,
            loss="huber",
            random_state=42
        )
    }


# --------------------------------------------------
# METRICS
# --------------------------------------------------
def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "R2 Score": r2_score(
            actual, predicted
        )
    }


# --------------------------------------------------
# WALK-FORWARD VALIDATION
# --------------------------------------------------
def run_validation(data, X, y, feature_columns):

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS
    )

    fold_results = []
    all_predictions = []

    models = create_models()

    print("\nStarting walk-forward validation...")

    for fold_number, (train_index, test_index) in enumerate(
        splitter.split(X), start=1
    ):

        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        test_dates = data["date"].iloc[test_index]

        fold_predictions = {}

        # ------------------------------------------
        # 1. Previous Observation Baseline
        # ------------------------------------------
        previous_predictions = np.maximum(
            X_test["children_discharged_lag_1"].to_numpy(),
            0
        )

        fold_predictions[
            "Previous Observation Baseline"
        ] = previous_predictions

        # ------------------------------------------
        # 2. Mean Baseline
        # ------------------------------------------
        mean_model = DummyRegressor(
            strategy="mean"
        )

        mean_model.fit(X_train, y_train)

        mean_predictions = np.maximum(
            mean_model.predict(X_test),
            0
        )

        fold_predictions[
            "Mean Baseline"
        ] = mean_predictions

        # ------------------------------------------
        # 3. Random Forest
        # ------------------------------------------
        rf_model = models["Random Forest"]

        rf_model.fit(X_train, y_train)

        rf_predictions = np.maximum(
            rf_model.predict(X_test),
            0
        )

        fold_predictions[
            "Random Forest"
        ] = rf_predictions

        # ------------------------------------------
        # 4. Gradient Boosting
        # ------------------------------------------
        gb_model = models["Gradient Boosting"]

        gb_model.fit(X_train, y_train)

        gb_predictions = np.maximum(
            gb_model.predict(X_test),
            0
        )

        fold_predictions[
            "Gradient Boosting"
        ] = gb_predictions

        # ------------------------------------------
        # SAVE FOLD RESULTS
        # ------------------------------------------
        for model_name, predictions in fold_predictions.items():

            metrics = calculate_metrics(
                y_test,
                predictions
            )

            fold_results.append({
                "Fold": fold_number,
                "Model": model_name,
                "Training Records": len(train_index),
                "Testing Records": len(test_index),
                **metrics
            })

        # ------------------------------------------
        # SAVE INDIVIDUAL PREDICTIONS
        # ------------------------------------------
        for position, row_index in enumerate(test_index):

            record = {
                "Fold": fold_number,
                "Date": test_dates.iloc[position],
                "Actual": y_test.iloc[position]
            }

            for model_name, predictions in fold_predictions.items():

                safe_name = (
                    model_name.lower().replace(" ", "_")
                )

                record[safe_name] = predictions[position]

            all_predictions.append(record)

        print(
            f"Fold {fold_number} completed | "
            f"Train: {len(train_index)} | "
            f"Test: {len(test_index)}"
        )

    return (
        pd.DataFrame(fold_results),
        pd.DataFrame(all_predictions)
    )


# --------------------------------------------------
# POOLED MODEL COMPARISON
# --------------------------------------------------
def create_summary(prediction_df):

    model_columns = {
        "Previous Observation Baseline":
            "previous_observation_baseline",

        "Mean Baseline":
            "mean_baseline",

        "Random Forest":
            "random_forest",

        "Gradient Boosting":
            "gradient_boosting"
    }

    results = []

    actual = prediction_df["Actual"]

    for model_name, column in model_columns.items():

        metrics = calculate_metrics(
            actual,
            prediction_df[column]
        )

        results.append({
            "Model": model_name,
            **metrics
        })

    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        ["MAE", "RMSE"]
    ).reset_index(drop=True)

    return summary


# --------------------------------------------------
# REFIT BEST MODEL ON ALL DATA
# --------------------------------------------------
def refit_best_model(
    best_model_name,
    X,
    y,
    feature_columns
):

    if best_model_name == "Previous Observation Baseline":

        strategy = "persistence"
        model = None

    elif best_model_name == "Mean Baseline":

        strategy = "mean"

        model = DummyRegressor(
            strategy="mean"
        )

        model.fit(X, y)

    elif best_model_name == "Random Forest":

        strategy = "model"
        model = create_models()["Random Forest"]
        model.fit(X, y)

    else:

        strategy = "model"
        model = create_models()["Gradient Boosting"]
        model.fit(X, y)

    model_bundle = {
        "model": model,
        "strategy": strategy,
        "model_name": best_model_name,
        "feature_columns": feature_columns,
        "target": TARGET
    }

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(
        model_bundle,
        MODEL_FILE
    )

    print(f"\nFinal selected model: {best_model_name}")
    print(f"Saved model: {MODEL_FILE}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------
def main():

    print("\nLoading engineered dataset...")

    df = load_data()

    feature_columns = select_features(df)

    data, X, y = prepare_data(
        df,
        feature_columns
    )

    print(f"Usable records: {len(data)}")
    print(f"Lag features: {len(feature_columns)}")
    print(f"Validation folds: {N_SPLITS}")

    fold_results, prediction_df = run_validation(
        data,
        X,
        y,
        feature_columns
    )

    summary = create_summary(
        prediction_df
    )

    # Select using pooled MAE, with RMSE as tie-breaker.
    best_model_name = summary.iloc[0]["Model"]

    os.makedirs(REPORT_DIR, exist_ok=True)

    fold_results.to_csv(
        FOLD_FILE,
        index=False
    )

    prediction_df.to_csv(
        PREDICTION_FILE,
        index=False
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    refit_best_model(
        best_model_name,
        X,
        y,
        feature_columns
    )

    print("\nFOLD-WISE RESULTS")
    print(fold_results.round(3).to_string(index=False))

    print("\nPOOLED VALIDATION RESULTS")
    print(summary.round(3).to_string(index=False))

    print("\nVALIDATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
