import os
import joblib
import pandas as pd
import numpy as np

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
# FILE PATHS
# --------------------------------------------------
INPUT_FILE = "data/processed/engineered_features.csv"

MODEL_DIR = "models"
OUTPUT_DIR = "outputs/reports"

MODEL_FILE = os.path.join(MODEL_DIR, "best_model.pkl")
EVALUATION_FILE = os.path.join(
    OUTPUT_DIR, "model_evaluation.csv"
)
PREDICTIONS_FILE = os.path.join(
    OUTPUT_DIR, "test_predictions.csv"
)

TARGET = "children_discharged"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
def load_data():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            "Engineered dataset not found. "
            "Run src.feature_engineering first."
        )

    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    return df


# --------------------------------------------------
# SELECT SAFE FEATURES
# --------------------------------------------------
def select_features(df):

    # Only use lagged features.
    # These contain information from previous observations,
    # not the current target observation.
    feature_columns = [
        column for column in df.columns
        if column.endswith(("_lag_1", "_lag_2", "_lag_3"))
    ]

    if not feature_columns:
        raise ValueError(
            "No lag features found. "
            "Run feature_engineering.py first."
        )

    if "children_discharged_lag_1" not in feature_columns:
        raise ValueError(
            "children_discharged_lag_1 is required "
            "for the previous-observation baseline."
        )

    return sorted(feature_columns)


# --------------------------------------------------
# PREPARE DATA
# --------------------------------------------------
def prepare_data(df, feature_columns):

    required_columns = feature_columns + [TARGET]

    data = df[["date"] + required_columns].copy()

    # Replace infinite values and remove rows that cannot
    # be used because their historical features are missing.

    data = data.replace([float("inf"), float("-inf")], pd.NA)
    data = data.dropna(subset=required_columns)

    X = data[feature_columns]
    y = data[TARGET]

    if len(data) < 30:
        raise ValueError(
            "Not enough usable observations for model training."
        )

    return data, X, y


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------
def evaluate_model(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = mean_squared_error(
        actual, predicted
    ) ** 0.5

    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }


# --------------------------------------------------
# TRAIN AND EVALUATE MODELS
# --------------------------------------------------
def train_models():

    print("\nLoading engineered dataset...")

    df = load_data()

    feature_columns = select_features(df)

    data, X, y = prepare_data(df, feature_columns)

    print(f"Usable observations: {len(data)}")
    print(f"Number of features: {len(feature_columns)}")

    # Chronological split: earlier records for training,
    # later records for testing.

    split_index = int(len(data) * 0.80)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    test_dates = data["date"].iloc[split_index:]

    print(f"Training observations: {len(X_train)}")
    print(f"Testing observations: {len(X_test)}")

    results = []
    predictions = {}

    # --------------------------------------------------
    # 1. Previous-observation baseline
    # --------------------------------------------------
    previous_predictions = X_test[
        "children_discharged_lag_1"
    ].clip(lower=0)

    previous_metrics = evaluate_model(
        y_test, previous_predictions
    )

    results.append({
        "Model": "Previous Observation Baseline",
        **previous_metrics
    })

    predictions["Previous Observation Baseline"] = (
        previous_predictions
    )

    # --------------------------------------------------
    # 2. Mean baseline
    # --------------------------------------------------
    mean_model = DummyRegressor(strategy="mean")

    mean_model.fit(X_train, y_train)

    mean_predictions = np.maximum(
        mean_model.predict(X_test), 0
    )

    mean_metrics = evaluate_model(
        y_test, mean_predictions
    )

    results.append({
        "Model": "Mean Baseline",
        **mean_metrics
    })

    predictions["Mean Baseline"] = mean_predictions

    # --------------------------------------------------
    # 3. Random Forest
    # --------------------------------------------------
    random_forest = RandomForestRegressor(
        n_estimators=300,
        max_depth=6,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    random_forest.fit(X_train, y_train)

    rf_predictions = np.maximum(
        random_forest.predict(X_test), 0
    )

    rf_metrics = evaluate_model(
        y_test, rf_predictions
    )

    results.append({
        "Model": "Random Forest",
        **rf_metrics
    })

    predictions["Random Forest"] = rf_predictions

    # --------------------------------------------------
    # 4. Gradient Boosting
    # --------------------------------------------------
    gradient_boosting = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.03,
        max_depth=2,
        loss="huber",
        random_state=42
    )

    gradient_boosting.fit(X_train, y_train)

    gb_predictions = np.maximum(
        gradient_boosting.predict(X_test), 0
    )

    gb_metrics = evaluate_model(
        y_test, gb_predictions
    )

    results.append({
        "Model": "Gradient Boosting",
        **gb_metrics
    })

    predictions["Gradient Boosting"] = gb_predictions

    # --------------------------------------------------
    # COMPARE MODELS
    # --------------------------------------------------
    evaluation_df = pd.DataFrame(results)

    evaluation_df = evaluation_df.sort_values(
        by="MAE"
    ).reset_index(drop=True)

    print("\nMODEL EVALUATION RESULTS")
    print(evaluation_df.round(3).to_string(index=False))

    # --------------------------------------------------
    # SELECT BEST MODEL
    # --------------------------------------------------
    best_model_name = evaluation_df.iloc[0]["Model"]

    if best_model_name == "Previous Observation Baseline":
        best_strategy = "persistence"
        best_model = None

    elif best_model_name == "Mean Baseline":
        best_strategy = "mean"
        best_model = mean_model

    elif best_model_name == "Random Forest":
        best_strategy = "model"
        best_model = random_forest

    else:
        best_strategy = "model"
        best_model = gradient_boosting

    # --------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model_bundle = {
        "model": best_model,
        "strategy": best_strategy,
        "model_name": best_model_name,
        "feature_columns": feature_columns,
        "target": TARGET
    }

    joblib.dump(model_bundle, MODEL_FILE)

    # --------------------------------------------------
    # SAVE EVALUATION RESULTS
    # --------------------------------------------------
    evaluation_df.to_csv(
        EVALUATION_FILE,
        index=False
    )

    # --------------------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------------------
    prediction_df = pd.DataFrame({
        "date": test_dates.values,
        "actual_children_discharged": y_test.values
    })

    for name, values in predictions.items():

        safe_name = name.lower().replace(" ", "_")

        prediction_df[
            f"{safe_name}_prediction"
        ] = values

    prediction_df.to_csv(
        PREDICTIONS_FILE,
        index=False
    )

    print("\nTRAINING COMPLETED")
    print(f"Best model: {best_model_name}")
    print(f"Saved model: {MODEL_FILE}")
    print(f"Evaluation report: {EVALUATION_FILE}")
    print(f"Test predictions: {PREDICTIONS_FILE}")

    return evaluation_df


# --------------------------------------------------
# MAIN
# --------------------------------------------------
if __name__ == "__main__":
    train_models()
