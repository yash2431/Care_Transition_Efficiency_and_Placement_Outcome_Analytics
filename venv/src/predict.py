import os
import pandas as pd

from src.utils import load_model, predict_value


INPUT_FILE = "data/processed/engineered_features.csv"
OUTPUT_FILE = "outputs/reports/next_observation_prediction.csv"


def load_latest_data():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            "Engineered dataset not found. "
            "Run feature_engineering.py first."
        )

    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    return df


def create_next_observation_features(df, feature_columns):

    if len(df) < 3:
        raise ValueError(
            "At least three historical observations are required."
        )

    latest_features = {}

    for feature in feature_columns:

        # Example: children_discharged_lag_1
        base_column, lag_number = feature.rsplit("_lag_", 1)

        lag_number = int(lag_number)

        if base_column not in df.columns:
            raise ValueError(
                f"Required historical column missing: {base_column}"
            )

        if len(df) < lag_number:
            raise ValueError(
                f"Not enough observations for {feature}"
            )

        value = df[base_column].iloc[-lag_number]

        if pd.isna(value):
            raise ValueError(
                f"Missing historical value for {feature}"
            )

        latest_features[feature] = float(value)

    return pd.DataFrame(
        [latest_features],
        columns=feature_columns
    )


def main():

    print("\nLoading historical data...")

    df = load_latest_data()

    model_bundle = load_model()

    feature_columns = model_bundle["feature_columns"]

    X_next = create_next_observation_features(
        df,
        feature_columns
    )

    prediction = predict_value(
        model_bundle,
        X_next
    )

    latest_date = df["date"].iloc[-1]

    os.makedirs("outputs/reports", exist_ok=True)

    result = pd.DataFrame([{
        "last_available_date": latest_date,
        "prediction_target": "children_discharged",
        "predicted_children_discharged": round(prediction, 2),
        "selected_model": model_bundle["model_name"]
    }])

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nNEXT OBSERVATION PREDICTION")
    print("--------------------------------")
    print(f"Last available date: {latest_date.date()}")
    print(f"Selected model: {model_bundle['model_name']}")
    print(f"Predicted children discharged: {prediction:.2f}")
    print("--------------------------------")

    print(f"Prediction saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
