import os
import joblib
import numpy as np

MODEL_FILE = "models/best_model.pkl"


def load_model():

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            "Trained model not found. "
            "Run python -m src.train_model first."
        )

    return joblib.load(MODEL_FILE)


def predict_value(model_bundle, features):

    strategy = model_bundle["strategy"]

    if strategy == "persistence":

        prediction = features[
            "children_discharged_lag_1"
        ].iloc[0]

    elif strategy == "mean":

        prediction = model_bundle["model"].predict(
            features
        )[0]

    else:

        prediction = model_bundle["model"].predict(
            features
        )[0]

    # Ensure prediction is a single non-negative number
    prediction = float(prediction)

    return max(0.0, prediction)
