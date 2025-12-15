# scripts/train_ridge.py

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


TARGET = "log_ret"


# ---------------------------------------------------------
# Build X, y for one-step-ahead regression
# ---------------------------------------------------------

def _build_xy(df, feature_cols):
    X = df[feature_cols].values
    y = df[TARGET].shift(-1).values

    return X[:-1], y[:-1]


# ---------------------------------------------------------
# Train model
# ---------------------------------------------------------

def train_and_get_model(train_df, params):

    if TARGET not in train_df.columns:
        raise ValueError(f"{TARGET} missing")

    feature_cols = [c for c in train_df.columns if c != TARGET]

    X, y = _build_xy(train_df, feature_cols)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    alpha = float(params.get("alpha", 1.0))
    model = Ridge(alpha=alpha)
    model.fit(Xs, y)

    return {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
    }


# ---------------------------------------------------------
# Predict recursively (using true features, not recursive)
# ---------------------------------------------------------

def predict_recursive(model_bundle, full_df, start_price, predict_dates):

    model = model_bundle["model"]
    scaler = model_bundle["scaler"]
    feature_cols = model_bundle["feature_cols"]

    df = full_df.sort_index()

    logrets = []

    for d in predict_dates:
        pos = df.index.get_loc(d)
        if pos == 0:
            raise ValueError("Cannot infer previous row")

        x = df.iloc[pos - 1][feature_cols].values.reshape(1, -1)
        xs = scaler.transform(x)
        logret = float(model.predict(xs)[0])
        logrets.append(logret)

    logrets = np.array(logrets)
    prices = start_price * np.exp(np.cumsum(logrets))

    return pd.Series(prices, index=predict_dates, name="ridge_pred")
