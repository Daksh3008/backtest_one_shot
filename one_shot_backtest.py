import os
import pandas as pd
import numpy as np

from scripts.dataset_loader import DatasetLoader
from scripts.train_lstm import train_and_get_model as train_lstm, predict_recursive as lstm_predict
from scripts.train_tcn import train_and_get_model as train_tcn, predict_recursive as tcn_predict
from scripts.train_ridge import train_and_get_model as train_ridge, predict_recursive as ridge_predict
from scripts.ensemble import fit_ridge_weights, predict_with_weights

PRED_HORIZON = 22
CLOSE = "brent_Close"


def load_feature_matrix(path="data/feature_matrix.csv"):
    print("[INFO] Loading feature matrix once...")
    df = pd.read_csv(path)
    df.rename(columns={df.columns[0]: "Date"}, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df.set_index("Date", inplace=True)
    return df


def run_one_shot(df_full, anchor_date):
    if anchor_date not in df_full.index:
        return None

    idx_anchor = df_full.index.get_loc(anchor_date)
    if idx_anchor + PRED_HORIZON >= len(df_full):
        return None

    train_df = df_full.iloc[:idx_anchor + 1]
    predict_dates = df_full.index[idx_anchor + 1: idx_anchor + 1 + PRED_HORIZON]
    start_price = float(train_df.iloc[-1][CLOSE])

    # ------------------ LSTM (fixed) ------------------
    lstm_params = {
        "seq_len": 40,
        "layers": 1,
        "hidden_dim": 32,
        "lr": 0.0044447541666908135,
        "batch_size": 32,
        "epochs": 30,
        "dropout": 0.2,
        "save_path": "models/lstm"
    }

    lstm_bundle = train_lstm(train_df.copy(), lstm_params)
    lstm_series = lstm_predict(lstm_bundle, df_full, start_price, predict_dates)
    lstm_series.name = "lstm_pred"

    # ------------------ TCN ------------------
    tcn_params = {
        "seq_len": 60,
        "epochs": 40,
        "channels": 48,
        "layers": 4,
        "lr": 1e-3,
        "attn_heads": 4,
        "attn_window": 8,
        "dropout": 0.1,
        "batch_size": 64,
        "save_path": "models/tcn"
    }

    tcn_bundle = train_tcn(train_df.copy(), tcn_params)
    tcn_logrets = tcn_predict(tcn_bundle, df_full, start_price, predict_dates)
    tcn_prices = start_price * np.exp(np.cumsum(tcn_logrets.values))
    tcn_series = pd.Series(tcn_prices, index=predict_dates, name="tcn_pred")

    # ------------------ Ridge ------------------
    ridge_params = {"alpha": 1.0}
    ridge_bundle = train_ridge(train_df.copy(), ridge_params)
    ridge_series = ridge_predict(ridge_bundle, df_full, start_price, predict_dates)
    ridge_series.name = "ridge_pred"

    # ------------------ Ensemble ------------------
    preds_dict = {
        "lstm": lstm_series,
        "tcn": tcn_series,
        "ridge": ridge_series
    }

    actuals = df_full[CLOSE]
    weights = fit_ridge_weights(preds_dict, actuals)
    ens_series = predict_with_weights(preds_dict, weights)
    ens_series.name = "ensemble_pred"

    return pd.DataFrame({
        "anchor_date": [anchor_date],
        "pred_date": [predict_dates[-1]],
        "lstm_price": [lstm_series.iloc[-1]],
        "tcn_price": [tcn_series.iloc[-1]],
        "ridge_price": [ridge_series.iloc[-1]],
        "ensemble_price": [ens_series.iloc[-1]],
        "actual_price": [actuals.loc[predict_dates[-1]]]
    })


def run_one_shot_backtest():
    df = load_feature_matrix()
    results = []

    anchors = df.index[df.index >= pd.Timestamp("2023-12-31")]
    anchors = anchors[anchors <= pd.Timestamp("2024-12-31")]

    for anchor in anchors:
        try:
            row = run_one_shot(df, anchor)
            if row is not None:
                results.append(row)
        except Exception as e:
            print(f"[ERROR] Anchor {anchor}: {e}")

    if results:
        out_df = pd.concat(results, ignore_index=True)
        os.makedirs("outputs", exist_ok=True)
        out_df.to_csv("outputs/one_shot_backtest.csv", index=False)
        print("[INFO] Saved outputs/one_shot_backtest.csv")
    else:
        print("[WARN] No results produced.")


if __name__ == "__main__":
    run_one_shot_backtest()
