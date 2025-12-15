# scripts/rolling_backtest.py

from __future__ import annotations
import os
import numpy as np
import pandas as pd

# model modules
import scripts.train_lstm as LSTM
import scripts.train_tcn as TCN
import scripts.train_ridge as RIDGE

from scripts import ensemble as ensemble_mod
from scripts import monte_carlo as mc_mod
from utils.io import save_excel

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from typing import Dict
import json


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


# ========================= Helpers ========================= #

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def last_day_of_month(ts: pd.Timestamp) -> pd.Timestamp:
    # kept for compatibility, no longer used in new logic
    if ts.month == 12:
        return pd.Timestamp(ts.year, 12, 31)
    return pd.Timestamp(ts.year, ts.month + 1, 1) - pd.Timedelta(days=1)


def month_range(start: pd.Timestamp, end: pd.Timestamp):
    cur = pd.Timestamp(start.year, start.month, 1)
    endm = pd.Timestamp(end.year, end.month, 1)
    while cur <= endm:
        yield cur
        if cur.month == 12:
            cur = pd.Timestamp(cur.year + 1, 1, 1)
        else:
            cur = pd.Timestamp(cur.year, cur.month + 1, 1)


# =============== Build monthly prediction table =============== #

def build_output_df(name, pred_s, actual_s):
    df = pd.DataFrame({
        "date": pred_s.index,
        "actual_price": actual_s.reindex(pred_s.index).values,
        "predicted_price": pred_s.values
    })
    df["pct_diff"] = (df["predicted_price"] - df["actual_price"]) / df["actual_price"] * 100
    df["model"] = name
    return df


def compute_rmse(actual, pred):
    idx = actual.index.intersection(pred.index)
    a = actual.loc[idx]
    p = pred.loc[idx]
    return float(np.sqrt(np.mean((a - p) ** 2)))


# ========================= Regime logic ========================= #

def classify_regime(df: pd.DataFrame, train_cutoff: pd.Timestamp) -> str:
    """
    Very simple momentum/vol regime classification based on recent log_ret.
    Uses last 40 days of data up to train_cutoff.
    """
    window = df.loc[df.index <= train_cutoff].tail(40)
    if "log_ret" not in window.columns or len(window) < 10:
        return "neutral"

    r = window["log_ret"]
    trend = r.mean()
    vol = r.std()

    # crude thresholds, can be tuned
    if abs(trend) > 0.002 and vol < 0.02:
        return "trending"
    if vol > 0.03:
        return "high_vol"
    return "neutral"


def regime_prior(regime: str) -> Dict[str, float]:
    """
    Prior weights per regime for models: lstm, tcn, ridge.
    """
    if regime == "trending":
        return {"lstm": 0.5, "tcn": 0.4, "ridge": 0.1}
    if regime == "high_vol":
        return {"lstm": 0.25, "tcn": 0.55, "ridge": 0.2}
    # neutral / default
    return {"lstm": 0.35, "tcn": 0.4, "ridge": 0.25}


# ========================= Main Runner ========================= #

def run_backtest(
    feature_path="data/feature_matrix.csv",
    outputs_excel="outputs/backtest_excels/train_end_date_month",
    outputs_sims="outputs/simulations",
    start_train_cutoff="2023-12-31",
    final_predict_month="2025-11",
    seq_len=120,   # this will be overridden by LSTM cfg but kept for safety checks
    mc_sims=200
):
    ensure_dir(outputs_excel)
    ensure_dir(outputs_sims)

    # ---------------- load data ---------------- #
    df = pd.read_csv(feature_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    df.index.name = "Date"

    if "date" in df.columns:
        df = df.drop(columns=["date"])

    if "log_ret" not in df.columns:
        raise ValueError("feature_matrix must contain 'log_ret'")

    if "brent_Close" not in df.columns:
        raise ValueError("feature_matrix must contain 'brent_Close'")

    CLOSE = "brent_Close"
    TARGET = "log_ret"

    # monthly iteration start and end
    start_m = pd.Timestamp(start_train_cutoff) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)
    end_m = pd.Timestamp(final_predict_month + "-01")

    TRADING_HORIZON = 22          # 22 trading days forecast
    TRAIN_CUTOFF_DAY = 4          # use 2nd of each month as train cutoff date

    metrics_rows = []
    weight_history: list[Dict[str, float]] = []

    for month in month_range(start_m, end_m):
        print(f"\n========== MONTH {month.strftime('%Y-%m')} ==========")

        # ---------------- new train / predict logic ---------------- #
        # Train cutoff = 2nd of this month
        train_cutoff = pd.Timestamp(year=month.year, month=month.month, day=TRAIN_CUTOFF_DAY)

        # Train on all history up to and including cutoff
        train_df = df.loc[df.index <= train_cutoff]

        # We'll override seq_len with LSTM config later, but use a conservative check here
        if len(train_df) < seq_len + 200:
            print(f"[SKIP] Not enough training rows before cutoff {train_cutoff.date()}")
            continue

        # Prediction dates = first 22 trading days AFTER cutoff
        future_idx = df.index[df.index > train_cutoff]
        predict_idx = future_idx[:TRADING_HORIZON]

        if len(predict_idx) < TRADING_HORIZON:
            print(
                f"[WARN] Only {len(predict_idx)} trading days available after {train_cutoff.date()}, "
                f"need {TRADING_HORIZON}. Skipping this month."
            )
            continue

        actuals = df.loc[predict_idx, CLOSE].astype(float)

        print(
            f"[INFO] train <= {train_cutoff.date()} | "
            f"predict {predict_idx[0].date()} -> {predict_idx[-1].date()} "
            f"({TRADING_HORIZON} trading days)"
        )

        # ---------------- train models (with Optuna params) ---------------- #
        lstm_cfg = load_json("config/lstm_recursive.json")
        tcn_cfg = load_json("config/tcn_recursive.json")
        ridge_cfg = load_json("config/ridge_recursive.json")

        # Override seq_len used for safety checks with LSTM's tuned window
        seq_len = lstm_cfg["seq_len"]

        lstm_params = {
            "seq_len": lstm_cfg["seq_len"],
            "layers": lstm_cfg["layers"],
            "hidden_dim": lstm_cfg["hidden_dim"],
            "lr": lstm_cfg["lr"],
            "batch_size": lstm_cfg["batch_size"],
            "epochs": lstm_cfg["epochs"],
        }

        tcn_params = {
            "seq_len": tcn_cfg["seq_len"],
            "channels": tcn_cfg["channels"],
            "layers": tcn_cfg["layers"],
            "lr": tcn_cfg["lr"],
            "batch_size": tcn_cfg["batch_size"],
            "epochs": tcn_cfg["epochs"],
        }

        ridge_params = {
            "seq_len": ridge_cfg["seq_len"],
            "alpha": ridge_cfg["alpha"],
        }

        print("[PARAMS] LSTM:", lstm_params)
        print("[PARAMS] TCN:", tcn_params)
        print("[PARAMS] RIDGE:", ridge_params)

        lstm_bundle = LSTM.train_and_get_model(train_df, lstm_params)
        tcn_bundle = TCN.train_and_get_model(train_df, tcn_params)
        ridge_bundle = RIDGE.train_and_get_model(train_df, ridge_params)

        # ---------------- predictions ---------------- #
        # LSTM recursive price forecast
        lstm_pred = LSTM.predict_recursive(
            lstm_bundle, df, start_price=None, predict_dates=predict_idx
        )
        lstm_pred.name = "lstm_pred"

        # TCN mean/logvar forecast -> price path
        tcn_mu, tcn_logvar = TCN.predict_recursive(
            tcn_bundle, df, start_price=None, predict_dates=predict_idx
        )
        tcn_pred_vals = df.loc[predict_idx[0], CLOSE] * np.exp(np.cumsum(tcn_mu.values))
        tcn_pred = pd.Series(tcn_pred_vals, index=predict_idx, name="tcn_pred")

        # Ridge one-step-ahead forecast (reconstructed as price path)
        ridge_pred = RIDGE.predict_recursive(
            ridge_bundle, df, start_price=None, predict_dates=predict_idx
        )
        ridge_pred.name = "ridge_pred"

        preds_dict = {
            "lstm": lstm_pred,
            "tcn": tcn_pred,
            "ridge": ridge_pred,
        }

        # ---------------- ensemble with memory + regime prior ---------------- #
        base_w = ensemble_mod.decayed_weight_memory(
            weight_history, decay=0.8, max_months=12
        )

        if not base_w:
            # no history yet: start equal
            n_models = len(preds_dict)
            base_w = {k: 1.0 / n_models for k in preds_dict.keys()}
            print(f"[INFO] No past weight history, using equal base weights: {base_w}")
        else:
            print(f"[INFO] Base weights from 12-month memory: {base_w}")

        regime = classify_regime(df, train_cutoff)
        prior_w = regime_prior(regime)
        print(f"[INFO] Regime for {month.strftime('%Y-%m')} detected as '{regime}' with prior {prior_w}")

        combined_w = ensemble_mod.combine_with_prior(base_w, prior_w)
        print(f"[INFO] Combined weights (memory + prior) used for predictions: {combined_w}")

        ensemble_pred = ensemble_mod.predict_with_weights(preds_dict, combined_w)
        ensemble_pred.name = "ensemble_pred"

        try:
            month_w = ensemble_mod.fit_ridge_weights(preds_dict, actuals, alpha=1.0)
            weight_history.append(month_w)
            print(f"[INFO] Fitted new month weights (stored in history): {month_w}")
        except Exception as e:
            print("[WARN] Ridge weight fitting failed; keeping history unchanged.", e)

        # ---------------- Monte Carlo (DISABLED REGION) ---------------- #
        """
        start_price = float(df.loc[df.index < predict_idx[0], CLOSE].iloc[-1])
        mc_paths = mc_mod.monte_carlo_paths(
            mean_rets=tcn_mu.values,
            logvar_rets=tcn_logvar.values,
            start_price=start_price,
            n_sims=mc_sims,
            random_state=42
        )
        mc_dates = list(predict_idx.insert(0, predict_idx[0] - pd.Timedelta(days=1)))
        mc_dates = pd.to_datetime(mc_dates)
        sim_plot = os.path.join(outputs_sims, f"simulation_{month.strftime('%Y_%m')}.png")
        mc_mod.plot_simulation(
            dates=mc_dates,
            paths=mc_paths,
            actual_series=None,
            out_path=sim_plot,
            title=f"MC {month.strftime('%Y-%m')}"
        )
        """

        # ---------------- Excel Output ---------------- #
        excel_month = month.strftime("%Y_%m")
        excel_path = os.path.join(outputs_excel, f"{excel_month}.xlsx")

        dfs_excel = {
            "lstm": build_output_df("lstm", lstm_pred, actuals),
            "tcn": build_output_df("tcn", tcn_pred, actuals),
            "ridge": build_output_df("ridge", ridge_pred, actuals),
            "ensemble": build_output_df("ensemble", ensemble_pred, actuals),
        }

        mets = {
            "model": ["lstm", "tcn", "ridge", "ensemble"],
            "rmse": [
                compute_rmse(actuals, lstm_pred),
                compute_rmse(actuals, tcn_pred),
                compute_rmse(actuals, ridge_pred),
                compute_rmse(actuals, ensemble_pred),
            ]
        }
        dfs_excel["metrics"] = pd.DataFrame(mets)

        save_excel(excel_path, dfs_excel)
        print(f"[SAVED] {excel_path}")

        # log monthly metrics
        for model_name, series in {
            "lstm": lstm_pred,
            "tcn": tcn_pred,
            "ridge": ridge_pred,
            "ensemble": ensemble_pred,
        }.items():
            metrics_rows.append({
                "month": excel_month,
                "model": model_name,
                "rmse": compute_rmse(actuals, series),
            })

        # ---------------- Plotting ---------------- #
        plt.figure(figsize=(12, 6))
        plt.plot(actuals.index, actuals.values, label="actual")
        plt.plot(lstm_pred.index, lstm_pred.values, label="lstm_pred")
        plt.plot(tcn_pred.index, tcn_pred.values, label="tcn_pred")
        plt.plot(ridge_pred.index, ridge_pred.values, label="ridge_pred")
        plt.plot(ensemble_pred.index, ensemble_pred.values, label="ensemble_pred")

        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.title(f"Backtest (cutoff=2nd, horizon=22 days) {excel_month}")
        plt.legend()
        ensure_dir(outputs_sims)
        plot_path = os.path.join(outputs_sims, f"backtest_{excel_month}.png")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"[PLOT] Saved {plot_path}")

    summary = pd.DataFrame(metrics_rows)
    summary.to_csv(os.path.join(outputs_excel, "metrics_summary.csv"), index=False)
    print("[DONE] Backtest complete, metrics_summary saved.")


# ---------------------- CLI Entrypoint ---------------------- #
if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    run_backtest()
