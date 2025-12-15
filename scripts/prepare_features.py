import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from utils.technicals import compute_indicators

ASSETS = {
    "brent": "BZ=F",
    "wti": "CL=F",
    "dxy": "DX-Y.NYB",
    "usdinr": "INR=X",
    "vix": "^VIX",
}

PARQUET_DIR = "data/parquet"
ADX_LOOKBACK = 10

# ---------------------------------------------------------------
# FAST LOADER WITH PARQUET CACHE
# ---------------------------------------------------------------

def fast_load_asset(raw_path: str, asset_name: str, ticker: str) -> pd.DataFrame:
    """
    If parquet exists: load instantly
    Else: load CSV once, convert to parquet
    """
    os.makedirs(PARQUET_DIR, exist_ok=True)
    parquet_path = os.path.join(PARQUET_DIR, f"{asset_name}.parquet")
    csv_path = os.path.join(raw_path, f"{asset_name}.csv")

    # Fast path
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        df.index = pd.to_datetime(df.index)
        return df

    # Fallback to CSV slow parse (only once ever)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"[ERROR] Missing file: {csv_path}")

    df = pd.read_csv(
        csv_path,
        header=[0, 1],
        index_col=0,
        dayfirst=True,
    )

    df.index.name = "date"
    df.index = df.index.astype(str).str.strip()
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()].sort_index()

    # extract simple OHLCV format
    wanted = ["Open","High","Low","Close","Volume","Price"]
    simple = pd.DataFrame(index=df.index)
    for field in wanted:
        col = (field, ticker)
        if col in df.columns:
            simple[field] = df[col]

    required = ["Open","High","Low","Close","Volume"]
    missing = [x for x in required if x not in simple.columns]
    if missing:
        raise ValueError(f"{asset_name} missing OHLCV: {missing}")

    # Save to parquet (10–20x faster next time)
    simple.to_parquet(parquet_path)

    return simple

# ---------------------------------------------------------------
# FEATURE HELPERS
# ---------------------------------------------------------------

_global_lr = LinearRegression()   # avoid re-instantiation

def rolling_vol(ret, windows=[5,10,20]):
    return pd.concat(
        {f"vol_{w}": ret.rolling(w).std() for w in windows},
        axis=1
    )

def rolling_ma_ret(ret, windows=[5,10]):
    return pd.concat(
        {f"ma_ret_{w}": ret.rolling(w).mean() for w in windows},
        axis=1
    )

def return_slope(ret, windows=[5,10]):
    arr = ret.values
    idx = ret.index
    out_frames = {}

    for w in windows:
        slopes = np.full(len(arr), np.nan)
        for i in range(w, len(arr)):
            window_vals = arr[i-w:i]
            if np.isnan(window_vals).any() or np.isinf(window_vals).any():
                continue
            X = np.arange(w).reshape(-1,1)
            y = window_vals.reshape(-1,1)
            _global_lr.fit(X,y)
            slopes[i] = _global_lr.coef_[0][0]
        out_frames[f"ret_slope_{w}"] = slopes

    return pd.DataFrame(out_frames, index=idx)

def atr(df, period=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    return tr.rolling(period).mean()

def garman_klass_vol(df):
    return (
        0.5 * np.log(df["High"]/df["Low"])**2
        - (2*np.log(2)-1)*(np.log(df["Close"]/df["Open"]))**2
    )

def obv(df):
    close = df["Close"]
    vol = df["Volume"]
    return (np.sign(close.diff()) * vol).fillna(0).cumsum()

def avg_vol_ratio(df, period=20):
    return df["Volume"] / df["Volume"].rolling(period).mean()

def pct_distance_MA(df, periods=[20,50,100]):
    close = df["Close"]
    out = {}
    for p in periods:
        ma = close.rolling(p).mean()
        out[f"pct_dist_ma{p}"] = (close - ma) / ma
    return pd.DataFrame(out)

def zscore(series, window=50):
    rmean = series.rolling(window).mean()
    rstd = series.rolling(window).std()
    return (series - rmean) / rstd

def rolling_entropy(ret, window=20):
    arr = ret.values
    out = np.full(len(arr), np.nan)

    for i in range(window, len(arr)):
        w = arr[i-window:i]
        if np.isnan(w).any() or np.isinf(w).any():
            continue
        hist, _ = np.histogram(w, bins=10, density=True)
        hist = hist[hist > 0]
        if len(hist):
            out[i] = -np.sum(hist * np.log(hist))

    return pd.Series(out, index=ret.index)

def ema_slope(series, period):
    ema = series.ewm(span=period, adjust=False).mean()
    arr = ema.values
    slopes = np.full(len(arr), np.nan)

    for i in range(period, len(arr)):
        y = arr[i-period:i].reshape(-1,1)
        X = np.arange(period).reshape(-1,1)
        _global_lr.fit(X,y)
        slopes[i] = _global_lr.coef_[0][0]

    return pd.Series(slopes, index=series.index)

# ---------------------------------------------------------------
# ADX + MOMENTUM (brent/wti/dxy only)
# ---------------------------------------------------------------

def compute_adx(df, n=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    plus_dm = (high.diff()).clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm[plus_dm < minus_dm] = 0
    minus_dm[minus_dm < plus_dm] = 0

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/n, adjust=False).mean()
    pdi = 100 * (plus_dm.ewm(alpha=1/n, adjust=False).mean() / atr)
    ndi = 100 * (minus_dm.ewm(alpha=1/n, adjust=False).mean() / atr)

    dx = (100 * (pdi - ndi).abs() / (pdi + ndi)).fillna(0)
    adx = dx.ewm(alpha=1/n, adjust=False).mean()

    return pdi, ndi, adx

def momentum_block(close):
    out = pd.DataFrame(index=close.index)

    out["mom_3"] = close.pct_change(3)
    out["mom_5"] = close.pct_change(5)
    out["mom_7"] = close.pct_change(7)
    out["mom_10"] = close.pct_change(10)

    out["roc_3"] = close.diff(3)
    out["roc_5"] = close.diff(5)
    out["roc_7"] = close.diff(7)
    out["roc_10"] = close.diff(10)

    out["vol_norm_5"] = out["roc_5"] / (close.rolling(5).std())
    out["vol_norm_10"] = out["roc_10"] / (close.rolling(10).std())

    out["break_high_10"] = (close >= close.rolling(10).max()).astype(int)
    out["break_low_10"] = (close <= close.rolling(10).min()).astype(int)

    ema10 = close.ewm(span=10).mean()
    ema20 = close.ewm(span=20).mean()
    ema50 = close.ewm(span=50).mean()

    out["ema10_dist"] = (close - ema10) / ema10
    out["ema20_dist"] = (close - ema20) / ema20
    out["ema50_dist"] = (close - ema50) / ema50

    out["acc_5"] = out["mom_5"].diff()
    out["acc_10"] = out["mom_10"].diff()

    return out

# ---------------------------------------------------------------
# MAIN BUILDER
# ---------------------------------------------------------------

def build_feature_matrix(raw_path="data") -> pd.DataFrame:
    asset_frames = {}

    for asset_name, ticker in ASSETS.items():
        base = fast_load_asset(raw_path, asset_name, ticker)

        base["ret"] = np.log(base["Close"] / base["Close"].shift(1))

        # TA
        ta = compute_indicators(base[["Open","High","Low","Close","Volume"]].copy())
        vol_df = rolling_vol(base["ret"])
        ma_ret = rolling_ma_ret(base["ret"])
        slope = return_slope(base["ret"])
        atr_df = atr(base)
        gk = garman_klass_vol(base)
        obv_df = obv(base)
        avgvr = avg_vol_ratio(base)
        pct_ma = pct_distance_MA(base)
        zsc = zscore(base["Close"])
        entr = rolling_entropy(base["ret"])
        ema100 = ema_slope(base["Close"], 100)
        ema200 = ema_slope(base["Close"], 200)

        df = pd.concat([
            base,
            ta[["rsi_14","macd","macd_signal","stoch_k","cci_20"]],
            vol_df,
            ma_ret,
            slope,
            atr_df.rename("atr_14"),
            gk.rename("gk_vol"),
            obv_df.rename("obv"),
            avgvr.rename("volume_ratio"),
            pct_ma,
            zsc.rename("zscore_50"),
            entr.rename("ret_entropy_20"),
            ema100.rename("ema100_slope"),
            ema200.rename("ema200_slope")
        ], axis=1)

        if asset_name in ["brent","wti","dxy"]:
            mom = momentum_block(base["Close"]).add_prefix(f"{asset_name}_")
            pdi, ndi, adx = compute_adx(base, n=ADX_LOOKBACK)
            df[f"{asset_name}_pdi_{ADX_LOOKBACK}"] = pdi
            df[f"{asset_name}_ndi_{ADX_LOOKBACK}"] = ndi
            df[f"{asset_name}_adx_{ADX_LOOKBACK}"] = adx
            df = pd.concat([df, mom], axis=1)

        asset_frames[asset_name] = df.add_prefix(f"{asset_name}_")

    # merge all assets
    full = pd.concat(asset_frames.values(), axis=1).sort_index().ffill()

    # final target
    full["close"] = full["brent_Close"].astype(float)
    full["log_ret"] = np.log(full["close"] / full["close"].shift(1))

    # cross-asset dependencies
    for asset_name in ASSETS:
        if asset_name == "brent":
            continue
        full[f"corr20_brent_{asset_name}"] = (
            full["brent_ret"].rolling(20).corr(full[f"{asset_name}_ret"])
        )
        full[f"corr60_brent_{asset_name}"] = (
            full["brent_ret"].rolling(60).corr(full[f"{asset_name}_ret"])
        )

    for asset_name in ASSETS:
        if asset_name == "brent":
            continue
        full[f"spread_ratio_{asset_name}"] = (
            full["brent_Close"] / full[f"{asset_name}_Close"]
        )
        full[f"ret_spread_{asset_name}"] = (
            full["brent_ret"] - full[f"{asset_name}_ret"]
        )

    full["oil_fx_pressure"] = full["brent_ret"] - full["usdinr_ret"]
    full["oil_usd_pressure"] = full["brent_ret"] - full["dxy_ret"]
    full["risk_off_pressure"] = full["brent_ret"] - full["vix_ret"]

    # calendar features
    dt = full.index
    full["dow"] = dt.weekday
    full["dom"] = dt.day
    full["month"] = dt.month
    full["is_month_end"] = dt.is_month_end.astype(int)
    full["is_month_start"] = dt.is_month_start.astype(int)

    # NA handling
    na_mask = full.isna()
    full = full.bfill()
    full = full.mask(na_mask, full * 0.001).fillna(1e-9)

    return full

# ---------------------------------------------------------------

def save_feature_matrix(df, path="data/feature_matrix.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=True)
    print(f"[INFO] Saved feature matrix to {path} | shape={df.shape}")

# ---------------------------------------------------------------

if __name__ == "__main__":
    print("[INFO] Building enriched feature matrix...")
    fm = build_feature_matrix()
    save_feature_matrix(fm)
