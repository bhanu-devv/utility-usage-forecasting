"""Clean the raw daily data and build model features."""
import numpy as np
import pandas as pd

FEATURES = [
    "avg_temp_f", "hdd", "cdd", "in_session", "is_weekend", "dow", "month",
    "sqft_k", "lag_1", "lag_7", "roll_mean_7", "roll_std_7",
    "type_academic", "type_admin", "type_lab", "type_residential",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Sort, validate, and fill short meter gaps by interpolation within each series."""
    df = df.sort_values(["building_id", "utility", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    dupes = df.duplicated(["building_id", "utility", "date"]).sum()
    assert dupes == 0, f"{dupes} duplicate readings found"
    assert (df["usage"].dropna() >= 0).all(), "negative usage found"
    df["usage_missing"] = df["usage"].isna().astype(int)
    df["usage"] = df.groupby(["building_id", "utility"])["usage"].transform(
        lambda s: s.interpolate(limit=3).bfill().ffill()
    )
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar, lag, and rolling features. Lags use only past days (no leakage)."""
    df = df.copy()
    g = df.groupby(["building_id", "utility"])["usage"]
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["lag_1"] = g.shift(1)
    df["lag_7"] = g.shift(7)
    df["roll_mean_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["roll_std_7"] = g.transform(lambda s: s.shift(1).rolling(7).std())
    for t in ["academic", "admin", "lab", "residential"]:
        df[f"type_{t}"] = (df["building_type"] == t).astype(int)
    return df.dropna(subset=["lag_1", "lag_7", "roll_mean_7", "roll_std_7"]).reset_index(drop=True)


def time_split(df: pd.DataFrame, cutoff: str = "2025-07-01"):
    """Train on the first two fiscal years, test on the last one."""
    return df[df["date"] < cutoff].copy(), df[df["date"] >= cutoff].copy()


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true > 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
