"""End-to-end pipeline: generate data, train forecasting models, detect anomalies, save results.

Run from the project root:  python src/run_pipeline.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, precision_score, recall_score, f1_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import generate_data
from features import FEATURES, add_features, clean, mape, time_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    raw = generate_data.main(str(ROOT / "data"))
    df = add_features(clean(raw))
    # Train forecasting models on normal days only, so leaks don't teach the model to expect leaks.
    train, test = time_split(df)
    train_fit = train[train["is_leak"] == 0]

    results, models = {}, {}
    for util in sorted(df["utility"].unique()):
        tr, te = train_fit[train_fit["utility"] == util], test[test["utility"] == util]
        X_tr, y_tr, X_te, y_te = tr[FEATURES], tr["usage"], te[FEATURES], te["usage"]

        candidates = {
            "Seasonal naive (same day last week)": None,
            "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "Gradient boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0),
        }
        util_res = {}
        for name, model in candidates.items():
            if model is None:
                pred = te["lag_7"].to_numpy()
            else:
                model.fit(X_tr, y_tr)
                pred = model.predict(X_te)
                models[(util, name)] = model
            normal = (te["is_leak"] == 0).to_numpy()
            util_res[name] = {
                "MAE": round(mean_absolute_error(y_te[normal], pred[normal]), 1),
                "MAPE_%": round(mape(y_te[normal], pred[normal]), 1),
                "R2": round(r2_score(y_te[normal], pred[normal]), 3),
            }
        results[util] = util_res
        test.loc[te.index, "forecast"] = models[(util, "Gradient boosting")].predict(X_te)

    # Anomaly detection 1: forecast residuals. Flag days far above the forecast,
    # scaled by each series' typical residual spread from the training period.
    train_gb = train_fit.copy()
    for util in df["utility"].unique():
        idx = train_gb["utility"] == util
        train_gb.loc[idx, "forecast"] = models[(util, "Gradient boosting")].predict(train_gb.loc[idx, FEATURES])
    train_gb["resid"] = train_gb["usage"] - train_gb["forecast"]
    spread = train_gb.groupby(["building_id", "utility"])["resid"].std().rename("resid_sd")
    test = test.join(spread, on=["building_id", "utility"])
    test["resid_z"] = (test["usage"] - test["forecast"]) / test["resid_sd"]
    test["flag_residual"] = (test["resid_z"] > 3).astype(int)

    # Anomaly detection 2: Isolation Forest on usage relative to recent behavior and weather.
    test["ratio_to_week"] = test["usage"] / test["roll_mean_7"]
    test["ratio_to_forecast"] = test["usage"] / test["forecast"]
    iso_feats = ["ratio_to_week", "ratio_to_forecast", "hdd", "cdd"]
    test["flag_iforest"] = 0
    for util in ["steam", "water"]:
        idx = test["utility"] == util
        iso = IsolationForest(n_estimators=300, contamination=0.03, random_state=0)
        test.loc[idx, "flag_iforest"] = (iso.fit_predict(test.loc[idx, iso_feats]) == -1).astype(int)

    leak_scope = test[test["utility"].isin(["steam", "water"])]
    anomaly = {}
    for col, label in [("flag_residual", "Forecast residual (z > 3)"), ("flag_iforest", "Isolation Forest")]:
        anomaly[label] = {
            "precision": round(precision_score(leak_scope["is_leak"], leak_scope[col]), 3),
            "recall": round(recall_score(leak_scope["is_leak"], leak_scope[col]), 3),
            "f1": round(f1_score(leak_scope["is_leak"], leak_scope[col]), 3),
        }
    # Event-level recall: a leak counts as caught if any of its days is flagged.
    ev = leak_scope[leak_scope["is_leak"] == 1].copy()
    ev["event"] = (ev.groupby(["building_id", "utility"])["date"].diff().dt.days != 1).cumsum()
    caught = ev.groupby("event")["flag_residual"].max()
    anomaly["Leak events caught (residual method)"] = f"{int(caught.sum())} of {len(caught)}"

    # Feature importance for the electric gradient-boosting model.
    te_e = test[test["utility"] == "electric"]
    pi = permutation_importance(models[("electric", "Gradient boosting")], te_e[FEATURES], te_e["usage"],
                                n_repeats=5, random_state=0)
    importance = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)

    # Save results.
    summary = {"forecast_test_FY2026": results, "anomaly_detection_test_FY2026": anomaly,
               "rows": len(raw), "buildings": int(raw["building_id"].nunique())}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    test[test["flag_residual"] == 1][["date", "building_id", "utility", "usage", "forecast", "resid_z", "is_leak"]] \
        .sort_values("resid_z", ascending=False).to_csv(OUT / "flagged_anomalies.csv", index=False)
    importance.round(2).to_csv(OUT / "feature_importance_electric.csv", header=["importance"])

    # Charts.
    b = test[(test["building_id"] == "B05") & (test["utility"] == "electric")]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(b["date"], b["usage"], lw=1, label="Actual")
    ax.plot(b["date"], b["forecast"], lw=1, label="Forecast (gradient boosting)")
    ax.set_title("Daily electric use, building B05, FY2026 test year")
    ax.set_ylabel("kWh"); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "forecast_vs_actual.png", dpi=120)

    s = test[(test["utility"] == "steam")]
    sb = s[s["building_id"] == s[s["is_leak"] == 1]["building_id"].iloc[0]] if s["is_leak"].any() else s[s["building_id"] == "B01"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(sb["date"], sb["usage"], lw=1, label="Actual")
    ax.plot(sb["date"], sb["forecast"], lw=1, label="Forecast")
    ax.scatter(sb.loc[sb["flag_residual"] == 1, "date"], sb.loc[sb["flag_residual"] == 1, "usage"],
               color="red", s=14, label="Flagged anomaly", zorder=3)
    ax.set_title(f"Steam use and flagged leak days, building {sb['building_id'].iloc[0]}")
    ax.set_ylabel("klb"); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "anomalies_steam.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    importance.head(8)[::-1].plot.barh(ax=ax)
    ax.set_title("Top features, electric forecast (permutation importance)")
    fig.tight_layout(); fig.savefig(OUT / "feature_importance.png", dpi=120)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
