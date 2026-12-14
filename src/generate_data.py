"""Generate a synthetic daily utility-usage dataset for a university campus.

The data is fictional. It mimics patterns seen in real campus utility data:
weather-driven heating and cooling load, weekday/weekend and semester cycles,
building size differences, random noise, and injected leak events (labeled),
so forecasting and anomaly-detection models can be trained and evaluated.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START, END = "2023-07-01", "2026-06-30"  # three fiscal years
N_BUILDINGS = 20
UTILITIES = {
    # name: (base use per 1,000 sq ft per day, heating sensitivity, cooling sensitivity, unit)
    "electric": (9.0, 0.02, 0.35, "kWh"),
    "steam": (4.0, 0.45, 0.00, "klb"),
    "water": (1.2, 0.00, 0.03, "kgal"),
}


def weather(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Daily average temperature (F) for a Great Lakes climate, plus degree days."""
    doy = dates.dayofyear.to_numpy()
    temp = 50 - 23 * np.cos(2 * np.pi * (doy - 20) / 365.25) + rng.normal(0, 6, len(dates))
    return pd.DataFrame(
        {
            "date": dates,
            "avg_temp_f": temp.round(1),
            "hdd": np.clip(65 - temp, 0, None).round(1),
            "cdd": np.clip(temp - 65, 0, None).round(1),
        }
    )


def academic_flag(dates: pd.DatetimeIndex) -> np.ndarray:
    """1 when classes are in session (fall and spring semesters), else 0."""
    m, d = dates.month, dates.day
    fall = ((m == 8) & (d >= 25)) | m.isin([9, 10, 11]) | ((m == 12) & (d <= 15))
    spring = ((m == 1) & (d >= 15)) | m.isin([2, 3, 4]) | ((m == 5) & (d <= 10))
    return (fall | spring).astype(int)


def main(out_dir: str = "data") -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START, END, freq="D")
    wx = weather(dates, rng)
    wx["in_session"] = academic_flag(dates)
    wx["is_weekend"] = (dates.dayofweek >= 5).astype(int)

    buildings = pd.DataFrame(
        {
            "building_id": [f"B{i:02d}" for i in range(1, N_BUILDINGS + 1)],
            "sqft_k": rng.integers(25, 260, N_BUILDINGS),  # thousands of sq ft
            "building_type": rng.choice(["academic", "residential", "lab", "admin"], N_BUILDINGS,
                                        p=[0.45, 0.2, 0.15, 0.2]),
        }
    )
    type_factor = {"academic": 1.0, "residential": 1.15, "lab": 1.6, "admin": 0.8}

    rows = []
    for b in buildings.itertuples():
        for util, (base, heat, cool, unit) in UTILITIES.items():
            occupancy = 0.55 + 0.35 * wx["in_session"] + (-0.25 * wx["is_weekend"])
            if b.building_type == "residential":
                occupancy = 0.75 + 0.25 * wx["in_session"]
            load = b.sqft_k * type_factor[b.building_type] * (
                base * occupancy + heat * wx["hdd"] + cool * wx["cdd"]
            )
            noise = rng.normal(1.0, 0.06, len(dates))
            usage = (load * noise).clip(lower=0)

            # Inject leak events: usage jumps 35-90% for 3-12 days (labeled).
            leak = np.zeros(len(dates), dtype=int)
            if util in ("steam", "water"):
                for _ in range(rng.integers(1, 4)):
                    s = rng.integers(60, len(dates) - 15)
                    length = rng.integers(3, 13)
                    usage[s:s + length] *= rng.uniform(1.35, 1.9)
                    leak[s:s + length] = 1

            rows.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "building_id": b.building_id,
                        "utility": util,
                        "unit": unit,
                        "usage": usage.round(2),
                        "is_leak": leak,
                    }
                )
            )

    df = pd.concat(rows, ignore_index=True)
    df = df.merge(wx, on="date").merge(buildings, on="building_id")

    # A few missing readings, like real meter gaps.
    gap_idx = rng.choice(df.index, size=int(len(df) * 0.003), replace=False)
    df.loc[gap_idx, "usage"] = np.nan

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "campus_utility_daily.csv", index=False)
    buildings.to_csv(out / "buildings.csv", index=False)
    print(f"Wrote {len(df):,} rows for {N_BUILDINGS} buildings x {len(UTILITIES)} utilities "
          f"({dates.min().date()} to {dates.max().date()}); {df['is_leak'].sum():,} leak-days labeled.")
    return df


if __name__ == "__main__":
    main()
