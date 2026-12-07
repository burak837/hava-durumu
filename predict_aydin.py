import json
import os
from datetime import datetime, timezone
import requests
import pandas as pd
import numpy as np
import joblib

LAT, LON = 37.8444, 27.8458  # Aydın, Efeler
MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless"]

def fetch_live_forecasts():
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "forecast_days": 10,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "wind_direction_10m",
            "pressure_msl",
            "cloud_cover",
            "shortwave_radiation",
            "precipitation"
        ],
        "models": MODELS,
        "timezone": "auto"
    }
    res = requests.get(url, params=params, timeout=30)
    res.raise_for_status()
    return res.json()

print("1. Canlı model verileri çekiliyor...")
raw = fetch_live_forecasts()
df = pd.DataFrame(raw["hourly"])
dt = pd.to_datetime(df["time"])

# Eksik model saatlerini (ör. ICON 8. günden sonra) grup ortalamasıyla doldur
for prefix in [
    "temperature_2m_", "relative_humidity_2m_", "wind_speed_10m_",
    "wind_direction_10m_", "pressure_msl_", "cloud_cover_",
    "shortwave_radiation_", "precipitation_"
]:
    cols = [c for c in df.columns if c.startswith(prefix)]
    if cols:
        row_mean = df[cols].mean(axis=1)
        for c in cols:
            df[c] = df[c].fillna(row_mean)

# Ortak zaman ve fiziksel özellikler
df["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24.0)
df["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24.0)
df["month_sin"] = np.sin(2 * np.pi * dt.dt.month / 12.0)
df["month_cos"] = np.cos(2 * np.pi * dt.dt.month / 12.0)

temp_cols = [c for c in df.columns if c.startswith("temperature_2m_")]
df["model_temp_mean"] = df[temp_cols].mean(axis=1)
df["model_temp_std"] = df[temp_cols].std(axis=1).fillna(0)

p_cols = [c for c in df.columns if c.startswith("precipitation_")]
df["model_precip_mean"] = df[p_cols].mean(axis=1)
df["model_precip_max"] = df[p_cols].max(axis=1)
df["model_precip_std"] = df[p_cols].std(axis=1).fillna(0)
df["model_precip_3h_sum"] = df["model_precip_mean"].rolling(3, min_periods=1).sum()

for m in MODELS:
    spd_col = f"wind_speed_10m_{m}"
    dir_col = f"wind_direction_10m_{m}"
    if spd_col in df.columns and dir_col in df.columns:
        rad = np.deg2rad(df[dir_col])
        df[f"wind_u_{m}"] = -df[spd_col] * np.sin(rad)
        df[f"wind_v_{m}"] = -df[spd_col] * np.cos(rad)

pres_cols = [c for c in df.columns if c.startswith("pressure_msl_")]
hum_cols = [c for c in df.columns if c.startswith("relative_humidity_2m_")]
pres_mean = df[pres_cols].mean(axis=1)
hum_mean = df[hum_cols].mean(axis=1)
df["pressure_diff_3h"] = pres_mean.diff(3).bfill()
df["pressure_diff_6h"] = pres_mean.diff(6).bfill()
df["temp_diff_3h"] = df["model_temp_mean"].diff(3).bfill()
df["humidity_mean"] = hum_mean
df["humidity_diff_3h"] = hum_mean.diff(3).bfill()

# 1) Sıcaklık AI Tahmini (v2 Residual)
temp_bundle = joblib.load("aydin_temp_ai.pkl")
X_temp = df[temp_bundle["features"]].ffill().bfill()
if temp_bundle.get("version") == "v2_residual":
    df["ai_temp"] = np.round(df["model_temp_mean"] + temp_bundle["model"].predict(X_temp), 1)
else:
    df["ai_temp"] = np.round(temp_bundle["model"].predict(X_temp), 1)

# 2) Yağış AI Tahmini (İki Aşamalı)
if os.path.exists("aydin_precip_ai.pkl"):
    p_bundle = joblib.load("aydin_precip_ai.pkl")
    X_p = df[p_bundle["features"]].ffill().bfill()
    probs = p_bundle["clf"].predict_proba(X_p)[:, 1]
    raw_amt = np.expm1(np.clip(p_bundle["reg"].predict(X_p), 0, None))
    thr = p_bundle.get("threshold", 0.45)
    df["ai_precip"] = np.round(np.where(probs >= thr, raw_amt, 0.0), 2)
else:
    df["ai_precip"] = np.round(df["model_precip_mean"].fillna(0), 2)

def avg_cols(prefix, dec=1):
    cols = [c for c in df.columns if c.startswith(prefix)]
    return [round(float(v), dec) if pd.notna(v) else None for v in df[cols].mean(axis=1)]

hourly_out = {
    "time": df["time"].tolist(),
    "temperature_2m": df["ai_temp"].tolist(),
    "precipitation": df["ai_precip"].tolist(),
    "wind_speed_10m": avg_cols("wind_speed_10m_", 1),
    "pressure_msl": avg_cols("pressure_msl_", 1),
    "relative_humidity_2m": avg_cols("relative_humidity_2m_", 0),
    "cloud_cover": avg_cols("cloud_cover_", 0)
}

df["date"] = df["time"].str.slice(0, 10)
daily_out = {"time": [], "temperature_2m_max": [], "temperature_2m_min": [], "precipitation_sum": [], "weather_code": []}

for d_str, grp in df.groupby("date", sort=True):
    t_max = round(float(grp["ai_temp"].max()), 1)
    t_min = round(float(grp["ai_temp"].min()), 1)
    p_sum = round(float(grp["ai_precip"].fillna(0).sum()), 1)
    w_code = 73 if (p_sum > 0.2 and t_min <= 1.5) else (63 if p_sum > 0.2 else 2)
    daily_out["time"].append(d_str)
    daily_out["temperature_2m_max"].append(t_max)
    daily_out["temperature_2m_min"].append(t_min)
    daily_out["precipitation_sum"].append(p_sum)
    daily_out["weather_code"].append(w_code)

output = {
    "model_name": "Aydın AI v2 (Sıcaklık + Yağış MOS)",
    "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    "elevation": raw.get("elevation", 65),
    "hourly": hourly_out,
    "daily": daily_out
}

with open("aydin_ai.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False)

print("2. Aydın AI (Sıcaklık + Yağış) tamamlandı -> aydin_ai.json oluşturuldu.")