import json
from datetime import datetime, timezone
import requests
import pandas as pd
import numpy as np
import joblib

LAT, LON = 37.8444, 27.8458  # Aydın, Efeler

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
            "precipitation"
        ],
        "models": ["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        "timezone": "auto"
    }
    res = requests.get(url, params=params, timeout=30)
    res.raise_for_status()
    return res.json()

print("1. Canlı model verileri çekiliyor...")
raw = fetch_live_forecasts()
df = pd.DataFrame(raw["hourly"])
df["time_dt"] = pd.to_datetime(df["time"])

# Eğitimle birebir aynı özellik mühendisliği
df["hour_sin"] = np.sin(2 * np.pi * df["time_dt"].dt.hour / 24.0)
df["hour_cos"] = np.cos(2 * np.pi * df["time_dt"].dt.hour / 24.0)
df["month_sin"] = np.sin(2 * np.pi * df["time_dt"].dt.month / 12.0)
df["month_cos"] = np.cos(2 * np.pi * df["time_dt"].dt.month / 12.0)

temp_cols = [c for c in df.columns if c.startswith("temperature_2m_")]
df["model_temp_mean"] = df[temp_cols].mean(axis=1)
df["model_temp_std"] = df[temp_cols].std(axis=1)

# Modeli yükle ve tahmin üret
bundle = joblib.load("aydin_temp_ai.pkl")
model = bundle["model"]
features = bundle["features"]

# Eksik saatleri (ör. ICON 8 gün sonrası) diğer modellerin ortalamasıyla doldur
X = df[features].copy()
for col in X.columns:
    if X[col].isna().any():
        prefix = col.rsplit("_", 1)[0]
        same_group = [c for c in X.columns if c.startswith(prefix)]
        X[col] = X[col].fillna(X[same_group].mean(axis=1))

df["ai_temp"] = np.round(model.predict(X), 1)

# PWA uyumlu yardımcı ortalamalar (yağış, rüzgar, basınç, nem)
def avg_cols(prefix, dec=1):
    cols = [c for c in df.columns if c.startswith(prefix)]
    return [round(float(v), dec) if pd.notna(v) else None for v in df[cols].mean(axis=1)]

hourly_out = {
    "time": df["time"].tolist(),
    "temperature_2m": df["ai_temp"].tolist(),
    "precipitation": avg_cols("precipitation_", 2),
    "wind_speed_10m": avg_cols("wind_speed_10m_", 1),
    "pressure_msl": avg_cols("pressure_msl_", 1),
    "relative_humidity_2m": avg_cols("relative_humidity_2m_", 0)
}

# Günlük özet hesapla
df["date"] = df["time"].str.slice(0, 10)
df["precip_mean"] = hourly_out["precipitation"]
daily_grp = df.groupby("date", sort=True)

daily_out = {
    "time": [],
    "temperature_2m_max": [],
    "temperature_2m_min": [],
    "precipitation_sum": [],
    "weather_code": []
}

for d_str, grp in daily_grp:
    t_max = round(float(grp["ai_temp"].max()), 1)
    t_min = round(float(grp["ai_temp"].min()), 1)
    p_sum = round(float(grp["precip_mean"].fillna(0).sum()), 1)
    w_code = 73 if (p_sum > 0.2 and t_min <= 1.5) else (63 if p_sum > 0.2 else 2)
    daily_out["time"].append(d_str)
    daily_out["temperature_2m_max"].append(t_max)
    daily_out["temperature_2m_min"].append(t_min)
    daily_out["precipitation_sum"].append(p_sum)
    daily_out["weather_code"].append(w_code)

output = {
    "model_name": "Aydın AI (Super-Ensemble)",
    "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    "elevation": raw.get("elevation", 65),
    "hourly": hourly_out,
    "daily": daily_out
}

with open("aydin_ai.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False)

print("2. Tahmin tamamlandı -> aydin_ai.json oluşturuldu.")