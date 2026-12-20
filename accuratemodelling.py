import time
import joblib
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 5 cities covering diverse Pakistani climates (urban, smog, coastal, arid, valley)
cities = {
    "Islamabad": (33.6844, 73.0479),
    "Lahore": (31.5204, 74.3587),
    "Karachi": (24.8607, 67.0011),
    "Quetta": (30.1798, 66.9750),
    "Peshawar": (34.0151, 71.5249),
}

start_date, end_date = "2025-01-01", "2025-12-31"
all_dfs = []

for city, (lat, lon) in cities.items():
  print(f"Fetching 1 year of real data for {city}...")

  w_res = requests.get(
      "https://archive-api.open-meteo.com/v1/archive?",
      params={
          "latitude": lat,
          "longitude": lon,
          "start_date": start_date,
          "end_date": end_date,
          "hourly": ["cloud_cover", "relative_humidity_2m", "is_day"],
          "timezone": "auto",
      },
  ).json()["hourly"]

  aq_res = requests.get(
      "https://air-quality-api.open-meteo.com/v1/air-quality?",
      params={
          "latitude": lat,
          "longitude": lon,
          "start_date": start_date,
          "end_date": end_date,
          "hourly": ["pm2_5"],
          "timezone": "auto",
      },
  ).json()["hourly"]

  city_df = pd.DataFrame({
      "cloud_cover": w_res["cloud_cover"],
      "humidity": w_res["relative_humidity_2m"],
      "pm2_5": aq_res["pm2_5"],
      "is_night": [0 if d == 1 else 1 for d in w_res["is_day"]],
  }).dropna()

  all_dfs.append(city_df)
  time.sleep(0.5)  # Pause briefly to avoid API rate limits

# Combine all 5 cities (~43,800 rows)
df = pd.concat(all_dfs, ignore_index=True)


def label_visibility(row):
  if row["is_night"] == 0 or row["cloud_cover"] > 60 or row["pm2_5"] > 150:
    return "Not Visible"
  elif (
      row["cloud_cover"] >= 25
      or row["humidity"] > 80
      or row["pm2_5"] > 75
  ):
    return "Partially Obscured"
  else:
    return "Clear to Spot"


df["visibility"] = df.apply(label_visibility, axis=1)
df.to_csv("pakistan_multi_city_weather.csv", index=False)

# Train/Test Split & Train Random Forest
X = df[["cloud_cover", "humidity", "pm2_5", "is_night"]]
y = df["visibility"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print(f"\n✅ Trained on {len(X_train):,} real multi-city hourly records!")
print(f"🎯 Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.2%}")

joblib.dump(model, "visibility_model.pkl")

