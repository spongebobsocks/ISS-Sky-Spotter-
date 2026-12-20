import joblib
import pandas as pd
import requests

# 1. Load your frozen AI model (NO CSV or .fit() needed!)
model = joblib.load("visibility_model.pkl")

def get_pakistan_city_coords(city_name: str):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {
        "name": city_name,
        "count": 5,
        "language": "en",
        "format": "json"
    }
    res = requests.get(url, params=params, timeout=5).json()
    
    for place in res.get("results", []):
        if place.get("country_code") == "PK":
            return {
                "name": place["name"],
                "province": place.get("admin1", ""),
                "lat": place["latitude"],
                "lon": place["longitude"]
            }
    return None

city_info=get_pakistan_city_coords(input("Enter your city:"))
lat=city_info["lat"]
lon=city_info["lon"]

import requests

weather_url = "https://api.open-meteo.com/v1/forecast?"
weather_params = {
    "latitude": lat,
    "longitude": lon,
    "current": ["cloud_cover", "is_day", "relative_humidity_2m"],
    "timezone": "auto"
}
w_res = requests.get(weather_url, params=weather_params)
weather_data = w_res.json()
weather_res = weather_data["current"]

# 2. Air Quality API (Note the 'air-quality-api.' subdomain and '/v1/air-quality' path)
aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality?"
aq_params = {
    "latitude": lat,
    "longitude": lon,
    "current": ["pm2_5"],
    "timezone": "auto"
}
aq_res = requests.get(aq_url, params=aq_params)
aq_data = aq_res.json()
aqoo_res = aq_data["current"]

# 3. Combine and print results
combined_data = {
    "time": weather_res["time"],
    "cloud_cover_percent": weather_res["cloud_cover"],
    "is_day": bool(weather_res["is_day"]),
    "humidity_percent": weather_res["relative_humidity_2m"],
    "pm2_5_ug_m3": aqoo_res["pm2_5"]
}

# 4. Format live data into the exact 4 columns your model expects
is_night = 0 if weather_res["is_day"] == 1 else 1

live_sky = pd.DataFrame(
    [[
        weather_res["cloud_cover"],
        weather_res["relative_humidity_2m"],
        aqoo_res["pm2_5"],
        is_night,
    ]],
    columns=["cloud_cover", "humidity", "pm2_5", "is_night"],
)

# 5. Predict visibility & confidence!
verdict = model.predict(live_sky)[0]
confidence = max(model.predict_proba(live_sky)[0]) * 100

print(f"\n📍 City: {city_info['name']}")
print(
    f"☁️ Clouds: {weather_res['cloud_cover']}% | 💧 Humidity:"
    f" {weather_res['relative_humidity_2m']}% | 🌫️ PM2.5: {aqoo_res['pm2_5']} µg/m³ |"
    f" 🌙 Night: {bool(is_night)}"
)
print(f"🛰️ AI Verdict: {verdict} ({confidence:.1f}% confidence)")
