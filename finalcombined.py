import joblib
import pandas as pd
import requests
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from skyfield.api import load, wgs84
import geocoder as g
import sqlite3

# 1. Load the AI model
model = joblib.load("visibility_model.pkl")

# func for Get Lat and Lon of the city user has put in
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

# choosing location through ip or typing 
print("Choose Location Method:")
print("1. Auto-detect live IP location")
print("2. Enter a Pakistani city")
choice = input("Enter 1 or 2: ")
#if 1 chosen we get ip 
city_info = None
if choice == "1":
  ip_loc = g.ip("me")
  if ip_loc.latlng:
    city_info = {
        "name": ip_loc.city or "Detected IP Location",
        "province": ip_loc.state or "Pakistan",
        "lat": ip_loc.lat,
        "lon": ip_loc.lng,
    }
#if 2 chosen we use the func to get lat lon
elif choice == "2":
  city_info = get_pakistan_city_coords(input("Enter your city: "))
  
# defining variables
if city_info:
  lat = city_info["lat"]
  lon = city_info["lon"]
else: print("City not found!")

# get pass time 
ts = load.timescale()
tle_url = (
  "https://celestrak.org"
   + "/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
  )
satellites = load.tle_file(tle_url)
sat_dict = {sat.name: sat for sat in satellites}
iss = sat_dict["ISS (ZARYA)"]

observer = wgs84.latlon(lat,lon)
start = datetime.now(timezone.utc)
end = start + timedelta(days=2)
pkt = ZoneInfo("Asia/Karachi")


#func for pass time over user only for iss
def get_passes(sat, label):
    times, events = sat.find_events(
        observer, ts.from_datetime(start), ts.from_datetime(end), 15.0
    )
    names = ["Rise", "Highest", "Set"]
    passes = []
    for t, event in zip(times, events):
      pkt_dt = t.utc_datetime().astimezone(pkt)
      passes.append({
          "satellite": label,
          "event": names[event],
          "event_code": event,
          "pkt_dt": pkt_dt,  # <-- Kept as a real datetime object!
      })
    return passes

iss_passes = get_passes(iss, "ISS")

# filter out first highest event for user lat lon
next_overhead = next((p for p in iss_passes if p["event_code"] == 1), None)

if next_overhead:
    pass_time = next_overhead["pkt_dt"]
    # Convert pass time into Open-Meteo's exact hourly format: "YYYY-MM-DDTHH:00"
    target_hour = pass_time.strftime("%Y-%m-%dT%H:00")

    print(
        f"\n🚀 Next ISS Overhead Pass ({city_info['name']}):"
        f" {pass_time.strftime('%Y-%m-%d %I:%M:%S %p PKT')}"
    )

# Get weather data of the city 
weather_url = "https://api.open-meteo.com/v1/forecast?"
weather_params = {
    "latitude": lat,
    "longitude": lon,
    "hourly": ["cloud_cover", "is_day", "relative_humidity_2m"],
    "timezone": "auto"
}
w_res = requests.get(weather_url, params=weather_params)
weather_data = w_res.json()
weather_res = weather_data["hourly"]

# Get particulate matter data of the city 
aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality?"
aq_params = {
    "latitude": lat,
    "longitude": lon,
    "hourly": ["pm2_5"],
    "timezone": "auto"
}
aq_res = requests.get(aq_url, params=aq_params)
aq_data = aq_res.json()
aqoo_res = aq_data["hourly"]

# 3. Combine all the required data into one dict 
combined_data = {
    "time": weather_res["time"],
    "cloud_cover_percent": weather_res["cloud_cover"],
    "is_day": bool(weather_res["is_day"]),
    "humidity_percent": weather_res["relative_humidity_2m"],
    "pm2_5_ug_m3": aqoo_res["pm2_5"]
}

idx = weather_res["time"].index(target_hour)

clouds = weather_res["cloud_cover"][idx]
humidity = weather_res["relative_humidity_2m"][idx]
pm25 = (
        aqoo_res["pm2_5"][idx]
        if target_hour in aqoo_res["time"]
        else 50)

# Give data in 4 columns as your model has been trained to accept
is_night = 0 if weather_res["is_day"][idx] == 1 else 1

live_sky = pd.DataFrame(
    [[
        weather_res["cloud_cover"][idx],
        weather_res["relative_humidity_2m"][idx],
        pm25,
        is_night,
    ]],
    columns=["cloud_cover", "humidity", "pm2_5", "is_night"],
)

# Let the model predict the visibility
verdict = model.predict(live_sky)[0]
confidence = max(model.predict_proba(live_sky)[0]) * 100

print(f"\n📍 City: {city_info['name']}")
print(
    f"☁️ Clouds: {clouds}% | 💧 Humidity:"
    f" {humidity}% | 🌫️ PM2.5: {pm25} µg/m³ |"
    f" 🌙 Night: {bool(is_night)}"
)
print(f"🛰️ AI Verdict: {verdict} ({confidence:.1f}% confidence)")

# create the table
conn = sqlite3.connect("sightings.db")
cursor = conn.cursor()

cursor.execute("""
    CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        city TEXT,
        cloud_cover REAL,
        pm2_5 REAL,
        verdict TEXT,
        note TEXT
    )
""")
conn.commit()

# Ask user if they want to save this log (INSERT)
save_choice = input("Do you want to log this observation? (y/n): ")
if save_choice.lower() == "y":
  note = input("Add a quick note (e.g., Clear sky from H-12 rooftop): ")
  now = datetime.now().strftime("%Y-%m-%d %H:%M")

  cursor.execute(
      """
        INSERT INTO logs (timestamp, city, cloud_cover, pm2_5, verdict, note)
        VALUES (?, ?, ?, ?, ?, ?)
    """,
      (
          now,
          city_info["name"],clouds,pm25,
          verdict,
          note,
      ),
  )
  conn.commit()
  print("✅ Saved to SQLite database!")

#Read and print all saved rows (SELECT)
print("\n--- Saved Sighting Logs ---")
saved_df = pd.read_sql_query("SELECT * FROM logs ORDER BY id DESC", conn)
print(saved_df.to_markdown(tablefmt="grid",index=False))

conn.close()