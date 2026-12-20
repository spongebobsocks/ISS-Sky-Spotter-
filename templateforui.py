from datetime import datetime, timedelta, timezone
import sqlite3
from zoneinfo import ZoneInfo
import geocoder as g
import joblib
import pandas as pd
import requests
from skyfield.api import EarthSatellite, load, wgs84
import streamlit as st

# --- PAGE CONFIG & GLOWING MISSION-CONTROL CSS ---
st.set_page_config(
    page_title="ISS & CSS Sky Spotter",
    page_icon="🛰️",
    layout="wide",
)

st.markdown(
    """
<style>
@import url('https://googleapis.com');

.stApp {
    background: radial-gradient(circle at top right, #0d1b2a 0%, #050811 55%, #020308 100%);
    color: #e0f2fe;
    font-family: 'Inter', sans-serif;
}

h1, h2, h3, .hud-title {
    font-family: 'Orbitron', sans-serif !important;
    letter-spacing: 1.5px;
    text-shadow: 0 0 15px rgba(0, 242, 254, 0.65);
}

.glow-card {
    background: rgba(13, 27, 42, 0.72);
    border: 1px solid rgba(0, 242, 254, 0.45);
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 0 22px rgba(0, 242, 254, 0.18), inset 0 0 12px rgba(0, 242, 254, 0.08);
    margin-bottom: 16px;
}

.verdict-clear {
    border: 2px solid #00ff88;
    box-shadow: 0 0 28px rgba(0, 255, 136, 0.45);
    color: #00ff88;
}

.verdict-partial {
    border: 2px solid #ffbe0b;
    box-shadow: 0 0 28px rgba(255, 190, 11, 0.45);
    color: #ffbe0b;
}

.verdict-blocked {
    border: 2px solid #ff2a6d;
    box-shadow: 0 0 28px rgba(255, 42, 109, 0.45);
    color: #ff2a6d;
}

.metric-val {
    font-family: 'Orbitron', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: #00f2fe;
    text-shadow: 0 0 12px rgba(0, 242, 254, 0.7);
}
</style>
""",
    unsafe_allow_html=True,
)


# --- CACHED LOADERS ---
@st.cache_resource
def load_ai_model():
  return joblib.load("visibility_model.pkl")


@st.cache_resource(ttl=3600)
def load_orbital_data():
  ts = load.timescale()
  tle_url = (
       "https://celestrak.org"
   + "/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
  )
  lines = requests.get(tle_url, timeout=10).text.strip().splitlines()

  sat_dict = {}
  for i in range(0, len(lines) - 2, 3):
    name = lines[i].strip()
    line1 = lines[i + 1].strip()
    line2 = lines[i + 2].strip()
    sat_dict[name] = EarthSatellite(line1, line2, name, ts)

  return ts, sat_dict


def get_pakistan_city_coords(city_name: str):
  url = "https://geocoding-api.open-meteo.com/v1/search"
  params = {"name": city_name, "count": 5, "language": "en", "format": "json"}
  res = requests.get(url, params=params, timeout=5).json()
  for place in res.get("results", []):
    if place.get("country_code") == "PK":
      return {
          "name": place["name"],
          "province": place.get("admin1", ""),
          "lat": place["latitude"],
          "lon": place["longitude"],
      }
  return None


model = load_ai_model()
ts, sat_dict = load_orbital_data()

# --- HERO BANNER WITH NASA ORBITAL IMAGE ---
col_hero1, col_hero2 = st.columns([2, 1])
with col_hero1:
  st.markdown(
      "<h1 style='color:#00f2fe;'>🛰️ ORBITAL SKY SPOTTER</h1>",
      unsafe_allow_html=True,
  )
  st.caption(
      "AI-Powered ISS & CSS Visibility Predictor • Live Orbital Mechanics +"
      " Atmospheric Telemetry"
  )
with col_hero2:
  st.image(
      "https://nasa.gov",
      caption="International Space Station in Low Earth Orbit (NASA)",
      use_container_width=True,
  )

# --- SIDEBAR CONTROLS ---
st.sidebar.markdown("## 📡 Ground Station Setup")
loc_method = st.sidebar.radio(
    "Location Method:", ["Enter Pakistani City", "Auto-Detect Live IP"]
)

city_info = None
if loc_method == "Auto-Detect Live IP":
  ip_loc = g.ip("me")
  if ip_loc.latlng:
    city_info = {
        "name": ip_loc.city or "Detected IP Location",
        "province": ip_loc.state or "Pakistan",
        "lat": ip_loc.lat,
        "lon": ip_loc.lng,
    }
else:
  city_input = st.sidebar.text_input("Pakistani City:", value="Islamabad")
  if city_input:
    city_info = get_pakistan_city_coords(city_input)

st.sidebar.markdown("---")
st.sidebar.markdown("## 🧪 Presentation Demo Override")
demo_night = st.sidebar.checkbox("Simulate Nighttime Sky (for Daytime Demos)")

if not city_info:
  st.error(
      "❌ City not found in Pakistan. Check spelling (e.g., Islamabad, Lahore,"
      " Karachi, Wah Cantt)."
  )
  st.stop()

lat, lon = city_info["lat"], city_info["lon"]

# --- ORBITAL PASS CALCULATION (ISS) ---
observer = wgs84.latlon(lat, lon)
start = datetime.now(timezone.utc)
end = start + timedelta(days=2)
pkt = ZoneInfo("Asia/Karachi")


def get_passes(sat, label):
  times, events = sat.find_events(
      observer, ts.from_datetime(start), ts.from_datetime(end), 15.0
  )
  names = ["Rise", "Highest", "Set"]
  return [
      {
          "satellite": label,
          "event": names[ev],
          "event_code": ev,
          "pkt_dt": t.utc_datetime().astimezone(pkt),
      }
      for t, ev in zip(times, events)
  ]


iss_passes = get_passes(sat_dict["ISS (ZARYA)"], "ISS (ZARYA)")
next_overhead = next((p for p in iss_passes if p["event_code"] == 1), None)

if not next_overhead:
  st.warning("No overhead ISS passes >15° elevation in the next 48 hours.")
  st.stop()

pass_time = next_overhead["pkt_dt"]
target_hour = pass_time.strftime("%Y-%m-%dT%H:00")

# --- FETCH FORECAST FOR PASS HOUR ---
weather_res = requests.get(
    "https://api.open-meteo.com/v1/forecast?",
    params={
        "latitude": lat,
        "longitude": lon,
        "hourly": ["cloud_cover", "is_day", "relative_humidity_2m"],
        "timezone": "auto",
        "forecast_days": 3,
    },
    timeout=5,
).json()["hourly"]

aqoo_res = requests.get(
    "https://air-quality-api.open-meteo.com/v1/air-quality?",
    params={
        "latitude": lat,
        "longitude": lon,
        "hourly": ["pm2_5"],
        "timezone": "auto",
        "forecast_days": 3,
    },
    timeout=5,
).json()["hourly"]

idx = weather_res["time"].index(target_hour)
clouds = weather_res["cloud_cover"][idx]
humidity = weather_res["relative_humidity_2m"][idx]
pm25 = aqoo_res["pm2_5"][idx] if target_hour in aqoo_res["time"] else 50.0
is_night = 1 if demo_night else (0 if weather_res["is_day"][idx] == 1 else 1)

# --- AI PREDICTION ---
live_sky = pd.DataFrame(
    [[clouds, humidity, pm25, is_night]],
    columns=["cloud_cover", "humidity", "pm2_5", "is_night"],
)
verdict = model.predict(live_sky)[0]
confidence = max(model.predict_proba(live_sky)[0]) * 100

verdict_style = (
    "verdict-clear"
    if verdict == "Clear to Spot"
    else (
        "verdict-partial"
        if verdict == "Partially Obscured"
        else "verdict-blocked"
    )
)

# --- DASHBOARD DISPLAY ---
st.markdown(
    f"""
<div class="glow-card {verdict_style}">
    <div style="font-size:0.95rem; opacity:0.85;">NEXT OVERHEAD FLYOVER • {city_info['name'].upper()}</div>
    <div style="font-family:'Orbitron',sans-serif; font-size:2.1rem; font-weight:900; margin:6px 0;">
        {verdict.upper()} ({confidence:.1f}% CONFIDENCE)
    </div>
    <div style="font-size:1.1rem; color:#e0f2fe;">
        🕒 Peak Overhead Time: <b>{pass_time.strftime('%Y-%m-%d %I:%M:%S %p PKT')}</b>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# 4 Glowing Telemetry Cards
c1, c2, c3, c4 = st.columns(4)
with c1:
  st.markdown(
      f'<div class="glow-card"><div>☁️ CLOUD COVER</div><div'
      f' class="metric-val">{clouds}%</div></div>',
      unsafe_allow_html=True,
  )
with c2:
  st.markdown(
      f'<div class="glow-card"><div>💧 HUMIDITY</div><div'
      f' class="metric-val">{humidity}%</div></div>',
      unsafe_allow_html=True,
  )
with c3:
  st.markdown(
      f'<div class="glow-card"><div>🌫️ PM2.5 SMOG</div><div'
      f' class="metric-val">{pm25} µg/m³</div></div>',
      unsafe_allow_html=True,
  )
with c4:
  sky_label = "NIGHT (DARK)" if is_night == 1 else "DAYLIGHT"
  st.markdown(
      f'<div class="glow-card"><div>🌙 SKY LIGHTING</div><div'
      f' class="metric-val">{sky_label}</div></div>',
      unsafe_allow_html=True,
  )

# --- MAP & VISUAL GALLERY ---
left_col, right_col = st.columns([1.3, 1])
with left_col:
  st.markdown("### 🗺️ Observer Ground Station")
  st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=10)

with right_col:
  st.markdown("### 🌌 Orbital Reference")
  st.image(
      "https://nasa.gov",
      caption="Earth's Limb & Nightglow from Orbit (NASA)",
      use_container_width=True,
  )

# --- SQLITE OBSERVATION LOGGER ---
st.markdown("---")
st.markdown("### 💾 Ground Truth Observation Log (`sightings.db`)")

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

with st.form("log_form"):
  note = st.text_input(
      "Observation Note:", placeholder="e.g., Clear sky from H-12 rooftop"
  )
  submitted = st.form_submit_button("🚀 Log Observation to Database")
  if submitted:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    cursor.execute(
        """
            INSERT INTO logs (timestamp, city, cloud_cover, pm2_5, verdict, note)
            VALUES (?, ?, ?, ?, ?, ?)
        """,
        (now, city_info["name"], clouds, pm25, verdict, note),
    )
    conn.commit()
    st.success("✅ Saved to sightings.db!")

saved_df = pd.read_sql_query("SELECT * FROM logs ORDER BY id DESC", conn)
st.dataframe(saved_df, use_container_width=True)
conn.close()
