# app.py
# Requirements:
# pip install streamlit requests pandas matplotlib pytz

import streamlit as st
import requests
from datetime import datetime
import pytz
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO

# ------------------ Page Config & CSS (Dark: black + blue + red; white font) ------------------
st.set_page_config(page_title="Weather & DateTime App", page_icon="🌤️", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --bg: #000000;
        --panel: #050505;
        --blue: #001f4d;   /* deep blue */
        --accent: #ff3b30; /* red accent */
        --muted: #6b7280;
        --white: #ffffff;
    }
    .stApp, .main {
        background-color: var(--bg);
        color: var(--white);
    }
    .css-1d391kg { background-color: var(--panel); } /* sidebar background (class may vary) */
    .stSidebar .stTextInput>div>div>input, .stTextInput>div>div>input {
        background-color: #001a33;
        color: var(--white);
    }
    .stButton>button {
        background: linear-gradient(90deg, var(--blue), #0047b3);
        color: var(--white);
        border: none;
        padding: 8px 12px;
        border-radius: 8px;
    }
    .stButton>button:hover { background: linear-gradient(90deg, #ff3b30, #d03a2b); }
    h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2 {
        color: var(--accent);
    }
    .stMetricLabel { color: var(--muted) !important; }
    .stMetricValue { color: var(--white) !important; }
    .stDownloadButton>button {
        background: #00264d;
        color: var(--white);
        border-radius: 8px;
    }
    /* Make table text white */
    .stTable td, .stTable th { color: var(--white) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------ Helpers ------------------
@st.cache_data(ttl=600)
def fetch_current_weather(city: str, api_key: str, units: str = "metric"):
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city, "appid": api_key, "units": units}
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()

@st.cache_data(ttl=600)
def fetch_forecast(city: str, api_key: str, units: str = "metric"):
    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {"q": city, "appid": api_key, "units": units}
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()

def pretty_time(dt_utc, tz_name="Asia/Kolkata", fmt="%d %b %Y %I:%M:%S %p (%Z)"):
    tz = pytz.timezone(tz_name)
    return dt_utc.astimezone(tz).strftime(fmt)

def build_forecast_dfs(forecast_json, tz_name="Asia/Kolkata"):
    rows = []
    for item in forecast_json.get("list", []):
        dt_utc = datetime.utcfromtimestamp(item["dt"]).replace(tzinfo=pytz.UTC)
        temp = item["main"]["temp"]
        desc = item["weather"][0]["description"]
        pop = item.get("pop", 0.0)  # precipitation probability (0..1)
        wind = item.get("wind", {}).get("speed", None)
        icon = item["weather"][0].get("icon", "")
        rows.append({
            "dt_utc": dt_utc,
            "temp": temp,
            "desc": desc,
            "pop": pop,
            "wind": wind,
            "icon": icon
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    # Localize to tz for display
    df["dt_local"] = df["dt_utc"].dt.tz_convert(tz_name)
    df["date_local"] = df["dt_local"].dt.date
    daily = df.groupby("date_local").agg(
        temp_min=("temp", "min"),
        temp_max=("temp", "max"),
        temp_mean=("temp", "mean"),
        pop_mean=("pop", "mean"),
        wind_mean=("wind", "mean"),
        descs=("desc", lambda x: ", ".join(dict.fromkeys(x)))
    ).reset_index().rename(columns={"date_local": "date"})
    return daily, df

def plot_daily_temp(df_daily):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(df_daily["date"], df_daily["temp_mean"], marker='o', linewidth=1.5)
    ax.fill_between(df_daily["date"], df_daily["temp_min"], df_daily["temp_max"], alpha=0.18)
    ax.set_title("Daily Temperature (mean / min-max)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Temperature")
    ax.grid(True, linestyle='--', linewidth=0.4)
    fig.tight_layout()
    return fig

def plot_hourly_temp(df_hourly, tz_name="Asia/Kolkata"):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(df_hourly["dt_local"], df_hourly["temp"], marker='o', linewidth=1)
    ax.set_title("Hourly Temperature (3-hour steps)")
    ax.set_xlabel("Date-Time")
    ax.set_ylabel("Temperature")
    ax.grid(True, linestyle='--', linewidth=0.4)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    return fig

def plot_precipitation(df_hourly, tz_name="Asia/Kolkata"):
    dfc = df_hourly.copy()
    dfc["pop_pct"] = dfc["pop"] * 100.0
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(dfc["dt_local"], dfc["pop_pct"], width=0.09, alpha=0.8)
    ax.set_title("Hourly Precipitation Probability (%)")
    ax.set_xlabel("Date-Time")
    ax.set_ylabel("Precipitation Probability (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle='--', linewidth=0.4, axis='y')
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    return fig

def plot_wind(df_hourly):
    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.plot(df_hourly["dt_local"], df_hourly["wind"], marker='o', linewidth=1)
    ax.set_title("Hourly Wind Speed (m/s)")
    ax.set_xlabel("Date-Time")
    ax.set_ylabel("Wind Speed (m/s)")
    ax.grid(True, linestyle='--', linewidth=0.4)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    return fig

# ------------------ Sidebar Inputs ------------------
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenWeatherMap API Key", type="password",
                            help="OpenWeatherMap से प्राप्त API Key डालें या secrets में रखें.")
    if not api_key:
        try:
            api_key = st.secrets["OPENWEATHER_API_KEY"]
        except Exception:
            api_key = ""
    city = st.text_input("City (example: Mumbai or Mumbai,IN)", value="Mumbai")
    units = st.selectbox("Units", options=["metric", "imperial"], index=0,
                         help="metric = °C, imperial = °F")
    tz_choice = st.selectbox("Timezone for display", options=["Asia/Kolkata", "UTC"], index=0)
    st.markdown("---")
    st.caption("UI: Dark theme • Colors: Black + Blue + Red • Font: White")

# ------------------ Main UI ------------------
st.title("🌤️ Weather Predictions & Date-Time")
st.subheader("Built for Ashwik — Dark theme (Black • Blue • Red)")

if not api_key:
    st.warning("कृपया sidebar में अपना OpenWeatherMap API Key डालें।")
    st.stop()

if not city:
    st.warning("कृपया शहर का नाम दर्ज करें।")
    st.stop()

# Fetch current weather
try:
    current = fetch_current_weather(city=city, api_key=api_key, units=units)
except requests.HTTPError as e:
    st.error(f"API error: {e}. Check API key and city name (use City,COUNTRY code for clarity).")
    st.stop()
except Exception as e:
    st.error(f"Error fetching current weather: {e}")
    st.stop()

# Display top summary with icon
weather = current.get("weather", [{}])[0]
icon = weather.get("icon", "")
weather_main = weather.get("main", "")
weather_desc = weather.get("description", "")
temp = current.get("main", {}).get("temp")
feels_like = current.get("main", {}).get("feels_like")
humidity = current.get("main", {}).get("humidity")
wind_speed = current.get("wind", {}).get("speed")
country = current.get("sys", {}).get("country")
dt_ts = datetime.utcfromtimestamp(current.get("dt", 0)).replace(tzinfo=pytz.UTC)
sunrise_ts = datetime.utcfromtimestamp(current.get("sys", {}).get("sunrise", 0)).replace(tzinfo=pytz.UTC)
sunset_ts = datetime.utcfromtimestamp(current.get("sys", {}).get("sunset", 0)).replace(tzinfo=pytz.UTC)

colA, colB = st.columns([2, 1])
with colA:
    cols = st.columns([1, 4])
    with cols[0]:
        if icon:
            icon_url = f"http://openweathermap.org/img/wn/{icon}@4x.png"
            st.image(icon_url, width=100)
    with cols[1]:
        st.markdown(f"### {city}, {country}")
        st.markdown(f"**{weather_main} — {weather_desc.title()}**")
        st.metric(label="Temperature", value=f"{temp}°{'C' if units=='metric' else 'F'}",
                  delta=f"Feels {feels_like}°")
        st.write(f"Humidity: **{humidity}%** • Wind: **{wind_speed} m/s**")
        st.write(f"Sunrise: {pretty_time(sunrise_ts, tz_choice)}  •  Sunset: {pretty_time(sunset_ts, tz_choice)}")
        st.write(f"Data time: {pretty_time(dt_ts, tz_choice)}")

with colB:
    now_utc = datetime.now(pytz.UTC)
    now_local = now_utc.astimezone(pytz.timezone(tz_choice))
    st.subheader("Local Date & Time")
    st.markdown(f"**{now_local.strftime('%A, %d %B %Y %I:%M:%S %p')}**")

st.markdown("---")

# Fetch forecast (5-day / 3-hour)
try:
    forecast_json = fetch_forecast(city=city, api_key=api_key, units=units)
except requests.HTTPError as e:
    st.error(f"Forecast API error: {e}")
    st.stop()
except Exception as e:
    st.error(f"Error fetching forecast: {e}")
    st.stop()

daily_df, hourly_df = build_forecast_dfs(forecast_json, tz_name=tz_choice)
if daily_df.empty or hourly_df.empty:
    st.info("Forecast data उपलब्ध नहीं है।")
    st.stop()

# Show daily forecast table
st.subheader("5-Day Forecast (Summary)")
table_df = daily_df.copy()
table_df["temp_min"] = table_df["temp_min"].round(1)
table_df["temp_max"] = table_df["temp_max"].round(1)
table_df["temp_mean"] = table_df["temp_mean"].round(1)
table_df["pop_mean"] = (table_df["pop_mean"] * 100).round(0).astype(int).astype(str) + "%"
table_df["wind_mean"] = table_df["wind_mean"].round(2)
table_df = table_df.rename(columns={
    "date":"Date", "temp_min":"Min Temp", "temp_max":"Max Temp",
    "temp_mean":"Mean Temp", "pop_mean":"Precip Prob", "wind_mean":"Wind (m/s)", "descs":"Weather"
})
st.table(table_df)

# Charts area
st.markdown("---")
st.subheader("Charts")

# Daily temperature chart
fig_daily = plot_daily_temp(daily_df)
st.pyplot(fig_daily)

# Hourly temperature
st.subheader("Hourly Temperature (3-hour steps)")
fig_hourly = plot_hourly_temp(hourly_df, tz_name=tz_choice)
st.pyplot(fig_hourly)

# Precipitation probability
st.subheader("Hourly Precipitation Probability (%)")
fig_precip = plot_precipitation(hourly_df, tz_name=tz_choice)
st.pyplot(fig_precip)

# Wind speed chart
st.subheader("Hourly Wind Speed (m/s)")
# sanitize wind column (may contain None)
hourly_df["wind"] = hourly_df["wind"].astype(float)
fig_wind = plot_wind(hourly_df)
st.pyplot(fig_wind)

# Export / Download options
st.markdown("---")
st.subheader("Export / Download")

# Forecast CSV (daily)
csv_buf = BytesIO()
table_df.to_csv(csv_buf, index=False)
st.download_button("⬇️ Download Forecast Summary (CSV)", data=csv_buf.getvalue(),
                   file_name=f"{city}_5day_forecast.csv", mime="text/csv")

# Hourly CSV
csv2 = BytesIO()
hourly_export = hourly_df[["dt_local", "temp", "desc", "pop", "wind"]].copy()
# format dt_local as string
hourly_export["dt_local"] = hourly_export["dt_local"].dt.strftime("%Y-%m-%d %H:%M:%S %Z")
hourly_export["pop_pct"] = (hourly_export["pop"] * 100).round(1)
hourly_export = hourly_export.rename(columns={"temp":"temperature", "desc":"weather", "pop_pct":"precip_prob_pct", "wind":"wind_m_s"})
hourly_export.to_csv(csv2, index=False)
st.download_button("⬇️ Download Hourly Data (CSV)", data=csv2.getvalue(),
                   file_name=f"{city}_hourly_forecast.csv", mime="text/csv")

# Download PNGs for charts
def fig_to_bytes(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight')
    buf.seek(0)
    return buf.getvalue()

st.download_button("⬇️ Download Daily Temp Chart (PNG)", data=fig_to_bytes(fig_daily),
                   file_name=f"{city}_daily_temp.png", mime="image/png")
st.download_button("⬇️ Download Hourly Temp Chart (PNG)", data=fig_to_bytes(fig_hourly),
                   file_name=f"{city}_hourly_temp.png", mime="image/png")
st.download_button("⬇️ Download Precipitation Chart (PNG)", data=fig_to_bytes(fig_precip),
                   file_name=f"{city}_precipitation.png", mime="image/png")
st.download_button("⬇️ Download Wind Chart (PNG)", data=fig_to_bytes(fig_wind),
                   file_name=f"{city}_wind.png", mime="image/png")

st.markdown("---")
st.caption("App built with Streamlit • Data by OpenWeatherMap")
