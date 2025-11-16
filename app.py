import os
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from streamlit_folium import st_folium
import folium
import google.generativeai as genai
import matplotlib
from dotenv import load_dotenv

# Load .env file
load_dotenv()

st.set_page_config(layout="wide", page_title="AQI Mapping MVP")

# ------------------------------
# GLOBAL GEO SETTINGS
# ------------------------------

LAT_MIN, LAT_MAX = 27.5, 29.5
LON_MIN, LON_MAX = 76.5, 77.8
GRID = 40   # 40x40 grid for your daily rasters

GEMINI_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_KEY:
    genai.configure(api_key=GEMINI_KEY)
else:
    print("❌ GEMINI_API_KEY not found. Add it to your env or Streamlit secrets.")
    

# ------------------------------
# VALUE PROCESSING HELPERS
# ------------------------------

# 1. AOD normalization values (compute once)
AOD_MIN = None
AOD_MAX = None

def compute_aod_range(aod):
    global AOD_MIN, AOD_MAX
    AOD_MIN = float(np.nanmin(aod))
    AOD_MAX = float(np.nanmax(aod))

def denorm_aod(x):
    """Convert normalized AOD → real AOD"""
    return x * (AOD_MAX - AOD_MIN) + AOD_MIN

def kelvin_to_celsius(k):
    return k - 273.15

# 2. Land use class mapping (MODIS-style remap)
LAND_USE_MAP = {
    10: "Forest",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Urban / Built-up",
    60: "Bare Ground",
    80: "Water Bodies",
    90: "Snow / Ice",
}
def landuse_label(v):
    v = int(round(v))
    return LAND_USE_MAP.get(v, f"Class {v}")


# ------------------------------
# Load Data
# ------------------------------

def load_array(name):
    return np.load(f"data/{name}.npy")

def add_heatmap_to_map(grid, lat_min, lat_max, lon_min, lon_max):
    m = folium.Map(location=[28.6, 77.2], zoom_start=9, control_scale=True)

    lat_steps = np.linspace(lat_min, lat_max, grid.shape[0])
    lon_steps = np.linspace(lon_min, lon_max, grid.shape[1])

    heat_data = []

    for i, lat in enumerate(lat_steps):
        for j, lon in enumerate(lon_steps):
            heat_data.append([lat, lon, float(grid[i, j])])

    # Heatmap layer
    folium.plugins.HeatMap(
        heat_data,
        radius=15,
        blur=25,
        max_zoom=13
    ).add_to(m)

    return m

def query_llm_gemini(params: dict, day: int) -> str:
    if not GEMINI_KEY:
        return "❌ Gemini API key missing. Set GEMINI_API_KEY in environment."

    prompt = f"""
        You are an environmental analyst. Provide a short, actionable insight for a 1 km grid cell.

        Required:
        1. Pollution risk level: Low / Moderate / High.
        2. One clear explanation of main drivers.
        3. Two practical recommendations for public health or urban planning.

        Environmental parameters:

        - AOD: {params['AOD']:.2f}
        - Predicted AOD: {params['Predicted AOD']:.2f}
        - NDVI: {params['NDVI']:.3f}
        - Temperature (°C): {params['Temperature']:.2f}
        - Humidity (%): {params['Humidity']:.2f}
        - Wind speed (m/s): {params['Wind']:.2f}
        - Land Use: {params['Land Use']}

        Return only the formatted insight.
    """

    try:
        genai.configure(api_key=GEMINI_KEY)

        model = genai.GenerativeModel("gemini-2.0-flash")

        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.2,
                "max_output_tokens": 250
            }
        )

        return response.text.strip()

    except Exception as e:
        return f"❌ Gemini Error: {str(e)}"



# Load datasets

aod = load_array("aod_2020")
temp = load_array("temperature_2020")
hum = load_array("humidity_2020")
wind = load_array("wind_2020")
land = load_array("land_use_2020")
ndvi = load_array("ndvi_2020")
pred = load_array("predicted_aod")   # shape: (366,40,40)

compute_aod_range(aod)

datasets = {
    "AOD": aod,
    "NDVI": ndvi,
    "Temperature": temp,
    "Humidity": hum,
    "Wind": wind,
    "Land Use": land,
    "Model Output (Predicted AOD)": pred
}

days = list(range(366))

# ------------------------------
# Sidebar Navigation
# ------------------------------

page = st.sidebar.radio(
    "Navigation",
    ["Map Explorer", "Parameter Trends", "AI Insights"]
)

# ------------------------------
# PAGE 1 — MAP EXPLORER
# ------------------------------
if page == "Map Explorer":
    st.title("🗺 Map Explorer (Real Geo Map)")

    param = st.selectbox("Choose parameter", list(datasets.keys()))
    day = st.slider("Select day (2020)", 0, 365, 0)

    grid = datasets[param][day]

    st.write("Rendering map...")

    LAT_MIN, LAT_MAX = 27.5, 29.5
    LON_MIN, LON_MAX = 76.5, 77.8

    fmap = add_heatmap_to_map(grid, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)

    st_folium(fmap, width=900, height=600)


# ------------------------------
# PAGE 2 — PARAMETER TRENDS
# ------------------------------
elif page == "Parameter Trends":
    st.title("📈 Parameter Trends Over 2020")

    param = st.selectbox(
        "Choose parameter to view trend:",
        ["AOD", "Predicted AOD", "NDVI", "Temperature", "Humidity", "Wind", "Land Use"]
    )

    # Mapping param → dataset
    trend_map = {
        "AOD": aod.mean(axis=(1,2)),
        "Predicted AOD": pred.squeeze().mean(axis=(1,2)),
        "NDVI": ndvi.mean(axis=(1,2)),
        "Temperature": temp.mean(axis=(1,2)),
        "Humidity": hum.mean(axis=(1,2)),
        "Wind": wind.mean(axis=(1,2)),
        "Land Use": land.mean(axis=(1,2))  # Static but still plottable
    }

    descriptions = {
        "AOD": "Aerosol Optical Depth — pollution load in the column of air.",
        "Predicted AOD": "Super-resolution model output — estimated fine AQI map.",
        "NDVI": "Vegetation greenness index — higher = more greenery.",
        "Temperature": "Daily average surface temperature (K).",
        "Humidity": "Relative humidity (%).",
        "Wind": "Wind speed (m/s).",
        "Land Use": "Land classification values in the region."
    }

    st.subheader(f"{param} Trend Over 2020")
    st.line_chart(trend_map[param])
    st.caption(descriptions[param])


# ------------------------------
# PAGE 3 — AI INSIGHTS (replace existing)
# ------------------------------
elif page == "AI Insights":
    st.title("🤖 AI Insights (click a location on the map)")

    # day selector
    day = st.slider("Select day (2020)", 0, 365, 0)

    # Build folium map with heat overlay (AOD) and click handler
    fmap = folium.Map(location=[(LAT_MIN + LAT_MAX) / 2, (LON_MIN + LON_MAX) / 2], zoom_start=9)

    # Convert grid to list of points for heatmap + popup
    lat_steps = np.linspace(LAT_MIN, LAT_MAX, GRID)
    lon_steps = np.linspace(LON_MIN, LON_MAX, GRID)

    # create a semi-transparent tile overlay with colored squares (via GeoJson)
    for i, lat in enumerate(lat_steps):
        for j, lon in enumerate(lon_steps):
            val = float(aod[day, i, j])  # main background metric
            # small rectangle for each cell (approx)
            cell = [
                [lat, lon],
                [lat, lon_steps[min(j+1, GRID-1)]],
                [lat_steps[min(i+1, GRID-1)], lon_steps[min(j+1, GRID-1)]],
                [lat_steps[min(i+1, GRID-1)], lon]
            ]
            color = plt.cm.inferno((val - np.nanmin(aod)) / (np.nanmax(aod) - np.nanmin(aod) + 1e-8))
            hexcol = matplotlib.colors.rgb2hex((color[0], color[1], color[2]))
            folium.vector_layers.Polygon(locations=cell, color=None, fill=True, fillColor=hexcol,
                                         fillOpacity=0.6, weight=0).add_to(fmap)

    # Add click for marker
    fmap.add_child(folium.LatLngPopup())  # shows lat/lon when clicking (works for debugging)

    # Show map and capture click
    st.write("Click on map to select a cell (the last clicked lat/lon appears).")
    map_data = st_folium(fmap, width=900, height=600)

    last_click = None
    if map_data and "last_clicked" in map_data and map_data["last_clicked"]:
        last_click = map_data["last_clicked"]
        st.success(f"Clicked at lat: {last_click['lat']:.6f}, lon: {last_click['lng']:.6f}")

    # Helper: lat/lon -> nearest grid cell
    def latlon_to_cell(lat, lon, lat_min, lat_max, lon_min, lon_max, grid):
        lat_steps = np.linspace(lat_min, lat_max, grid)
        lon_steps = np.linspace(lon_min, lon_max, grid)
        i = int(np.argmin(np.abs(lat_steps - lat)))
        j = int(np.argmin(np.abs(lon_steps - lon)))
        i = np.clip(i, 0, grid - 1)
        j = np.clip(j, 0, grid - 1)
        return i, j

    # If user clicked, find cell and show parameters
    if last_click:
        i, j = latlon_to_cell(last_click["lat"], last_click["lng"],
                            LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, GRID)

        # Extract raw values
        raw_aod = float(aod[day, i, j])
        raw_pred = float(pred[day, i, j])

        # Convert them to human-friendly
        real_aod = denorm_aod(raw_aod)
        real_pred = denorm_aod(raw_pred)
        temp_c = kelvin_to_celsius(temp[day, i, j])
        land_label = landuse_label(land[day, i, j])

        params_ui = {
            "AOD (Real)": round(real_aod, 2),
            "Predicted AOD (Real)": round(real_pred, 2),
            "NDVI": round(float(ndvi[day, i, j]), 3),
            "Temperature (°C)": round(float(temp_c), 2),
            "Humidity (%)": round(float(hum[day, i, j]), 2),
            "Wind (m/s)": round(float(wind[day, i, j]), 2),
            "Land Use": land_label
        }

        st.subheader("📌 Cleaned Environmental Parameters")
        st.json(params_ui)

        # LLM still gets raw parameters OR real values?
        # RECOMMEND: send REAL values to LLM
        params_for_llm = {
            "AOD": float(real_aod),
            "Predicted AOD": float(real_pred),
            "NDVI": float(ndvi[day, i, j]),
            "Temperature": float(temp_c),
            "Humidity": float(hum[day, i, j]),
            "Wind": float(wind[day, i, j]),
            "Land Use": land_label
        }

        with st.spinner("Generating AI insight with Gemini..."):
            insight = query_llm_gemini(params_for_llm, day)

        st.subheader("🧠 AI Insight")
        st.markdown(insight)


