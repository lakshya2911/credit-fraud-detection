"""Crop Yield Predictor - Enhanced Streamlit UI with Transparent Farmers Background."""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="wide",
)

# Custom vector illustration: farmers tending sunlit fields over rolling hills
FARMERS_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMax slice">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#fef9c3" stop-opacity="0.55"/>
      <stop offset="55%" stop-color="#dcfce7" stop-opacity="0.35"/>
      <stop offset="100%" stop-color="#bbf7d0" stop-opacity="0.15"/>
    </linearGradient>
    <radialGradient id="sun" cx="78%" cy="22%" r="28%">
      <stop offset="0%" stop-color="#f59e0b" stop-opacity="0.32"/>
      <stop offset="60%" stop-color="#fcd34d" stop-opacity="0.12"/>
      <stop offset="100%" stop-color="#fcd34d" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="hill1" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#166534" stop-opacity="0.20"/>
      <stop offset="100%" stop-color="#14532d" stop-opacity="0.32"/>
    </linearGradient>
    <linearGradient id="hill2" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#15803d" stop-opacity="0.25"/>
      <stop offset="100%" stop-color="#14532d" stop-opacity="0.38"/>
    </linearGradient>
  </defs>

  <rect width="1440" height="900" fill="url(#sky)"/>
  <circle cx="1120" cy="195" r="260" fill="url(#sun)"/>

  <!-- Distant hills & barn silhouette -->
  <path d="M0 620 Q340 500 720 570 T1440 540 L1440 900 L0 900 Z" fill="url(#hill1)"/>
  <g fill="#14532d" opacity="0.22">
    <path d="M1040 538 L1040 498 L1075 474 L1110 498 L1110 538 Z"/>
    <rect x="1122" y="486" width="16" height="52" rx="4"/>
    <circle cx="1130" cy="486" r="8"/>
  </g>

  <!-- Foreground terraced crop field -->
  <path d="M0 700 Q420 625 890 685 T1440 650 L1440 900 L0 900 Z" fill="url(#hill2)"/>
  <g stroke="#ca8a04" stroke-width="2.5" opacity="0.28" fill="none">
    <path d="M0 755 Q440 695 920 750 T1440 725"/>
    <path d="M0 800 Q460 745 960 795 T1440 775"/>
    <path d="M0 845 Q480 795 1000 840 T1440 825"/>
  </g>

  <!-- Farmer 1 (left, straw hat & hoe/scythe inspecting wheat) -->
  <g transform="translate(210, 505)" fill="#14532d" opacity="0.34">
    <ellipse cx="48" cy="22" rx="34" ry="8"/>
    <path d="M30 20 Q48 -2 66 20 Z"/>
    <circle cx="48" cy="36" r="12"/>
    <path d="M26 55 Q48 48 70 55 L76 122 L20 122 Z"/>
    <path d="M28 60 L6 105 L18 110 L35 72 Z"/>
    <path d="M68 60 L92 102 L82 108 L60 72 Z"/>
    <rect x="92" y="34" width="5" height="170" rx="2" transform="rotate(14 92 34)"/>
    <rect x="28" y="120" width="15" height="72" rx="5"/>
    <rect x="53" y="120" width="15" height="72" rx="5"/>
  </g>

  <!-- Farmer 2 (right-center, straw hat carrying harvest basket) -->
  <g transform="translate(1135, 520)" fill="#14532d" opacity="0.34">
    <ellipse cx="45" cy="22" rx="32" ry="7.5"/>
    <path d="M28 20 Q45 -2 62 20 Z"/>
    <circle cx="45" cy="36" r="11.5"/>
    <path d="M24 54 Q45 47 66 54 L70 118 L20 118 Z"/>
    <path d="M-8 76 L26 76 L20 106 L-2 106 Z"/>
    <path d="M-4 76 Q9 58 22 76" fill="none" stroke="#14532d" stroke-width="4"/>
    <path d="M24 62 L8 82 L16 88 L30 70 Z"/>
    <path d="M64 60 L78 98 L68 102 L56 68 Z"/>
    <rect x="26" y="116" width="14" height="68" rx="5"/>
    <rect x="50" y="116" width="14" height="68" rx="5"/>
  </g>

  <!-- Golden wheat stalks along bottom edge -->
  <g stroke="#a16207" stroke-width="2.5" stroke-linecap="round" opacity="0.32" fill="none">
    <path d="M90 900 Q96 845 106 810 M115 900 Q118 850 124 820 M142 900 Q138 848 134 815"/>
    <path d="M1285 900 Q1290 845 1300 810 M1312 900 Q1315 850 1322 820 M1340 900 Q1335 848 1330 815"/>
  </g>
</svg>"""


def apply_custom_theme() -> None:
    """Inject glassmorphism styles and transparent farmer field SVG background."""
    svg_b64 = base64.b64encode(FARMERS_SVG.encode("utf-8")).decode("ascii")
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-color: #f4faf5;
            background-image:
                linear-gradient(180deg, rgba(255, 255, 255, 0.55) 0%, rgba(240, 253, 244, 0.72) 100%),
                url("data:image/svg+xml;base64,{svg_b64}");
            background-size: cover;
            background-position: center bottom;
            background-attachment: fixed;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        .block-container {{
            max-width: 1120px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }}

        .hero-banner {{
            background: linear-gradient(135deg, rgba(20, 83, 45, 0.92), rgba(21, 128, 61, 0.88));
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 20px;
            padding: 28px 32px;
            color: #ffffff;
            box-shadow: 0 16px 40px rgba(20, 83, 45, 0.18);
            margin-bottom: 1.5rem;
        }}

        .hero-pill {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            background: rgba(254, 240, 138, 0.2);
            border: 1px solid rgba(254, 240, 138, 0.45);
            color: #fef08a;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }}

        .hero-banner h1 {{
            margin: 0;
            font-size: 2.2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff;
        }}

        .hero-banner p {{
            margin: 6px 0 0;
            font-size: 1rem;
            color: rgba(240, 253, 244, 0.9);
        }}

        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
            margin-top: 18px;
        }}

        .kpi-box {{
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 14px;
            padding: 12px 16px;
        }}

        .kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: rgba(220, 252, 231, 0.85);
            font-weight: 600;
        }}

        .kpi-value {{
            margin-top: 4px;
            font-size: 1.35rem;
            font-weight: 700;
            color: #ffffff;
        }}

        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: rgba(255, 255, 255, 0.82);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(22, 101, 52, 0.16) !important;
            border-radius: 18px !important;
            box-shadow: 0 10px 30px rgba(20, 83, 45, 0.08);
            padding: 6px 8px;
        }}

        div.stButton > button[kind="primary"] {{
            width: 100%;
            background: linear-gradient(135deg, #15803d, #ca8a04);
            border: none;
            border-radius: 14px;
            padding: 0.85rem 1.5rem;
            font-size: 1.05rem;
            font-weight: 700;
            color: #ffffff;
            box-shadow: 0 10px 24px rgba(21, 128, 61, 0.28);
            transition: transform 0.15s ease, filter 0.15s ease;
        }}

        div.stButton > button[kind="primary"]:hover {{
            filter: brightness(1.06);
            transform: translateY(-1px);
        }}

        .result-card {{
            margin-top: 1rem;
            background: linear-gradient(135deg, rgba(236, 253, 245, 0.95), rgba(254, 249, 195, 0.92));
            backdrop-filter: blur(12px);
            border: 1.5px solid rgba(21, 128, 61, 0.35);
            border-radius: 18px;
            padding: 22px 26px;
            box-shadow: 0 14px 32px rgba(20, 83, 45, 0.12);
        }}

        .result-title {{
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #166534;
        }}

        .result-number {{
            font-size: 2.35rem;
            font-weight: 800;
            color: #14532d;
            margin: 4px 0 8px;
        }}

        .result-tags {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 10px;
        }}

        .tag-pill {{
            padding: 4px 11px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid rgba(22, 101, 52, 0.2);
            font-size: 0.82rem;
            font-weight: 600;
            color: #14532d;
        }}

        @media (max-width: 720px) {{
            .kpi-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def train_model():
    df = pd.read_csv(Path(__file__).parent / "crop_yield.csv.gz")
    x = df[
        [
            "Region",
            "Soil_Type",
            "Crop",
            "Rainfall_mm",
            "Temperature_Celsius",
            "Fertilizer_Used",
            "Irrigation_Used",
            "Weather_Condition",
            "Days_to_Harvest",
        ]
    ]
    y = df["Yield_tons_per_hectare"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=0.2)

    encoder = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), ["Region", "Soil_Type", "Crop", "Weather_Condition"]),
        remainder="passthrough",
    )
    model = make_pipeline(encoder, LinearRegression())
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)

    r2 = r2_score(y_test, prediction)
    mea = mean_absolute_error(y_test, prediction)
    return model, x.columns, r2, mea


apply_custom_theme()
model, columns, r2, mea = train_model()

st.markdown(
    f"""
    <div class="hero-banner">
        <span class="hero-pill">Smart Agriculture Analytics</span>
        <h1>🌾 Crop Yield Predictor</h1>
        <p>Forecast harvest productivity using regional soil, climate, and farm management inputs.</p>
        <div class="kpi-grid">
            <div class="kpi-box">
                <div class="kpi-label">Model Accuracy (R²)</div>
                <div class="kpi-value">{r2:.3f}</div>
            </div>
            <div class="kpi-box">
                <div class="kpi-label">Average Error (MAE)</div>
                <div class="kpi-value">{mea:.2f} t/ha</div>
            </div>
            <div class="kpi-box">
                <div class="kpi-label">Input Parameters</div>
                <div class="kpi-value">{len(columns)} Features</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.subheader("🌱 Field & Crop Profile")
        region = st.selectbox("Region", ["North", "South", "East", "West"])
        soil_type = st.selectbox("Soil type", ["Sandy", "Clay", "Loam", "Silt", "Peaty", "Chalky"])
        crop = st.selectbox("Crop", ["Cotton", "Rice", "Barley", "Soybean", "Wheat", "Maize"])
        weather = st.selectbox("Weather condition", ["Cloudy", "Rainy", "Sunny"])

with right:
    with st.container(border=True):
        st.subheader("🌦️ Climate & Agronomic Inputs")
        rainfall_mm = st.slider("Rainfall (mm)", 100, 1000, 550)
        temperature_celsius = st.slider("Temperature (°C)", 15.0, 40.0, 27.5)
        days_to_harvest = st.slider("Days to harvest", 60, 149, 104)
        c1, c2 = st.columns(2)
        with c1:
            fertilizer_used = st.checkbox("Fertilizer used")
        with c2:
            irrigation_used = st.checkbox("Irrigation used")

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

if st.button("🌾 Predict Crop Yield", type="primary"):
    new_data = pd.DataFrame(
        [
            [
                region,
                soil_type,
                crop,
                rainfall_mm,
                temperature_celsius,
                fertilizer_used,
                irrigation_used,
                weather,
                days_to_harvest,
            ]
        ],
        columns=columns,
    )
    new_prediction = model.predict(new_data)[0]

    fert_tag = "Fertilizer: Yes" if fertilizer_used else "Fertilizer: No"
    irrig_tag = "Irrigation: Yes" if irrigation_used else "Irrigation: No"

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-title">Estimated Harvest Output</div>
            <div class="result-number">{new_prediction:.2f} tons / hectare</div>
            <div class="result-tags">
                <span class="tag-pill">🌾 {crop}</span>
                <span class="tag-pill">📍 {region}</span>
                <span class="tag-pill">🪨 {soil_type} Soil</span>
                <span class="tag-pill">☀️ {weather}</span>
                <span class="tag-pill">🌧️ {rainfall_mm} mm</span>
                <span class="tag-pill">🌡️ {temperature_celsius:.1f} °C</span>
                <span class="tag-pill">🧪 {fert_tag}</span>
                <span class="tag-pill">💧 {irrig_tag}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
