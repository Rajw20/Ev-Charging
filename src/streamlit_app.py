from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# PAGE + THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="VoltIQ | EV Charging Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_ev_charging_data.csv"
FEATURE_PATH = BASE_DIR / "outputs" / "feature_engineering" / "feature_engineered_data.csv"
RESULT_PATH = BASE_DIR / "outputs" / "model_results" / "model_comparison.csv"
MODEL_DIR = BASE_DIR / "models"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    :root {
      --bg: #07111f;
      --panel: #101e30;
      --panel2: #14253a;
      --line: rgba(148, 163, 184, .16);
      --muted: #91a4ba;
      --text: #edf5fb;
      --mint: #5eead4;
      --lime: #b7f36b;
      --blue: #60a5fa;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
      background:
        radial-gradient(circle at 85% 2%, rgba(20,184,166,.13), transparent 25%),
        radial-gradient(circle at 8% 20%, rgba(59,130,246,.10), transparent 28%),
        #07111f;
      color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(7,17,31,.72); }
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #0c1929 0%, #091522 100%);
      border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #e5eef7; }
    .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px; }
    h1,h2,h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.035em; }
    h1 { color: #f4fbff; }
    .hero {
      position: relative; overflow: hidden;
      padding: 27px 30px; border: 1px solid rgba(94,234,212,.22);
      border-radius: 24px; margin-bottom: 22px;
      background: linear-gradient(115deg, rgba(16,38,56,.98), rgba(12,31,48,.88) 55%, rgba(17,54,57,.72));
      box-shadow: 0 18px 55px rgba(0,0,0,.20);
    }
    .hero:after {
      content: "⚡"; position: absolute; right: 4%; top: -30px;
      font-size: 150px; opacity: .07; transform: rotate(12deg);
    }
    .eyebrow { color: var(--mint); font-size: 11px; font-weight: 700; letter-spacing: .18em; text-transform: uppercase; }
    .hero-title { font-family: 'Space Grotesk',sans-serif; font-size: clamp(29px,4vw,46px); font-weight: 700; line-height: 1.05; margin: 8px 0; color: #f7fbff; }
    .hero-sub { color: #a8bdcf; font-size: 14px; max-width: 720px; line-height: 1.6; }
    .hero-chip { display:inline-block; margin: 15px 7px 0 0; padding: 6px 11px; border: 1px solid rgba(94,234,212,.2); border-radius: 99px; color:#b8fff3; background:rgba(45,212,191,.08); font-size:11px; font-weight:600; }
    .section-head { display:flex; align-items:center; justify-content:space-between; margin: 23px 0 12px; }
    .section-title { font-family:'Space Grotesk',sans-serif; font-size:19px; font-weight:700; color:#eef8ff; }
    .section-note { color:#8298ae; font-size:11px; }
    .metric-card {
      background: linear-gradient(145deg, rgba(20,37,58,.98), rgba(13,28,45,.98));
      border: 1px solid rgba(148,163,184,.14); border-radius: 17px;
      padding: 17px 18px; min-height: 116px;
      box-shadow: 0 10px 30px rgba(0,0,0,.12);
    }
    .metric-label { color:#8fa6bc; font-size:10px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
    .metric-value { color:#f3fbff; font-family:'Space Grotesk',sans-serif; font-size:26px; font-weight:700; margin-top:9px; }
    .metric-foot { color:#5eead4; font-size:11px; margin-top:4px; }
    .panel {
      background: linear-gradient(145deg, rgba(17,33,52,.96), rgba(12,26,42,.96));
      border:1px solid rgba(148,163,184,.14); border-radius:18px;
      padding: 16px 17px; margin-bottom: 14px;
    }
    .insight {
      border-left: 3px solid #5eead4; background:rgba(45,212,191,.07);
      border-radius: 0 12px 12px 0; padding:12px 15px; color:#c9d9e8;
      font-size:13px; line-height:1.55;
    }
    .tiny { color:#8398ad; font-size:11px; }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
      background-color:#12243a !important; border-color:#29415a !important; border-radius:10px !important;
    }
    .stButton > button {
      border:0; border-radius:11px; color:#06201f; font-weight:700;
      background:linear-gradient(100deg,#5eead4,#b7f36b); padding:.62rem 1rem;
    }
    .stButton > button:hover { color:#061b1a; filter:brightness(1.06); }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    hr { border-color:rgba(148,163,184,.13); }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------
@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    data = pd.read_csv(DATA_PATH)
    if "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for col in ["energy_kwh", "cost_rs", "duration_min", "start_hour"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data

@st.cache_data
def load_features():
    if FEATURE_PATH.exists():
        data = pd.read_csv(FEATURE_PATH)
        if "date" in data.columns:
            data["date"] = pd.to_datetime(data["date"], errors="coerce")
        return data
    return None

df = load_data()
if df is None:
    st.error(f"Could not find the cleaned dataset at: {DATA_PATH}")
    st.info("Run `python src/data_cleaning.py` first, then launch this dashboard again.")
    st.stop()

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------
def money(value):
    return f"₹{value:,.0f}"

def metric_card(label, value, foot):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>',
        unsafe_allow_html=True,
    )

def chart_theme(fig, height=320):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#b8c9d9", family="DM Sans"),
        margin=dict(l=12, r=12, t=42, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        title=dict(font=dict(size=14, color="#edf5fb", family="Space Grotesk")),
        xaxis=dict(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.10)"),
        yaxis=dict(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.10)"),
    )
    return fig

def feature_columns(target):
    features = load_features()
    if features is None or target not in features.columns:
        return None, None
    excluded = [
        "session_id", "date", "day_of_week", "hour_category",
        "data_type", "city_encoded", "charger_type_encoded"
    ]
    if target == "energy_kwh":
        excluded += ["energy_per_minute", "energy_per_hour", "cost_rs",
                     "cost_per_kwh", "cost_per_minute"]
    else:
        excluded += ["cost_per_kwh", "cost_per_minute"]
    X = features.drop(columns=[target] + excluded, errors="ignore")
    X = X.select_dtypes(include=np.number)
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=True) > 1]
    return features, X

# ---------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------
st.sidebar.markdown("## ⚡ VoltIQ")
st.sidebar.caption("EV charging intelligence workspace")
st.sidebar.markdown("---")
st.sidebar.markdown("### Explore your data")

cities = sorted(df["city"].dropna().astype(str).unique()) if "city" in df else []
chargers = sorted(df["charger_type"].dropna().astype(str).unique()) if "charger_type" in df else []

selected_cities = st.sidebar.multiselect("Cities", cities, default=cities)
selected_chargers = st.sidebar.multiselect("Charger types", chargers, default=chargers)

filtered = df.copy()
if selected_cities and "city" in filtered:
    filtered = filtered[filtered["city"].astype(str).isin(selected_cities)]
if selected_chargers and "charger_type" in filtered:
    filtered = filtered[filtered["charger_type"].astype(str).isin(selected_chargers)]

if "date" in filtered.columns and filtered["date"].notna().any():
    min_date = filtered["date"].min().date()
    max_date = filtered["date"].max().date()
    date_range = st.sidebar.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        filtered = filtered[filtered["date"].between(start_date, end_date + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))]

st.sidebar.markdown("---")
st.sidebar.markdown('<div class="tiny">DATASET STATUS</div>', unsafe_allow_html=True)
st.sidebar.markdown(f"**{len(filtered):,}** sessions in current view")
st.sidebar.caption("Local dataset · Filters update all analytics")

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">EV OPERATIONS • ANALYTICS • MACHINE LEARNING</div>
      <div class="hero-title">Charge smarter.<br><span style="color:#5eead4">See the energy story.</span></div>
      <div class="hero-sub">A decision dashboard for understanding charging behaviour, energy consumption,
      station patterns and machine-learning predictions across your EV charging dataset.</div>
      <span class="hero-chip">⚡ EV intelligence</span>
      <span class="hero-chip">◈ Data-driven insights</span>
      <span class="hero-chip">↗ Predictive analytics</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-head"><div class="section-title">Your charging network at a glance</div><div class="section-note">LIVE FILTERED VIEW · LOCAL DATA</div></div>', unsafe_allow_html=True)

total_sessions = len(filtered)
total_energy = filtered["energy_kwh"].sum() if "energy_kwh" in filtered else 0
total_cost = filtered["cost_rs"].sum() if "cost_rs" in filtered else 0
avg_duration = filtered["duration_min"].mean() if "duration_min" in filtered else 0
avg_energy = filtered["energy_kwh"].mean() if "energy_kwh" in filtered else 0

kpis = st.columns(5)
with kpis[0]: metric_card("Charging sessions", f"{total_sessions:,}", "Sessions in selected period")
with kpis[1]: metric_card("Energy delivered", f"{total_energy:,.0f} kWh", "Total energy consumption")
with kpis[2]: metric_card("Charging spend", money(total_cost), "Total recorded charging cost")
with kpis[3]: metric_card("Avg. energy / session", f"{avg_energy:.1f} kWh", "Mean energy per session")
with kpis[4]: metric_card("Avg. duration", f"{avg_duration:.0f} min", "Mean session duration")

# ---------------------------------------------------------
# OVERVIEW CHARTS
# ---------------------------------------------------------
st.markdown('<div class="section-head"><div class="section-title">Charging behaviour</div><div class="section-note">PATTERNS & PERFORMANCE</div></div>', unsafe_allow_html=True)
c1, c2 = st.columns([1.35, 1])
with c1:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    if "date" in filtered and "energy_kwh" in filtered:
        trend = filtered.dropna(subset=["date"]).groupby("date", as_index=False)["energy_kwh"].sum()
        fig = px.area(trend, x="date", y="energy_kwh", title="Daily energy delivered",
                      color_discrete_sequence=["#5eead4"])
        fig.update_traces(line_width=2.5, fillcolor="rgba(45,212,191,.13)")
        st.plotly_chart(chart_theme(fig, 330), use_container_width=True)
    else:
        st.info("Date or energy fields are not available for this chart.")
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    if "charger_type" in filtered:
        charger_counts = filtered["charger_type"].fillna("Unknown").value_counts().rename_axis("Charger").reset_index(name="Sessions")
        fig = px.pie(charger_counts, names="Charger", values="Sessions", hole=.68,
                     title="Sessions by charger type",
                     color_discrete_sequence=["#5eead4", "#60a5fa", "#b7f36b", "#a78bfa"])
        fig.update_traces(textposition="outside", textinfo="percent")
        st.plotly_chart(chart_theme(fig, 330), use_container_width=True)
    else:
        st.info("Charger type field is not available.")
    st.markdown("</div>", unsafe_allow_html=True)

c3, c4 = st.columns(2)
with c3:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    if "city" in filtered:
        city_summary = filtered.groupby("city", as_index=False).agg(Sessions=("session_id", "count"), Energy=("energy_kwh", "sum"))
        city_summary = city_summary.sort_values("Sessions", ascending=True)
        fig = px.bar(city_summary, x="Sessions", y="city", orientation="h", title="Charging activity by city",
                     color="Energy", color_continuous_scale=["#164e63", "#5eead4"])
        fig.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_title="Sessions")
        st.plotly_chart(chart_theme(fig, 300), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with c4:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    if "start_hour" in filtered:
        hourly = filtered.groupby("start_hour", as_index=False).agg(Sessions=("session_id", "count"), Energy=("energy_kwh", "mean"))
        fig = px.bar(hourly, x="start_hour", y="Sessions", title="When do drivers plug in?",
                     color="Sessions", color_continuous_scale=["#1d4ed8", "#5eead4"])
        fig.update_xaxes(dtick=2, title="Hour of day")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(chart_theme(fig, 300), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# ML INSIGHTS
# ---------------------------------------------------------
st.markdown('<div class="section-head"><div class="section-title">Machine learning performance</div><div class="section-note">MODEL BENCHMARKS FROM YOUR TRAINING OUTPUT</div></div>', unsafe_allow_html=True)
if RESULT_PATH.exists():
    results = pd.read_csv(RESULT_PATH)
    m1, m2 = st.columns([1.3, 1])
    with m1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        if {"Model", "R2_Score", "Target"}.issubset(results.columns):
            fig = px.bar(results, x="Model", y="R2_Score", color="Target", barmode="group",
                         title="R² score by model and prediction target",
                         color_discrete_sequence=["#5eead4", "#60a5fa"])
            fig.update_yaxes(title="R² score")
            st.plotly_chart(chart_theme(fig, 320), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with m2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Model leaderboard**")
        show_cols = [c for c in ["Target", "Model", "MAE", "RMSE", "R2_Score"] if c in results.columns]
        st.dataframe(results[show_cols].sort_values("RMSE").round(4), hide_index=True, use_container_width=True)
        st.markdown('<div class="tiny">Metrics are read from the existing model_comparison.csv output.</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info("Model comparison file not found. Run the model training script to populate this section.")

# ---------------------------------------------------------
# PREDICTION STUDIO
# ---------------------------------------------------------
st.markdown('<div class="section-head"><div class="section-title">Prediction studio</div><div class="section-note">INTERACTIVE MODEL INFERENCE</div></div>', unsafe_allow_html=True)
st.markdown('<div class="panel">', unsafe_allow_html=True)
st.markdown("Explore estimated energy use and charging cost using the trained models included with this project.")
p1, p2, p3, p4 = st.columns(4)
with p1:
    city = st.selectbox("City", cities if cities else ["Pune"])
with p2:
    charger = st.selectbox("Charger type", chargers if chargers else ["DC 60 kW"])
with p3:
    duration = st.slider("Session duration (minutes)", 15, 480, 90, 5)
with p4:
    start_hour = st.slider("Start hour", 0, 23, 18)

features = load_features()
if features is not None:
    month_value = int(features["month"].median()) if "month" in features else 6
    day_number_value = int(features["day_number"].median()) if "day_number" in features else 2
    day_of_month_value = int(features["day_of_month"].median()) if "day_of_month" in features else 15
else:
    month_value, day_number_value, day_of_month_value = 6, 2, 15

is_weekend = 1 if pd.Timestamp.today().weekday() >= 5 else 0
is_peak = 1 if start_hour in [8, 9, 17, 18, 19, 20] else 0

def make_input(target, energy_value=None):
    _, X_ref = feature_columns(target)
    if X_ref is None:
        return None
    row = X_ref.median(numeric_only=True).to_dict()
    row["start_hour"] = start_hour
    row["duration_min"] = duration
    row["day_number"] = day_number_value
    row["month"] = month_value
    row["day_of_month"] = day_of_month_value
    row["is_weekend"] = is_weekend
    row["is_peak_hour"] = is_peak
    for c in [x for x in row if x.startswith("city_")]:
        row[c] = 1 if c == f"city_{city}" else 0
    for c in [x for x in row if x.startswith("charger_")]:
        row[c] = 1 if c == f"charger_{charger}" else 0
    if energy_value is not None:
        row["energy_kwh"] = energy_value
        if "energy_per_minute" in row:
            row["energy_per_minute"] = energy_value / max(duration, 1)
        if "energy_per_hour" in row:
            row["energy_per_hour"] = energy_value / max(duration, 1) * 60
    return pd.DataFrame([row], columns=X_ref.columns)

if st.button("⚡ Generate charging estimate", use_container_width=False):
    energy_model_path = MODEL_DIR / "best_energy_model.pkl"
    cost_model_path = MODEL_DIR / "best_cost_model.pkl"
    if not energy_model_path.exists() or not cost_model_path.exists():
        st.warning("Trained model files were not found. Run `python src/model_training.py` first.")
    else:
        try:
            energy_model = joblib.load(energy_model_path)
            cost_model = joblib.load(cost_model_path)
            energy_input = make_input("energy_kwh")
            predicted_energy = float(energy_model.predict(energy_input)[0])
            cost_input = make_input("cost_rs", predicted_energy)
            predicted_cost = float(cost_model.predict(cost_input)[0])
            r1, r2, r3 = st.columns(3)
            with r1: metric_card("Estimated energy", f"{predicted_energy:.2f} kWh", "Model-based estimate")
            with r2: metric_card("Estimated cost", money(predicted_cost), "Model-based estimate")
            with r3: metric_card("Estimated rate", f"₹{predicted_cost / max(predicted_energy, .01):.2f}/kWh", "Implied session cost rate")
            st.caption("Predictions depend on the training data and selected inputs; they are estimates, not live charger quotes.")
        except Exception as exc:
            st.error(f"Could not generate prediction: {exc}")
st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# DATA EXPLORER + FOOTER
# ---------------------------------------------------------
with st.expander("Explore filtered session records"):
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered data (CSV)", csv, "ev_charging_filtered.csv", "text/csv")

st.markdown("---")
st.markdown(
    '<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#7890a7;font-size:11px;">'
    '<span>⚡ VOLTIQ · EV CHARGING INTELLIGENCE</span>'
    '<span>Built with Python · Pandas · Plotly · Streamlit · Scikit-learn</span></div>',
    unsafe_allow_html=True,
)
