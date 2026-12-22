
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "model_results"

OUTPUT_DIR.mkdir(exist_ok=True)

DATA_PATH = OUTPUT_DIR / "cleaned_ev_charging_data.csv"
MODEL_PATH = MODEL_DIR / "model_comparison.csv"

# ==========================================
# 2. LOAD DATA
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Check your cleaned CSV file location."
    )

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Find columns automatically
def get_column(names):
    for name in names:
        for col in df.columns:
            if col.lower().replace(" ", "_") == name:
                return col
    return None

city_col = get_column(["city", "location", "station_city"])
energy_col = get_column(["energy_kwh", "energy_consumed_kwh"])
cost_col = get_column(["charging_cost", "cost", "total_cost"])
duration_col = get_column(["charging_duration", "duration_minutes"])
charger_col = get_column(["charger_type", "charger"])
time_col = get_column(["start_time", "timestamp", "date", "session_date"])

# Convert numerical columns
for col in [energy_col, cost_col, duration_col]:
    if col:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ==========================================
# 3. CALCULATE KPIs
# ==========================================

total_sessions = len(df)

total_energy = (
    df[energy_col].sum() if energy_col else 0
)

total_cost = (
    df[cost_col].sum() if cost_col else 0
)

avg_energy = (
    df[energy_col].mean() if energy_col else 0
)

avg_duration = (
    df[duration_col].mean() if duration_col else 0
)

# ==========================================
# 4. DASHBOARD DESIGN
# ==========================================

plt.rcParams["font.family"] = "DejaVu Sans"

fig = plt.figure(figsize=(20, 12))
fig.patch.set_facecolor("#101827")

fig.suptitle(
    "EV CHARGING INTELLIGENCE DASHBOARD",
    fontsize=25,
    fontweight="bold",
    color="white",
    x=0.05,
    y=0.97,
    ha="left"
)

fig.text(
    0.05, 0.93,
    "Electric Vehicle Analytics | Energy | Cost | Performance | Machine Learning",
    color="#AAB8CC",
    fontsize=11
)

# ==========================================
# 5. KPI CARDS
# ==========================================

kpis = [
    ("TOTAL SESSIONS", f"{total_sessions:,}"),
    ("TOTAL ENERGY", f"{total_energy:,.1f} kWh"),
    ("TOTAL COST", f"₹{total_cost:,.0f}"),
    ("AVG ENERGY", f"{avg_energy:,.2f} kWh"),
    ("AVG DURATION", f"{avg_duration:,.1f} min")
]

for i, (label, value) in enumerate(kpis):

    x = 0.05 + i * 0.185

    fig.text(
        x, 0.865, label,
        fontsize=10,
        color="#AAB8CC",
        fontweight="bold"
    )

    fig.text(
        x, 0.825, value,
        fontsize=19,
        color="#45D6C4",
        fontweight="bold"
    )

# ==========================================
# 6. CHART SETTINGS
# ==========================================

axes = []

positions = [
    [0.06, 0.54, 0.27, 0.23],
    [0.37, 0.54, 0.27, 0.23],
    [0.68, 0.54, 0.27, 0.23],
    [0.06, 0.20, 0.27, 0.23],
    [0.37, 0.20, 0.27, 0.23],
    [0.68, 0.20, 0.27, 0.23]
]

for position in positions:
    ax = fig.add_axes(position)
    ax.set_facecolor("#1B2940")

    ax.tick_params(colors="white", labelsize=8)

    for spine in ax.spines.values():
        spine.set_color("#34445C")

    ax.grid(axis="y", alpha=0.2)

    axes.append(ax)

# ==========================================
# 7. CITY-WISE CHARGING SESSIONS
# ==========================================

ax = axes[0]

ax.set_title(
    "Sessions by City",
    color="white",
    fontweight="bold"
)

if city_col:
    city_data = (
        df[city_col]
        .fillna("Unknown")
        .value_counts()
        .head(8)
    )

    ax.barh(
        city_data.index.astype(str),
        city_data.values
    )

    ax.set_xlabel("Sessions", color="white")

else:
    ax.text(
        0.5, 0.5, "City data unavailable",
        color="white", ha="center"
    )

# ==========================================
# 8. ENERGY CONSUMPTION
# ==========================================

ax = axes[1]

ax.set_title(
    "Energy Consumption Distribution",
    color="white",
    fontweight="bold"
)

if energy_col:
    ax.hist(
        df[energy_col].dropna(),
        bins=20,
        edgecolor="#1B2940"
    )

    ax.set_xlabel("Energy (kWh)", color="white")
    ax.set_ylabel("Sessions", color="white")

else:
    ax.text(0.5, 0.5, "Energy data unavailable",
            color="white", ha="center")

# ==========================================
# 9. CHARGING COST ANALYSIS
# ==========================================

ax = axes[2]

ax.set_title(
    "Charging Cost Distribution",
    color="white",
    fontweight="bold"
)

if cost_col:
    ax.hist(
        df[cost_col].dropna(),
        bins=20,
        edgecolor="#1B2940"
    )

    ax.set_xlabel("Charging Cost", color="white")
    ax.set_ylabel("Sessions", color="white")

else:
    ax.text(0.5, 0.5, "Cost data unavailable",
            color="white", ha="center")

# ==========================================
# 10. CHARGER TYPE ANALYSIS
# ==========================================

ax = axes[3]

ax.set_title(
    "Charger Type Comparison",
    color="white",
    fontweight="bold"
)

if charger_col:
    charger_data = df[charger_col].fillna(
        "Unknown"
    ).value_counts()

    ax.bar(
        charger_data.index.astype(str),
        charger_data.values
    )

    ax.set_ylabel("Sessions", color="white")
    ax.tick_params(axis="x", rotation=20)

else:
    ax.text(0.5, 0.5, "Charger data unavailable",
            color="white", ha="center")

# ==========================================
# 11. PEAK CHARGING HOURS
# ==========================================

ax = axes[4]

ax.set_title(
    "Peak Charging Hours",
    color="white",
    fontweight="bold"
)

if time_col:

    time_data = pd.to_datetime(
        df[time_col],
        errors="coerce"
    )

    hourly_data = (
        time_data.dt.hour
        .value_counts()
        .sort_index()
        .reindex(range(24), fill_value=0)
    )

    ax.plot(
        hourly_data.index,
        hourly_data.values,
        marker="o",
        linewidth=2
    )

    ax.set_xlabel("Hour of Day", color="white")
    ax.set_ylabel("Sessions", color="white")

else:
    ax.text(0.5, 0.5, "Time data unavailable",
            color="white", ha="center")

# ==========================================
# 12. MACHINE LEARNING COMPARISON
# ==========================================

ax = axes[5]

ax.set_title(
    "Machine Learning Model Comparison",
    color="white",
    fontweight="bold"
)

if MODEL_PATH.exists():

    model_df = pd.read_csv(MODEL_PATH)

    numeric_cols = model_df.select_dtypes(
        include=np.number
    ).columns.tolist()

    name_col = next(
        (c for c in model_df.columns
         if any(x in c.lower()
                for x in ["model", "algorithm", "name"])),
        None
    )

    metric_col = next(
        (c for c in numeric_cols
         if any(x in c.lower()
                for x in ["r2", "accuracy", "rmse", "mae"])),
        None
    )

    if name_col and metric_col:

        ax.bar(
            model_df[name_col].astype(str),
            model_df[metric_col]
        )

        ax.set_ylabel(metric_col, color="white")
        ax.tick_params(axis="x", rotation=25)

    else:
        ax.text(
            0.5, 0.5, "Check model result columns",
            color="white", ha="center"
        )

else:
    ax.text(
        0.5, 0.5, "Model results not found",
        color="white", ha="center"
    )

# ==========================================
# 13. FOOTER
# ==========================================

fig.text(
    0.05, 0.08,
    "DATA SOURCE: EV CHARGING DATASET",
    fontsize=9,
    color="#AAB8CC"
)

fig.text(
    0.95, 0.08,
    "POWERED BY PYTHON | PANDAS | MATPLOTLIB | MACHINE LEARNING",
    fontsize=9,
    color="#45D6C4",
    ha="right"
)

# ==========================================
# 14. SAVE SINGLE DASHBOARD PNG
# ==========================================

dashboard_path = (
    OUTPUT_DIR / "EV_Charging_Intelligence_Dashboard.png"
)

plt.savefig(
    dashboard_path,
    dpi=250,
    facecolor=fig.get_facecolor(),
    bbox_inches="tight"
)

plt.close(fig)

print("\n===================================")
print("EV DASHBOARD CREATED SUCCESSFULLY!")
print("===================================")
print("Dashboard saved at:")
print(dashboard_path)
