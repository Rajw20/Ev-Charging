
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "cleaned_ev_charging_data.csv"

EDA_DIR = BASE_DIR / "outputs" / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# Visualization style
sns.set_theme(style="whitegrid", palette="viridis")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    if not DATA_PATH.exists():
        print("ERROR: Cleaned dataset not found!")
        print("Expected location:", DATA_PATH)
        print("Run data_cleaning.py first.")
        return None

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    print("\nEVCharge Intelligence - EDA")
    print("=" * 50)

    print("\nDataset Shape:", df.shape)

    print("\nDataset Information:")
    print(df.info())

    print("\nStatistical Summary:")
    print(df.describe())

    return df


# ==========================================
# 1. CITY-WISE CHARGING SESSIONS
# ==========================================

def city_analysis(df):

    plt.figure()

    city_data = df["city"].value_counts()

    sns.barplot(
        x=city_data.index,
        y=city_data.values
    )

    plt.title("EV Charging Sessions by City")
    plt.xlabel("City")
    plt.ylabel("Number of Sessions")
    plt.xticks(rotation=30)

    plt.tight_layout()
    plt.savefig(EDA_DIR / "01_sessions_by_city.png")
    plt.close()


# ==========================================
# 2. ENERGY CONSUMPTION ANALYSIS
# ==========================================

def energy_analysis(df):

    plt.figure()

    sns.histplot(
        df["energy_kwh"],
        bins=30,
        kde=True
    )

    plt.title("Energy Consumption Distribution")
    plt.xlabel("Energy Consumed (kWh)")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(EDA_DIR / "02_energy_consumption.png")
    plt.close()


# ==========================================
# 3. CHARGING COST ANALYSIS
# ==========================================

def cost_analysis(df):

    plt.figure()

    sns.histplot(
        df["cost_rs"],
        bins=30,
        kde=True
    )

    plt.title("EV Charging Cost Distribution")
    plt.xlabel("Charging Cost (Rs)")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(EDA_DIR / "03_charging_cost.png")
    plt.close()


# ==========================================
# 4. CHARGER TYPE COMPARISON
# ==========================================

def charger_analysis(df):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.barplot(
        data=df,
        x="charger_type",
        y="energy_kwh",
        hue="charger_type",
        legend=False,
        estimator="mean",
        ax=axes[0]
    )

    axes[0].set_title("Average Energy by Charger Type")
    axes[0].set_xlabel("Charger Type")
    axes[0].set_ylabel("Average Energy (kWh)")

    sns.barplot(
        data=df,
        x="charger_type",
        y="duration_min",
        hue="charger_type",
        legend=False,
        estimator="mean",
        ax=axes[1]
    )

    axes[1].set_title("Average Charging Duration")
    axes[1].set_xlabel("Charger Type")
    axes[1].set_ylabel("Duration (Minutes)")

    plt.tight_layout()
    plt.savefig(EDA_DIR / "04_charger_comparison.png")
    plt.close()


# ==========================================
# 5. PEAK CHARGING HOURS
# ==========================================

def peak_hour_analysis(df):

    hourly_sessions = df.groupby(
        "start_hour"
    ).size().reindex(range(24), fill_value=0)

    plt.figure()

    sns.lineplot(
        x=hourly_sessions.index,
        y=hourly_sessions.values,
        marker="o"
    )

    plt.title("EV Charging Demand by Hour")
    plt.xlabel("Starting Hour")
    plt.ylabel("Number of Charging Sessions")
    plt.xticks(range(24))

    plt.tight_layout()
    plt.savefig(EDA_DIR / "05_peak_hours.png")
    plt.close()


# ==========================================
# 6. CHARGING DURATION ANALYSIS
# ==========================================

def duration_analysis(df):

    plt.figure()

    sns.boxplot(
        data=df,
        x="charger_type",
        y="duration_min"
    )

    plt.title("Charging Duration by Charger Type")
    plt.xlabel("Charger Type")
    plt.ylabel("Duration (Minutes)")

    plt.tight_layout()
    plt.savefig(EDA_DIR / "06_duration_analysis.png")
    plt.close()


# ==========================================
# 7. CORRELATION HEATMAP
# ==========================================

def correlation_analysis(df):

    numeric_data = df.select_dtypes(
        include=np.number
    )

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        numeric_data.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("EV Charging Feature Correlation")

    plt.tight_layout()
    plt.savefig(EDA_DIR / "07_correlation_heatmap.png")
    plt.close()


# ==========================================
# 8. GENERATE EDA SUMMARY
# ==========================================

def generate_summary(df):

    summary = pd.DataFrame({

        "Metric": [
            "Total Charging Sessions",
            "Total Energy Consumed (kWh)",
            "Average Energy per Session",
            "Total Charging Revenue (Rs)",
            "Average Charging Cost (Rs)",
            "Average Charging Duration (Min)",
            "Most Popular City",
            "Most Popular Charger Type",
            "Peak Charging Hour"
        ],

        "Value": [
            len(df),
            round(df["energy_kwh"].sum(), 2),
            round(df["energy_kwh"].mean(), 2),
            round(df["cost_rs"].sum(), 2),
            round(df["cost_rs"].mean(), 2),
            round(df["duration_min"].mean(), 2),
            df["city"].mode()[0],
            df["charger_type"].mode()[0],
            int(df["start_hour"].value_counts().idxmax())
        ]
    })

    summary.to_csv(
        EDA_DIR / "eda_summary.csv",
        index=False
    )

    print("\nEDA SUMMARY")
    print("=" * 50)
    print(summary.to_string(index=False))


# ==========================================
# MAIN FUNCTION
# ==========================================

def run_eda():

    df = load_data()

    if df is None:
        return

    city_analysis(df)
    energy_analysis(df)
    cost_analysis(df)
    charger_analysis(df)
    peak_hour_analysis(df)
    duration_analysis(df)
    correlation_analysis(df)

    generate_summary(df)

    print("\n" + "=" * 50)
    print("EDA COMPLETED SUCCESSFULLY!")
    print("All graphs saved inside:", EDA_DIR)
    print("=" * 50)


if __name__ == "__main__":
    run_eda()
