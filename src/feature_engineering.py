
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "outputs" / "cleaned_ev_charging_data.csv"

OUTPUT_DIR = BASE_DIR / "outputs" / "feature_engineering"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_PATH = OUTPUT_DIR / "feature_engineered_data.csv"
SUMMARY_PATH = OUTPUT_DIR / "feature_summary.csv"


# ==========================================
# LOAD CLEANED DATA
# ==========================================

def load_data():

    if not DATA_PATH.exists():
        print("ERROR: Cleaned dataset not found!")
        print("Expected location:", DATA_PATH)
        print("Run data_cleaning.py first.")
        return None

    df = pd.read_csv(DATA_PATH)

    print("\nEVCharge Intelligence")
    print("FEATURE ENGINEERING")
    print("=" * 50)

    print("Original Dataset Shape:", df.shape)

    return df


# ==========================================
# 1. DATE FEATURE ENGINEERING
# ==========================================

def create_date_features(df):

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df["day_of_week"] = df["date"].dt.day_name()

    df["day_number"] = df["date"].dt.dayofweek

    df["month"] = df["date"].dt.month

    df["day_of_month"] = df["date"].dt.day

    df["is_weekend"] = (
        df["day_number"] >= 5
    ).astype(int)

    print("\nDate features created successfully!")

    return df


# ==========================================
# 2. HOUR CATEGORY
# ==========================================

def create_hour_category(df):

    conditions = [
        df["start_hour"].between(5, 11),
        df["start_hour"].between(12, 16),
        df["start_hour"].between(17, 20)
    ]

    categories = [
        "Morning",
        "Afternoon",
        "Evening"
    ]

    df["hour_category"] = np.select(
        conditions,
        categories,
        default="Night"
    )

    print("Hour categories created successfully!")

    return df


# ==========================================
# 3. PEAK HOUR DETECTION
# ==========================================

def create_peak_hour(df):

    # Assumed peak periods:
    # Morning: 7 AM - 10 AM
    # Evening: 5 PM - 9 PM

    df["is_peak_hour"] = (
        df["start_hour"].between(7, 10) |
        df["start_hour"].between(17, 21)
    ).astype(int)

    print("Peak hour feature created successfully!")

    return df


# ==========================================
# 4. ENERGY EFFICIENCY
# ==========================================

def create_energy_features(df):

    df["energy_per_minute"] = (
        df["energy_kwh"] /
        df["duration_min"].replace(0, np.nan)
    )

    df["energy_per_hour"] = (
        df["energy_per_minute"] * 60
    )

    print("Energy features created successfully!")

    return df


# ==========================================
# 5. CHARGING COST FEATURES
# ==========================================

def create_cost_features(df):

    df["cost_per_kwh"] = (
        df["cost_rs"] /
        df["energy_kwh"].replace(0, np.nan)
    )

    df["cost_per_minute"] = (
        df["cost_rs"] /
        df["duration_min"].replace(0, np.nan)
    )

    print("Cost features created successfully!")

    return df


# ==========================================
# 6. CITY AND CHARGER ENCODING
# ==========================================

def encode_categorical_features(df):

    # Label encoding for simple category representation

    df["city_encoded"] = (
        df["city"].astype("category").cat.codes
    )

    df["charger_type_encoded"] = (
        df["charger_type"].astype("category").cat.codes
    )

    # One-hot encoding

    df = pd.get_dummies(
        df,
        columns=["city", "charger_type"],
        prefix=["city", "charger"],
        dtype=int
    )

    print("Categorical encoding completed!")

    return df


# ==========================================
# 7. FEATURE SUMMARY
# ==========================================

def generate_feature_summary(df):

    summary = pd.DataFrame({

        "Feature": df.columns,

        "Data_Type": [
            str(dtype) for dtype in df.dtypes
        ],

        "Missing_Values": df.isnull().sum().values,

        "Unique_Values": [
            df[col].nunique() for col in df.columns
        ]
    })

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    print("\nFeature Summary:")
    print(summary.to_string(index=False))


# ==========================================
# 8. SAVE FEATURE ENGINEERED DATA
# ==========================================

def save_data(df):

    df.to_csv(
        FEATURE_PATH,
        index=False
    )

    print("\nFeature engineered dataset saved!")
    print("Location:", FEATURE_PATH)

    print("Final Dataset Shape:", df.shape)


# ==========================================
# MAIN FUNCTION
# ==========================================

def run_feature_engineering():

    df = load_data()

    if df is None:
        return

    df = create_date_features(df)

    df = create_hour_category(df)

    df = create_peak_hour(df)

    df = create_energy_features(df)

    df = create_cost_features(df)

    df = encode_categorical_features(df)

    generate_feature_summary(df)

    save_data(df)

    print("\n" + "=" * 50)
    print("FEATURE ENGINEERING COMPLETED!")
    print("=" * 50)


if __name__ == "__main__":
    run_feature_engineering()
