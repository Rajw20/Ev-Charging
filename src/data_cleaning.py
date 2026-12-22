
import pandas as pd
import json
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "SYNTHETIC_ev_charging_sessions_1200.csv"
JSON_PATH = BASE_DIR / "dataset" / "ev_charging_data.json"
OUTPUT_PATH = BASE_DIR / "outputs" / "cleaned_ev_charging_data.csv"

def clean_data():

    print("EVCharge Intelligence - Data Cleaning")
    print("-" * 45)

    # Check dataset
    if not DATA_PATH.exists():
        print("ERROR: Dataset not found!")
        print("Expected:", DATA_PATH)
        return

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    print("Original shape:", df.shape)

    # Remove duplicate records
    df.drop_duplicates(inplace=True)

    # Handle missing values
    df.dropna(subset=["session_id", "date", "city"], inplace=True)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df.dropna(subset=["date"], inplace=True)

    # Convert numeric columns
    numeric_columns = [
        "start_hour",
        "duration_min",
        "energy_kwh",
        "cost_rs"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(subset=numeric_columns, inplace=True)

    # Validate data ranges
    df = df[
        (df["start_hour"].between(0, 23)) &
        (df["duration_min"] > 0) &
        (df["energy_kwh"] > 0) &
        (df["cost_rs"] >= 0)
    ]

    # Save cleaned CSV
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    # Generate JSON
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    json_data = df.copy()
    json_data["date"] = json_data["date"].dt.strftime("%Y-%m-%d")

    json_data.to_json(
        JSON_PATH,
        orient="records",
        indent=4
    )

    print("\nData cleaning completed!")
    print("Final shape:", df.shape)
    print("CSV saved:", OUTPUT_PATH)
    print("JSON saved:", JSON_PATH)

if __name__ == "__main__":
    clean_data()
