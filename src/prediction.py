
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "outputs" /
    "feature_engineering" /
    "feature_engineered_data.csv"
)

MODEL_DIR = BASE_DIR / "models"

RESULT_DIR = BASE_DIR / "outputs" / "model_results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ==========================================
# LOAD FEATURE ENGINEERED DATA
# ==========================================

def load_data():

    if not DATA_PATH.exists():

        print("ERROR: Feature engineered dataset not found!")

        print("Expected location:", DATA_PATH)

        print("Run feature_engineering.py first.")

        return None

    df = pd.read_csv(DATA_PATH)

    print("\nEVCharge Intelligence")
    print("MACHINE LEARNING MODEL TRAINING")
    print("=" * 55)

    print("\nDataset Shape:", df.shape)

    print("\nAvailable Features:")
    print(df.columns.tolist())

    return df


# ==========================================
# SELECT MACHINE LEARNING FEATURES
# ==========================================

def prepare_features(df, target):

    # Columns that must never be used as predictors
    excluded_columns = [
        "session_id",
        "date",
        "day_of_week",
        "hour_category",
        "data_type",
        "city_encoded",
        "charger_type_encoded"
    ]

    # Prevent target leakage
    if target == "energy_kwh":

        excluded_columns += [
            "energy_per_minute",
            "energy_per_hour",
            "cost_rs",
            "cost_per_kwh",
            "cost_per_minute"
        ]

    elif target == "cost_rs":

        excluded_columns += [
            "cost_per_kwh",
            "cost_per_minute"
        ]

    # Select numeric features only
    X = df.drop(
        columns=[target] + excluded_columns,
        errors="ignore"
    )

    X = X.select_dtypes(include=np.number)

    y = pd.to_numeric(df[target], errors="coerce")

    # Remove invalid target rows
    valid_rows = y.notna() & np.isfinite(y)

    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()

    # Remove features containing only missing values
    X = X.dropna(axis=1, how="all")

    # Remove constant features
    X = X.loc[:, X.nunique(dropna=True) > 1]

    if X.empty:
        raise ValueError(
            f"No usable features found for {target}."
        )

    print(f"\nTarget Variable: {target}")
    print("Number of Features:", X.shape[1])
    print("Feature Names:", X.columns.tolist())

    return X, y


# ==========================================
# DEFINE MACHINE LEARNING MODELS
# ==========================================

def get_models():

    models = {

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            loss="squared_error",
            random_state=RANDOM_STATE
        )
    }

    return models


# ==========================================
# MODEL TRAINING AND COMPARISON
# ==========================================

def train_models(X, y, target):

    print("\n" + "=" * 55)
    print(f"TRAINING MODELS FOR: {target}")
    print("=" * 55)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    # 5-fold cross-validation
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    model_results = []

    best_model = None
    best_model_name = None
    best_cv_rmse = float("inf")

    # Compare algorithms
    for name, algorithm in get_models().items():

        print(f"\nTraining: {name}")

        # Imputation is fitted separately inside each CV fold
        pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "model",
                algorithm
            )
        ])

        # Cross-validation
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=-1
        )

        cv_rmse = np.sqrt(-cv_scores)

        mean_cv_rmse = cv_rmse.mean()

        std_cv_rmse = cv_rmse.std()

        # Fit on training data
        pipeline.fit(X_train, y_train)

        # Test prediction
        predictions = pipeline.predict(X_test)

        # Evaluation metrics
        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        print("CV RMSE:", round(mean_cv_rmse, 4))
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R2 Score:", round(r2, 4))

        model_results.append({

            "Target": target,
            "Model": name,
            "CV_RMSE_Mean": mean_cv_rmse,
            "CV_RMSE_Std": std_cv_rmse,
            "MAE": mae,
            "RMSE": rmse,
            "R2_Score": r2

        })

        # Select model using training CV RMSE
        if mean_cv_rmse < best_cv_rmse:

            best_cv_rmse = mean_cv_rmse

            best_model = pipeline

            best_model_name = name

            best_predictions = predictions.copy()

    # Save best model
    model_filename = (
        "best_energy_model.pkl"
        if target == "energy_kwh"
        else "best_cost_model.pkl"
    )

    model_path = MODEL_DIR / model_filename

    joblib.dump(best_model, model_path)

    # Save test predictions
    prediction_df = pd.DataFrame({

        "Actual": y_test.values,

        "Predicted": best_predictions,

        "Error": y_test.values - best_predictions

    })

    prediction_filename = (
        "energy_predictions.csv"
        if target == "energy_kwh"
        else "cost_predictions.csv"
    )

    prediction_df.to_csv(
        RESULT_DIR / prediction_filename,
        index=False
    )

    # Feature importance for best model
    importance = pd.DataFrame({

        "Feature": X.columns,

        "Importance": best_model.named_steps[
            "model"
        ].feature_importances_

    }).sort_values(
        by="Importance",
        ascending=False
    )

    importance.to_csv(
        RESULT_DIR / f"{target}_feature_importance.csv",
        index=False
    )

    print("\nBEST MODEL:", best_model_name)
    print("Best CV RMSE:", round(best_cv_rmse, 4))
    print("Model saved:", model_path)

    return model_results


# ==========================================
# SAVE MODEL COMPARISON
# ==========================================

def save_comparison(all_results):

    comparison = pd.DataFrame(all_results)

    comparison = comparison.sort_values(
        by=["Target", "CV_RMSE_Mean"]
    )

    comparison.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nMODEL PERFORMANCE COMPARISON")
    print("=" * 75)

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nComparison saved successfully!")


# ==========================================
# MAIN FUNCTION
# ==========================================

def run_training():

    df = load_data()

    if df is None:
        return

    all_results = []

    # ENERGY PREDICTION
    X_energy, y_energy = prepare_features(
        df,
        "energy_kwh"
    )

    energy_results = train_models(
        X_energy,
        y_energy,
        "energy_kwh"
    )

    all_results.extend(energy_results)

    # COST PREDICTION
    X_cost, y_cost = prepare_features(
        df,
        "cost_rs"
    )

    cost_results = train_models(
        X_cost,
        y_cost,
        "cost_rs"
    )

    all_results.extend(cost_results)

    # Save comparison
    save_comparison(all_results)

    print("\n" + "=" * 55)
    print("MACHINE LEARNING TRAINING COMPLETED!")
    print("=" * 55)

    print("Models saved inside:", MODEL_DIR)

    print("Results saved inside:", RESULT_DIR)


if __name__ == "__main__":
    run_training()
