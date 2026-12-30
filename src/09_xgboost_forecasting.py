
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor

# ==========================================
# 1. LOAD DATA
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "daily_model_dataset.csv"
)

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["arrival_date"],
    index_col="arrival_date"
).sort_index()

# ==========================================
# 2. FEATURES AND TARGET
# ==========================================

features = [
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "day_of_year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28"
]

X = df[features]
y = df["booking_count"]

# ==========================================
# 3. TIME SERIES VALIDATION
# ==========================================

tscv = TimeSeriesSplit(
    n_splits=5,
    test_size=60
)

results = []

# ==========================================
# 4. TRAIN AND EVALUATE
# ==========================================

for fold, (train_idx, test_idx) in enumerate(
    tscv.split(X), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # --------------------------
    # RANDOM FOREST
    # --------------------------

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    rf_predictions = rf.predict(X_test)

    # --------------------------
    # XGBOOST
    # --------------------------

    xgb = XGBRegressor(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )

    xgb.fit(X_train, y_train)

    xgb_predictions = xgb.predict(X_test)

    # --------------------------
    # BASELINE
    # --------------------------

    baseline_predictions = X_test["lag_7"].values

    # --------------------------
    # METRICS
    # --------------------------

    results.append({
        "Fold": fold,

        "Baseline_MAE": mean_absolute_error(
            y_test, baseline_predictions
        ),

        "RF_MAE": mean_absolute_error(
            y_test, rf_predictions
        ),

        "XGB_MAE": mean_absolute_error(
            y_test, xgb_predictions
        ),

        "Baseline_RMSE": np.sqrt(
            mean_squared_error(
                y_test, baseline_predictions
            )
        ),

        "RF_RMSE": np.sqrt(
            mean_squared_error(
                y_test, rf_predictions
            )
        ),

        "XGB_RMSE": np.sqrt(
            mean_squared_error(
                y_test, xgb_predictions
            )
        )
    })

    print(f"\nFOLD {fold}")

    print(
        "Baseline MAE:",
        round(results[-1]["Baseline_MAE"], 2)
    )

    print(
        "Random Forest MAE:",
        round(results[-1]["RF_MAE"], 2)
    )

    print(
        "XGBoost MAE:",
        round(results[-1]["XGB_MAE"], 2)
    )

# ==========================================
# 5. FINAL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(results_df.round(2).to_string(index=False))

print("\nAVERAGE MODEL PERFORMANCE")

summary = results_df.drop(columns="Fold").mean()

print(summary.round(2))

# ==========================================
# 6. SAVE RESULTS
# ==========================================

output_path = (
    PROJECT_ROOT / "reports"
    / "xgboost_model_comparison.csv"
)

results_df.to_csv(output_path, index=False)

print("\nResults saved:", output_path)

# ==========================================
# 7. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": xgb.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nXGBOOST FEATURE IMPORTANCE")

print(importance.to_string(index=False))

print("\nXGBOOST FORECASTING COMPLETED!")
