
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "daily_model_dataset.csv"
)

REPORT_PATH = PROJECT_ROOT / "reports"
FIGURE_PATH = REPORT_PATH / "figures"

REPORT_PATH.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["arrival_date"],
    index_col="arrival_date"
).sort_index()

# ==========================================
# 3. FEATURES AND TARGET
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
# 4. CHRONOLOGICAL SPLIT
# ==========================================

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print(
    "Test period:",
    X_test.index.min().date(),
    "to",
    X_test.index.max().date()
)

# ==========================================
# 5. BASELINE MODEL
# ==========================================

baseline_predictions = X_test["lag_7"].to_numpy()

# ==========================================
# 6. TRAIN XGBOOST
# ==========================================

model = XGBRegressor(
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

model.fit(X_train, y_train)

raw_predictions = model.predict(X_test)

# Booking counts cannot be negative.
# Keep raw predictions for diagnostic comparison.
predictions = np.maximum(raw_predictions, 0)

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


baseline_metrics = calculate_metrics(
    y_test, baseline_predictions
)

xgb_raw_metrics = calculate_metrics(
    y_test, raw_predictions
)

xgb_metrics = calculate_metrics(
    y_test, predictions
)

print("\n========== MODEL COMPARISON ==========")

print("\nBASELINE")
for key, value in baseline_metrics.items():
    print(key, ":", round(value, 4))

print("\nXGBOOST - RAW")
for key, value in xgb_raw_metrics.items():
    print(key, ":", round(value, 4))

print("\nXGBOOST - NON-NEGATIVE")
for key, value in xgb_metrics.items():
    print(key, ":", round(value, 4))

improvement = (
    (baseline_metrics["MAE"] - xgb_metrics["MAE"])
    / baseline_metrics["MAE"]
) * 100

print("\nMAE improvement over baseline:")
print(round(improvement, 2), "%")

# Positive bias = underprediction
bias = np.mean(y_test.to_numpy() - predictions)

print("\nMean prediction bias:", round(bias, 2))

# ==========================================
# 8. SAVE PREDICTIONS
# ==========================================

results = pd.DataFrame({
    "actual_bookings": y_test.to_numpy(),
    "baseline_prediction": baseline_predictions,
    "raw_xgboost_prediction": raw_predictions,
    "predicted_bookings": predictions
}, index=y_test.index)

results["prediction_error"] = (
    results["actual_bookings"] -
    results["predicted_bookings"]
)

results.to_csv(
    REPORT_PATH / "final_xgboost_predictions.csv"
)

# ==========================================
# 9. ACTUAL VS PREDICTED
# ==========================================

plt.figure(figsize=(13, 5))

plt.plot(
    results.index,
    results["actual_bookings"],
    label="Actual Demand"
)

plt.plot(
    results.index,
    results["predicted_bookings"],
    label="XGBoost Prediction"
)

plt.title("Actual vs Predicted Daily Booking Demand")
plt.xlabel("Date")
plt.ylabel("Bookings")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "actual_vs_predicted.png",
    dpi=300
)

plt.show()

# ==========================================
# 10. ERROR DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    results["prediction_error"],
    bins=30,
    kde=True
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2
)

plt.title("XGBoost Prediction Error Distribution")
plt.xlabel("Actual - Predicted Bookings")
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "prediction_error.png",
    dpi=300
)

plt.show()

# ==========================================
# 11. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(
    "Importance",
    ascending=True
)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("XGBoost Feature Importance")
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "xgboost_feature_importance.png",
    dpi=300
)

plt.show()

print("\nEvaluation reports saved in:", REPORT_PATH)
print("\nMODEL EVALUATION COMPLETED!")
