
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. LOAD PROCESSED DATA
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
)

df = df.sort_index()

print("Dataset shape:", df.shape)

# ==========================================
# 2. DEFINE FEATURES AND TARGET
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
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print(
    "\nTraining period:",
    X_train.index.min(),
    "to",
    X_train.index.max()
)

print(
    "Testing period:",
    X_test.index.min(),
    "to",
    X_test.index.max()
)

# ==========================================
# 4. BASELINE MODEL
# ==========================================

baseline_predictions = X_test["lag_7"].values

# ==========================================
# 5. RANDOM FOREST MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# ==========================================
# 6. EVALUATION FUNCTION
# ==========================================

def evaluate_model(actual, predicted, model_name):

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print(f"\n{model_name}")
    print("-" * 35)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))


# ==========================================
# 7. COMPARE MODELS
# ==========================================

print("\n========== MODEL PERFORMANCE ==========")

evaluate_model(
    y_test,
    baseline_predictions,
    "Baseline Model (7-day lag)"
)

evaluate_model(
    y_test,
    predictions,
    "Random Forest Model"
)

# ==========================================
# 8. SAVE PREDICTIONS
# ==========================================

results = pd.DataFrame(
    {
        "actual_bookings": y_test.values,
        "baseline_prediction": baseline_predictions,
        "random_forest_prediction": predictions
    },
    index=y_test.index
)

results.to_csv(
    PROJECT_ROOT / "reports"
    / "demand_forecasting_predictions.csv"
)

print("\nPredictions saved successfully!")

# ==========================================
# 9. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

print("\nDEMAND FORECASTING COMPLETED!")
