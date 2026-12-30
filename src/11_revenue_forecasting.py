
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "daily_model_dataset.csv"
REPORT_PATH = PROJECT_ROOT / "reports"
FIGURE_PATH = REPORT_PATH / "figures"

REPORT_PATH.mkdir(exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

# 2. Load dataset
df = pd.read_csv(
    DATA_PATH,
    parse_dates=["arrival_date"],
    index_col="arrival_date"
).sort_index()

print("Dataset shape:", df.shape)

# 3. Define forecasting features
# Only use information available before the forecast date.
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
    "rolling_mean_28",

    "revenue_lag_1",
    "revenue_lag_7",
    "revenue_lag_14",
    "revenue_lag_28",
    "revenue_rolling_mean_7",
    "revenue_rolling_mean_28"
]

X = df[features]
y = df["estimated_revenue"]

# 4. Chronological train-test split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Test period:", X_test.index.min(), "to", X_test.index.max())

# 5. Baseline forecast
baseline_predictions = X_test["revenue_lag_7"].values

# 6. Random Forest
rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

# 7. XGBoost
xgb_model = XGBRegressor(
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

xgb_model.fit(X_train, y_train)
xgb_predictions = xgb_model.predict(X_test)

# 8. Evaluation function
def evaluate_model(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4)
    }

results = pd.DataFrame([
    evaluate_model("Baseline - 7 Day Lag", y_test, baseline_predictions),
    evaluate_model("Random Forest", y_test, rf_predictions),
    evaluate_model("XGBoost", y_test, xgb_predictions)
])

print("\n========== REVENUE MODEL COMPARISON ==========")
print(results.to_string(index=False))

# 9. Save model comparison
results.to_csv(
    REPORT_PATH / "revenue_model_comparison.csv",
    index=False
)

# 10. Save predictions
prediction_df = pd.DataFrame({
    "actual_revenue": y_test,
    "baseline_prediction": baseline_predictions,
    "random_forest_prediction": rf_predictions,
    "xgboost_prediction": xgb_predictions
}, index=y_test.index)

prediction_df.to_csv(
    REPORT_PATH / "revenue_forecast_predictions.csv"
)

# 11. Actual vs predicted chart
plt.figure(figsize=(14, 6))

plt.plot(
    y_test.index,
    y_test.values,
    label="Actual Revenue"
)

plt.plot(
    y_test.index,
    xgb_predictions,
    label="XGBoost Revenue Prediction"
)

plt.title("Actual vs Predicted Daily Revenue")
plt.xlabel("Date")
plt.ylabel("Estimated Revenue")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "actual_vs_predicted_revenue.png",
    dpi=300
)

plt.show()

# 12. Feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": xgb_model.feature_importances_
}).sort_values("Importance", ascending=True)

plt.figure(figsize=(10, 7))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.title("XGBoost Revenue Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "revenue_feature_importance.png",
    dpi=300
)

plt.show()

print("\nRevenue forecasting reports saved successfully!")
print("REVENUE FORECASTING COMPLETED!")
