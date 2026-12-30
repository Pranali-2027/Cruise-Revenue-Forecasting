
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBRegressor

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

REPORT_PATH.mkdir(exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

FORECAST_DAYS = 30

# ==========================================
# 2. LOAD HISTORICAL DATA
# ==========================================

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["arrival_date"],
    index_col="arrival_date"
).sort_index()

print("Historical dataset:", df.shape)

# ==========================================
# 3. DEFINE FEATURES
# ==========================================

demand_features = [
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

revenue_features = demand_features + [
    "revenue_lag_1",
    "revenue_lag_7",
    "revenue_lag_14",
    "revenue_lag_28",
    "revenue_rolling_mean_7",
    "revenue_rolling_mean_28"
]

# ==========================================
# 4. TRAIN DEMAND MODEL
# ==========================================

X_demand = df[demand_features]
y_demand = df["booking_count"]

demand_model = XGBRegressor(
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

demand_model.fit(X_demand, y_demand)

print("\nDemand model trained successfully!")

# ==========================================
# 5. TRAIN REVENUE MODEL
# ==========================================

X_revenue = df[revenue_features]
y_revenue = df["estimated_revenue"]

revenue_model = XGBRegressor(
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

revenue_model.fit(X_revenue, y_revenue)

print("Revenue model trained successfully!")

# ==========================================
# 6. PREPARE HISTORICAL SERIES
# ==========================================

demand_history = df["booking_count"].astype(float).tolist()

revenue_history = df["estimated_revenue"].astype(float).tolist()

last_date = df.index.max()

forecast_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=FORECAST_DAYS,
    freq="D"
)

# ==========================================
# 7. BUILD FUTURE FEATURES
# ==========================================

def create_future_features(date, demand_values, revenue_values):

    features = {
        "day_of_week": date.day_of_week,
        "day_of_month": date.day,
        "month": date.month,
        "quarter": date.quarter,
        "day_of_year": date.day_of_year,
        "is_weekend": int(date.day_of_week >= 5),

        "lag_1": demand_values[-1],
        "lag_7": demand_values[-7],
        "lag_14": demand_values[-14],
        "lag_28": demand_values[-28],

        "rolling_mean_7": np.mean(demand_values[-7:]),
        "rolling_mean_28": np.mean(demand_values[-28:]),

        "revenue_lag_1": revenue_values[-1],
        "revenue_lag_7": revenue_values[-7],
        "revenue_lag_14": revenue_values[-14],
        "revenue_lag_28": revenue_values[-28],

        "revenue_rolling_mean_7": np.mean(revenue_values[-7:]),
        "revenue_rolling_mean_28": np.mean(revenue_values[-28:])
    }

    return features

# ==========================================
# 8. RECURSIVE 30-DAY FORECAST
# ==========================================

forecast_results = []

for forecast_date in forecast_dates:

    future_features = create_future_features(
        forecast_date,
        demand_history,
        revenue_history
    )

    # Prepare demand input
    demand_input = pd.DataFrame(
        [future_features],
        columns=demand_features
    )

    # Predict demand
    predicted_demand = demand_model.predict(
        demand_input
    )[0]

    predicted_demand = max(0, predicted_demand)

    # Prepare revenue input
    revenue_input = pd.DataFrame(
        [future_features],
        columns=revenue_features
    )

    # Predict revenue
    predicted_revenue = revenue_model.predict(
        revenue_input
    )[0]

    predicted_revenue = max(0, predicted_revenue)

    # Store predictions
    forecast_results.append({
        "forecast_date": forecast_date,
        "predicted_bookings": round(predicted_demand),
        "predicted_revenue": round(predicted_revenue, 2)
    })

    # Add predictions to history
    # so the next day can use them
    demand_history.append(predicted_demand)
    revenue_history.append(predicted_revenue)

# ==========================================
# 9. CREATE FORECAST DATAFRAME
# ==========================================

forecast_df = pd.DataFrame(forecast_results)

forecast_df = forecast_df.set_index("forecast_date")

print("\n========== 30-DAY FORECAST ==========")

print(forecast_df.to_string())

# ==========================================
# 10. BUSINESS SUMMARY
# ==========================================

print("\n========== BUSINESS SUMMARY ==========")

print(
    "Total predicted bookings:",
    int(forecast_df["predicted_bookings"].sum())
)

print(
    "Total predicted revenue:",
    round(forecast_df["predicted_revenue"].sum(), 2)
)

print(
    "Average daily bookings:",
    round(forecast_df["predicted_bookings"].mean(), 2)
)

print(
    "Average daily revenue:",
    round(forecast_df["predicted_revenue"].mean(), 2)
)

# ==========================================
# 11. SAVE FORECAST
# ==========================================

output_path = (
    REPORT_PATH / "30_day_demand_revenue_forecast.csv"
)

forecast_df.to_csv(output_path)

print("\nForecast saved:", output_path)

# ==========================================
# 12. DEMAND FORECAST CHART
# ==========================================

plt.figure(figsize=(13, 5))

plt.plot(
    forecast_df.index,
    forecast_df["predicted_bookings"],
    marker="o",
    label="Predicted Bookings"
)

plt.title("Next 30 Days - Demand Forecast")
plt.xlabel("Date")
plt.ylabel("Predicted Bookings")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "30_day_demand_forecast.png",
    dpi=300
)

plt.show()

# ==========================================
# 13. REVENUE FORECAST CHART
# ==========================================

plt.figure(figsize=(13, 5))

plt.plot(
    forecast_df.index,
    forecast_df["predicted_revenue"],
    marker="o",
    label="Predicted Revenue"
)

plt.title("Next 30 Days - Revenue Forecast")
plt.xlabel("Date")
plt.ylabel("Predicted Estimated Revenue")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "30_day_revenue_forecast.png",
    dpi=300
)

plt.show()

print("\n30-DAY FORECASTING COMPLETED SUCCESSFULLY!")
