
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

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

# Five chronological validation folds
tscv = TimeSeriesSplit(
    n_splits=5,
    test_size=60
)

results = []

for fold, (train_idx, test_idx) in enumerate(
    tscv.split(X), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Random Forest
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Baseline: previous 7-day demand
    baseline = X_test["lag_7"].values

    rf_mae = mean_absolute_error(
        y_test, predictions
    )

    rf_rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    baseline_mae = mean_absolute_error(
        y_test, baseline
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_test, baseline)
    )

    results.append({
        "Fold": fold,
        "Test_Start": X_test.index.min().date(),
        "Test_End": X_test.index.max().date(),
        "RF_MAE": rf_mae,
        "RF_RMSE": rf_rmse,
        "Baseline_MAE": baseline_mae,
        "Baseline_RMSE": baseline_rmse
    })

    print(f"\nFOLD {fold}")
    print("Test period:", X_test.index.min().date(),
          "to", X_test.index.max().date())
    print("Random Forest MAE:", round(rf_mae, 2))
    print("Baseline MAE:", round(baseline_mae, 2))

# Summary
results_df = pd.DataFrame(results)

print("\n========== VALIDATION RESULTS ==========")
print(results_df.round(2).to_string(index=False))

print("\nAVERAGE PERFORMANCE")
print(
    results_df[
        ["RF_MAE", "RF_RMSE",
         "Baseline_MAE", "Baseline_RMSE"]
    ].mean().round(2)
)

output_path = (
    PROJECT_ROOT / "reports"
    / "time_series_validation.csv"
)

results_df.to_csv(output_path, index=False)

print("\nValidation report saved:", output_path)
print("\nTIME SERIES VALIDATION COMPLETED!")
