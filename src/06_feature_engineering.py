
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hotels.csv"

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "daily_model_dataset.csv"
)

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

print("Original dataset:", df.shape)

# ==========================================
# 3. CREATE ARRIVAL DATE
# ==========================================

month_mapping = {
    "January": 1, "February": 2,
    "March": 3, "April": 4,
    "May": 5, "June": 6,
    "July": 7, "August": 8,
    "September": 9, "October": 10,
    "November": 11, "December": 12
}

df["month_number"] = (
    df["arrival_date_month"].map(month_mapping)
)

df["arrival_date"] = pd.to_datetime({
    "year": df["arrival_date_year"],
    "month": df["month_number"],
    "day": df["arrival_date_day_of_month"]
}, errors="coerce")

# ==========================================
# 4. PREPARE HISTORICAL DEMAND AND REVENUE
# ==========================================

df["total_nights"] = (
    df["stays_in_week_nights"] +
    df["stays_in_weekend_nights"]
)

# Exclude cancelled reservations
df = df[df["is_canceled"] == 0].copy()

df = df[
    df["arrival_date"].notna() &
    (df["total_nights"] > 0) &
    (df["adr"] >= 0)
].copy()

# Estimated lodging revenue proxy
df["estimated_revenue"] = (
    df["adr"] * df["total_nights"]
)

# ==========================================
# 5. AGGREGATE DAILY DATA
# ==========================================

daily = (
    df.groupby("arrival_date")
    .agg(
        booking_count=("hotel", "count"),
        total_nights=("total_nights", "sum"),
        estimated_revenue=("estimated_revenue", "sum")
    )
)

# Include dates without arrivals
all_dates = pd.date_range(
    start=daily.index.min(),
    end=daily.index.max(),
    freq="D"
)

daily = daily.reindex(all_dates, fill_value=0)

daily.index.name = "arrival_date"

print("\nDaily dataset:", daily.shape)

# ==========================================
# 6. CALENDAR FEATURES
# ==========================================

daily["day_of_week"] = daily.index.day_of_week
daily["day_of_month"] = daily.index.day
daily["month"] = daily.index.month
daily["quarter"] = daily.index.quarter
daily["day_of_year"] = daily.index.day_of_year

daily["is_weekend"] = (
    daily["day_of_week"] >= 5
).astype(int)

# ==========================================
# 7. BOOKING LAG FEATURES
# ==========================================

for lag in [1, 7, 14, 28]:

    daily[f"lag_{lag}"] = (
        daily["booking_count"].shift(lag)
    )

# ==========================================
# 8. BOOKING ROLLING FEATURES
# ==========================================

daily["rolling_mean_7"] = (
    daily["booking_count"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

daily["rolling_mean_28"] = (
    daily["booking_count"]
    .shift(1)
    .rolling(window=28)
    .mean()
)

# ==========================================
# 9. REVENUE LAG FEATURES
# ==========================================

for lag in [1, 7, 14, 28]:

    daily[f"revenue_lag_{lag}"] = (
        daily["estimated_revenue"].shift(lag)
    )

# ==========================================
# 10. REVENUE ROLLING FEATURES
# ==========================================

daily["revenue_rolling_mean_7"] = (
    daily["estimated_revenue"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

daily["revenue_rolling_mean_28"] = (
    daily["estimated_revenue"]
    .shift(1)
    .rolling(window=28)
    .mean()
)

# ==========================================
# 11. REMOVE ROWS WITHOUT HISTORY
# ==========================================

daily = daily.dropna().copy()

# ==========================================
# 12. SAVE MODEL DATASET
# ==========================================

daily.to_csv(OUTPUT_PATH)

# ==========================================
# 13. FEATURE ENGINEERING REPORT
# ==========================================

print("\n========== FEATURE ENGINEERING REPORT ==========")

print("\nFinal dataset shape:")
print(daily.shape)

print("\nAll features:")
print(daily.columns.tolist())

print("\nFirst five records:")
print(daily.head())

print("\nMissing values:")
print(daily.isnull().sum())

print("\nRevenue feature verification:")

revenue_features = [
    "estimated_revenue",
    "revenue_lag_1",
    "revenue_lag_7",
    "revenue_lag_14",
    "revenue_lag_28",
    "revenue_rolling_mean_7",
    "revenue_rolling_mean_28"
]

print(daily[revenue_features].head())

print("\nSaved successfully:")
print(OUTPUT_PATH)

print("\nFEATURE ENGINEERING COMPLETED!")
