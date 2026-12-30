
import pandas as pd
from pathlib import Path

# ==========================================
# PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("Preparing dashboard datasets...")

# ==========================================
# 1. LOAD DATA
# ==========================================

daily_df = pd.read_csv(
    PROCESSED_DIR / "daily_model_dataset.csv",
    parse_dates=["arrival_date"]
)

raw_df = pd.read_csv(DATA_DIR / "raw" / "hotels.csv")

raw_df["arrival_date"] = pd.to_datetime(
    raw_df["arrival_date_year"].astype(str) + "-" +
    raw_df["arrival_date_month"] + "-" +
    raw_df["arrival_date_day_of_month"].astype(str),
    errors="coerce"
)

forecast_df = pd.read_csv(
    REPORTS_DIR / "30_day_demand_revenue_forecast.csv",
    parse_dates=["forecast_date"]
)

print("\nFiles loaded successfully!")

# ==========================================
# 2. EXECUTIVE KPI SUMMARY
# ==========================================

# Calculate total nights
raw_df["total_nights"] = (
    raw_df["stays_in_week_nights"].fillna(0)
    + raw_df["stays_in_weekend_nights"].fillna(0)
)

# Separate confirmed bookings
confirmed_df = raw_df[
    raw_df["is_canceled"] == 0
].copy()

confirmed_bookings = len(confirmed_df)

# Apply the same revenue-quality filters as Script 04
confirmed_df = confirmed_df[
    (confirmed_df["total_nights"] > 0) &
    (confirmed_df["adr"] >= 0) &
    (confirmed_df["arrival_date"].notna())
].copy()

# Calculate estimated room revenue proxy
confirmed_df["estimated_revenue"] = (
    confirmed_df["adr"] * confirmed_df["total_nights"]
)

total_bookings = len(raw_df)
total_cancellations = int(raw_df["is_canceled"].sum())

cancellation_rate = (
    total_cancellations / total_bookings
) * 100

total_nights = confirmed_df["total_nights"].sum()

total_estimated_revenue = (
    confirmed_df["estimated_revenue"].sum()
)

average_adr = confirmed_df["adr"].mean()

kpi_df = pd.DataFrame({
    "metric": [
        "Total Bookings",
        "Confirmed Bookings",
        "Total Cancellations",
        "Cancellation Rate (%)",
        "Confirmed Stay Nights",
        "Estimated Revenue Proxy",
        "Average ADR - Confirmed"
    ],
    "value": [
        total_bookings,
        confirmed_bookings,
        total_cancellations,
        round(cancellation_rate, 2),
        int(total_nights),
        round(total_estimated_revenue, 2),
        round(average_adr, 2)
    ]
})

kpi_df.to_csv(
    REPORTS_DIR / "dashboard_executive_kpis.csv",
    index=False
)

print("\nConfirmed bookings:", confirmed_bookings)
print("Cancelled bookings:", total_cancellations)

# ==========================================
# 3. HISTORICAL DAILY TRENDS
# ==========================================

historical_df = daily_df[
    [
        "arrival_date",
        "booking_count",
        "estimated_revenue",
        "total_nights"
    ]
].copy()

historical_df.to_csv(
    REPORTS_DIR / "dashboard_historical_trends.csv",
    index=False
)

# ==========================================
# 4. MONTHLY REVENUE ANALYSIS
# ==========================================

confirmed_df["arrival_date"] = pd.to_datetime({
    "year": confirmed_df["arrival_date_year"],
    "month": confirmed_df["arrival_date_month"].map({
        "January": 1,
        "February": 2,
        "March": 3,
        "April": 4,
        "May": 5,
        "June": 6,
        "July": 7,
        "August": 8,
        "September": 9,
        "October": 10,
        "November": 11,
        "December": 12
    }),
    "day": confirmed_df["arrival_date_day_of_month"]
})

monthly_df = (
    confirmed_df.groupby(
        confirmed_df["arrival_date"].dt.to_period("M")
    )
    .agg(
        bookings=("arrival_date", "count"),
        estimated_revenue=("estimated_revenue", "sum"),
        total_nights=("total_nights", "sum")
    )
    .reset_index()
)

monthly_df["arrival_date"] = (
    monthly_df["arrival_date"].astype(str)
)

monthly_df.to_csv(
    REPORTS_DIR / "dashboard_monthly_analysis.csv",
    index=False
)

# ==========================================
# 5. MARKET SEGMENT ANALYSIS
# ==========================================

segment_df = (
    confirmed_df.groupby("market_segment")
    .agg(
        bookings=("market_segment", "count"),
        estimated_revenue=("estimated_revenue", "sum"),
        total_nights=("total_nights", "sum")
    )
    .reset_index()
)

segment_df["revenue_contribution_pct"] = (
    segment_df["estimated_revenue"]
    / segment_df["estimated_revenue"].sum()
) * 100

segment_df = segment_df.sort_values(
    "estimated_revenue",
    ascending=False
)

segment_df.to_csv(
    REPORTS_DIR / "dashboard_market_segments.csv",
    index=False
)


# ==========================================
# 6. HOTEL TYPE ANALYSIS
# ==========================================

hotel_df = (
    confirmed_df.groupby("hotel")
    .agg(
        bookings=("hotel", "count"),
        estimated_revenue=("estimated_revenue", "sum"),
        total_nights=("total_nights", "sum"),
        average_adr=("adr", "mean")
    )
    .reset_index()
)

hotel_df.to_csv(
    REPORTS_DIR / "dashboard_hotel_analysis.csv",
    index=False
)

# ==========================================
# 7. FORECAST DATA
# ==========================================

forecast_df.to_csv(
    REPORTS_DIR / "dashboard_forecast.csv",
    index=False
)

# ==========================================
# 8. COMPLETION SUMMARY
# ==========================================

print("\n========== DASHBOARD DATA SUMMARY ==========")

print("\nExecutive KPIs:")
print(kpi_df)

print("\nMonthly Analysis:")
print(monthly_df.head())

print("\nMarket Segment Analysis:")
print(segment_df)

print("\nHotel Analysis:")
print(hotel_df)

print("\nForecast Preview:")
print(forecast_df.head())

print("\nAll dashboard datasets saved successfully!")

print("\nGenerated files:")
print("1. dashboard_executive_kpis.csv")
print("2. dashboard_historical_trends.csv")
print("3. dashboard_monthly_analysis.csv")
print("4. dashboard_market_segments.csv")
print("5. dashboard_hotel_analysis.csv")
print("6. dashboard_forecast.csv")
