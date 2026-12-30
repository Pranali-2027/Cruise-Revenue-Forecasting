
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    PROJECT_ROOT / "data" / "raw" / "hotels.csv"
)

# Keep completed bookings
df = df[df["is_canceled"] == 0].copy()

# Calculate stay duration
df["total_nights"] = (
    df["stays_in_week_nights"] +
    df["stays_in_weekend_nights"]
)

# Remove invalid records
df = df[
    (df["total_nights"] > 0) &
    (df["adr"] >= 0)
].copy()

# Calculate estimated room revenue
df["estimated_revenue"] = (
    df["adr"] * df["total_nights"]
)

print("\n========== REVENUE KPIs ==========")

# KPI 1: Total revenue proxy
total_revenue = df["estimated_revenue"].sum()

print("\n1. Total Estimated Revenue:")
print(round(total_revenue, 2))

# KPI 2: Average revenue per booking
average_booking_revenue = df["estimated_revenue"].mean()

print("\n2. Average Revenue per Booking:")
print(round(average_booking_revenue, 2))

# KPI 3: Average revenue per occupied night
total_nights = df["total_nights"].sum()

average_revenue_per_night = (
    total_revenue / total_nights
)

print("\n3. Average Revenue per Occupied Night:")
print(round(average_revenue_per_night, 2))

# KPI 4: Revenue contribution by segment
segment_revenue = (
    df.groupby("market_segment")["estimated_revenue"]
    .sum()
)

segment_contribution = (
    segment_revenue / total_revenue * 100
).sort_values(ascending=False)

print("\n4. Revenue Contribution by Market Segment (%):")
print(segment_contribution.round(2))

# KPI 5: Average length of stay by hotel
average_stay = (
    df.groupby("hotel")["total_nights"]
    .mean()
)

print("\n5. Average Length of Stay by Hotel:")
print(average_stay.round(2))

# Save KPI report
kpi_report = pd.DataFrame({
    "KPI": [
        "Total Estimated Revenue",
        "Average Revenue per Booking",
        "Average Revenue per Occupied Night"
    ],
    "Value": [
        total_revenue,
        average_booking_revenue,
        average_revenue_per_night
    ]
})

kpi_report.to_csv(
    PROJECT_ROOT / "reports" / "revenue_kpis.csv",
    index=False
)

print("\nKPI report saved successfully!")
print("Revenue KPI analysis completed!")
