
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# =====================================
# 1. LOAD DATA
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hotels.csv"

FIGURE_PATH = PROJECT_ROOT / "reports" / "figures"
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)

# =====================================
# 2. CREATE ARRIVAL DATE
# =====================================

month_mapping = {
    "January": 1, "February": 2,
    "March": 3, "April": 4,
    "May": 5, "June": 6,
    "July": 7, "August": 8,
    "September": 9, "October": 10,
    "November": 11, "December": 12
}

df["month_number"] = df["arrival_date_month"].map(month_mapping)

df["arrival_date"] = pd.to_datetime({
    "year": df["arrival_date_year"],
    "month": df["month_number"],
    "day": df["arrival_date_day_of_month"]
}, errors="coerce")

# =====================================
# 3. DATA PREPARATION
# =====================================

df["total_nights"] = (
    df["stays_in_week_nights"] +
    df["stays_in_weekend_nights"]
)

# Exclude cancelled bookings
revenue_df = df[df["is_canceled"] == 0].copy()

# Remove invalid records for this analysis
revenue_df = revenue_df[
    (revenue_df["total_nights"] > 0) &
    (revenue_df["adr"] >= 0) &
    (revenue_df["arrival_date"].notna())
].copy()

# Calculate estimated room revenue proxy
revenue_df["estimated_revenue"] = (
    revenue_df["adr"] * revenue_df["total_nights"]
)

print("\nRevenue dataset shape:", revenue_df.shape)

print(
    "\nTotal estimated room revenue proxy:",
    round(revenue_df["estimated_revenue"].sum(), 2)
)

# =====================================
# 4. REVENUE BY HOTEL TYPE
# =====================================

hotel_revenue = (
    revenue_df.groupby("hotel")["estimated_revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nREVENUE BY HOTEL TYPE")
print(hotel_revenue.round(2))

plt.figure(figsize=(8, 5))

sns.barplot(
    x=hotel_revenue.index,
    y=hotel_revenue.values
)

plt.title("Estimated Revenue by Hotel Type")
plt.xlabel("Hotel Type")
plt.ylabel("Estimated Revenue Proxy")

plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "revenue_by_hotel.png",
    dpi=300
)

plt.show()

# =====================================
# 5. REVENUE BY MARKET SEGMENT
# =====================================

segment_revenue = (
    revenue_df.groupby("market_segment")["estimated_revenue"]
    .sum()
    .sort_values(ascending=False)
)

print("\nREVENUE BY MARKET SEGMENT")
print(segment_revenue.round(2))

plt.figure(figsize=(10, 5))

sns.barplot(
    x=segment_revenue.values,
    y=segment_revenue.index
)

plt.title("Estimated Revenue by Market Segment")
plt.xlabel("Estimated Revenue Proxy")
plt.ylabel("Market Segment")

plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "revenue_by_segment.png",
    dpi=300
)

plt.show()

# =====================================
# 6. MONTHLY REVENUE ANALYSIS
# =====================================

monthly_revenue = (
    revenue_df.groupby(
        revenue_df["arrival_date"].dt.to_period("M")
    )["estimated_revenue"]
    .sum()
)

monthly_revenue.index = monthly_revenue.index.astype(str)

print("\nMONTHLY REVENUE")
print(monthly_revenue.round(2))

plt.figure(figsize=(12, 5))

monthly_revenue.plot(marker="o")

plt.title("Monthly Estimated Revenue Trend")
plt.xlabel("Arrival Month")
plt.ylabel("Estimated Revenue Proxy")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "monthly_revenue.png",
    dpi=300
)

plt.show()

# =====================================
# 7. SAVE ANALYSIS REPORT
# =====================================

revenue_report = pd.DataFrame({
    "month": monthly_revenue.index,
    "estimated_revenue": monthly_revenue.values
})

revenue_report.to_csv(
    PROJECT_ROOT / "reports" / "monthly_revenue.csv",
    index=False
)

print("\nAll revenue analysis completed successfully!")
print("Reports saved in:", PROJECT_ROOT / "reports")
