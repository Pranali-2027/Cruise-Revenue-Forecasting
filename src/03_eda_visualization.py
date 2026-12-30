
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --------------------------------
# 1. LOAD DATA
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hotels.csv"
FIGURE_PATH = PROJECT_ROOT / "reports" / "figures"

FIGURE_PATH.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("Dataset loaded:", df.shape)

# --------------------------------
# 2. CREATE ARRIVAL DATE
# --------------------------------

month_mapping = {
    "January": 1, "February": 2,
    "March": 3, "April": 4,
    "May": 5, "June": 6,
    "July": 7, "August": 8,
    "September": 9, "October": 10,
    "November": 11, "December": 12
}

df["arrival_month_number"] = (
    df["arrival_date_month"].map(month_mapping)
)

df["arrival_date"] = pd.to_datetime(
    {
        "year": df["arrival_date_year"],
        "month": df["arrival_month_number"],
        "day": df["arrival_date_day_of_month"]
    },
    errors="coerce"
)

print("\nArrival date created successfully.")

# --------------------------------
# 3. MONTHLY BOOKING DEMAND
# --------------------------------

monthly_bookings = (
    df.groupby(df["arrival_date"].dt.to_period("M"))
      .size()
)

monthly_bookings.index = monthly_bookings.index.astype(str)

plt.figure(figsize=(12, 5))

monthly_bookings.plot(marker="o")

plt.title("Monthly Booking Demand")
plt.xlabel("Arrival Month")
plt.ylabel("Number of Bookings")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "monthly_booking_demand.png",
    dpi=300
)

plt.show()

# --------------------------------
# 4. CANCELLATION RATE BY HOTEL
# --------------------------------

cancellation = (
    df.groupby("hotel")["is_canceled"]
      .mean() * 100
)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=cancellation.index,
    y=cancellation.values
)

plt.title("Cancellation Rate by Hotel")
plt.xlabel("Hotel Type")
plt.ylabel("Cancellation Rate (%)")

plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "cancellation_by_hotel.png",
    dpi=300
)

plt.show()

# --------------------------------
# 5. BOOKINGS BY MARKET SEGMENT
# --------------------------------

segment_counts = df["market_segment"].value_counts()

plt.figure(figsize=(10, 5))

sns.barplot(
    x=segment_counts.values,
    y=segment_counts.index
)

plt.title("Bookings by Market Segment")
plt.xlabel("Number of Bookings")
plt.ylabel("Market Segment")

plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "market_segment.png",
    dpi=300
)

plt.show()

# --------------------------------
# 6. ADR DISTRIBUTION
# --------------------------------

# Limit the chart to the 99th percentile
# for readability. Original data is unchanged.

adr_limit = df["adr"].quantile(0.99)

adr_for_plot = df.loc[
    df["adr"].between(0, adr_limit),
    "adr"
]

plt.figure(figsize=(10, 5))

sns.histplot(
    adr_for_plot,
    bins=40,
    kde=True
)

plt.title("Average Daily Rate Distribution")
plt.xlabel("ADR")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "adr_distribution.png",
    dpi=300
)

plt.show()

# --------------------------------
# 7. SAVE MONTHLY DATA
# --------------------------------

monthly_report = pd.DataFrame({
    "month": monthly_bookings.index,
    "booking_count": monthly_bookings.values
})

monthly_report.to_csv(
    PROJECT_ROOT / "reports" / "monthly_booking_analysis.csv",
    index=False
)

print("\nAll visualizations generated successfully!")
print("Saved in:", FIGURE_PATH)
