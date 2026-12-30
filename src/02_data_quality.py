
import pandas as pd
from pathlib import Path

# 1. Load dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hotels.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("          DATA QUALITY ANALYSIS")
print("=" * 55)

# 2. Missing value percentage
missing = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

print("\nMISSING VALUE REPORT")
print(missing[missing["Missing_Count"] > 0])

# 3. Duplicate analysis
print("\nDUPLICATE ANALYSIS")
print("Exact duplicate rows:", df.duplicated().sum())
print("Original records:", len(df))

# 4. Cancellation analysis
print("\nCANCELLATION ANALYSIS")
print(df["is_canceled"].value_counts())

cancellation_rate = df["is_canceled"].mean() * 100

print(
    f"Cancellation rate: {cancellation_rate:.2f}%"
)

# 5. ADR analysis
print("\nAVERAGE DAILY RATE ANALYSIS")
print(df["adr"].describe())

# 6. Booking segment analysis
print("\nMARKET SEGMENT DISTRIBUTION")
print(df["market_segment"].value_counts())

# 7. Hotel type analysis
print("\nHOTEL DISTRIBUTION")
print(df["hotel"].value_counts())

# 8. Save report
REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_report.csv"

missing.to_csv(REPORT_PATH)

print("\nReport saved successfully!")
print(REPORT_PATH)

print("\nDATA QUALITY ANALYSIS COMPLETED")
