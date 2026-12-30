import pandas as pd
from pathlib import Path

# Find project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset location
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hotels.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")

print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. First 5 Records:")
print(df.head().to_string())

print("\n3. Column Names:")
for column in df.columns:
    print(column)

print("\n4. Data Types:")
print(df.dtypes)

print("\n5. Missing Values:")
print(df.isnull().sum())

print("\n6. Duplicate Records:")
print(df.duplicated().sum())

print("\n========== INSPECTION COMPLETED ==========")