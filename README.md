# Cruise Revenue Forecasting & Demand Analytics

An end-to-end data science and business intelligence project focused on booking demand analysis, revenue estimation, forecasting, and interactive dashboard reporting.

## Project Overview

This project explores how historical booking data can be used to understand customer booking patterns, analyze revenue performance, and forecast future demand.

The project uses a publicly available Hotel Booking Demand dataset as a **revenue-management analogue** for the cruise and hospitality industry. It is an independent portfolio project and does not use Royal Caribbean Group's internal or operational data.

The objective is to demonstrate practical skills in data analysis, feature engineering, machine learning, time-series validation, revenue forecasting, and business intelligence.

## Business Objectives

- Analyze historical booking and cancellation patterns.
- Identify key revenue-contributing market segments.
- Compare revenue performance across hotel types.
- Develop machine learning models for booking demand forecasting.
- Forecast estimated revenue using historical booking trends.
- Present business insights through an interactive Power BI dashboard.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Forecasting | Time-series analysis, lag features, rolling statistics |
| Business Intelligence | Microsoft Power BI |
| Development | VS Code, Jupyter |

## Dataset

**Dataset:** Hotel Booking Demand

**Source:** [TidyTuesday – Hotel Booking Dataset](https://github.com/rfordatascience/tidytuesday/blob/master/data/2020/2020-02-11/hotels.csv)

- Records: 119,390 bookings
- Features: 32 columns
- Historical data: 2015–2017
- Includes booking status, arrival dates, hotel type, market segment, average daily rate (ADR), and stay duration.

The dataset is used to demonstrate transferable revenue-management analytics concepts. It is not cruise booking data.

## Project Workflow

### 1. Data Understanding and Quality Analysis
- Dataset inspection and structural analysis.
- Missing-value and duplicate-record analysis.
- Booking cancellation analysis.
- Identification of revenue-related data quality issues.

### 2. Exploratory Data Analysis
- Booking trends over time.
- Cancellation patterns by hotel type.
- ADR distribution.
- Market segment analysis.
- Revenue comparison across hotel categories.

### 3. Revenue Analytics
Estimated room revenue is calculated using:

`Estimated Revenue = ADR × Total Nights`

Revenue calculations use confirmed bookings that pass the applicable data-quality filters.

Key business metrics include:
- Total bookings
- Confirmed bookings
- Cancellation rate
- Estimated revenue proxy
- Average ADR
- Revenue contribution by market segment

### 4. Feature Engineering
Created daily-level forecasting data with features such as:
- Calendar features
- Booking demand
- Total stay nights
- Estimated revenue
- Lag features
- Rolling averages

### 5. Demand Forecasting
Developed and evaluated:
- Baseline forecasting model
- Random Forest
- XGBoost

Chronological time-series validation was used to evaluate model performance across five folds.

### 6. Revenue Forecasting
Developed revenue prediction models using historical revenue patterns and engineered features.

Models compared:
- Baseline
- Random Forest
- XGBoost

### 7. Future Forecasting
Generated a 30-day recursive forecast for September 2017, following the historical dataset period.

### 8. Power BI Dashboard
Created an interactive dashboard containing five report pages:

1. Executive Overview
2. Market Segment Analysis
3. Hotel Performance
4. 30-Day Forecast
5. Model Performance

## Model Performance

### Demand Forecasting – Five-Fold Time-Series Validation

| Model | Average MAE | Average RMSE |
|---|---:|---:|
| Baseline | 25.54 | 32.82 |
| Random Forest | 19.96 | 25.42 |
| XGBoost | **18.97** | **24.62** |

XGBoost achieved the lowest average MAE and RMSE among the three demand forecasting approaches in this validation experiment.

### Revenue Forecasting

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline | 9,875.94 | 12,147.33 | 0.2557 |
| Random Forest | 7,407.22 | 9,536.64 | 0.5413 |
| XGBoost | **7,118.28** | **9,153.76** | **0.5774** |

XGBoost achieved the best results among the evaluated revenue forecasting models.

*Note: Demand and revenue metrics are calculated on their respective evaluation setups. They should not be compared directly.*

## Business Insights

- The dataset contains 119,390 total bookings.
- There are 75,166 confirmed bookings.
- There are 44,224 cancelled bookings.
- The overall cancellation rate is 37.04%.
- The estimated revenue proxy is approximately 25.996 million dataset currency units.
- Online Travel Agencies contribute the largest share of estimated revenue, at approximately 52.76%.
- City Hotel and Resort Hotel show different revenue and ADR characteristics.

## Project Structure

```text
Cruise-Revenue-Forecasting/
│
├── data/
│   ├── raw/
│   │   └── hotels.csv
│   └── processed/
│       └── daily_model_dataset.csv
│
├── src/
│   ├── 01_check_dataset.py
│   ├── 02_data_quality.py
│   ├── 03_eda_visualization.py
│   ├── 04_revenue_analysis.py
│   ├── 05_revenue_kpis.py
│   ├── 06_feature_engineering.py
│   ├── 07_demand_forecasting.py
│   ├── 08_time_series_validation.py
│   ├── 09_xgboost_forecasting.py
│   ├── 10_model_evaluation.py
│   ├── 11_revenue_forecasting.py
│   ├── 12_future_forecast.py
│   └── 13_dashboard_data_preparation.py
│
├── reports/
│   ├── figures/
│   ├── dashboard_executive_kpis.csv
│   ├── dashboard_forecast.csv
│   ├── dashboard_historical_trends.csv
│   ├── dashboard_hotel_analysis.csv
│   ├── dashboard_market_segments.csv
│   ├── dashboard_monthly_analysis.csv
│   └── model evaluation and analysis reports
│
├── models/
├── notebooks/
├── requirements.txt
├── Cruise_Revenue_Forecasting_Dashboard.pbix
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Pranali-2027/Cruise-Revenue-Forecasting.git
cd Cruise-Revenue-Forecasting
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

Windows PowerShell:

```powershell
.venv\Scripts\Activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Python scripts

Run the scripts in numerical order:

```bash
python src/01_check_dataset.py
python src/02_data_quality.py
python src/03_eda_visualization.py
python src/04_revenue_analysis.py
python src/05_revenue_kpis.py
python src/06_feature_engineering.py
python src/07_demand_forecasting.py
python src/08_time_series_validation.py
python src/09_xgboost_forecasting.py
python src/10_model_evaluation.py
python src/11_revenue_forecasting.py
python src/12_future_forecast.py
python src/13_dashboard_data_preparation.py
```

### 5. Open the Power BI Dashboard

Open:

`Cruise_Revenue_Forecasting_Dashboard.pbix`

The dashboard uses the generated CSV files in the `reports/` directory.

## Limitations and Future Improvements

- The dataset represents hotel bookings, not actual cruise reservations.
- The 30-day forecast is a historical continuation into September 2017, not a live forecast.
- Recursive forecasting can accumulate prediction errors.
- The current forecasting approach does not incorporate external factors such as pricing changes, holidays, economic conditions, or marketing campaigns.
- The demand model's holdout-test R² is slightly negative, despite a lower MAE than the baseline. Further model improvement and evaluation are needed.
- Future work could include prediction intervals, external demand drivers, richer validation, and deployment through an API or interactive application.

## Author

**Pranali Misal**

B.Tech – Electronics & Telecommunication Engineering

Skills: Python | Data Science | Machine Learning | XGBoost | Forecasting | Power BI

